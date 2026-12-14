//! Gameplay tasks: async gameplay logic, such as a character's life or a round's phases, that the application's tick
//! polls.
//!
//! The application owns a [`Runtime`] beside its other state, and the runtime owns the context its tasks reach, such
//! as the world scope and the systems they drive. Start tasks with [`Runtime::spawn`], [`Runtime::spawn_on`], or
//! [`Runtime::attach`]. From each simulation step, call [`Runtime::advance`] with the step's time, then
//! [`Runtime::poll`] before and after the systems whose messages tasks await. A task can wait for animation root
//! motion or a ray query's answer and continue in the same tick.
//!
//! Tasks wait on time through a [`Loop`], and on everything else through the message bus:
//! - [`Loop::tick`] resolves at the loop's next tick with its simulation time since the wait began.
//! - [`Loop::sleep`] resolves once that much of the loop's simulation time has passed.
//! - [`Loop::every`] makes an [`Interval`], whose [`Interval::next`] resolves at a fixed rate of the loop's simulation
//!   time, for work that doesn't need every tick, such as an agent re-planning its route.
//! - [`DefaultListener::recv`] resolves with a channel's next message. A task keeps its own listeners, so it reads
//!   the same channels a system would.
//! - [`Tasks::with`] resolves on its first poll with the context the runtime owns.
//!
//! Tasks never read wall-clock time. A loop's clock moves only by the deltas [`Runtime::advance`] receives while it is
//! the active loop, so pausing, slowing, or fixing the step happens in one place, and every task polled in a tick
//! reads the same time.
//!
//! # Loops
//!
//! Every runtime starts with the game loop, [`Runtime::game_loop`], and the application adds others with
//! [`Runtime::add_loop`]. Tasks don't belong to a loop: hand a task the loops it uses and pick one in each wait. Only
//! the active loop moves, so [`Tasks::activate`] on a cutscene's loop suspends every task that waits on the game loop
//! until the game loop is active again, while the cutscene's own tasks keep ticking.
//!
//! # Waits and cancellation
//!
//! A wait stays registered only while its task keeps polling the future that made it: every poll numbers the task,
//! and a wait the latest poll did not register again no longer wakes the task. Dropping a wait future, as the losing
//! branch of a `select!` is, cancels it that way, and the runtime removes the waits a poll dropped once that poll
//! ends. A task that ends leaves no waits behind. Combinators that
//! poll every live branch on each poll, such as `select!` and `join!`, keep their branches registered. Do not hold a
//! pending wait in a combinator that polls only woken branches.
//!
//! A [`Loop::tick`] first polled in a poll takes over the tick wait the same task dropped in that poll, so a task
//! that selects over channel messages and ticks in a loop still counts every tick while messages keep winning, and a task
//! that switches from one Rust loop to another mid-tick resolves the new one's tick in the same poll. It takes over
//! only a tick wait on the same [`Loop`].
//!
//! Next, spawn the first entity behaviors with [`Runtime::spawn_on`].

#![expect(
	clippy::disallowed_types,
	reason = "Not given one owner yet; see \"Give the remaining shared state one owner\" in todo.md"
)]

use std::{
	cmp::{Ordering, Reverse},
	collections::{BinaryHeap, VecDeque},
	future::Future,
	marker::PhantomData,
	pin::Pin,
	sync::Arc,
	task::{ContextBuilder, Poll, Wake, Waker},
};

use smallvec::SmallVec;
use utils::{StableVec, StableVecHandle, r#async::FusedFuture, hash::HashMap, sync::Mutex};

use crate::{
	MediaTime,
	core::{
		factory::CreateMessage,
		handle::Handle,
		messaging::listener::{DefaultListener, Listener as _},
		messaging::message::DeleteMessage,
		messaging::message_bus::MessageScope,
	},
	simulation::time::Time,
};

type BoxedTask = Pin<Box<dyn Future<Output = ()> + 'static>>;

pub use utils::r#async::select_biased;

pub use crate::{and, perform};

/// Awaits related activities in written order, discarding their results.
///
/// Use this inside a [`perform!`] branch for activities that belong to the same update. Each expression is
/// created only after the previous one finishes, so successive calls can borrow the same mutable state.
/// If an activity suspends, the group suspends there; later activities start when it finishes.
///
/// Write `when future => { activities }` to run activities only if the event is ready at that point. The event is
/// polled once in the current task's context, then dropped. A pending event skips its activities without suspending
/// the group. Event futures must tolerate cancellation; keep their underlying listener or state between updates.
/// The body uses the same awaited activity syntax, and can suspend once selected, just like an ordinary activity.
#[macro_export]
macro_rules! and {
	() => {};
	(when $event:expr => { $($activities:tt)* } $($rest:tt)*) => {{
		// Keep the probe's borrow inside the condition and preserve the runtime's task context. A noop context would
		// prevent guards such as `Tasks::with` from accessing the state lent by `Runtime::poll`.
		if {
			let mut event = ::std::pin::pin!($event);
			::std::future::poll_fn(|context| {
				::std::task::Poll::Ready(::std::future::Future::poll(event.as_mut(), context).is_ready())
			}).await
		} {
			$crate::and! { $($activities)* }
		}
		$crate::and! { $($rest)* }
	}};
	(; $($rest:tt)*) => { $crate::and! { $($rest)* } };
	($activity:expr; $($rest:tt)*) => {{
		$activity.await;
		$crate::and! { $($rest)* }
	}};
	($activity:expr) => {{ $activity.await; }};
}

/// Repeats async branches, checking their waits in written order.
///
/// Write `when future => { actions }` to handle an event, or `each value = future => { actions }` to handle
/// repeated updates and use their results. Wait expressions are rebuilt for each selection and fused automatically.
/// The first ready wait chooses the branch, whose actions run to completion before another branch is chosen. An
/// await inside those actions can suspend the entire performance. Use `break` to end it or `return` to end the
/// enclosing task.
///
/// Add `always { actions }` for a shared step before each selection, including the first. It runs again after a
/// selected branch finishes, and may await while borrowing the same state as the branches. It does not run in
/// parallel with a branch or while a nested performance is active. `break` and `return` leave immediately.
///
/// Nest a performance inside a branch to replace the outer activities until that inner performance ends.
/// The original [`select_biased!`] branch syntax is also accepted; fuse those futures yourself.
#[macro_export]
macro_rules! perform {
	// Hooks run in the caller's scope, so they can borrow the same state as branches without a second future or task.
	(@branches [] [$($always:block)+]) => {
		loop { $($always)* }
	};
	(@branches [$($branches:tt)*] [$($always:block)*]) => {
		loop {
			$($always)*
			$crate::gameplay::tasks::select_biased! { $($branches)* }
		}
	};
	(@branches [$($branches:tt)*] [$($always:block)*] , $($rest:tt)*) => {
		$crate::perform!(@branches [$($branches)*] [$($always)*] $($rest)*)
	};
	(@branches [$($branches:tt)*] [$($always:block)*] always $actions:block $($rest:tt)*) => {
		$crate::perform!(@branches [$($branches)*] [$($always)* $actions] $($rest)*)
	};
	(@branches [$($branches:tt)*] [$($always:block)*] when $event:expr => $actions:block $($rest:tt)*) => {
		$crate::perform!(@branches [
			$($branches)*
			_ = $crate::utils::r#async::FutureExt::fuse($event) => $actions,
		] [$($always)*] $($rest)*)
	};
	(@branches [$($branches:tt)*] [$($always:block)*] each $value:pat = $event:expr => $actions:block $($rest:tt)*) => {
		$crate::perform!(@branches [
			$($branches)*
			$value = $crate::utils::r#async::FutureExt::fuse($event) => $actions,
		] [$($always)*] $($rest)*)
	};
	// Preserve raw `select_biased!` syntax when it is mixed with shared steps.
	(@branches [$($branches:tt)*] [$($always:block)*] $next:tt $($rest:tt)*) => {
		$crate::perform!(@branches [$($branches)* $next] [$($always)*] $($rest)*)
	};
	(always $($branches:tt)*) => {
		$crate::perform!(@branches [] [] always $($branches)*)
	};
	(when $($branches:tt)*) => {
		$crate::perform!(@branches [] [] when $($branches)*)
	};
	(each $($branches:tt)*) => {
		$crate::perform!(@branches [] [] each $($branches)*)
	};
	($($branches:tt)*) => {
		$crate::perform!(@branches [] [] $($branches)*)
	};
}

/// Task slots are reused, so a wake or a wait left by an ended task finds nothing instead of its successor.
type TaskId = StableVecHandle;

/// The `Runtime` struct keeps gameplay tasks and the context they reach alive between simulation steps.
///
/// The application owns one beside its other state, built on the world scope with [`Self::new`] and the context its
/// tasks reach through [`Tasks::with`]. Spawn tasks through [`Self::spawn`], and from each simulation step call
/// [`Self::advance`] once and [`Self::poll`] after every stage whose output tasks wait for. Step the systems that live
/// in the context through [`Self::context_mut`] between polls. Tasks run on the thread that polls, one at a time, in
/// the order they were woken, so the same inputs replay the same way.
pub struct Runtime<C> {
	/// The futures of the live tasks, by slot index. They live outside [`Self::lent`] because a task's future is
	/// polled while the rest is lent to it.
	running: Vec<Option<Running>>,
	/// What every task poll reaches through its context: the runtime's state and the application's context.
	lent: TaskPoll<C>,
	/// Receives the wakes of foreign futures, which may come from any thread.
	remote: Arc<RemoteWakes>,
	/// Reused to drain [`Self::remote`] without allocating.
	woken: Vec<TaskId>,
	/// Swapped with [`State::spawned`] so spawned futures are adopted without allocating.
	adopting: Vec<(TaskId, BoxedTask)>,
	deletions: DefaultListener<DeleteMessage>,
	/// The scope whose factories [`Self::attach`] listens on.
	world: MessageScope,
	/// The behaviors [`Self::attach`] registered, each starting tasks for the entities that get its kind.
	attached: Vec<Box<dyn Attached>>,
}

/// The `TaskPoll` struct is what the runtime lends to each task poll through [`ContextBuilder::ext`].
///
/// It owns everything a task's futures reach, since the poll context lends a `'static` value: the waits and clock in
/// [`Self::state`], and the application's context in [`Self::context`].
struct TaskPoll<C> {
	state: State,
	context: C,
}

impl<C: 'static> TaskPoll<C> {
	/// Returns the state the runtime lent to `cx`.
	fn from_context<'a>(cx: &'a mut std::task::Context<'_>) -> &'a mut Self {
		cx.ext().downcast_mut::<Self>().expect(
			"A gameplay task future was polled outside its runtime. The most likely cause is awaiting it on another executor, or with a `Tasks` of another context type, instead of inside a task its runtime polls.",
		)
	}
}

/// The `Attached` trait starts one attached behavior's tasks, keeping its kind's type out of the runtime.
trait Attached {
	/// Starts a task for every entity that got the kind since the last call and has none running.
	fn start(&mut self, state: &mut State);
	/// Forgets `handle`, an entity the world deleted, whose task already ended.
	fn forget(&mut self, handle: Handle);
}

/// The `Attachment` struct is one behavior [`Runtime::attach`] registered: its kind's creations and the task each
/// one starts.
struct Attachment<T: Clone + Send + Sync + 'static, C, B> {
	creations: DefaultListener<CreateMessage<T>>,
	behave: B,
	/// The entities whose task started, so a replaced component doesn't start a second one.
	started: utils::hash::HashSet<Handle>,
	context: PhantomData<fn(C)>,
}

impl<T, C, F, B> Attached for Attachment<T, C, B>
where
	T: Clone + Send + Sync + 'static,
	C: 'static,
	F: Future<Output = ()> + 'static,
	B: Fn(Tasks<C>, Handle, T) -> F,
{
	fn start(&mut self, state: &mut State) {
		while let Some(creation) = self.creations.read() {
			let handle = creation.handle();
			if !self.started.insert(handle) {
				continue;
			}
			let future = (self.behave)(Tasks::new(), handle, creation.into_data());
			state.spawn(Some(handle), Box::pin(future));
		}
	}

	fn forget(&mut self, handle: Handle) {
		self.started.remove(&handle);
	}
}

/// The `Running` struct keeps one live task's future beside the waker its polls hand out.
struct Running {
	future: BoxedTask,
	waker: Waker,
}

impl<C: 'static> Runtime<C> {
	/// Creates a runtime that owns `context`, whose tasks end with the entities of `world` they were spawned on.
	///
	/// Next, spawn tasks through [`Self::spawn`].
	pub fn new(world: &MessageScope, context: C) -> Self {
		Self {
			running: Vec::new(),
			lent: TaskPoll {
				state: State::new(),
				context,
			},
			remote: Arc::new(RemoteWakes::default()),
			woken: Vec::new(),
			adopting: Vec::new(),
			deletions: world.channel::<DeleteMessage>().listener(),
			world: world.clone(),
			attached: Vec::new(),
		}
	}

	/// Returns the context tasks reach through [`Tasks::with`].
	pub fn context(&self) -> &C {
		&self.lent.context
	}

	/// Returns the context tasks reach through [`Tasks::with`], to step the systems that live in it between polls.
	pub fn context_mut(&mut self) -> &mut C {
		&mut self.lent.context
	}

	/// Returns the simulation time of `on`: the sum of every delta [`Self::advance`] gave it while it was active.
	pub fn now(&self, on: Loop<C>) -> MediaTime {
		self.lent.state.loops[on.index].clock.elapsed
	}

	/// Returns the game loop: the loop every runtime starts with, active until a task activates another.
	///
	/// Hand it to the tasks that make up the game, such as a character's or an NPC's, and have them wait on it. Next,
	/// add a loop for work that must run while the game stands still with [`Self::add_loop`].
	pub fn game_loop(&self) -> Loop<C> {
		Loop::at(GAME_LOOP)
	}

	/// Adds a loop, inactive and at zero simulation time, and returns it.
	///
	/// Use one for work that suspends the game while it runs, such as a cutscene: its tasks wait on the new loop, and a
	/// task makes it active with [`Tasks::activate`] while the game's tasks, which wait on the game loop, stand still.
	pub fn add_loop(&mut self) -> Loop<C> {
		self.lent.state.loops.push(LoopState::default());
		Loop::at(self.lent.state.loops.len() - 1)
	}

	/// Starts `behave` as a task for every entity that gets a `T` from now on; deleting the entity cancels it.
	///
	/// Use it to give a kind behavior, so a level or prefab that places the kind also places its logic. `behave`
	/// receives the entity's handle and its `T`, and runs once per entity: a `T` that replaces an earlier one starts
	/// nothing. Attach before spawning, since only entities created after the call start a task. The tasks start on
	/// the next [`Self::advance`] or [`Self::poll`]. Next, register `T` as a kind with
	/// [`Spawner::register`](crate::gameplay::Spawner::register).
	pub fn attach<T, F>(&mut self, behave: impl Fn(Tasks<C>, Handle, T) -> F + 'static)
	where
		T: Clone + Send + Sync + 'static,
		F: Future<Output = ()> + 'static,
	{
		self.attached.push(Box::new(Attachment {
			creations: self.world.factory::<T>().listener(),
			behave,
			started: Default::default(),
			context: PhantomData::<fn(C)>,
		}));
	}

	/// Starts the attached tasks of entities created since the last call.
	fn start_attached(&mut self) {
		for attached in &mut self.attached {
			attached.start(&mut self.lent.state);
		}
	}

	/// Starts a task with the token it waits and spawns children through.
	///
	/// `create` builds the future now; [`Self::poll`] first polls it.
	pub fn spawn<F: Future<Output = ()> + 'static>(&mut self, create: impl FnOnce(Tasks<C>) -> F) {
		let future = create(Tasks::new());
		self.lent.state.spawn(None, Box::pin(future));
	}

	/// Starts an entity's task; deleting `owner` cancels the task and drops its future.
	///
	/// `create` builds the future now. Next, call [`Self::poll`] to run it.
	pub fn spawn_on<F: Future<Output = ()> + 'static>(&mut self, owner: Handle, create: impl FnOnce(Tasks<C>) -> F) {
		let future = create(Tasks::new());
		self.lent.state.spawn(Some(owner), Box::pin(future));
	}

	/// Starts a tick: ends the tasks of deleted entities, moves the clock by `time`'s delta, and wakes the tasks
	/// waiting for a tick and those whose sleep is due.
	///
	/// Call it once per simulation step, before the step's first [`Self::poll`]. Only the delta counts, so a paused
	/// step that passes a zero delta still resolves tick waits, with zero, while sleeps hold.
	pub fn advance(&mut self, time: Time) {
		// Attached tasks start before deletions end tasks, so an entity created and deleted in one tick ends both.
		self.start_attached();
		self.end_deleted();

		// Only the active loop moves; the waits on every other loop keep what they had counted.
		let State {
			loops,
			active,
			tasks,
			ready,
			..
		} = &mut self.lent.state;
		let active = *active;
		let on = &mut loops[active];
		on.clock.tick += 1;
		on.clock.elapsed += time.delta();

		let mut ticking = std::mem::take(&mut on.ticking);
		for id in ticking.drain(..) {
			let Some(task) = tasks.get_mut(id) else { continue };
			task.listed.retain(|listed| *listed != active);
			// Only the latest poll's waits count; the rest belong to futures the task dropped or stopped polling.
			let poll = task.poll;
			task.ticks.retain(|wait| wait.poll == poll);
			if task.ticks.iter().any(|wait| wait.on == active) {
				wake(ready, task, id);
			}
		}
		on.ticking = ticking;

		let elapsed = on.clock.elapsed;
		while let Some(Reverse(deadline)) = on.deadlines.peek()
			&& deadline.at <= elapsed
		{
			let Reverse(deadline) = on.deadlines.pop().expect("the deadline was just peeked");
			let Some(task) = tasks.get_mut(deadline.task) else {
				continue;
			};
			let Some(index) = task.sleeps.iter().position(|wait| wait.token == deadline.token) else {
				continue;
			};
			if task.sleeps[index].poll == task.poll {
				wake(ready, task, deadline.task);
			} else {
				task.sleeps.swap_remove(index);
				on.sleeping -= 1;
			}
		}
	}

	/// Polls every woken task, including the tasks those polls spawn or wake, lending each poll the runtime's context.
	///
	/// Call it after [`Self::advance`] and again after each stage whose messages tasks wait for, such as an animation
	/// step whose root motion a character awaits.
	pub fn poll(&mut self) {
		self.start_attached();
		loop {
			self.adopt();

			let state = &mut self.lent.state;
			let Some(id) = state.ready.pop_front() else { break };
			// Generational handles reject wakes left by ended tasks.
			let Some(task) = state.tasks.get_mut(id) else { continue };
			task.queued = false;
			state.polls += 1;
			task.poll = state.polls;
			state.current = Some(id);

			let running = self.running[id.index()]
				.as_mut()
				.expect("a live task's future was adopted before its first poll");
			let result = {
				let mut poll_context = ContextBuilder::from_waker(&running.waker).ext(&mut self.lent).build();
				running.future.as_mut().poll(&mut poll_context)
			};

			let state = &mut self.lent.state;
			state.current = None;
			if result.is_ready() {
				state.end(id);
				self.running[id.index()] = None;
			} else {
				// Wait futures can't reach the runtime as they drop, so every poll sweeps the waits it left behind.
				state.sweep(id);
			}
		}
	}

	/// Moves the tasks spawned since the last poll into [`Self::running`] and queues the wakes foreign futures sent.
	fn adopt(&mut self) {
		let state = &mut self.lent.state;
		std::mem::swap(&mut self.adopting, &mut state.spawned);
		for (id, future) in self.adopting.drain(..) {
			// A task can end before its first poll when the world deletes its owner, and its future drops here.
			if !state.tasks.contains_handle(id) {
				continue;
			}
			if self.running.len() <= id.index() {
				self.running.resize_with(id.index() + 1, || None);
			}
			let waker = Waker::from(Arc::new(TaskWaker {
				task: id,
				remote: Arc::clone(&self.remote),
			}));
			self.running[id.index()] = Some(Running { future, waker });
		}

		// `wake` skips tasks already queued, so repeated foreign wakes poll a task once.
		std::mem::swap(&mut self.woken, &mut *self.remote.ready.lock());
		for id in self.woken.drain(..) {
			if let Some(task) = state.tasks.get_mut(id) {
				wake(&mut state.ready, task, id);
			}
		}
	}

	/// Ends the tasks spawned on entities the world deleted.
	fn end_deleted(&mut self) {
		while let Some(deletion) = self.deletions.read() {
			let handle = *deletion.handle();
			for attached in &mut self.attached {
				attached.forget(handle);
			}
			let state = &mut self.lent.state;
			for id in state.owned.remove(&handle).unwrap_or_default() {
				state.end(id);
				if let Some(slot) = self.running.get_mut(id.index()) {
					*slot = None;
				}
			}
		}
	}
}

/// The `Tasks` struct is the token gameplay tasks spawn, switch loops, and reach their context through.
///
/// Every task gets one from [`Runtime::spawn`] or [`Runtime::attach`]; copy it into helpers and child tasks. It holds
/// nothing: its futures reach the runtime that polls them, so they must be awaited inside one of its tasks. `C` is the
/// context that runtime owns, which [`Self::with`] reaches. Tasks wait on time through a [`Loop`] instead.
pub struct Tasks<C> {
	context: PhantomData<fn(&mut C)>,
}

impl<C> Clone for Tasks<C> {
	fn clone(&self) -> Self {
		*self
	}
}

impl<C> Copy for Tasks<C> {}

impl<C: 'static> Tasks<C> {
	fn new() -> Self {
		Self { context: PhantomData }
	}

	/// Starts `future` as a task that runs until it returns, once awaited. It is first polled in the same
	/// [`Runtime::poll`], after the tasks already woken.
	pub fn spawn(self, future: impl Future<Output = ()> + 'static) -> impl Future<Output = ()> {
		let future: BoxedTask = Box::pin(future);
		lent(move |lent: &mut TaskPoll<C>| lent.state.spawn(None, future))
	}

	/// Starts `future` as a task that also ends, dropping its future, when the world deletes `owner`.
	///
	/// Spawn an entity's behavior on the entity, so deleting it cancels whatever the behavior was waiting for.
	pub fn spawn_on(self, owner: Handle, future: impl Future<Output = ()> + 'static) -> impl Future<Output = ()> {
		let future: BoxedTask = Box::pin(future);
		lent(move |lent: &mut TaskPoll<C>| lent.state.spawn(Some(owner), future))
	}

	/// Makes `next` the active loop from the next [`Runtime::advance`] on, and resolves at once with the loop that was
	/// active before.
	///
	/// Every task that waits on the loop it replaces stands still until that loop is active again, such as the game's
	/// tasks while a cutscene plays on its own loop. Keep the returned loop and activate it again when the work ends.
	pub fn activate(self, next: Loop<C>) -> impl Future<Output = Loop<C>> {
		lent(move |lent: &mut TaskPoll<C>| Loop::at(std::mem::replace(&mut lent.state.active, next.index)))
	}

	/// Returns a future that runs `read` on its first poll with the context the runtime owns.
	///
	/// The future is ready at once; awaiting it only reaches the context. Keep the borrow inside `read`: the context is
	/// lent to one poll at a time.
	pub fn with<R>(self, read: impl FnOnce(&mut C) -> R) -> impl Future<Output = R> {
		lent(move |lent: &mut TaskPoll<C>| read(&mut lent.context))
	}
}

/// Returns a future that resolves on its first poll with `reach` applied to what the runtime lends the poll.
fn lent<C: 'static, R>(reach: impl FnOnce(&mut TaskPoll<C>) -> R) -> impl Future<Output = R> {
	let mut reach = Some(reach);
	std::future::poll_fn(move |poll_context| {
		let reach = reach.take().expect(
			"A gameplay task read was polled after it completed. The most likely cause is polling a finished future again.",
		);
		Poll::Ready(reach(TaskPoll::<C>::from_context(poll_context)))
	})
}

/// The index of the loop every runtime starts with; see [`Runtime::game_loop`].
const GAME_LOOP: usize = 0;

/// The `Loop` struct names a clock gameplay tasks wait on, so the application can stop every task that waits on one
/// loop by making another active, such as the game's tasks while a cutscene plays.
///
/// Get the game loop from [`Runtime::game_loop`] and add others with [`Runtime::add_loop`]. A loop is a copyable
/// name: pass it into the tasks that use it, and pick it in each wait with [`Self::tick`], [`Self::sleep`],
/// [`Self::every`], or [`Self::now`]. Its futures reach the runtime that polls them, so await them inside one of its
/// tasks. Next, switch loops with [`Tasks::activate`].
pub struct Loop<C> {
	index: usize,
	context: PhantomData<fn(&mut C)>,
}

impl<C> Clone for Loop<C> {
	fn clone(&self) -> Self {
		*self
	}
}

impl<C> Copy for Loop<C> {}

impl<C> PartialEq for Loop<C> {
	fn eq(&self, other: &Self) -> bool {
		self.index == other.index
	}
}

impl<C> Eq for Loop<C> {}

impl<C> std::fmt::Debug for Loop<C> {
	fn fmt(&self, formatter: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
		formatter.debug_tuple("Loop").field(&self.index).finish()
	}
}

impl<C: 'static> Loop<C> {
	fn at(index: usize) -> Self {
		Self {
			index,
			context: PhantomData,
		}
	}

	/// Resolves at once with the loop's simulation time: the sum of every delta [`Runtime::advance`] gave it while it
	/// was active.
	pub fn now(self) -> impl Future<Output = MediaTime> {
		lent(move |lent: &mut TaskPoll<C>| lent.state.loops[self.index].clock.elapsed)
	}

	/// Returns a future that resolves at the loop's next tick with its simulation time since the wait began.
	///
	/// A task that waited on something else for a few ticks gets all of them, so time-based motion moves by the time
	/// that passed rather than the last tick's delta. Ticks the loop missed while inactive never count.
	pub fn tick(self) -> Tick<C> {
		Tick {
			on: self.index,
			wait: None,
			done: false,
			context: PhantomData,
		}
	}

	/// Returns a future that resolves once `duration` of the loop's simulation time has passed since its first poll.
	pub fn sleep(self, duration: MediaTime) -> Sleep<C> {
		Sleep {
			on: self.index,
			duration,
			wait: None,
			done: false,
			context: PhantomData,
		}
	}

	/// Resolves at once with an interval that fires every `period` of the loop's simulation time, starting one period
	/// from now.
	///
	/// Keep the interval across a task's loop and await [`Interval::next`] in it. Spread many intervals of the same
	/// period across ticks with [`Interval::phase`].
	///
	/// # Panics
	///
	/// Panics when `period` isn't greater than zero.
	pub fn every(self, period: MediaTime) -> impl Future<Output = Interval<C>> {
		assert_period(period);
		lent(move |lent: &mut TaskPoll<C>| {
			let now = lent.state.loops[self.index].clock.elapsed;
			Interval {
				on: self.index,
				period,
				anchor: now,
				last: now,
				context: PhantomData,
			}
		})
	}
}

/// The `Tick` struct is the future [`Loop::tick`] returns.
pub struct Tick<C> {
	/// The loop whose ticks the wait counts.
	on: usize,
	/// The wait's token and the tick and time it counts from, once first polled.
	wait: Option<(u64, u64, MediaTime)>,
	done: bool,
	context: PhantomData<fn(&mut C)>,
}

impl<C: 'static> Future for Tick<C> {
	type Output = MediaTime;

	fn poll(self: Pin<&mut Self>, cx: &mut std::task::Context<'_>) -> Poll<MediaTime> {
		let this = self.get_mut();
		if this.done {
			return Poll::Pending;
		}
		let on = this.on;
		let state = &mut TaskPoll::<C>::from_context(cx).state;
		let id = state.current();
		let clock = state.loops[on].clock;
		let task = state.tasks.get_mut(id).expect("the polled task is live");
		let poll = task.poll;

		let (token, since, since_elapsed) = match this.wait {
			Some(wait) => wait,
			None => {
				state.tokens += 1;
				// Take over the tick wait on the same loop of a future this task dropped in this poll, so its ticks still
				// count.
				let replaced = task
					.ticks
					.iter()
					.enumerate()
					.filter(|(_, wait)| wait.poll != poll && wait.on == on)
					.min_by_key(|(_, wait)| wait.since)
					.map(|(index, _)| index);
				let (since, since_elapsed) = match replaced {
					Some(index) => {
						let wait = task.ticks.swap_remove(index);
						(wait.since, wait.since_elapsed)
					}
					None => (clock.tick, clock.elapsed),
				};
				(state.tokens, since, since_elapsed)
			}
		};

		if clock.tick > since {
			task.ticks.retain(|wait| wait.token != token);
			this.done = true;
			return Poll::Ready(clock.elapsed - since_elapsed);
		}

		match task.ticks.iter_mut().find(|wait| wait.token == token) {
			Some(wait) => wait.poll = poll,
			None => task.ticks.push(TickWait {
				on,
				token,
				since,
				since_elapsed,
				poll,
			}),
		}
		if !task.listed.contains(&on) {
			task.listed.push(on);
			state.loops[on].ticking.push(id);
		}
		this.wait = Some((token, since, since_elapsed));
		Poll::Pending
	}
}

impl<C: 'static> FusedFuture for Tick<C> {
	fn is_terminated(&self) -> bool {
		self.done
	}
}

/// The `Sleep` struct is the future [`Loop::sleep`] returns.
pub struct Sleep<C> {
	/// The loop whose time the wait counts.
	on: usize,
	duration: MediaTime,
	/// The wait's token and deadline, once first polled.
	wait: Option<(u64, MediaTime)>,
	done: bool,
	context: PhantomData<fn(&mut C)>,
}

impl<C: 'static> Future for Sleep<C> {
	type Output = ();

	fn poll(self: Pin<&mut Self>, cx: &mut std::task::Context<'_>) -> Poll<()> {
		let this = self.get_mut();
		if this.done {
			return Poll::Pending;
		}
		let duration = this.duration;
		let state = &mut TaskPoll::<C>::from_context(cx).state;
		let polled = poll_deadline(state, this.on, &mut this.wait, |elapsed| elapsed + duration);
		this.done = polled.is_ready();
		polled.map(|_| ())
	}
}

impl<C: 'static> FusedFuture for Sleep<C> {
	fn is_terminated(&self) -> bool {
		self.done
	}
}

/// The `Interval` struct keeps a task's fixed-rate schedule between its waits, so work such as re-planning a route
/// runs a few times a second instead of every tick.
///
/// Make it with [`Loop::every`] before a task's loop and await [`Self::next`] inside it, or use `next` as a
/// [`perform!`] `each` wait. The schedule lives here rather than in the wait futures, so a wait that loses a
/// `select!` keeps its deadline for the next one.
pub struct Interval<C> {
	/// The loop whose time the deadlines count.
	on: usize,
	period: MediaTime,
	/// The deadline the next one counts from: the latest deadline the interval passed, or the start plus the phase
	/// before the first fire.
	anchor: MediaTime,
	/// The simulation time of the latest fire, or of the interval's start before the first fire.
	last: MediaTime,
	context: PhantomData<fn(&mut C)>,
}

impl<C: 'static> Interval<C> {
	/// Delays every deadline of the interval by `offset`.
	///
	/// Give the intervals of many entities different offsets within one period, so their fires land on different ticks
	/// instead of the same one. Derive the offset from the entity, not from a random source, to keep runs repeatable.
	///
	/// # Panics
	///
	/// Panics when `offset` is negative.
	pub fn phase(mut self, offset: MediaTime) -> Self {
		assert!(
			offset >= MediaTime::ZERO,
			"An interval phase was negative. The most likely cause is an offset computed by subtracting a later time from an earlier one."
		);
		self.anchor += offset;
		self
	}

	/// Changes the time between deadlines, counting the next deadline from the latest one the interval passed.
	///
	/// Use it to make an agent think less often as it moves away from the player. A next deadline that has already
	/// passed resolves the next wait at once, or at the next advance that moves simulation time when the interval
	/// already fired in this one.
	///
	/// # Panics
	///
	/// Panics when `period` isn't greater than zero.
	pub fn set_period(&mut self, period: MediaTime) {
		assert_period(period);
		self.period = period;
	}

	/// Returns a future that resolves at the interval's next deadline with the simulation time since its previous fire.
	///
	/// A fire passes every deadline simulation time reached, so a task that waited on something else for several
	/// periods fires once, with all the time that passed.
	#[expect(
		clippy::should_implement_trait,
		reason = "returns a future to await, like an async stream's `next`; an `Iterator` can't wait"
	)]
	pub fn next(&mut self) -> IntervalTick<'_, C> {
		IntervalTick {
			interval: self,
			wait: None,
			done: false,
		}
	}
}

/// The `IntervalTick` struct is the future [`Interval::next`] returns.
pub struct IntervalTick<'a, C> {
	interval: &'a mut Interval<C>,
	/// The wait's token and deadline, once first polled.
	wait: Option<(u64, MediaTime)>,
	done: bool,
}

impl<C: 'static> Future for IntervalTick<'_, C> {
	type Output = MediaTime;

	fn poll(self: Pin<&mut Self>, cx: &mut std::task::Context<'_>) -> Poll<MediaTime> {
		let this = self.get_mut();
		if this.done {
			return Poll::Pending;
		}
		let interval = &mut *this.interval;
		// A period shortened right after a fire can put the next deadline at or before that fire. Waiting until time
		// moves past the fire keeps the interval to one fire per advance.
		let deadline = (interval.anchor + interval.period).max(interval.last + MediaTime::from_ticks(1));
		let state = &mut TaskPoll::<C>::from_context(cx).state;
		let Poll::Ready(now) = poll_deadline(state, interval.on, &mut this.wait, |_| deadline) else {
			return Poll::Pending;
		};
		this.done = true;
		// Pass every deadline that simulation time reached, so a late fire doesn't repeat for the ones it missed.
		let passed = (now - interval.anchor).as_ticks() / interval.period.as_ticks();
		interval.anchor += interval.period * passed;
		let since = now - interval.last;
		interval.last = now;
		Poll::Ready(since)
	}
}

impl<C: 'static> FusedFuture for IntervalTick<'_, C> {
	fn is_terminated(&self) -> bool {
		self.done
	}
}

/// Panics unless `period` can separate an interval's deadlines.
fn assert_period(period: MediaTime) {
	assert!(
		period > MediaTime::ZERO,
		"An interval period wasn't greater than zero. The most likely cause is a rate converted to a period that rounded down to zero ticks."
	);
}

/// Polls the polled task's wait for a deadline on loop `on` and resolves with that loop's simulation time once it is
/// reached.
///
/// `due` computes the deadline from the loop's simulation time at the wait's first poll. `wait` keeps the wait's token
/// and deadline between polls, so the caller's future can register it again and remove it once it resolves.
fn poll_deadline(
	state: &mut State,
	on: usize,
	wait: &mut Option<(u64, MediaTime)>,
	due: impl FnOnce(MediaTime) -> MediaTime,
) -> Poll<MediaTime> {
	let id = state.current();
	let elapsed = state.loops[on].clock.elapsed;
	let task = state.tasks.get_mut(id).expect("the polled task is live");
	let poll = task.poll;
	let (token, deadline) = match *wait {
		Some(wait) => wait,
		None => {
			state.tokens += 1;
			(state.tokens, due(elapsed))
		}
	};

	if elapsed >= deadline {
		if let Some(index) = task.sleeps.iter().position(|wait| wait.token == token) {
			task.sleeps.swap_remove(index);
			state.loops[on].sleeping -= 1;
		}
		return Poll::Ready(elapsed);
	}

	match task.sleeps.iter_mut().find(|wait| wait.token == token) {
		Some(wait) => wait.poll = poll,
		// A first poll, or a wait its task stopped polling for a while, which a sweep removed with its deadline.
		None => {
			task.sleeps.push(SleepWait { on, token, poll });
			let on = &mut state.loops[on];
			on.sleeping += 1;
			on.deadlines.push(Reverse(Deadline {
				at: deadline,
				token,
				task: id,
			}));
		}
	}
	*wait = Some((token, deadline));
	Poll::Pending
}

/// The `State` struct is the part of the runtime its tasks' futures reach: the loops, the tasks' waits, and the queue
/// of woken tasks.
///
/// The runtime owns it and lends it to each task poll inside [`TaskPoll`], so a task can spawn and wait from anywhere
/// in its code.
struct State {
	/// Every loop's clock and waits, by [`Loop`] index. The first is the game loop.
	loops: SmallVec<[LoopState; 2]>,
	/// The index of the loop [`Runtime::advance`] moves.
	active: usize,
	tasks: StableVec<TaskState>,
	ready: VecDeque<TaskId>,
	/// The task being polled. `None` between polls.
	current: Option<TaskId>,
	/// Numbers task polls so a wait can tell whether the latest poll of its task registered it.
	polls: u64,
	/// Hands every tick and sleep wait a distinct token.
	tokens: u64,
	/// The tasks each entity owns; see [`Tasks::spawn_on`].
	owned: HashMap<Handle, SmallVec<[TaskId; 2]>>,
	/// Spawned tasks whose futures the runtime has not taken yet.
	spawned: Vec<(TaskId, BoxedTask)>,
}

/// The `LoopState` struct keeps one [`Loop`]'s clock and the waits on it, so an inactive loop's waits keep what they
/// counted until it is active again.
#[derive(Default)]
struct LoopState {
	clock: Clock,
	/// The tasks with a tick wait on this loop, which its next advance wakes.
	ticking: Vec<TaskId>,
	deadlines: BinaryHeap<Reverse<Deadline>>,
	/// The sleeps tasks wait on, so [`State::compact_deadlines`] knows how many of the deadlines still count.
	sleeping: usize,
}

impl State {
	/// Creates the state of a runtime that has only the game loop, active.
	fn new() -> Self {
		let mut loops = SmallVec::new();
		loops.push(LoopState::default());
		Self {
			loops,
			active: GAME_LOOP,
			tasks: StableVec::default(),
			ready: VecDeque::new(),
			current: None,
			polls: 0,
			tokens: 0,
			owned: HashMap::default(),
			spawned: Vec::new(),
		}
	}

	fn spawn(&mut self, owner: Option<Handle>, future: BoxedTask) {
		let id = self.tasks.push(TaskState {
			owner,
			queued: true,
			..TaskState::default()
		});
		if let Some(owner) = owner {
			self.owned.entry(owner).or_default().push(id);
		}
		self.ready.push_back(id);
		self.spawned.push((id, future));
	}

	/// Forgets an ended task and removes its waits.
	fn end(&mut self, id: TaskId) {
		let Some(task) = self.tasks.remove(id) else { return };
		for wait in &task.sleeps {
			self.loops[wait.on].sleeping -= 1;
		}
		for on in 0..self.loops.len() {
			self.compact_deadlines(on);
		}
		if let Some(owner) = task.owner
			&& let Some(owned) = self.owned.get_mut(&owner)
		{
			owned.retain(|owned| *owned != id);
			if owned.is_empty() {
				self.owned.remove(&owner);
			}
		}
	}

	/// Removes the waits that the latest poll of a pending task did not register again, since they belong to futures it
	/// dropped or stopped polling.
	///
	/// The runtime calls it after every pending poll. A tick wait it removes has done its job: a tick first polled in
	/// the same poll already took its time over.
	fn sweep(&mut self, id: TaskId) {
		let Some(task) = self.tasks.get_mut(id) else { return };
		let poll = task.poll;
		task.ticks.retain(|wait| wait.poll == poll);
		let loops = &mut self.loops;
		let mut swept = false;
		task.sleeps.retain(|wait| {
			let keep = wait.poll == poll;
			if !keep {
				loops[wait.on].sleeping -= 1;
				swept = true;
			}
			keep
		});
		if swept {
			for on in 0..self.loops.len() {
				self.compact_deadlines(on);
			}
		}
	}

	/// Rebuilds loop `on`'s deadline heap once most of its entries belong to sleeps that ended, so long sleeps of ended
	/// or cancelled waits don't pile up until they fall due.
	fn compact_deadlines(&mut self, on: usize) {
		let LoopState { deadlines, sleeping, .. } = &mut self.loops[on];
		if deadlines.len() <= 2 * *sleeping + 64 {
			return;
		}
		let tasks = &self.tasks;
		deadlines.retain(|Reverse(deadline)| {
			tasks
				.get(deadline.task)
				.is_some_and(|task| task.sleeps.iter().any(|wait| wait.token == deadline.token))
		});
	}

	/// Returns the task being polled.
	fn current(&self) -> TaskId {
		self.current.expect(
			"A gameplay task wait was polled outside a task poll. The most likely cause is awaiting it on another executor instead of inside a task its runtime polls.",
		)
	}
}

#[derive(Default)]
struct TaskState {
	/// The number of the task's latest poll; see [`State::polls`].
	poll: u64,
	/// Whether the task is in [`State::ready`].
	queued: bool,
	/// The loops whose [`LoopState::ticking`] lists the task.
	listed: SmallVec<[usize; 1]>,
	owner: Option<Handle>,
	ticks: SmallVec<[TickWait; 1]>,
	sleeps: SmallVec<[SleepWait; 1]>,
}

/// Queues `task` for the next poll unless it already is.
fn wake(ready: &mut VecDeque<TaskId>, task: &mut TaskState, id: TaskId) {
	if !task.queued {
		task.queued = true;
		ready.push_back(id);
	}
}

#[derive(Clone, Copy, Default)]
struct Clock {
	/// Counts [`Runtime::advance`] calls, so a tick wait knows whether a tick began since it started.
	tick: u64,
	elapsed: MediaTime,
}

struct TickWait {
	/// The loop whose ticks the wait counts.
	on: usize,
	token: u64,
	/// The tick and time the wait counts from.
	since: u64,
	since_elapsed: MediaTime,
	poll: u64,
}

struct SleepWait {
	/// The loop whose deadline heap holds the wait's deadline.
	on: usize,
	token: u64,
	poll: u64,
}

/// The `Deadline` struct orders pending sleeps by when they are due; the token breaks ties so equal times stay
/// deterministic.
struct Deadline {
	at: MediaTime,
	token: u64,
	task: TaskId,
}

impl PartialEq for Deadline {
	fn eq(&self, other: &Self) -> bool {
		self.cmp(other) == Ordering::Equal
	}
}

impl Eq for Deadline {}

impl PartialOrd for Deadline {
	fn partial_cmp(&self, other: &Self) -> Option<Ordering> {
		Some(self.cmp(other))
	}
}

impl Ord for Deadline {
	fn cmp(&self, other: &Self) -> Ordering {
		(self.at, self.token).cmp(&(other.at, other.token))
	}
}

/// The `RemoteWakes` struct collects wakes of foreign futures, such as channels, which may arrive from any thread.
#[derive(Default)]
struct RemoteWakes {
	ready: Mutex<Vec<TaskId>>,
}

/// The `TaskWaker` struct is the [`Waker`] a task's polls hand out, so futures such as channels can wake the task.
///
/// The runtime's own waits wake tasks directly; this only carries the wakes of futures that use the waker.
struct TaskWaker {
	task: TaskId,
	remote: Arc<RemoteWakes>,
}

impl Wake for TaskWaker {
	fn wake(self: Arc<Self>) {
		self.wake_by_ref();
	}

	fn wake_by_ref(self: &Arc<Self>) {
		self.remote.ready.lock().push(self.task);
	}
}

#[cfg(test)]
mod tests;
