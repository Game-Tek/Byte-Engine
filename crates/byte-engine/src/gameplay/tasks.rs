//! Tick-polled async gameplay tasks using deterministic per-[`Loop`] simulation clocks and message-bus waits.
//! Call [`Runtime::advance`] then [`Runtime::poll`] each step; waits stay registered only while polled (avoid selective-poll combinators), and [`Loop::tick`] inherits dropped same-loop tick waits.

use std::{
	cmp::{Ordering, Reverse},
	collections::BinaryHeap,
	future::Future,
	marker::PhantomData,
	pin::Pin,
	task::Poll,
};

use smallvec::SmallVec;
pub use utils::r#async::select_biased;
use utils::{r#async::FusedFuture, hash::HashMap};

use crate::{
	MediaTime,
	core::{
		execution::tasks::{self as scheduler, BoxedTask, Lends, Scheduler, TaskId, lent, lent_state},
		factory::CreateMessage,
		handle::Handle,
		messaging::listener::{DefaultListener, Listener as _},
		messaging::message::DeleteMessage,
		messaging::message_bus::MessageScope,
	},
	simulation::time::Time,
};
pub use crate::{and, perform};

/// Sequentially awaits activities inside a [`perform!`] branch (allowing shared mutable borrows between steps).
/// `when future => { ... }` polls `future` once in the current task context and runs the block only if immediately ready.
#[macro_export]
macro_rules! and {
	() => {};
	(when $event:expr => { $($activities:tt)* } $($rest:tt)*) => {{
		// Probe inside `poll_fn` to preserve the lent task context (a noop context breaks `Tasks::with`) and drop borrows before the body.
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

/// Loops over prioritized [`select_biased!`] branches (`when`/`each` auto-fuse; optional `always { ... }` runs before each selection).
/// Chosen branches run to completion (including awaits) before re-selecting; `break` exits the loop, `return` exits the task.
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

/// Single-threaded deterministic executor owning gameplay tasks and their shared context `C`.
/// Call [`Self::advance`] once per step and [`Self::poll`] between system stages; step context systems via [`Self::context_mut`].
pub struct Runtime<C> {
	/// What every task poll reaches through its context: the tasks, their waits, and the application's context.
	lent: TaskPoll<C>,
	deletions: DefaultListener<DeleteMessage>,
	/// The scope whose factories [`Self::attach`] listens on.
	world: MessageScope,
	/// The behaviors [`Self::attach`] registered, each starting tasks for the entities that get its kind.
	attached: Vec<Box<dyn Attached>>,
}

/// `'static` payload lent into task poll contexts, pairing scheduler/clock `state` with application `context`.
struct TaskPoll<C> {
	state: State,
	context: C,
}

impl<C: 'static> Lends for TaskPoll<C> {
	type Waits = TaskState;

	fn scheduler(&mut self) -> &mut Scheduler<TaskState> {
		&mut self.state.tasks
	}
}

/// The `Attached` trait starts one attached behavior's tasks, keeping its kind's type out of the runtime.
trait Attached {
	/// Starts a task for every entity that got the kind since the last call and has none running.
	fn start(&mut self, state: &mut State);
	/// Forgets `handle`, an entity the world deleted, whose task already ended.
	fn forget(&mut self, handle: Handle);
}

/// Registered [`Runtime::attach`] behavior listening for component `T` creations.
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

impl<C: 'static> Runtime<C> {
	/// Creates a runtime owning `context` and cancelling entity-owned tasks on `world` deletions.
	pub fn new(world: &MessageScope, context: C) -> Self {
		Self {
			lent: TaskPoll {
				state: State::new(),
				context,
			},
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

	/// Returns the default active game loop; add suspendable loops (e.g. cutscenes) via [`Self::add_loop`].
	pub fn game_loop(&self) -> Loop<C> {
		Loop::at(GAME_LOOP)
	}

	/// Adds an inactive loop at time zero; activate it via [`Tasks::activate`] to pause tasks on other loops.
	pub fn add_loop(&mut self) -> Loop<C> {
		self.lent.state.loops.push(LoopState::default());
		Loop::at(self.lent.state.loops.len() - 1)
	}

	/// Spawns `behave` once per future entity created with component `T` (cancelled on entity deletion; ignores component replacements).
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

	/// Spawns an unowned task (polled starting on the next [`Self::poll`]).
	pub fn spawn<F: Future<Output = ()> + 'static>(&mut self, create: impl FnOnce(Tasks<C>) -> F) {
		let future = create(Tasks::new());
		self.lent.state.spawn(None, Box::pin(future));
	}

	/// Spawns a task tied to `owner` (cancelled and dropped when `owner` is deleted).
	pub fn spawn_on<F: Future<Output = ()> + 'static>(&mut self, owner: Handle, create: impl FnOnce(Tasks<C>) -> F) {
		let future = create(Tasks::new());
		self.lent.state.spawn(Some(owner), Box::pin(future));
	}

	/// Advances the active loop by `time.delta()`, ends deleted-entity tasks, and wakes due tick/sleep waits (call before [`Self::poll`]).
	///
	/// When `time.delta() <= MediaTime::ZERO` (such as while world time is paused), attached tasks still register and
	/// deleted entities' tasks still end, while the loop's tick counter, elapsed clock, and tick/sleep waits stay frozen.
	pub fn advance(&mut self, time: Time) {
		// Attached tasks start before deletions end tasks, so an entity created and deleted in one tick ends both.
		self.start_attached();
		self.end_deleted();
		if time.delta() <= MediaTime::ZERO {
			return;
		}

		// Only the active loop moves; the waits on every other loop keep what they had counted.
		let State {
			loops, active, tasks, ..
		} = &mut self.lent.state;
		let active = *active;
		let on = &mut loops[active];
		on.clock.tick += 1;
		on.clock.elapsed += time.delta();

		let mut ticking = std::mem::take(&mut on.ticking);
		for id in ticking.drain(..) {
			tasks.wake_if(id, |task, poll| {
				task.unmark_listed(active);
				// Performance: manually unrolled `len() == 1` fast path avoids `SmallVec::retain` overhead on the
				// common single-wait case (measured ~19% faster together with `Tick::poll` in `benches/tasks.rs::tick_waits`).
				if task.ticks.len() == 1 {
					let wait = &task.ticks[0];
					if wait.poll == poll {
						wait.on == active
					} else {
						task.ticks.clear();
						false
					}
				} else {
					// Only the latest poll's waits count; the rest belong to futures the task dropped or stopped polling.
					task.ticks.retain(|wait| wait.poll == poll);
					task.ticks.iter().any(|wait| wait.on == active)
				}
			});
		}
		on.ticking = ticking;

		let elapsed = on.clock.elapsed;
		while let Some(Reverse(deadline)) = on.deadlines.peek()
			&& deadline.at <= elapsed
		{
			let Reverse(deadline) = on.deadlines.pop().expect("the deadline was just peeked");
			let sleeping = &mut on.sleeping;
			tasks.wake_if(deadline.task, |task, poll| {
				let Some(index) = task.sleeps.iter().position(|wait| wait.token == deadline.token) else {
					return false;
				};
				let counts = task.sleeps[index].poll == poll;
				if !counts {
					task.sleeps.swap_remove(index);
					*sleeping -= 1;
				}
				counts
			});
		}
	}

	/// Polls all ready tasks (and any they spawn/wake) with access to `C`; call after [`Self::advance`] and message-producing stages.
	pub fn poll(&mut self) {
		if !self.attached.is_empty() {
			self.start_attached();
		}
		scheduler::poll_ready(
			&mut self.lent,
			// Sweep stale tick waits inline; only call `sweep_sleeps` when loop-level `sleeping`/heap compaction is needed.
			|task, poll| task.sweep_ticks_and_check_sleeps(poll),
			|lent, id, poll, result| match result {
				Poll::Ready(()) => lent.state.end(id),
				Poll::Pending => lent.state.sweep_sleeps(id, poll),
			},
		);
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
			}
		}
	}
}

/// Zero-sized copyable capability token for spawning tasks, switching [`Loop`]s, and accessing `C` via [`Self::with`] inside polled tasks.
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

	/// Spawns `future` to be polled later in the same [`Runtime::poll`].
	pub fn spawn(self, future: impl Future<Output = ()> + 'static) -> impl Future<Output = ()> {
		let future: BoxedTask = Box::pin(future);
		lent(move |lent: &mut TaskPoll<C>| lent.state.spawn(None, future))
	}

	/// Spawns `future` tied to `owner`, cancelling it when `owner` is deleted.
	pub fn spawn_on(self, owner: Handle, future: impl Future<Output = ()> + 'static) -> impl Future<Output = ()> {
		let future: BoxedTask = Box::pin(future);
		lent(move |lent: &mut TaskPoll<C>| lent.state.spawn(Some(owner), future))
	}

	/// Switches the active loop to `next` starting on the next [`Runtime::advance`] and returns the previously active loop.
	pub fn activate(self, next: Loop<C>) -> impl Future<Output = Loop<C>> {
		lent(move |lent: &mut TaskPoll<C>| Loop::at(std::mem::replace(&mut lent.state.active, next.index)))
	}

	/// Immediately accesses the lent runtime context `C` inside `read` (resolves on first poll).
	pub fn with<R>(self, read: impl FnOnce(&mut C) -> R) -> impl Future<Output = R> {
		lent(move |lent: &mut TaskPoll<C>| read(&mut lent.context))
	}
}

/// The index of the loop every runtime starts with; see [`Runtime::game_loop`].
const GAME_LOOP: usize = 0;

/// Copyable clock handle ([`Runtime::game_loop`] / [`Runtime::add_loop`]) for pausing groups of waits when another loop is activated.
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

	/// Resolves immediately with this loop's accumulated active simulation time.
	pub fn now(self) -> impl Future<Output = MediaTime> {
		lent(move |lent: &mut TaskPoll<C>| lent.state.loops[self.index].clock.elapsed)
	}

	/// Resolves on this loop's next tick with elapsed active simulation time since the wait began (ignoring inactive time).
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

	/// Creates an [`Interval`] firing every `period` of active simulation time; panics if `period <= 0`.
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
		let state = &mut lent_state::<TaskPoll<C>>(cx).state;
		let (id, poll) = state.tasks.current();
		let clock = state.loops[on].clock;

		// Performance: resolve reached tick without touching `StableVec`, and track `(poll, token)` so the next
		// `Tick` polled in the same poll overwrites `task.ticks[0]` in place. Removing this fast path regresses
		// `benches/tasks.rs::tick_waits` by ~19% (~67 µs -> ~80 µs).
		if let Some((token, since, since_elapsed)) = this.wait
			&& clock.tick > since
		{
			if state.resolved_tick_poll != poll {
				state.resolved_tick_poll = poll;
				state.resolved_tick_token = token;
			} else {
				let task = state.tasks.get_mut(id).expect("the polled task is live");
				task.ticks.retain(|wait| wait.token != token);
			}
			this.done = true;
			return Poll::Ready(clock.elapsed - since_elapsed);
		}

		let task = state.tasks.get_mut(id).expect("the polled task is live");
		let resolved_token = (state.resolved_tick_poll == poll).then_some(state.resolved_tick_token);

		// Common steady-state case: a fresh `Tick` polled right after the previous `Tick` resolved in the same poll.
		if this.wait.is_none() && task.ticks.len() == 1 && resolved_token == Some(task.ticks[0].token) {
			state.tokens += 1;
			let token = state.tokens;
			let wait = &mut task.ticks[0];
			wait.on = on;
			wait.token = token;
			wait.since = clock.tick;
			wait.since_elapsed = clock.elapsed;
			wait.poll = poll;
			if task.mark_listed(on) {
				state.loops[on].ticking.push(id);
			}
			this.wait = Some((token, clock.tick, clock.elapsed));
			return Poll::Pending;
		}

		let (is_fresh, token, since, since_elapsed) = match this.wait {
			Some((token, since, since_elapsed)) => (false, token, since, since_elapsed),
			None => {
				state.tokens += 1;
				// Inherit a dropped same-loop tick wait from this poll (excluding already-resolved waits) so ticks aren't lost.
				let (since, since_elapsed) = if task.ticks.is_empty() {
					(clock.tick, clock.elapsed)
				} else {
					let replaced = task
						.ticks
						.iter()
						.enumerate()
						.filter(|(_, wait)| wait.poll != poll && wait.on == on && Some(wait.token) != resolved_token)
						.min_by_key(|(_, wait)| wait.since)
						.map(|(index, _)| index);
					match replaced {
						Some(index) => {
							let wait = task.ticks.swap_remove(index);
							(wait.since, wait.since_elapsed)
						}
						None => (clock.tick, clock.elapsed),
					}
				};
				(true, state.tokens, since, since_elapsed)
			}
		};

		if clock.tick > since {
			if !is_fresh {
				if task.ticks.len() == 1 && task.ticks[0].token == token {
					task.ticks.clear();
				} else {
					task.ticks.retain(|wait| wait.token != token);
				}
			}
			this.done = true;
			return Poll::Ready(clock.elapsed - since_elapsed);
		}

		let already_registered = !is_fresh
			&& if let Some(wait) = task.ticks.iter_mut().find(|wait| wait.token == token) {
				wait.poll = poll;
				true
			} else {
				false
			};
		if !already_registered {
			task.ticks.push(TickWait {
				on,
				token,
				since,
				since_elapsed,
				poll,
			});
		}
		if task.mark_listed(on) {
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
		let state = &mut lent_state::<TaskPoll<C>>(cx).state;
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

/// Fixed-rate simulation-time schedule created via [`Loop::every`]; lives outside wait futures so losing a `select!` preserves the deadline.
pub struct Interval<C> {
	/// The loop whose time the deadlines count.
	on: usize,
	period: MediaTime,
	/// Reference deadline for the next fire (latest passed deadline, or start + phase).
	anchor: MediaTime,
	/// The simulation time of the latest fire, or of the interval's start before the first fire.
	last: MediaTime,
	context: PhantomData<fn(&mut C)>,
}

impl<C: 'static> Interval<C> {
	/// Offsets all deadlines by `offset` (use deterministic per-entity offsets to stagger ticks); panics if negative.
	pub fn phase(mut self, offset: MediaTime) -> Self {
		assert!(
			offset >= MediaTime::ZERO,
			"An interval phase was negative. The most likely cause is an offset computed by subtracting a later time from an earlier one."
		);
		self.anchor += offset;
		self
	}

	/// Updates the interval period relative to the last anchor (at most once per advance if now overdue); panics if `<= 0`.
	pub fn set_period(&mut self, period: MediaTime) {
		assert_period(period);
		self.period = period;
	}

	/// Awaits the next deadline, returning elapsed time since the previous fire (skips missed deadlines instead of bursting).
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
		// Enforce at least 1 tick after `last` so shortening `period` cannot fire twice in one advance.
		let deadline = (interval.anchor + interval.period).max(interval.last + MediaTime::from_ticks(1));
		let state = &mut lent_state::<TaskPoll<C>>(cx).state;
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

/// Polls a deadline wait on loop `on` (computing `due` on first poll) and resolves with the loop's elapsed time when reached.
fn poll_deadline(
	state: &mut State,
	on: usize,
	wait: &mut Option<(u64, MediaTime)>,
	due: impl FnOnce(MediaTime) -> MediaTime,
) -> Poll<MediaTime> {
	let (id, poll) = state.tasks.current();
	let elapsed = state.loops[on].clock.elapsed;
	let task = state.tasks.get_mut(id).expect("the polled task is live");
	let (is_fresh, token, deadline) = match *wait {
		Some((token, deadline)) => (false, token, deadline),
		None => {
			state.tokens += 1;
			(true, state.tokens, due(elapsed))
		}
	};

	if elapsed >= deadline {
		if !is_fresh && let Some(index) = task.sleeps.iter().position(|wait| wait.token == token) {
			task.sleeps.swap_remove(index);
			state.loops[on].sleeping -= 1;
		}
		return Poll::Ready(elapsed);
	}

	let already_registered = !is_fresh
		&& if let Some(wait) = task.sleeps.iter_mut().find(|wait| wait.token == token) {
			wait.poll = poll;
			true
		} else {
			false
		};
	if !already_registered {
		// A first poll, or a wait its task stopped polling for a while, which a sweep removed with its deadline.
		task.sleeps.push(SleepWait { on, token, poll });
		let on = &mut state.loops[on];
		on.sleeping += 1;
		on.deadlines.push(Reverse(Deadline {
			at: deadline,
			token,
			task: id,
		}));
	}
	*wait = Some((token, deadline));
	Poll::Pending
}

/// Scheduler, loop clocks, and waits lent into task polls via [`TaskPoll`].
struct State {
	/// Every loop's clock and waits, by [`Loop`] index. The first is the game loop.
	loops: SmallVec<[LoopState; 2]>,
	/// The index of the loop [`Runtime::advance`] moves.
	active: usize,
	tasks: Scheduler<TaskState>,
	/// Hands every tick and sleep wait a distinct token.
	tokens: u64,
	/// `(poll, token)` of a lazily-resolved [`Tick`] so the next `Tick` in the same poll overwrites it in place without inheriting `since`.
	resolved_tick_poll: u64,
	resolved_tick_token: u64,
	/// The tasks each entity owns; see [`Tasks::spawn_on`].
	owned: HashMap<Handle, SmallVec<[TaskId; 2]>>,
}

/// Per-[`Loop`] clock and pending waits preserved while inactive.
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
			tasks: Scheduler::default(),
			tokens: 0,
			resolved_tick_poll: 0,
			resolved_tick_token: 0,
			owned: HashMap::default(),
		}
	}

	fn spawn(&mut self, owner: Option<Handle>, future: BoxedTask) {
		let id = self.tasks.spawn(future, |task| task.owner = owner);
		if let Some(owner) = owner {
			self.owned.entry(owner).or_default().push(id);
		}
	}

	/// Ends a task, dropping its future, and removes its waits.
	fn end(&mut self, id: TaskId) {
		let Some(mut task) = self.tasks.end(id) else { return };
		let had_sleeps = !task.sleeps.is_empty();
		for wait in task.sleeps.drain(..) {
			self.loops[wait.on].sleeping -= 1;
		}
		if had_sleeps {
			for on in 0..self.loops.len() {
				self.compact_deadlines(on);
			}
		}
		if let Some(owner) = task.owner.take()
			&& let Some(owned) = self.owned.get_mut(&owner)
		{
			owned.retain(|owned| *owned != id);
			if owned.is_empty() {
				self.owned.remove(&owner);
			}
		}
		task.clear_listed();
		task.ticks.clear();
		self.tasks.recycle(task);
	}

	/// Removes the stale sleep waits that poll `poll` did not register again and compacts affected deadline heaps.
	fn sweep_sleeps(&mut self, id: TaskId, poll: u64) {
		let Some(task) = self.tasks.get_mut(id) else { return };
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

	/// Compacts loop `on`'s deadline heap when stale entries exceed `2 * sleeping + 64`.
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
}

/// Per-task metadata stored alongside its future (owner and active waits).
#[derive(Default)]
struct TaskState {
	/// Bitmask of loop indices (`< 64`) whose [`LoopState::ticking`] lists this task.
	listed_mask: u64,
	/// Overflow list for loop indices `>= 64` (never allocated in typical runtimes).
	#[expect(
		clippy::box_collection,
		reason = "keeps TaskState 8 bytes instead of 24 bytes for the <64-loop common case"
	)]
	listed_extra: Option<Box<Vec<usize>>>,
	owner: Option<Handle>,
	ticks: SmallVec<[TickWait; 1]>,
	sleeps: SmallVec<[SleepWait; 1]>,
}

impl TaskState {
	/// Marks loop `on` as listing this task; returns `true` if it was not already marked.
	#[inline]
	fn mark_listed(&mut self, on: usize) -> bool {
		if on < 64 {
			let bit = 1u64 << on;
			if (self.listed_mask & bit) != 0 {
				return false;
			}
			self.listed_mask |= bit;
			return true;
		}
		let extra = self.listed_extra.get_or_insert_with(|| Box::new(Vec::new()));
		if extra.contains(&on) {
			return false;
		}
		extra.push(on);
		true
	}

	/// Clears the listed mark for loop `on`.
	#[inline]
	fn unmark_listed(&mut self, on: usize) {
		if on < 64 {
			self.listed_mask &= !(1u64 << on);
		} else if let Some(extra) = &mut self.listed_extra {
			extra.retain(|listed| *listed != on);
		}
	}

	/// Clears all listed marks when recycling a task.
	#[inline]
	fn clear_listed(&mut self) {
		self.listed_mask = 0;
		if let Some(extra) = &mut self.listed_extra {
			extra.clear();
		}
	}

	/// Drops stale tick waits from earlier polls and reports whether any sleep wait is stale and needs loop cleanup.
	// Performance: `len() == 1` fast paths avoid `SmallVec::retain`/iterator overhead on the common single-wait case
	// (verified via `benches/tasks.rs::tick_waits`).
	#[inline]
	fn sweep_ticks_and_check_sleeps(&mut self, poll: u64) -> bool {
		if self.ticks.len() == 1 {
			if self.ticks[0].poll != poll {
				self.ticks.clear();
			}
		} else if !self.ticks.is_empty() {
			self.ticks.retain(|wait| wait.poll == poll);
		}
		if self.sleeps.is_empty() {
			false
		} else if self.sleeps.len() == 1 {
			self.sleeps[0].poll != poll
		} else {
			self.sleeps.iter().any(|wait| wait.poll != poll)
		}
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

/// Deadline heap entry ordered by `(at, token)` for deterministic tie-breaking.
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

#[cfg(test)]
mod tests;
