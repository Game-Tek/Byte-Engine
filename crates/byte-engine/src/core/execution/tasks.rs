//! The single-threaded task scheduler that the UI runtime and the gameplay task runtime are built on.
//!
//! Both runtimes poll their tasks on the thread that owns them, one at a time, and lend their whole state to each
//! poll through [`std::task::Context::ext`], so a task's futures reach the runtime without holding a handle to it.
//! What they share lives here: the task slots, the queue of woken tasks, the wakers that foreign futures and other
//! threads wake tasks through, and the poll numbers that let a runtime drop the waits a poll stopped renewing. Each
//! runtime keeps its own waits, clock, and ownership rule in the per-task value `W` it stores in its [`Scheduler`].
//!
//! Next, implement [`Lends`] for the state a runtime lends, and drive its tasks with [`poll_ready`].

use std::{
	any::Any,
	collections::VecDeque,
	future::Future,
	pin::Pin,
	sync::atomic::{AtomicBool, Ordering},
	task::{Context, ContextBuilder, Poll, Wake, Waker},
};

use utils::{StableVec, StableVecHandle, sync::Mutex};

/// A task's future, boxed so tasks of every shape share one slot type.
pub(crate) type BoxedTask = Pin<Box<dyn Future<Output = ()> + 'static>>;

/// Identifies a task in its [`Scheduler`]. Slots are reused, so a wake or a wait left by an ended task finds nothing
/// instead of its successor.
pub(crate) type TaskId = StableVecHandle;

/// The `Scheduler` struct keeps a runtime's live tasks, the queue of tasks to poll next, and the per-task waits `W`
/// the runtime registers, so the UI and gameplay runtimes don't each carry their own executor.
///
/// The runtime owns it inside the state it lends to every poll, so a wait future reaches its task's `W` through
/// [`Self::current`] and [`Self::get_mut`], and a runtime wakes tasks from its own events through [`Self::wake`].
/// Ended tasks leave their `W` and waker for the next spawned task when the runtime hands them back through
/// [`Self::recycle`], so a screen that opens again allocates nothing.
pub(crate) struct Scheduler<W> {
	tasks: StableVec<Slot<W>>,
	/// The woken tasks in the order they are polled.
	ready: VecDeque<TaskId>,
	/// The task being polled and the number of its poll. `None` between polls.
	current: Option<(TaskId, u64)>,
	/// Numbers task polls so a wait can tell whether the latest poll of its task registered it.
	polls: u64,
	/// Ended tasks' waits, cleared by the runtime, for the next spawned tasks.
	spare_waits: Vec<W>,
	/// Ended tasks' wakers, renamed for the next spawned task when nothing else still holds them.
	spare_wakers: Vec<SharedTaskWaker>,
	/// Receives the wakes that foreign futures and other threads send through [`TaskWaker`].
	remote: SharedRemoteWakes,
	/// Reused to drain [`Self::remote`] without allocating.
	woken: Vec<TaskId>,
}

/// The `Slot` struct is one live task: its future, its waker, and what its runtime keeps for it.
struct Slot<W> {
	/// Empty while the task is being polled.
	future: Option<BoxedTask>,
	/// Set as the task is spawned, once its slot names it.
	waker_state: Option<SharedTaskWaker>,
	/// Pre-built [`Waker`] moved out during each poll and restored afterward so polling avoids cloning and dropping
	/// the underlying `Arc` on every tick.
	waker: Option<Waker>,
	/// The number of the task's latest poll.
	poll: u64,
	/// Whether the task is in [`Scheduler::ready`].
	queued: bool,
	waits: W,
}

impl<W: Default> Default for Scheduler<W> {
	fn default() -> Self {
		Self::with_capacity(0)
	}
}

impl<W: Default> Scheduler<W> {
	/// Creates a scheduler with room for `capacity` tasks before it allocates.
	pub(crate) fn with_capacity(capacity: usize) -> Self {
		Self {
			tasks: StableVec::with_capacity(capacity),
			ready: VecDeque::with_capacity(capacity),
			current: None,
			polls: 0,
			spare_waits: Vec::new(),
			spare_wakers: Vec::new(),
			remote: SharedRemoteWakes::default(),
			woken: Vec::new(),
		}
	}

	/// Starts `future` as a task and queues its first poll after the tasks already woken.
	///
	/// `init` fills in the task's waits, such as its owner; they start cleared, from an ended task's storage when
	/// there is one.
	pub(crate) fn spawn(&mut self, future: BoxedTask, init: impl FnOnce(&mut W)) -> TaskId {
		let mut waits = self.spare_waits.pop().unwrap_or_default();
		init(&mut waits);
		let id = self.tasks.push(Slot {
			future: Some(future),
			waker_state: None,
			waker: None,
			poll: 0,
			queued: true,
			waits,
		});
		// The waker names its task, so it is made once the task has a slot. A waker something else still holds could
		// wake the new task for the old one, so only a uniquely held one is renamed.
		let waker = self
			.spare_wakers
			.pop()
			.and_then(|mut waker| {
				let unique = SharedTaskWaker::get_mut(&mut waker)?;
				unique.task = id;
				*unique.queued.get_mut() = false;
				Some(waker)
			})
			.unwrap_or_else(|| {
				SharedTaskWaker::new(TaskWaker {
					task: id,
					queued: AtomicBool::new(false),
					remote: SharedRemoteWakes::clone(&self.remote),
				})
			});
		let slot = self.tasks.get_mut(id).expect("the task was just pushed");
		slot.waker = Some(Waker::from(SharedTaskWaker::clone(&waker)));
		slot.waker_state = Some(waker);
		self.ready.push_back(id);
		id
	}
}

impl<W> Scheduler<W> {
	/// Ends task `id`, dropping its future, and returns its waits so the runtime can release what they hold.
	///
	/// Returns `None` when the task already ended. Clear the waits and hand them to [`Self::recycle`] to let the next
	/// spawned task reuse their storage. Dropping the future runs its destructors, which may send the runtime work of
	/// its own, such as the UI's removals of the scopes a component mounted.
	pub(crate) fn end(&mut self, id: TaskId) -> Option<W> {
		let slot = self.tasks.remove(id)?;
		drop(slot.future);
		// Drop the cached `Waker` first so `waker_state` becomes uniquely owned when nothing else holds a clone.
		drop(slot.waker);
		self.spare_wakers.extend(slot.waker_state);
		Some(slot.waits)
	}

	/// Keeps the waits of an ended task, which the runtime cleared, for the next spawned task.
	pub(crate) fn recycle(&mut self, waits: W) {
		self.spare_waits.push(waits);
	}

	/// Ends every task and forgets every wake, as a runtime does when it is dropped.
	pub(crate) fn clear(&mut self) {
		self.ready.clear();
		self.remote.ready.lock().clear();
		self.remote.pending.store(false, Ordering::Release);
		self.tasks.clear();
	}

	/// Queues task `id` for the next poll unless it is queued already or ended.
	pub(crate) fn wake(&mut self, id: TaskId) {
		if let Some(slot) = self.tasks.get_mut(id) {
			queue(&mut self.ready, slot, id);
		}
	}

	/// Visits the waits of every live task and wakes each task the visit returns `true` for.
	///
	/// Use it for runtime events that may concern any task, such as an input that every task waiting on its target
	/// receives.
	pub(crate) fn wake_each(&mut self, mut visit: impl FnMut(&mut W) -> bool) {
		for (id, slot) in self.tasks.handled_iter_mut() {
			if visit(&mut slot.waits) {
				queue(&mut self.ready, slot, id);
			}
		}
	}

	/// Returns the waits of task `id`, or `None` once it ended.
	pub(crate) fn get(&self, id: TaskId) -> Option<&W> {
		self.tasks.get(id).map(|slot| &slot.waits)
	}

	/// Returns the waits of task `id` for a wait to register in, or `None` once it ended.
	pub(crate) fn get_mut(&mut self, id: TaskId) -> Option<&mut W> {
		self.tasks.get_mut(id).map(|slot| &mut slot.waits)
	}

	/// Visits the waits of task `id` with the number of its latest poll, which the waits that poll registered carry,
	/// and wakes the task when the visit returns `true`. Does nothing once the task ended.
	///
	/// Use it for a runtime event that concerns one task, such as a tick the task waits for, so the waits that still
	/// count decide whether the task runs.
	pub(crate) fn wake_if(&mut self, id: TaskId, visit: impl FnOnce(&mut W, u64) -> bool) {
		if let Some(slot) = self.tasks.get_mut(id)
			&& visit(&mut slot.waits, slot.poll)
		{
			queue(&mut self.ready, slot, id);
		}
	}

	/// Returns every live task with its waits.
	pub(crate) fn iter(&self) -> impl Iterator<Item = (TaskId, &W)> {
		self.tasks.handled_iter().map(|(id, slot)| (id, &slot.waits))
	}

	/// Returns the waits of every live task.
	pub(crate) fn waits_mut(&mut self) -> impl Iterator<Item = &mut W> {
		self.tasks.iter_mut().map(|slot| &mut slot.waits)
	}

	/// Returns the task being polled and the number of its poll.
	///
	/// # Panics
	///
	/// Panics between polls, where no task can register a wait.
	pub(crate) fn current(&self) -> (TaskId, u64) {
		self.current.expect(
			"A task wait was polled outside a task poll. The most likely cause is awaiting it on another executor, or after its task's poll returned. Await it inside a task its runtime spawned.",
		)
	}

	/// Reports whether a task is woken and waits to be polled.
	pub(crate) fn has_ready(&self) -> bool {
		!self.ready.is_empty() || self.remote.pending.load(Ordering::Acquire)
	}

	/// Sets the waker that runs the host's next poll, which a wake from a foreign future or another thread also wakes.
	pub(crate) fn set_host_waker(&self, waker: Waker) {
		*self.remote.host.lock() = Some(waker);
		self.remote.has_host.store(true, Ordering::Release);
	}

	/// Queues the wakes foreign futures sent, then takes the next woken task out for its poll, or returns `None` once
	/// no task waits.
	fn take_ready(&mut self) -> Option<Ready> {
		// Check with a relaxed load first so steady-state polls with no remote wakes avoid an atomic RMW per task.
		// Clearing the flag before taking the wakes keeps a wake pushed meanwhile flagged for the next poll.
		if self.remote.pending.load(Ordering::Relaxed) && self.remote.pending.swap(false, Ordering::Acquire) {
			std::mem::swap(&mut self.woken, &mut *self.remote.ready.lock());
			for id in self.woken.drain(..) {
				let Some(slot) = self.tasks.get_mut(id) else { continue };
				// Clear before polling so a wake sent during the poll queues another one.
				if let Some(waker) = &slot.waker_state {
					waker.queued.store(false, Ordering::Release);
				}
				queue(&mut self.ready, slot, id);
			}
		}

		loop {
			let id = self.ready.pop_front()?;
			let Some(slot) = self.tasks.get_mut(id) else { continue };
			slot.queued = false;
			// Polls don't nest, so only the task being polled lacks its future, and it isn't queued.
			let Some(future) = slot.future.take() else { continue };
			let waker = slot.waker.take().expect("a spawned task has a waker");
			self.polls += 1;
			slot.poll = self.polls;
			self.current = Some((id, self.polls));
			return Some(Ready {
				id,
				poll: self.polls,
				future,
				waker,
			});
		}
	}

	/// Hands a polled task's future and waker back, runs `on_pending` on its waits while the slot is already
	/// borrowed, and returns its result (or `false` if the task already ended).
	fn restore(&mut self, id: TaskId, future: BoxedTask, waker: Waker, on_pending: impl FnOnce(&mut W) -> bool) -> bool {
		self.current = None;
		if let Some(slot) = self.tasks.get_mut(id) {
			slot.future = Some(future);
			slot.waker = Some(waker);
			on_pending(&mut slot.waits)
		} else {
			false
		}
	}
}

/// Queues `slot`'s task unless it is queued already.
fn queue<W>(ready: &mut VecDeque<TaskId>, slot: &mut Slot<W>, id: TaskId) {
	if !slot.queued {
		slot.queued = true;
		ready.push_back(id);
	}
}

/// The `Ready` struct is one woken task taken out of its scheduler while it is polled, so the poll can lend the
/// runtime's whole state, scheduler included, to the task's future.
struct Ready {
	id: TaskId,
	poll: u64,
	future: BoxedTask,
	waker: Waker,
}

/// The `Lends` trait names the scheduler inside the state a runtime lends to every task poll, so [`poll_ready`] can
/// poll the runtime's tasks while lending them that state.
pub(crate) trait Lends: Any {
	/// What the runtime keeps per task.
	type Waits;

	/// Returns the scheduler the lent state owns.
	fn scheduler(&mut self) -> &mut Scheduler<Self::Waits>;
}

/// Polls every woken task, including the tasks those polls spawn or wake, lending each poll `lent`.
///
/// For a pending poll, `on_pending` runs directly on the task's waits while its slot is already borrowed; return
/// `true` to also run `settle` with the full lent state, or `false` to skip `settle` on the common path.
/// For a ready poll, `settle` always runs while the task is still live so the runtime can release its waits with
/// [`Scheduler::end`]; a ready task `settle` leaves live ends right after.
pub(crate) fn poll_ready<L: Lends>(
	lent: &mut L,
	mut on_pending: impl FnMut(&mut L::Waits, u64) -> bool,
	mut settle: impl FnMut(&mut L, TaskId, u64, Poll<()>),
) {
	while let Some(Ready {
		id,
		poll,
		mut future,
		waker,
	}) = lent.scheduler().take_ready()
	{
		let result = {
			let mut context = ContextBuilder::from_waker(&waker).ext(&mut *lent).build();
			future.as_mut().poll(&mut context)
		};
		let scheduler = lent.scheduler();
		let needs_settle = match result {
			Poll::Pending => scheduler.restore(id, future, waker, |waits| on_pending(waits, poll)),
			Poll::Ready(()) => {
				scheduler.current = None;
				drop(waker);
				drop(future);
				true
			}
		};
		if needs_settle {
			settle(lent, id, poll, result);
		}
		if result.is_ready() {
			lent.scheduler().end(id);
		}
	}
}

/// Returns the state the runtime polling `context` lent it, as type `L`.
///
/// # Panics
///
/// Panics when no runtime lent an `L`, as when a runtime's future is awaited on another executor.
pub(crate) fn lent_state<'a, L: Any>(context: &'a mut Context<'_>) -> &'a mut L {
	context.ext().downcast_mut::<L>().expect(
		"A task future was polled outside the runtime it belongs to. The most likely cause is awaiting it on another executor, or in a runtime of another kind or context type. Await it inside a task its runtime spawned.",
	)
}

/// Returns a future that resolves on its first poll with `reach` applied to the state its runtime lends the poll.
///
/// Reads and writes of runtime state are these futures, so a task changes its runtime from anywhere in its code
/// without holding a handle to it.
pub(crate) fn lent<L: Any, R>(reach: impl FnOnce(&mut L) -> R) -> impl Future<Output = R> {
	let mut reach = Some(reach);
	std::future::poll_fn(move |context| {
		let reach = reach.take().expect(
			"A task's read of its runtime was polled after it completed. The most likely cause is polling a finished future again. Await each read once.",
		);
		Poll::Ready(reach(lent_state::<L>(context)))
	})
}

/// The `RemoteWakes` struct collects the wakes that foreign futures, such as channels, send from any thread.
#[derive(Default)]
struct RemoteWakes {
	ready: Mutex<Vec<TaskId>>,
	/// Whether [`Self::ready`] may hold wakes, so a scheduler with none skips its lock before every poll.
	pending: AtomicBool,
	/// Whether [`Self::host`] holds a waker, so runtimes with no host waker never lock [`Self::host`] on wake.
	has_host: AtomicBool,
	/// Runs the host's next poll; see [`Scheduler::set_host_waker`].
	host: Mutex<Option<Waker>>,
}

/// The `TaskWaker` struct is the [`Waker`] a task's polls hand out, so foreign futures can wake the task from any
/// thread; the runtime's own waits wake tasks through [`Scheduler::wake`] instead.
struct TaskWaker {
	task: TaskId,
	/// Coalesces the wakes sent between two drains of [`RemoteWakes::ready`].
	queued: AtomicBool,
	remote: SharedRemoteWakes,
}

impl Wake for TaskWaker {
	fn wake(self: SharedTaskWaker) {
		self.wake_by_ref();
	}

	fn wake_by_ref(self: &SharedTaskWaker) {
		if !self.queued.swap(true, Ordering::AcqRel) {
			self.remote.ready.lock().push(self.task);
			// Only the first wake in a batch needs to wake the host, and runtimes without one skip both the RMW and lock.
			if self.remote.has_host.load(Ordering::Acquire) {
				if !self.remote.pending.swap(true, Ordering::AcqRel)
					&& let Some(host) = self.remote.host.lock().as_ref()
				{
					host.wake_by_ref();
				}
			} else {
				self.remote.pending.store(true, Ordering::Release);
			}
		}
	}
}

/// [`Wake`] takes `Arc<Self>`, and the wakers go to foreign futures and other threads that outlive any borrow the
/// scheduler could lend, so the scheduler and every waker it handed out share the waker state and the queue it wakes.
#[expect(
	clippy::disallowed_types,
	reason = "std's `Wake` trait requires `Arc`, and wakers outlive any borrow the scheduler could lend"
)]
type SharedTaskWaker = std::sync::Arc<TaskWaker>;

#[expect(
	clippy::disallowed_types,
	reason = "every `TaskWaker` reaches the queue from any thread, so the scheduler and its wakers share it"
)]
type SharedRemoteWakes = std::sync::Arc<RemoteWakes>;

#[cfg(test)]
mod tests {
	use super::*;

	/// The `Lent` struct is a minimal runtime state: a scheduler whose tasks record a value each poll.
	#[derive(Default)]
	struct Lent {
		scheduler: Scheduler<u32>,
		log: Vec<u32>,
	}

	impl Lends for Lent {
		type Waits = u32;

		fn scheduler(&mut self) -> &mut Scheduler<u32> {
			&mut self.scheduler
		}
	}

	/// Returns a future that records `value` and then waits for `polls` more polls, waking itself through its waker.
	fn record(value: u32, polls: u32) -> BoxedTask {
		let mut left = polls;
		Box::pin(std::future::poll_fn(move |context| {
			lent_state::<Lent>(context).log.push(value);
			if left == 0 {
				return Poll::Ready(());
			}
			left -= 1;
			context.waker().wake_by_ref();
			Poll::Pending
		}))
	}

	#[test]
	fn polls_tasks_in_spawn_order_and_requeues_waker_wakes() {
		let mut lent = Lent::default();
		lent.scheduler.spawn(record(1, 1), |_| {});
		lent.scheduler.spawn(record(2, 0), |_| {});
		poll_ready(&mut lent, |_, _| false, |_, _, _, _| {});
		assert_eq!(lent.log, [1, 2, 1]);
		assert_eq!(lent.scheduler.iter().count(), 0, "finished tasks ended");
	}

	#[test]
	fn a_task_spawned_during_a_poll_runs_in_the_same_pass() {
		let mut lent = Lent::default();
		let parent: BoxedTask = Box::pin(std::future::poll_fn(|context| {
			let lent = lent_state::<Lent>(context);
			lent.log.push(1);
			lent.scheduler.spawn(record(2, 0), |_| {});
			Poll::Ready(())
		}));
		lent.scheduler.spawn(parent, |_| {});
		poll_ready(&mut lent, |_, _| false, |_, _, _, _| {});
		assert_eq!(lent.log, [1, 2]);
	}

	#[test]
	fn ending_a_task_drops_its_future_and_rejects_its_stale_wakes() {
		let mut lent = Lent::default();
		let id = lent.scheduler.spawn(record(1, 5), |waits| *waits = 7);
		assert_eq!(lent.scheduler.end(id), Some(7));
		lent.scheduler.wake(id);
		poll_ready(&mut lent, |_, _| false, |_, _, _, _| {});
		assert!(lent.log.is_empty(), "an ended task was polled");
	}

	#[test]
	fn settle_sees_each_poll_with_its_number() {
		let mut lent = Lent::default();
		lent.scheduler.spawn(record(1, 1), |_| {});
		let mut settled = Vec::new();
		poll_ready(
			&mut lent,
			|_, _| true,
			|lent, id, poll, result| {
				assert!(lent.scheduler.get(id).is_some(), "the task is live while it settles");
				settled.push((poll, result.is_ready()));
			},
		);
		assert_eq!(settled, [(1, false), (2, true)]);
	}

	#[test]
	#[expect(
		clippy::disallowed_types,
		reason = "the test observes the host through a std `Wake` implementation"
	)]
	fn a_wake_from_another_thread_wakes_the_host() {
		/// The `Flag` struct records whether the host was woken.
		#[derive(Default)]
		struct Flag(AtomicBool);
		impl std::task::Wake for Flag {
			fn wake(self: std::sync::Arc<Self>) {
				self.0.store(true, Ordering::Release);
			}
		}

		let mut lent = Lent::default();
		let host = std::sync::Arc::new(Flag::default());
		lent.scheduler.set_host_waker(Waker::from(std::sync::Arc::clone(&host)));
		let mut stash = None;
		let parked: BoxedTask = Box::pin(std::future::poll_fn(move |context| {
			if stash.is_some() {
				return Poll::Ready(());
			}
			stash = Some(context.waker().clone());
			Poll::Pending
		}));
		lent.scheduler.spawn(parked, |_| {});
		poll_ready(&mut lent, |_, _| false, |_, _, _, _| {});
		assert!(!lent.scheduler.has_ready());
		// A clone of the parked task's waker, as a worker thread would hold.
		let waker = {
			let (id, _) = lent.scheduler.iter().next().expect("the task is parked");
			let slot = lent.scheduler.tasks.get(id).expect("the task is live");
			slot.waker.as_ref().expect("a spawned task has a waker").clone()
		};
		std::thread::scope(|scope| {
			scope.spawn(|| waker.wake_by_ref());
		});
		assert!(host.0.load(Ordering::Acquire), "the host was not woken");
		assert!(lent.scheduler.has_ready());
		poll_ready(&mut lent, |_, _| false, |_, _, _, _| {});
		assert_eq!(lent.scheduler.iter().count(), 0, "the woken task finished");
	}
}
