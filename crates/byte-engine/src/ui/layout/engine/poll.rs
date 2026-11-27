//! The engine state lent to every task poll, and the loop that polls the woken tasks with it.

use std::{
	sync::{
		atomic::Ordering,
		mpsc::{Receiver, Sender},
	},
	task::ContextBuilder,
	time::Instant,
};

use super::*;

/// Returns a future that runs `write` on its first poll with the engine state lent to the polling task.
///
/// Declarations, edits, and structural changes are these futures, so they write straight into [`UiPoll::tree`] and
/// [`UiPoll::runtime`]. The removals of mounts dropped earlier in the poll land first, as they happened first.
pub(super) fn direct<C: 'static, T>(write: impl FnOnce(&mut UiPoll<C>) -> T) -> impl Future<Output = T> {
	let mut write = Some(write);
	std::future::poll_fn(move |cx| {
		let write = write
			.take()
			.expect("A UI write was polled after it completed. The most likely cause is polling a finished future again.");
		let poll = UiPoll::<C>::from_context(cx);
		poll.apply_commands();
		Poll::Ready(write(poll))
	})
}

/// The `UiPoll` struct is the engine state a UI future reaches while its task is polled.
///
/// The [`Engine`] owns it as a plain field and lends it by `&mut` to every task poll through [`TaskContext::ext`],
/// so no future or context keeps a handle to the engine. Wait futures such as [`RenderFuture`] and [`EventFuture`]
/// hold only identifiers and register through it; reads such as [`Read`] and [`With`] complete from it on their first
/// poll. Element declarations, edits, and structural changes write through it into [`Self::tree`] and
/// [`Self::runtime`] directly; see [`direct`].
///
/// A wait stays registered only while its task keeps polling it: after each poll, the runtime drops the waits that
/// poll did not register again. Dropping a wait future, as a losing `select!` branch is, cancels it that way.
/// Combinators that re-poll every live branch on each poll, such as `select!`, `join!`, and `fuse`, keep their
/// branches registered. Do not hold a pending wait in a combinator that polls only woken branches.
///
/// Next, see [`poll_ready_tasks`], the only place that lends it.
pub(crate) struct UiPoll<C> {
	pub(super) runtime: Runtime,
	/// The application context components read through [`Context::with`].
	pub(super) ctx: C,
	/// The task being polled and the number of its poll; see [`Registration::polled`]. `None` between polls.
	pub(super) current: Option<(TaskId, u64)>,
	/// The live elements, which declarations and edits write into while their task is polled.
	pub(super) tree: RetainedTree,
	/// Receives the removals that dropped mounts send; see [`MountedComponentFuture`].
	pub(super) commands: Receiver<UiCommand>,
	/// Handed to every mount as it starts, so its destructor can send its removal.
	pub(super) sender: Sender<UiCommand>,
	/// Whether the application context was lent mutably since polled values last read it; see [`poll_reads`].
	pub(super) written: bool,
}

impl<C: 'static> UiPoll<C> {
	/// Returns the poll state the engine lent to `cx`.
	pub(crate) fn from_context<'a>(cx: &'a mut TaskContext<'_>) -> &'a mut Self {
		cx.ext().downcast_mut::<Self>().expect(
			"A UI future was polled outside a UI engine. The most likely cause is polling a UI future from another executor instead of awaiting it inside a mounted component.",
		)
	}

	/// Applies the removals dropped mounts sent so far, including the ones that applying them sends, so a direct
	/// write lands after the changes that happened before it.
	pub(super) fn apply_commands(&mut self) {
		while let Ok(command) = self.commands.try_recv() {
			apply(command, &mut self.runtime, &mut self.tree);
		}
	}

	/// Applies one structural change in order with the removals of dropped mounts.
	pub(super) fn apply(&mut self, command: UiCommand) {
		self.apply_commands();
		apply(command, &mut self.runtime, &mut self.tree);
		// A removal drops the futures of the tasks it ends, and dropped mounts among them send their own removal.
		self.apply_commands();
	}

	/// Returns the task being polled and the number of its poll.
	pub(super) fn current(&self) -> (TaskId, u64) {
		self.current.expect(
			"A UI future was polled between task polls. The most likely cause is polling it outside its engine's task loop.",
		)
	}

	/// Registers a UI timer that wakes this task at `deadline`.
	pub(crate) fn wait_until(&mut self, deadline: Instant) {
		let (task, poll) = self.current();
		self.runtime.wait_until(task, deadline, poll);
	}

	/// Returns the application context for a polled read, and registers this task to read it again after the next
	/// write. Reading doesn't count as a write.
	pub(crate) fn read_context(&mut self) -> &C {
		let (task, poll) = self.current();
		self.runtime.wait_for_read(task, poll);
		&self.ctx
	}
}

/// Polls every woken task, applying the removals of mounts each poll dropped before polling the next one.
///
/// Each poll lends `core` to the task's futures through [`TaskContext::ext`], so their writes land during the poll;
/// see [`UiPoll`]. After the poll, the task keeps only the waits that poll registered, which cancels the waits of
/// futures it dropped or stopped polling.
pub(super) fn poll_ready_tasks<C: 'static>(core: &mut UiPoll<C>) {
	loop {
		let runtime = &mut core.runtime;
		let Some(id) = runtime.wakes.ready.lock().pop_front() else {
			return;
		};
		runtime.polls += 1;
		let poll = runtime.polls;
		// Generational handles reject wakes left by removed tasks.
		let Some(task) = runtime.tasks.get_mut(id) else { continue };
		let Some(mut future) = task.future.take() else { continue };
		let waker = task
			.waker
			.as_ref()
			.expect("A running UI task has no waker. The task was not started by its runtime.");
		// Acquire preceding wakes, then clear before polling so a new wake schedules another poll.
		waker.queued.swap(false, Ordering::AcqRel);
		let waker = Waker::from(Arc::clone(waker));

		core.current = Some((id, poll));
		let result = {
			let mut cx = ContextBuilder::from_waker(&waker).ext(&mut *core).build();
			future.as_mut().poll(&mut cx)
		};
		core.current = None;

		let runtime = &mut core.runtime;
		match result {
			Poll::Ready(()) => {
				drop(future);
				runtime.recycle(id);
			}
			Poll::Pending => {
				if let Some(task) = runtime.tasks.get_mut(id) {
					task.keep_waits_from(poll);
					task.future = Some(future);
				}
			}
		}
		core.apply_commands();
	}
}

/// The most rounds of polled reads one evaluation runs. Each round can change what the next one reads, so a cycle
/// of components that keep changing each other's values must not stall the frame.
const READ_ROUNDS: u32 = 8;

/// Reads every polled value again while the application context was written since the last read, and runs the
/// tasks whose value changed.
///
/// A task that changes the context while it runs starts another round, so a value one component writes reaches
/// another in the same evaluation. Polled values never ask for ticks: [`super::Engine::next_tick`] asks for one only
/// while a write is left unread.
pub(super) fn poll_reads<C: 'static>(core: &mut UiPoll<C>) {
	for _ in 0..READ_ROUNDS {
		if !core.written {
			return;
		}
		core.written = false;
		if !core.runtime.has_readers() {
			return;
		}
		core.runtime.wake_readers();
		poll_ready_tasks(core);
	}
	if core.written {
		log::warn!(
			"UI components changed the application context in every one of {READ_ROUNDS} rounds of polled reads, so the rest wait for the next frame. The most likely cause is two components whose bodies change each other's polled values. Make one of them compare before writing, or follow the other through a watch."
		);
	}
}
