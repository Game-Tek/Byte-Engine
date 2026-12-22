//! Task scheduling, event delivery, focus, and retained runtime state.

use std::{any::Any, time::Instant};

use smallvec::SmallVec;

use super::*;
pub(super) use crate::core::execution::tasks::TaskId;
use crate::{
	accessibility::MotionPreference,
	core::execution::tasks::{BoxedTask, Scheduler},
	ui::animation::{Animatable, Animation, Motion, Values},
};

/// The `UiTask` struct is what the runtime keeps for one spawned component beside its future in the [`Scheduler`]:
/// the scope that ends it and the waits its futures registered.
///
/// A wait stays registered only while the task keeps polling the future that made it: after each poll,
/// [`poll_ready_tasks`] drops the waits that poll did not register again. See [`UiPoll`] for how a wait future
/// reaches its task.
#[derive(Default)]
pub(crate) struct UiTask {
	pub(super) owner: ScopeId,
	/// The path the task was declared at, so removing an element it was declared under ends it.
	pub(super) path: u64,
	pub(super) events: Channel<UiEvent>,
	pub(super) keys: Channel<UiKeyEvent>,
	pub(super) text_edits: Channel<UiTextEditEvent>,
	pub(super) frame_waits: Vec<FrameWait>,
	pub(super) timer_waits: Vec<Registration<Instant>>,
	/// Each element whose extent this task waits to change, with the extent it last knew.
	pub(super) extent_waits: Vec<Registration<(Id, LayoutExtent)>>,
	/// The poll that last registered a wait on a polled value, which [`poll_reads`] wakes after context writes.
	/// A task needs one entry however many polled values it waits on, since one poll reads them all.
	pub(super) read_wait: Option<u64>,
	/// The poll that last registered a wait on an element's focus or pressed state, which
	/// [`Runtime::wake_state_waits`] wakes after any change of either; see [`super::FocusChangeFuture`] and
	/// [`super::PressChangeFuture`].
	pub(super) state_wait: Option<u64>,
}

impl UiTask {
	/// Empties an ended task's storage, keeping its capacity for the next spawned task.
	fn clear(&mut self) {
		self.events.clear();
		self.keys.clear();
		self.text_edits.clear();
		self.frame_waits.clear();
		self.timer_waits.clear();
		self.extent_waits.clear();
		self.read_wait = None;
		self.state_wait = None;
	}

	/// Drops every wait the poll numbered `poll` did not register again.
	///
	/// A future that its task stopped polling, such as the losing branch of a selection, was dropped or put aside,
	/// so its wait must not deliver input or keep the engine ticking.
	pub(super) fn keep_waits_from(&mut self, poll: u64) {
		self.frame_waits.retain(|wait| wait.polled == poll);
		self.events.keep_waits_from(poll);
		self.keys.keep_waits_from(poll);
		self.text_edits.keep_waits_from(poll);
		self.timer_waits.retain(|wait| wait.polled == poll);
		self.extent_waits.retain(|wait| wait.polled == poll);
		self.read_wait = self.read_wait.filter(|polled| *polled == poll);
		self.state_wait = self.state_wait.filter(|polled| *polled == poll);
	}
}

/// The `Registration` struct records one wait a task's future made and the poll that last made it.
pub(super) struct Registration<K> {
	pub(super) key: K,
	/// The number of the task poll that last registered this wait.
	pub(super) polled: u64,
}

/// Registers `key` for the current poll, reusing the entry an earlier poll left.
fn register<K: PartialEq>(waits: &mut Vec<Registration<K>>, key: K, poll: u64) {
	match waits.iter_mut().find(|wait| wait.key == key) {
		Some(wait) => wait.polled = poll,
		None => waits.push(Registration { key, polled: poll }),
	}
}

/// The `UiInput` trait describes one kind of input a component waits for on an element, such as a pointer event or
/// a key.
///
/// Wait for one with [`ContainerContext::on`], [`ContainerContext::on_key`], or [`ContainerContext::on_text_edit`];
/// each returns an [`InputFuture`] that resolves with the next matching input for its element.
///
/// [`ContainerContext::on`]: crate::ui::EvaluationContext::on
/// [`ContainerContext::on_key`]: crate::ui::EvaluationContext::on_key
/// [`ContainerContext::on_text_edit`]: crate::ui::EvaluationContext::on_text_edit
pub trait UiInput: Clone + 'static {
	/// What a wait selects among the inputs for its element, such as the pointer event kind.
	type Filter: PartialEq + Copy;

	/// Returns the element this input is addressed to.
	fn target(&self) -> Id;

	/// Reports whether a wait for `filter` receives this input.
	fn matches(&self, filter: Self::Filter) -> bool;
}

/// The `Routes` trait finds a task's [`Channel`] for one input kind, so delivery code is written once.
///
/// [`Runtime::push_event`] delivers every kind through it. A new input kind implements [`UiInput`], adds one [`Channel`] to
/// [`UiTask`], and implements `Routes` for the task.
pub(super) trait Routes<E: UiInput> {
	fn channel(&mut self) -> &mut Channel<E>;
}

impl UiInput for UiEvent {
	type Filter = Events;

	fn target(&self) -> Id {
		self.target
	}

	fn matches(&self, kind: Events) -> bool {
		self.kind == kind
	}
}

impl Routes<UiEvent> for UiTask {
	fn channel(&mut self) -> &mut Channel<UiEvent> {
		&mut self.events
	}
}

impl UiInput for UiKeyEvent {
	type Filter = Key;

	fn target(&self) -> Id {
		self.target
	}

	fn matches(&self, key: Key) -> bool {
		self.key == key
	}
}

impl Routes<UiKeyEvent> for UiTask {
	fn channel(&mut self) -> &mut Channel<UiKeyEvent> {
		&mut self.keys
	}
}

/// A text-edit wait receives every edit of its element, so it has nothing to select.
impl UiInput for UiTextEditEvent {
	type Filter = ();

	fn target(&self) -> Id {
		self.target
	}

	fn matches(&self, _: ()) -> bool {
		true
	}
}

impl Routes<UiTextEditEvent> for UiTask {
	fn channel(&mut self) -> &mut Channel<UiTextEditEvent> {
		&mut self.text_edits
	}
}

/// The `Channel` struct holds one task's waits for one input kind and the inputs delivered to them.
///
/// An input is kept only when the task waits for it; see [`Runtime::push_event`].
pub(super) struct Channel<E: UiInput> {
	/// Delivered inputs the task has not taken yet, in delivery order.
	inbox: VecDeque<E>,
	waits: Vec<Registration<(Id, E::Filter)>>,
}

impl<E: UiInput> Default for Channel<E> {
	fn default() -> Self {
		Self {
			inbox: VecDeque::new(),
			waits: Vec::new(),
		}
	}
}

impl<E: UiInput> Channel<E> {
	/// Registers the poll numbered `poll` as waiting for inputs to `target` that `filter` selects.
	fn wait(&mut self, target: Id, filter: E::Filter, poll: u64) {
		register(&mut self.waits, (target, filter), poll);
	}

	/// Moves `input` into the inbox when a wait selects it, and returns whether one did; `false` keeps nothing.
	///
	/// The wait stays until a poll stops renewing it, so every input of one batch, such as two characters typed in
	/// one frame, reaches the task in order instead of only the first.
	fn deliver(&mut self, input: &E) -> bool {
		let delivered = self
			.waits
			.iter()
			.any(|wait| wait.key.0 == input.target() && input.matches(wait.key.1));
		if delivered {
			self.inbox.push_back(input.clone());
		}
		delivered
	}

	/// Takes the oldest delivered input for `target` that a wait for `filter` receives.
	fn take(&mut self, target: Id, filter: E::Filter) -> Option<E> {
		let index = self
			.inbox
			.iter()
			.position(|input| input.target() == target && input.matches(filter))?;
		self.inbox.remove(index)
	}

	pub(super) fn keep_waits_from(&mut self, poll: u64) {
		self.waits.retain(|wait| wait.polled == poll);
	}

	fn clear(&mut self) {
		self.inbox.clear();
		self.waits.clear();
	}

	/// Drops the waits and inputs of removed elements.
	fn remove_targets(&mut self, targets: &utils::hash::HashSet<Id>) {
		self.waits.retain(|wait| !targets.contains(&wait.key.0));
		self.inbox.retain(|input| !targets.contains(&input.target()));
	}
}

/// The `FrameWait` struct keeps one pending [`RenderFuture`] and the frame it counts from.
///
/// A frame wait its task stopped polling, as the losing branch of a selection is, stays until the poll ends. A new
/// frame wait first polled in that poll takes over its frame, so a component that selects over events and frames in a
/// loop still sees every frame while events keep winning.
pub(super) struct FrameWait {
	/// Identifies the [`RenderFuture`] that owns this wait.
	pub(super) token: u64,
	/// The frame the wait counts from. It resolves once a later frame begins.
	pub(super) seen: u64,
	/// The number of the task poll that last registered this wait.
	pub(super) polled: u64,
}

/// The `ScopeId` struct identifies one mounted scope so the tasks spawned inside it end with it.
///
/// Scope paths can repeat between live mounts, so ownership uses this identity instead,
/// which an engine never hands out twice.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
#[repr(transparent)]
pub(super) struct ScopeId(std::num::NonZeroU64);

impl Default for ScopeId {
	fn default() -> Self {
		Self::ROOT
	}
}

const _: () = assert!(size_of::<Option<ScopeId>>() == size_of::<u64>());

impl ScopeId {
	/// The scope of the root component, which is never removed.
	pub(super) const ROOT: Self = Self(std::num::NonZeroU64::MIN);
}

pub(super) fn sanitize_opacity(opacity: f32) -> f32 {
	if opacity.is_finite() { opacity.clamp(0.0, 1.0) } else { 1.0 }
}

pub struct Runtime {
	/// The mounted components' tasks, which reuse an ended task's storage and waker, so a screen that opens again
	/// allocates none.
	pub(super) tasks: Scheduler<UiTask>,
	/// Reused by [`Self::end_tasks`] to collect the tasks it ends.
	ending: Vec<TaskId>,
	next_scope: std::num::NonZeroU64,
	/// Hands every [`RenderFuture`] a distinct [`FrameWait::token`].
	next_frame_token: u64,
	/// Each layer's focused element, at most one per layer; see [`Focus`].
	pub(super) focus: Vec<Focus>,
	/// The element the pointer presses and the one Enter presses; see [`Self::set_pressed`].
	pub(super) pressed: [Option<Id>; 2],
	/// Keyed by id, which is already a well-mixed hash, so the fast hasher is enough.
	pub(super) geometry: utils::hash::HashMap<Id, Published>,
	pub(super) pointer: PointerState,
	pub(super) drag: Drag,
	pub(super) frame: u64,
	/// The time between the previous frame and this one, which animation runs advance by.
	pub(super) frame_time: crate::simulation::time::MediaTime,
	pub(super) clock: FrameClock,
	/// Whether animations move or jump to their targets; see [`super::Engine::set_motion`].
	pub(super) motion: crate::accessibility::MotionPreference,
	/// The animations components hold handles to, which each frame ticks; see `tick_animations`. A handle's
	/// drop removes its animation through [`UiCommand::RemoveAnimation`].
	pub(super) animations: StableVec<Animated>,
	/// The scroll of every container that was scrolled; see [Scrolling](/docs/reference/gui/layout#scrolling).
	pub(super) scroll: super::scroll_motion::ScrollMotion,
}

/// The `Focus` struct is the element one layer gives keys and typed text, so each modal or overlay keeps its own while
/// the layers under it keep theirs.
#[derive(Debug, Clone, Copy, PartialEq)]
pub(super) struct Focus {
	/// The absolute-depth container that starts the layer, or `None` for the base layer; see
	/// [`RetainedTree::layer_of`](super::super::retained_tree::RetainedTree::layer_of).
	pub(super) layer: Option<Id>,
	pub(super) element: Id,
}

/// The `FrameClock` enum is where frame times come from: the wall clock, until the host advances time by hand, such
/// as a test that steps through an animation, and from then on only what it advanced.
pub(super) enum FrameClock {
	/// When the previous frame began, `None` before the first.
	Wall(Option<Instant>),
	/// The time advanced by hand since the previous frame.
	Manual(crate::simulation::time::MediaTime),
}

impl FrameClock {
	/// The longest frame time the wall clock reports, so a frame after a stall or an idle stretch doesn't jump an
	/// animation to its end.
	const MAX_WALL_FRAME: f32 = 1.0 / 30.0;

	/// Starts a frame and returns the time since the previous one.
	fn tick(&mut self) -> crate::simulation::time::MediaTime {
		use crate::simulation::time::MediaTime;
		match self {
			FrameClock::Wall(last) => {
				let now = Instant::now();
				let elapsed = last.map_or(0.0, |last| now.duration_since(last).as_secs_f32());
				*last = Some(now);
				MediaTime::from_seconds_f32(elapsed.min(Self::MAX_WALL_FRAME))
			}
			FrameClock::Manual(advanced) => std::mem::replace(advanced, MediaTime::ZERO),
		}
	}

	/// Moves time on by `elapsed`; the first call stops the clock from following the wall clock.
	pub(super) fn advance(&mut self, elapsed: crate::simulation::time::MediaTime) {
		match self {
			FrameClock::Wall(_) => *self = FrameClock::Manual(elapsed),
			FrameClock::Manual(advanced) => *advanced += elapsed,
		}
	}
}

/// The `Published` struct is what the runtime keeps of one element from the last layout, for reads and extent waits.
#[derive(Debug, Clone, Copy, PartialEq)]
pub(super) struct Published {
	/// The transformed boxes a geometry read reports.
	pub(super) geometry: ElementGeometry,
	/// The logical and content sizes layout resolved, before visual transforms, which an [`ExtentChangeFuture`]
	/// compares.
	pub(super) extent: LayoutExtent,
	/// Which of its position's places the element took; see [`EvaluationContext::position_choice`].
	pub(super) position_choice: u8,
}

impl Published {
	/// Records `element` from the transformed layout, with its extent from the untransformed `placement`.
	pub(super) fn of(element: &LayoutElement, placement: &[LayoutElement], placement_indices: &[usize]) -> Self {
		let placed = &placement[placement_indices[element.index]];
		Self {
			geometry: element.geometry(),
			extent: LayoutExtent {
				size: placed.size,
				content: placed.content,
			},
			position_choice: placed.position_choice,
		}
	}
}

impl Runtime {
	/// Adds an animation for the engine to tick and returns its id.
	pub(super) fn add_animation(&mut self, animated: Animated) -> AnimationId {
		self.animations.push(animated)
	}

	/// Stops and forgets the animation `id`, whose handle dropped.
	pub(super) fn remove_animation(&mut self, id: AnimationId) {
		self.animations.remove(id);
	}

	/// Moves every animation that moves or changed by this frame's time, writes its frame into `tree`, and wakes the
	/// tasks waiting on it.
	pub(super) fn tick_animations(&mut self, tree: &mut RetainedTree) {
		let (elapsed, motion) = (self.frame_time, self.motion);
		for animated in self.animations.iter_mut() {
			if !animated.animation.wants_tick() {
				continue;
			}
			animated.animation.tick(elapsed, motion, tree);
			animated.ticks += 1;
			for task in animated.waiting.drain(..) {
				// A task that ended since it waited is gone; generational handles find nothing.
				self.tasks.wake(task);
			}
		}
	}

	pub(super) fn new() -> Self {
		// Most screens start a handful of components together. Reserve their scheduler storage once.
		const TASK_CAPACITY: usize = 16;
		Self {
			tasks: Scheduler::with_capacity(TASK_CAPACITY),
			ending: Vec::new(),
			next_scope: ScopeId::ROOT.0,
			next_frame_token: 0,
			focus: Vec::new(),
			pressed: [None; 2],
			geometry: utils::hash::HashMap::default(),
			pointer: PointerState::default(),
			drag: Drag::new(DRAG_THRESHOLD),
			frame: 0,
			frame_time: crate::simulation::time::MediaTime::ZERO,
			clock: FrameClock::Wall(None),
			motion: crate::accessibility::MotionPreference::Full,
			animations: StableVec::new(),
			scroll: Default::default(),
		}
	}

	/// Reports whether a component waits for the next frame or to be polled, or an animation moves.
	pub(super) fn needs_tick(&self) -> bool {
		self.tasks.iter().any(|(_, task)| !task.frame_waits.is_empty()) || self.tasks.has_ready() || self.animating()
	}

	/// Returns the earliest deadline a pending UI timer waits for.
	pub(super) fn next_deadline(&self) -> Option<Instant> {
		self.tasks
			.iter()
			.flat_map(|(_, task)| task.timer_waits.iter().map(|wait| wait.key))
			.min()
	}

	/// Returns an identity for a newly mounted scope.
	pub(super) fn next_scope(&mut self) -> ScopeId {
		self.next_scope = self
			.next_scope
			.checked_add(1)
			.expect("UI scope identities are exhausted. The engine mounted u64::MAX scopes. Restart the application.");
		ScopeId(self.next_scope)
	}

	/// Starts a task owned by `owner` and declared at `path`, and schedules its first poll.
	pub(super) fn spawn(&mut self, owner: ScopeId, path: u64, future: BoxedTask) {
		self.tasks.spawn(future, |task| {
			task.owner = owner;
			task.path = path;
		});
	}

	/// Ends a task, dropping its future, and keeps its storage for the next spawned task.
	pub(super) fn recycle(&mut self, id: TaskId) {
		if let Some(mut task) = self.tasks.end(id) {
			task.clear();
			self.tasks.recycle(task);
		}
	}

	/// Ends every task the predicate selects and drops its future.
	///
	/// A dropped future may own mounted scopes, which send the commands that end them; see
	/// [`UiPoll::apply_commands`].
	pub(super) fn end_tasks(&mut self, select: impl Fn(&UiTask) -> bool) {
		let mut ending = std::mem::take(&mut self.ending);
		ending.extend(self.tasks.iter().filter(|(_, task)| select(task)).map(|(id, _)| id));
		for id in ending.drain(..) {
			self.recycle(id);
		}
		self.ending = ending;
	}

	/// Starts a frame: wakes the tasks that wait for one and the timers that are due.
	pub(super) fn begin_frame(&mut self) {
		self.frame += 1;
		self.frame_time = self.clock.tick();
		self.wake_due_timers(Instant::now());
		self.tasks.wake_each(|task| !task.frame_waits.is_empty());
	}

	/// Wakes every task with a UI timer that is due at `now`.
	pub(super) fn wake_due_timers(&mut self, now: Instant) {
		self.tasks.wake_each(|task| {
			let waiting = task.timer_waits.len();
			task.timer_waits.retain(|wait| wait.key > now);
			task.timer_waits.len() != waiting
		});
	}

	/// Starts a frame wait for a [`RenderFuture`] polled for the first time and returns its token and frame.
	///
	/// The wait takes over the frame of a wait its task has not polled in this poll yet, which is usually one it
	/// dropped. Frames that began while that wait was pending then still count. Otherwise it counts from the current
	/// frame.
	pub(super) fn start_frame_wait(&mut self, task: TaskId, poll: u64) -> (u64, u64) {
		self.next_frame_token += 1;
		let token = self.next_frame_token;
		let frame = self.frame;
		let Some(task) = self.tasks.get_mut(task) else {
			return (token, frame);
		};
		let replaced = task
			.frame_waits
			.iter()
			.enumerate()
			.filter(|(_, wait)| wait.polled != poll)
			.min_by_key(|(_, wait)| wait.seen)
			.map(|(index, _)| index);
		let seen = replaced.map_or(frame, |index| task.frame_waits.swap_remove(index).seen);
		(token, seen)
	}

	/// Keeps the frame wait `token` registered for the current poll.
	pub(super) fn keep_frame_wait(&mut self, task: TaskId, token: u64, seen: u64, poll: u64) {
		let Some(task) = self.tasks.get_mut(task) else { return };
		match task.frame_waits.iter_mut().find(|wait| wait.token == token) {
			Some(wait) => wait.polled = poll,
			None => task.frame_waits.push(FrameWait {
				token,
				seen,
				polled: poll,
			}),
		}
	}

	/// Removes the frame wait `token` once its future resolved.
	pub(super) fn end_frame_wait(&mut self, task: TaskId, token: u64) {
		if let Some(task) = self.tasks.get_mut(task) {
			task.frame_waits.retain(|wait| wait.token != token);
		}
	}

	/// Registers the current poll of `task` as waiting for `E` inputs to `target` that `filter` selects.
	pub(super) fn wait_for_event<E: UiInput>(&mut self, task: TaskId, target: Id, filter: E::Filter, poll: u64)
	where
		UiTask: Routes<E>,
	{
		if let Some(task) = self.tasks.get_mut(task) {
			Routes::<E>::channel(task).wait(target, filter, poll);
		}
	}

	pub(super) fn wait_until(&mut self, task: TaskId, deadline: Instant, poll: u64) {
		if let Some(task) = self.tasks.get_mut(task) {
			register(&mut task.timer_waits, deadline, poll);
		}
	}

	/// Registers the current poll of `task` as waiting on a polled value. The wait asks for no tick of its own.
	pub(super) fn wait_for_read(&mut self, task: TaskId, poll: u64) {
		if let Some(task) = self.tasks.get_mut(task) {
			task.read_wait = Some(poll);
		}
	}

	/// Reports whether any task waits on a polled value.
	pub(super) fn has_readers(&self) -> bool {
		self.tasks.iter().any(|(_, task)| task.read_wait.is_some())
	}

	/// Wakes every task that waits on a polled value, so its next poll reads the value again.
	pub(super) fn wake_readers(&mut self) {
		self.tasks.wake_each(|task| task.read_wait.is_some());
	}

	/// Registers the current poll of `task` as waiting for the extent of `target` to differ from `known`.
	pub(super) fn wait_for_extent(&mut self, task: TaskId, target: Id, known: LayoutExtent, poll: u64) {
		if let Some(task) = self.tasks.get_mut(task) {
			register(&mut task.extent_waits, (target, known), poll);
		}
	}

	/// Wakes every task that waits for an extent the last layout changed.
	///
	/// Call it after publishing geometry. The woken wait resolves when its task is polled later in the same
	/// evaluation, so a component sees the new extent before the next layout.
	pub(super) fn wake_extent_changes(&mut self) {
		let geometry = &self.geometry;
		self.tasks.wake_each(|task| {
			task.extent_waits.iter().any(|wait| {
				let (target, known) = wait.key;
				geometry.get(&target).is_some_and(|published| published.extent != known)
			})
		});
	}

	/// Delivers an input to every task that waits for it.
	///
	/// Inputs that fire while nobody awaits them are discarded instead of queuing for a later wait. An input already
	/// delivered to a task's inbox stays: several inputs can land in one frame, and a component reads them one wait
	/// at a time.
	pub(super) fn push_event<E: UiInput>(&mut self, input: E)
	where
		UiTask: Routes<E>,
	{
		self.tasks.wake_each(|task| Routes::<E>::channel(task).deliver(&input));
	}

	/// Takes the oldest input `task` received for `target` that `filter` selects.
	pub(super) fn take_event<E: UiInput>(&mut self, task: TaskId, target: Id, filter: E::Filter) -> Option<E>
	where
		UiTask: Routes<E>,
	{
		Routes::<E>::channel(self.tasks.get_mut(task)?).take(target, filter)
	}

	/// Makes `target` the focused element of `layer`, the layer it's in, replacing the one before.
	pub(super) fn request_focus(&mut self, target: Id, layer: Option<Id>) {
		self.focus.retain(|focus| focus.layer != layer && focus.element != target);
		self.focus.push(Focus { layer, element: target });
		self.wake_state_waits();
	}

	/// Leaves `target`'s layer without a focused element, if `target` was it.
	pub(super) fn release_focus(&mut self, target: Id) {
		let before = self.focus.len();
		self.focus.retain(|focus| focus.element != target);
		if self.focus.len() != before {
			self.wake_state_waits();
		}
	}

	/// Takes focus from every element the last layout didn't place, as a release would.
	pub(super) fn release_unplaced(&mut self) {
		let before = self.focus.len();
		let geometry = &self.geometry;
		self.focus.retain(|focus| geometry.contains_key(&focus.element));
		if self.focus.len() != before {
			self.wake_state_waits();
		}
	}

	/// Returns the focused element of `layer`, if it has one.
	pub(super) fn focused_in(&self, layer: Option<Id>) -> Option<Id> {
		self.focus
			.iter()
			.find(|focus| focus.layer == layer)
			.map(|focus| focus.element)
	}

	/// Reports whether `target` is its layer's focused element.
	pub(super) fn holds_focus(&self, target: Id) -> bool {
		self.focus.iter().any(|focus| focus.element == target)
	}

	/// Returns the boxes of the element keys reach, as a geometry read reports them, or `None` when no layer has a
	/// placed focused element.
	pub(super) fn focus_box(&self) -> Option<ElementGeometry> {
		self.focused()
			.and_then(|id| self.geometry.get(&id))
			.map(|published| published.geometry)
	}

	/// Returns the element keys and text input reach: the focused element of the highest-painting layer among the
	/// elements the last layout placed.
	pub(super) fn focused(&self) -> Option<Id> {
		let geometry = &self.geometry;
		// The base layer paints under every absolute-depth layer; a layer whose container isn't placed takes nothing.
		let rank = |layer: Option<Id>| match layer {
			None => Some(-1),
			Some(layer) => geometry
				.get(&layer)
				.map(|published| i64::from(published.geometry.logical.z())),
		};
		self.focus
			.iter()
			.filter(|focus| geometry.contains_key(&focus.element))
			.filter_map(|focus| Some((rank(focus.layer)?, focus.element)))
			.max_by_key(|&(rank, _)| rank)
			.map(|(_, element)| element)
	}

	/// Registers the current poll of `task` as waiting for any element's focus or pressed state to change.
	pub(super) fn wait_for_state(&mut self, task: TaskId, poll: u64) {
		if let Some(task) = self.tasks.get_mut(task) {
			task.state_wait = Some(poll);
		}
	}

	/// Wakes every task that waits on an element's focus or pressed state, so its next poll checks it again. Both
	/// change rarely, so waking every waiter is cheaper than tracking which element each one waits on.
	pub(super) fn wake_state_waits(&mut self) {
		self.tasks.wake_each(|task| task.state_wait.is_some());
	}

	/// Replaces the pressed elements, one by the pointer and one by Enter, waking state waits when they changed. See
	/// [Pressed state](/docs/reference/gui/interaction#pressed-state).
	pub(super) fn set_pressed(&mut self, pressed: [Option<Id>; 2]) {
		if self.pressed != pressed {
			self.pressed = pressed;
			self.wake_state_waits();
		}
	}

	/// Replaces the published geometry with `elements`, the transformed layout; see [`Published::of`].
	pub(super) fn update_geometry(
		&mut self,
		elements: &[LayoutElement],
		placement: &[LayoutElement],
		placement_indices: &[usize],
	) {
		self.geometry.clear();
		self.geometry.extend(
			elements
				.iter()
				.map(|element| (element.id, Published::of(element, placement, placement_indices))),
		);
	}

	/// Removes input and geometry owned by the deleted elements.
	pub(super) fn remove_targets(&mut self, targets: &utils::hash::HashSet<Id>) {
		let before = self.focus.len();
		self.focus.retain(|focus| !targets.contains(&focus.element));
		if self.focus.len() != before {
			self.wake_state_waits();
		}
		// Delete known keys instead of searching the removal list for every live entry.
		for id in targets {
			self.geometry.remove(id);
		}

		for task in self.tasks.waits_mut() {
			task.events.remove_targets(targets);
			task.keys.remove_targets(targets);
			task.text_edits.remove_targets(targets);
		}
	}
}

// Animations the runtime owns and ticks, whatever their value and motion; the handles components hold live in
// `animations`.

/// The `AnimationFrame` struct lets an animation's every-frame callback edit the elements its value drives, any number
/// of them, by id; get an element's id from [`EvaluationContext::id`].
pub struct AnimationFrame<'a> {
	tree: &'a mut RetainedTree,
}

impl AnimationFrame<'_> {
	/// Edits the container `target` with `setup`, as [`EvaluationContext::update_container`] does. An element removed
	/// since is skipped, so an animation can outlive what it drove.
	pub fn update_container(&mut self, target: Id, setup: impl Setup<Container>) {
		self.update(target, setup);
	}

	/// Edits the curve `target` with `setup`, as [`EvaluationContext::update_curve`] does, such as routing it again while
	/// what it outlines changes size. See [`Self::update_container`].
	pub fn update_curve(&mut self, target: Id, setup: impl Setup<Curve>) {
		self.update(target, setup);
	}

	fn update<K: ElementKind>(&mut self, target: Id, setup: impl Setup<K>) {
		let updated = self.tree.update_element(target, |element, spares| {
			super::properties::properties::<K>(element, spares).map(setup).is_some()
		});
		match updated {
			Some(true) => {}
			Some(false) => log::error!(
				"An animation skipped an edit because its target is another kind of element. The most likely cause is passing the id of a text or an image to `update_container` or `update_curve`. Call the method that matches the element."
			),
			None => log::debug!("An animation skipped an edit because its target was removed."),
		}
	}
}

/// The callback an animation calls on each frame it moves; see [`EvaluationContext::animation`].
pub(super) type FrameCallback<V> = Box<dyn FnMut(&mut AnimationFrame<'_>, Values<V>)>;

/// Identifies an animation in [`Runtime::animations`]. Slots are reused, so a handle whose animation was removed
/// finds nothing instead of its successor.
pub(super) type AnimationId = StableVecHandle;

/// The `Animated` struct is one animation the engine ticks, with the bookkeeping every animation needs whatever its
/// value and motion: the frames it wrote and the tasks waiting for its next one.
pub(super) struct Animated {
	pub(super) animation: Box<dyn Tick>,
	/// How many frames the engine wrote, which [`AnimationWait`] compares.
	pub(super) ticks: u64,
	/// The tasks waiting on an [`AnimationWait`], woken by the next write. A task that stopped waiting is woken
	/// once more for nothing, which costs one poll.
	pub(super) waiting: SmallVec<[TaskId; 1]>,
}

/// The `Slot` struct is the typed part of an animation the engine owns: the animation and its every-frame callback.
pub(super) struct Slot<V: Animatable, M: Motion> {
	pub(super) animation: Animation<V, M>,
	pub(super) frame: FrameCallback<V>,
	/// Whether the component changed the animation since the engine last wrote it, so a snap or a retarget is drawn even
	/// when it leaves the animation at rest.
	pub(super) changed: bool,
}

/// The `Tick` trait is how the engine reaches every animation it ticks whatever its value and motion.
///
/// It extends [`Any`] so a handle's futures, which know the value and motion, downcast to their [`Slot`].
pub(super) trait Tick: Any {
	/// Whether the animation moves or was changed, so the engine needs a frame for it.
	fn wants_tick(&self) -> bool;
	/// Advances the animation by `elapsed`, or to its target under reduced `motion`, and writes its frame.
	fn tick(&mut self, elapsed: crate::simulation::time::MediaTime, motion: MotionPreference, tree: &mut RetainedTree);
}

/// Moves `animation` on by `elapsed`, or straight to its target under reduced `motion`, so neither an engine-ticked
/// animation nor a run plays out its motion for a player who asked for less.
pub(super) fn advance<V: Animatable, M: Motion>(
	animation: &mut Animation<V, M>,
	elapsed: crate::simulation::time::MediaTime,
	motion: MotionPreference,
) {
	match motion {
		MotionPreference::Full => _ = animation.step(elapsed),
		MotionPreference::Reduced => animation.snap(animation.target()),
	}
}

impl<V: Animatable + 'static, M: Motion + 'static> Tick for Slot<V, M> {
	fn wants_tick(&self) -> bool {
		self.changed || !self.animation.is_settled()
	}

	fn tick(&mut self, elapsed: crate::simulation::time::MediaTime, motion: MotionPreference, tree: &mut RetainedTree) {
		self.changed = false;
		advance(&mut self.animation, elapsed, motion);
		(self.frame)(&mut AnimationFrame { tree }, self.animation.values());
	}
}

impl Runtime {
	/// Returns the slot of the animation `id`, which the engine owns, beside its frame count and waiting tasks.
	///
	/// # Panics
	///
	/// Panics when the animation was removed, which only its handle's drop does, so a live handle always finds it.
	pub(super) fn animation_slot<V: Animatable + 'static, M: Motion + 'static>(
		&mut self,
		id: AnimationId,
	) -> (&mut Slot<V, M>, u64, &mut SmallVec<[TaskId; 1]>) {
		let Animated {
			animation,
			ticks,
			waiting,
		} = self.animations.get_mut(id).expect(
			"An animation handle outlived its animation. The most likely cause is a handle used with an engine other than the one that made it.",
		);
		let animation: &mut dyn Any = &mut **animation;
		let slot = animation
			.downcast_mut::<Slot<V, M>>()
			.expect("an animation handle's value and motion types match its slot");
		(slot, *ticks, waiting)
	}
}

/// Adds `task` to `waiting` unless it is already there.
pub(super) fn wait(waiting: &mut SmallVec<[TaskId; 1]>, task: TaskId) {
	if !waiting.contains(&task) {
		waiting.push(task);
	}
}

impl Runtime {
	/// Whether an animation moves or was changed, so the next frame must tick it.
	pub(super) fn animating(&self) -> bool {
		self.animations.iter().any(|animated| animated.animation.wants_tick())
	}
}
