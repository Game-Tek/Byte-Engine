//! Futures used by mounted UI components.

use std::sync::mpsc::Sender;

use super::*;
use crate::core::execution::tasks::lent_state;
use crate::ui::animation::{Animatable, Animation, Ending, Motion, Values};

/// The `Read` struct reads one value from the engine's runtime while its task is polled.
///
/// Get one from [`Context::geometry`], [`Context::pointer`], or [`Context::drag`] and await it. It completes on its
/// first poll, so awaiting it never yields to other tasks.
pub struct Read<C, T> {
	pub(super) target: Id,
	pub(super) read: fn(&Runtime, Id) -> T,
	pub(super) ctx: PhantomData<fn() -> C>,
}

impl<C, T> Unpin for Read<C, T> {}

impl<C: 'static, T> Future for Read<C, T> {
	type Output = T;

	fn poll(self: Pin<&mut Self>, cx: &mut TaskContext<'_>) -> Poll<Self::Output> {
		Poll::Ready((self.read)(&lent_state::<UiPoll<C>>(cx).runtime, self.target))
	}
}

/// The `With` struct reads or changes the engine's application context while its task is polled.
///
/// Get one from [`Context::with`] and await it. It completes on its first poll with what `read` returned.
pub struct With<C, F> {
	pub(super) read: Option<F>,
	pub(super) ctx: PhantomData<fn() -> C>,
}

impl<C, F> Unpin for With<C, F> {}

impl<C: 'static, F: FnOnce(&mut C) -> T, T> Future for With<C, F> {
	type Output = T;

	fn poll(mut self: Pin<&mut Self>, cx: &mut TaskContext<'_>) -> Poll<Self::Output> {
		let read = self.read.take().expect(
			"A UI context read was polled after it completed. The most likely cause is polling a finished future again.",
		);
		let poll = lent_state::<UiPoll<C>>(cx);
		// The closure may change the context, so polled values read it again.
		poll.written = true;
		Poll::Ready(read(&mut poll.ctx))
	}
}

/// The `RenderFuture` struct resolves on the first frame that begins after it was first polled, with that frame's
/// time: the time since the frame before, from the engine's clock, which a component steps its own animations by.
///
/// A wait its task stops polling before it resolves, as the losing branch of a selection is, hands the frame it was
/// counting from to the next wait its task first polls in the same poll. A component that selects over events and
/// frames in a loop therefore still sees every frame while events keep winning.
pub struct RenderFuture<C = ()> {
	/// The token and frame of this wait, set on its first poll.
	pub(super) wait: Option<(u64, u64)>,
	pub(super) complete: bool,
	pub(super) ctx: PhantomData<fn() -> C>,
}

impl<C> Unpin for RenderFuture<C> {}

impl<C: 'static> Future for RenderFuture<C> {
	type Output = crate::simulation::time::MediaTime;

	fn poll(mut self: Pin<&mut Self>, cx: &mut TaskContext<'_>) -> Poll<Self::Output> {
		if self.complete {
			return Poll::Pending;
		}
		let access = lent_state::<UiPoll<C>>(cx);
		let (task, poll) = access.current();
		let runtime = &mut access.runtime;
		let (token, seen) = *self.wait.get_or_insert_with(|| runtime.start_frame_wait(task, poll));
		if seen < runtime.frame {
			runtime.end_frame_wait(task, token);
			self.complete = true;
			return Poll::Ready(runtime.frame_time);
		}
		runtime.keep_frame_wait(task, token, seen, poll);
		Poll::Pending
	}
}

impl<C: 'static> FusedFuture for RenderFuture<C> {
	fn is_terminated(&self) -> bool {
		self.complete
	}
}

/// The `OnStart` trait is a run's start callback: it writes a container's properties once, as the run begins, from
/// the values the animation serves. See [`Animate::on_start`].
pub trait OnStart<V>: for<'s> FnOnce(Properties<'s, Container>, Values<V>) -> Properties<'s, Container> {}

impl<V, F: for<'s> FnOnce(Properties<'s, Container>, Values<V>) -> Properties<'s, Container>> OnStart<V> for F {}

/// The `OnFrame` trait is a run's every-frame callback: it writes a container's properties from each frame's values.
/// See [`Animate::on_every_frame`].
pub trait OnFrame<V>: for<'s> FnMut(Properties<'s, Container>, Values<V>) -> Properties<'s, Container> {}

impl<V, F: for<'s> FnMut(Properties<'s, Container>, Values<V>) -> Properties<'s, Container>> OnFrame<V> for F {}

/// The `OnEnd` trait is a run's end callback: it writes a container's properties once the run settles or is
/// interrupted. It must own what it uses, since an interrupted run hands it to the engine to apply later. See
/// [`Animate::on_end`].
pub trait OnEnd<V>:
	for<'s> FnOnce(Properties<'s, Container>, Values<V>, Ending) -> Properties<'s, Container> + 'static
{
}

impl<V, F: for<'s> FnOnce(Properties<'s, Container>, Values<V>, Ending) -> Properties<'s, Container> + 'static> OnEnd<V> for F {}

/// The type a run's start or every-frame callback has while none was given; it's never called.
pub type NoStart<V> = for<'s> fn(Properties<'s, Container>, Values<V>) -> Properties<'s, Container>;
/// See [`NoStart`].
pub type NoEnd<V> = for<'s> fn(Properties<'s, Container>, Values<V>, Ending) -> Properties<'s, Container>;

/// The `Animate` struct is one run of an [`Animation`] on a container: it serves the animation's values to the
/// callbacks you chain on, one frame at a time, until the animation settles.
///
/// Get one from [`EvaluationContext::animate`], chain [`Self::on_start`], [`Self::on_every_frame`], and
/// [`Self::on_end`], then await it. It holds only the container's id, so it can wait in a `select!` beside other waits
/// on the same element; dropping it interrupts the run, and the animation keeps its state for the next one.
pub struct Animate<'a, C, V, M, S = NoStart<V>, F = NoStart<V>, E = NoEnd<V>>
where
	V: Animatable + 'static,
	M: Motion,
	E: OnEnd<V>,
{
	pub(super) target: Id,
	pub(super) animation: &'a mut Animation<V, M>,
	pub(super) start: Option<S>,
	pub(super) frame: Option<F>,
	/// The frame wait between two frames of the run.
	pub(super) render: Option<RenderFuture<C>>,
	pub(super) started: bool,
	pub(super) complete: bool,
	pub(super) end: EndGuard<V, E>,
}

/// The `EndGuard` struct keeps a run's end callback and, once the run has written its first frame, hands it to the
/// engine if the run is dropped before it settles, since a destructor can't edit the tree itself.
pub(super) struct EndGuard<V: 'static, E: OnEnd<V>> {
	target: Id,
	end: Option<E>,
	/// The engine's command channel, taken on the first poll of a run with an end.
	sender: Option<Sender<UiCommand>>,
	/// The values the run wrote last, which an interrupted end receives.
	written: Option<Values<V>>,
}

impl<V: 'static, E: OnEnd<V>> EndGuard<V, E> {
	pub(super) fn new(target: Id, end: Option<E>) -> Self {
		Self {
			target,
			end,
			sender: None,
			written: None,
		}
	}

	/// Takes the end callback for a run that settled, which then calls it itself instead of the guard.
	fn take_for_settled(&mut self) -> Option<E> {
		self.end.take()
	}

	/// Arms the guard with the engine's command channel, so an interrupted run's end still reaches the tree. A run
	/// without an end needs no channel.
	fn arm(&mut self, sender: &Sender<UiCommand>) {
		if self.end.is_some() {
			self.sender = Some(sender.clone());
		}
	}

	/// Records the values the run wrote last, which an interrupted end receives.
	fn record(&mut self, values: Values<V>) {
		self.written = Some(values);
	}
}

impl<V: 'static, E: OnEnd<V>> Drop for EndGuard<V, E> {
	fn drop(&mut self) {
		let (Some(end), Some(sender), Some(values)) = (self.end.take(), self.sender.take(), self.written.take()) else {
			return;
		};
		// The engine applies it before the next change any component makes. Once the engine is gone, nothing is left
		// to edit, so a failed send is ignored.
		let _ = sender.send(UiCommand::Edit {
			target: self.target,
			edit: Box::new(move |c| end(c, values, Ending::Interrupted)),
		});
	}
}

// The run never pins its fields, so it can move freely and wait in a `select!` without being pinned first.
impl<C, V: Animatable + 'static, M: Motion, S, F, E: OnEnd<V>> Unpin for Animate<'_, C, V, M, S, F, E> {}

impl<'a, C, V: Animatable + 'static, M: Motion, S, F, E: OnEnd<V>> Animate<'a, C, V, M, S, F, E> {
	/// Calls `start` once, as the run begins, in the same edit as its first frame: the place for what the target
	/// decides at once, such as a logical size or a position.
	pub fn on_start<S2: OnStart<V>>(self, start: S2) -> Animate<'a, C, V, M, S2, F, E> {
		Animate {
			target: self.target,
			animation: self.animation,
			start: Some(start),
			frame: self.frame,
			render: self.render,
			started: self.started,
			complete: self.complete,
			end: self.end,
		}
	}

	/// Calls `frame` on the run's first frame and on each one after, until the animation settles: the place for what
	/// the current value drives, such as a display size, a transform, or an opacity.
	pub fn on_every_frame<F2: OnFrame<V>>(self, frame: F2) -> Animate<'a, C, V, M, S, F2, E> {
		Animate {
			target: self.target,
			animation: self.animation,
			start: self.start,
			frame: Some(frame),
			render: self.render,
			started: self.started,
			complete: self.complete,
			end: self.end,
		}
	}

	/// Calls `end` once the run ends: in the edit of its last frame when the animation settles, or, when the run is
	/// dropped first, before the next change any component makes, with the values it wrote last. `Ending` says which.
	pub fn on_end<E2: OnEnd<V>>(self, end: E2) -> Animate<'a, C, V, M, S, F, E2> {
		// The guard being replaced holds no end to send, since the run hasn't started.
		Animate {
			target: self.target,
			animation: self.animation,
			start: self.start,
			frame: self.frame,
			render: self.render,
			started: self.started,
			complete: self.complete,
			end: EndGuard::new(self.target, Some(end)),
		}
	}
}

impl<C: 'static, V, M, S, F, E> Animate<'_, C, V, M, S, F, E>
where
	V: Animatable + 'static,
	M: Motion,
	S: OnStart<V>,
	F: OnFrame<V>,
	E: OnEnd<V>,
{
	/// Writes one frame of the run in one edit: the start on the first, then the every-frame callback, then the end once
	/// the animation settled. Returns whether it settled.
	fn write(&mut self, poll: &mut UiPoll<C>) -> bool {
		let values = self.animation.values();
		let settled = self.animation.is_settled();
		let start = self.start.take();
		let frame = self.frame.as_mut();
		let end = if settled { self.end.take_for_settled() } else { None };
		let edited = poll.tree.update_element(self.target, move |element, spares| {
			let Some(mut c) = super::properties::properties::<Container>(element, spares) else {
				return false;
			};
			if let Some(start) = start {
				c = start(c, values);
			}
			if let Some(frame) = frame {
				c = frame(c, values);
			}
			if let Some(end) = end {
				c = end(c, values, Ending::Settled);
			}
			let _ = c;
			true
		});
		match edited {
			Some(true) => {}
			Some(false) => log::error!(
				"An animation run skipped a frame because its element isn't a container. The most likely cause is calling `animate` on the context of a text or an image. Run it on a container's context instead."
			),
			// A run on a removed element still plays out, so code that awaits it carries on.
			None => log::debug!("An animation run skipped a frame because its element was removed."),
		}
		self.end.record(values);
		settled
	}
}

impl<C: 'static, V, M, S, F, E> Future for Animate<'_, C, V, M, S, F, E>
where
	V: Animatable + 'static,
	M: Motion,
	S: OnStart<V>,
	F: OnFrame<V>,
	E: OnEnd<V>,
{
	type Output = ();

	fn poll(self: Pin<&mut Self>, cx: &mut TaskContext<'_>) -> Poll<Self::Output> {
		let this = self.get_mut();
		if this.complete {
			return Poll::Pending;
		}
		if !this.started {
			this.started = true;
			let poll = lent_state::<UiPoll<C>>(cx);
			// The end of a run interrupted earlier lands before this run's start.
			poll.apply_commands();
			this.end.arm(&poll.sender);
			if this.write(poll) {
				this.complete = true;
				return Poll::Ready(());
			}
		}
		loop {
			let render = this.render.get_or_insert(RenderFuture {
				wait: None,
				complete: false,
				ctx: PhantomData,
			});
			let Poll::Ready(frame_time) = Pin::new(render).poll(cx) else {
				return Poll::Pending;
			};
			this.render = None;
			let poll = lent_state::<UiPoll<C>>(cx);
			poll.apply_commands();
			advance(this.animation, frame_time, poll.runtime.motion);
			if this.write(poll) {
				this.complete = true;
				return Poll::Ready(());
			}
		}
	}
}

impl<C: 'static, V, M, S, F, E> FusedFuture for Animate<'_, C, V, M, S, F, E>
where
	V: Animatable + 'static,
	M: Motion,
	S: OnStart<V>,
	F: OnFrame<V>,
	E: OnEnd<V>,
{
	fn is_terminated(&self) -> bool {
		self.complete
	}
}

/// The `Follows` trait names what layout or input decides about an element that a component can wait to change, as the
/// runtime that decides it answers for each kind of value; see [`ChangeFuture`]. `K` tells apart kinds that share a
/// value type, such as focus and the pressed state.
pub trait Follows<T: Copy + PartialEq + 'static, K = T> {
	/// Returns the value for `target` now, or `None` while it has none, such as an element that isn't laid out.
	#[doc(hidden)]
	fn current(&self, target: Id) -> Option<T>;

	/// Registers `task` to be woken when the value for `target` may have moved from `known`.
	#[doc(hidden)]
	fn wait(&mut self, task: TaskId, target: Id, known: T, poll: u64);
}

impl Follows<LayoutExtent> for Runtime {
	fn current(&self, target: Id) -> Option<LayoutExtent> {
		self.geometry.get(&target).map(|published| published.extent)
	}

	fn wait(&mut self, task: TaskId, target: Id, known: LayoutExtent, poll: u64) {
		self.wait_for_extent(task, target, known, poll);
	}
}

/// The `Focused` type is the kind a [`FocusChangeFuture`] follows: whether an element holds its layer's focus.
#[doc(hidden)]
pub enum Focused {}

/// The `Pressed` type is the kind a [`PressChangeFuture`] follows: whether a release would actuate an element.
#[doc(hidden)]
pub enum Pressed {}

/// The `Scrolled` type is the kind a [`ScrollChangeFuture`] follows: where a container's scroll stands.
#[doc(hidden)]
pub enum Scrolled {}

impl Follows<crate::ui::Values<crate::ui::Offset>, Scrolled> for Runtime {
	fn current(&self, target: Id) -> Option<crate::ui::Values<crate::ui::Offset>> {
		Some(self.scroll.values(target))
	}

	fn wait(&mut self, task: TaskId, _: Id, _: crate::ui::Values<crate::ui::Offset>, poll: u64) {
		self.wait_for_state(task, poll);
	}
}

/// The `FocusBox` type is the kind a [`FocusBoxChangeFuture`] follows: the boxes of the element keys reach.
#[doc(hidden)]
pub enum FocusBox {}

impl Follows<Option<ElementGeometry>, FocusBox> for Runtime {
	fn current(&self, _: Id) -> Option<Option<ElementGeometry>> {
		Some(self.focus_box())
	}

	fn wait(&mut self, task: TaskId, _: Id, _: Option<ElementGeometry>, poll: u64) {
		self.wait_for_state(task, poll);
	}
}

impl Follows<bool, Focused> for Runtime {
	fn current(&self, target: Id) -> Option<bool> {
		Some(self.holds_focus(target))
	}

	fn wait(&mut self, task: TaskId, _: Id, _: bool, poll: u64) {
		self.wait_for_state(task, poll);
	}
}

impl Follows<bool, Pressed> for Runtime {
	fn current(&self, target: Id) -> Option<bool> {
		Some(self.pressed.contains(&Some(target)))
	}

	fn wait(&mut self, task: TaskId, _: Id, _: bool, poll: u64) {
		self.wait_for_state(task, poll);
	}
}

/// The `ChangeFuture` struct resolves with what the engine decided about an element once it differs from the value the
/// component last knew. It checks on every poll and after every change, so a change before the first poll resolves it
/// at once.
pub struct ChangeFuture<C, T, K = T> {
	pub(super) target: Id,
	pub(super) known: T,
	pub(super) complete: bool,
	pub(super) ctx: PhantomData<fn() -> (C, K)>,
}

/// The `ExtentChangeFuture` type lets a component follow what layout decides about an element's size, such as the
/// size a fit container takes or how far a list's rows overflow it, by resolving with the element's [`LayoutExtent`]
/// once it differs from the one the component last knew.
///
/// Get one from [`Context::extent_change`] and await it, usually in a `select!` with [`Context::render`] while a
/// driver animates the display size, or with the scroll events that move the content. A wait on an element that
/// isn't laid out stays pending.
pub type ExtentChangeFuture<C = ()> = ChangeFuture<C, LayoutExtent>;

/// The `FocusChangeFuture` type lets a component follow whether its element keeps the focus, such as a text field
/// that ends typing once a press elsewhere takes it, without checking the pointer every frame.
///
/// Get one from [`Context::focus_change`] and await it beside the field's inputs.
pub type FocusChangeFuture<C = ()> = ChangeFuture<C, bool, Focused>;

/// The `PressChangeFuture` type lets a component follow whether its element is pressed, such as a button that sinks
/// while the pointer or the Enter key holds it and rises however the press ends.
///
/// Get one from [`Context::press_change`] and await it beside [`ContainerContext::on`] for
/// [`Events::Actuated`](crate::ui::Events::Actuated). See [Pressed state](/docs/reference/gui/interaction#pressed-state).
pub type PressChangeFuture<C = ()> = ChangeFuture<C, bool, Pressed>;

/// The `FocusBoxChangeFuture` type lets a component follow where the element keys reach is, such as a focus ring that
/// glides from one tile to the next.
///
/// Get one from [`Context::focus_box_change`] and await it in a loop. See [Focus](/docs/reference/gui/focus).
pub type FocusBoxChangeFuture<C = ()> = ChangeFuture<C, Option<ElementGeometry>, FocusBox>;

/// The `ScrollChangeFuture` type lets a component follow a container's scroll, such as a scroll bar that tracks a
/// list or a header that fades as the content moves under it.
///
/// Get one from [`Context::scroll_change`] and await it in a loop. Its target is the position, which hits follow, and
/// its current value is where the content is drawn. See [Scrolling](/docs/reference/gui/layout#scrolling).
pub type ScrollChangeFuture<C = ()> = ChangeFuture<C, crate::ui::Values<crate::ui::Offset>, Scrolled>;

impl<C, T, K> ChangeFuture<C, T, K> {
	pub(super) fn new(target: Id, known: T) -> Self {
		Self {
			target,
			known,
			complete: false,
			ctx: PhantomData,
		}
	}
}

impl<C, T, K> Unpin for ChangeFuture<C, T, K> {}

impl<C: 'static, T: Copy + PartialEq + 'static, K> Future for ChangeFuture<C, T, K>
where
	Runtime: Follows<T, K>,
{
	type Output = T;

	fn poll(mut self: Pin<&mut Self>, cx: &mut TaskContext<'_>) -> Poll<Self::Output> {
		if self.complete {
			return Poll::Pending;
		}
		let access = lent_state::<UiPoll<C>>(cx);
		let (task, poll) = access.current();
		if let Some(current) = Follows::<T, K>::current(&access.runtime, self.target)
			&& current != self.known
		{
			self.complete = true;
			return Poll::Ready(current);
		}
		Follows::<T, K>::wait(&mut access.runtime, task, self.target, self.known, poll);
		Poll::Pending
	}
}

impl<C: 'static, T: Copy + PartialEq + 'static, K> FusedFuture for ChangeFuture<C, T, K>
where
	Runtime: Follows<T, K>,
{
	fn is_terminated(&self) -> bool {
		self.complete
	}
}

/// The `InputFuture` struct resolves with the next input of one kind that reaches its element, such as a click.
///
/// Get one from [`ContainerContext::on`], [`ContainerContext::on_key`], or [`ContainerContext::on_text_edit`] and
/// await it, usually inside a loop or a `select!`. A wait counts only while its task keeps polling it, so an input
/// that arrives after the task stops awaiting the future is not kept for it.
///
/// [`ContainerContext::on`]: crate::ui::ContainerContext::on
/// [`ContainerContext::on_key`]: crate::ui::ContainerContext::on_key
/// [`ContainerContext::on_text_edit`]: crate::ui::ContainerContext::on_text_edit
pub struct InputFuture<C, E: UiInput> {
	pub(super) target: Id,
	pub(super) filter: E::Filter,
	pub(super) complete: bool,
	pub(super) ctx: PhantomData<fn() -> C>,
}

/// Resolves with the next pointer [`UiEvent`] of one [`Events`] kind.
pub type EventFuture<C = ()> = InputFuture<C, UiEvent>;

/// Resolves with the next press of one [`Key`] while the element is focused.
pub type KeyFuture<C = ()> = InputFuture<C, UiKeyEvent>;

/// Resolves with the next [`TextEdit`] made while the element is focused.
pub type TextEditFuture<C = ()> = InputFuture<C, UiTextEditEvent>;

impl<C, E: UiInput> InputFuture<C, E> {
	pub(super) fn new(target: Id, filter: E::Filter) -> Self {
		Self {
			target,
			filter,
			complete: false,
			ctx: PhantomData,
		}
	}
}

impl<C, E: UiInput> Unpin for InputFuture<C, E> {}

impl<C: 'static, E: UiInput> Future for InputFuture<C, E>
where
	UiTask: Routes<E>,
{
	type Output = E;

	fn poll(mut self: Pin<&mut Self>, cx: &mut TaskContext<'_>) -> Poll<Self::Output> {
		if self.complete {
			return Poll::Pending;
		}
		let access = lent_state::<UiPoll<C>>(cx);
		let (task, poll) = access.current();
		if let Some(input) = access.runtime.take_event::<E>(task, self.target, self.filter) {
			self.complete = true;
			return Poll::Ready(input);
		}
		access.runtime.wait_for_event::<E>(task, self.target, self.filter, poll);
		Poll::Pending
	}
}

impl<C: 'static, E: UiInput> FusedFuture for InputFuture<C, E>
where
	UiTask: Routes<E>,
{
	fn is_terminated(&self) -> bool {
		self.complete
	}
}

#[cfg(test)]
mod frame_wait_tests {
	use super::*;

	/// Mounts a surface that selects over its drag events and frames, events first, and counts each.
	fn selecting_surface() -> Engine<(u32, u32)> {
		let mut engine = Engine::with_context((0, 0));
		engine.mount(async move |ctx| {
			let mut surface = ctx
				.element("surface")
				.container(|c| c.hit_testable(true).draggable(true))
				.await;
			loop {
				let dragged = utils::r#async::select_biased! {
					_ = surface.on(Events::Dragged) => true,
					_ = surface.render() => false,
				};
				ctx.with(|(events, frames)| if dragged { *events += 1 } else { *frames += 1 })
					.await;
			}
		});
		engine.evaluate(Size::new(100, 100), &bumpalo::Bump::new());
		engine
	}

	#[test]
	fn a_frame_wait_that_keeps_losing_a_selection_still_sees_every_frame() {
		let mut engine = selecting_surface();
		assert!(engine.pointer_pressed(UiPoint::new(0.0, 0.0)));
		for step in 1..=20 {
			engine.pointer_moved(UiPoint::new(step as f32 * 0.04, 0.0));
			engine.evaluate(Size::new(100, 100), &bumpalo::Bump::new());
		}
		let (events, frames) = *engine.ctx();
		assert!(events >= 15, "the drag did not reach the surface every frame: {events}");
		assert_eq!(frames, 20, "continuous events starved the frame wait");
	}

	#[test]
	fn a_frame_wait_after_idle_frames_still_waits_for_the_next_frame() {
		let mut engine = Engine::with_context(0);
		engine.mount(async move |ctx| {
			let mut surface = ctx
				.element("surface")
				.container(|c| c.hit_testable(true).draggable(true))
				.await;
			loop {
				// The frame wait loses once and is abandoned while the task idles on events alone.
				utils::r#async::select_biased! {
					_ = surface.on(Events::Grabbed) => {},
					_ = surface.render() => {},
				};
				surface.on(Events::DragEnded).await;
				surface.render().await;
				ctx.with(|ticks| *ticks += 1).await;
			}
		});
		let frame = |engine: &mut Engine<u32>| {
			engine.evaluate(Size::new(100, 100), &bumpalo::Bump::new());
		};
		frame(&mut engine);
		engine.pointer_pressed(UiPoint::new(0.0, 0.0));
		for _ in 0..10 {
			frame(&mut engine);
		}
		engine.pointer_released(UiPoint::new(0.0, 0.0));
		frame(&mut engine);
		assert_eq!(*engine.ctx(), 0, "a stale frame wait resolved without a new frame");
		frame(&mut engine);
		assert_eq!(*engine.ctx(), 1);
	}

	#[test]
	fn a_frame_wait_its_task_stopped_polling_stops_requesting_frames() {
		let mut engine = Engine::new();
		engine.mount(async move |ctx| {
			let mut surface = ctx
				.element("surface")
				.container(|c| c.hit_testable(true).draggable(true))
				.await;
			// The frame wait loses the selection, and the task then waits for events alone.
			utils::r#async::select_biased! {
				_ = surface.on(Events::Grabbed) => {},
				_ = surface.render() => {},
			};
			surface.on(Events::DragEnded).await;
		});
		engine.evaluate(Size::new(100, 100), &bumpalo::Bump::new());
		assert!(engine.next_tick().is_some(), "a pending frame wait did not request a frame");
		engine.pointer_pressed(UiPoint::new(0.0, 0.0));
		engine.evaluate(Size::new(100, 100), &bumpalo::Bump::new());
		assert_eq!(engine.next_tick(), None, "a dropped frame wait still requests frames");
	}
}

#[cfg(test)]
mod extent_change_tests {
	use super::*;
	use crate::ui::{Watch, geometry::Sizing, geometry::transform::Transform};

	/// Mounts a fit panel around a label. Each write to `edits` applies one edit to the panel or its label, then the
	/// component waits for the panel's extent to change and records each extent it sees in the context.
	fn fit_panel(edits: &Watch<u32>, edit: fn(u32) -> Edit) -> Engine<std::vec::Vec<LayoutExtent>> {
		let mut engine = Engine::with_context(std::vec::Vec::new());
		let edits = edits.clone();
		engine.mount(async move |ctx| {
			let mut subscriber = edits.subscribe();
			let mut panel = ctx.element("panel").container(|c| c.size(Sizing::fit())).await;
			let mut label = panel.element("label").text("ab", |t| t).await;
			let mut known = LayoutExtent::default();
			loop {
				known = panel.extent_change(known).await;
				ctx.with(|seen| seen.push(known)).await;
				let step = *subscriber.changed().await;
				match edit(step) {
					Edit::Text(content) => label.update_text(|t| t.content(content)).await,
					Edit::Display(width) => panel.update_container(|c| c.display_width(Sizing::pixels(width))).await,
					Edit::Scale(scale) => {
						panel
							.update_container(|c| c.transform(Transform::default().scale(scale)))
							.await
					}
				}
			}
		});
		engine
	}

	enum Edit {
		Text(&'static str),
		Display(f32),
		Scale(f32),
	}

	fn evaluate(engine: &mut Engine<std::vec::Vec<LayoutExtent>>) {
		engine.evaluate(Size::new(400, 300), &bumpalo::Bump::new());
	}

	#[test]
	fn an_extent_change_completes_in_the_evaluation_whose_layout_changed_the_size() {
		let edits = Watch::new(0);
		let mut engine = fit_panel(&edits, |_| Edit::Text("a much longer label"));
		evaluate(&mut engine);
		assert_eq!(
			engine.ctx().len(),
			1,
			"the first layout did not complete a wait given an empty extent"
		);
		let first = engine.ctx()[0];
		assert!(first.size.x() > 0.0 && first.size.y() > 0.0);
		assert_eq!(first.content, first.size, "a fit container's content differs from its size");

		edits.set(1);
		evaluate(&mut engine);
		assert_eq!(
			engine.ctx().len(),
			2,
			"the text edit's layout did not complete the wait in the same evaluation"
		);
		assert!(engine.ctx()[1].size.x() > first.size.x());
	}

	#[test]
	fn display_and_transform_edits_never_complete_an_extent_change() {
		for edit in [|_| Edit::Display(10.0), |_| Edit::Scale(2.0)] as [fn(u32) -> Edit; 2] {
			let edits = Watch::new(0);
			let mut engine = fit_panel(&edits, edit);
			evaluate(&mut engine);
			edits.set(1);
			evaluate(&mut engine);
			evaluate(&mut engine);
			assert_eq!(
				engine.ctx().len(),
				1,
				"an edit that leaves the extent alone completed the wait"
			);
			assert_eq!(engine.next_tick(), None, "a pending extent wait requested frames");
		}
	}

	/// The list's logical height, which its rows overflow.
	const LIST_HEIGHT: f32 = 100.0;
	const ROW_HEIGHT: f32 = 40.0;
	/// The padding above and below the rows.
	const INSET: f32 = 5.0;

	enum ListEdit {
		/// Appends a row to the list's flow.
		Append,
		/// Doubles the first row's height, which keeps the tree's shape.
		Grow,
		/// Moves the first row down, the way a component scrolls its content.
		Scroll,
		/// Adds a child with an absolute position and one with an absolute depth, both past the list's bottom.
		Absolute,
	}

	fn row(c: Properties<'_, Container>) -> Properties<'_, Container> {
		c.width(Sizing::pixels(50.0)).height(Sizing::pixels(ROW_HEIGHT))
	}

	/// Mounts a fixed-height column of five rows that overflow it. Each write to `edits` applies one edit, then the
	/// component waits for the list's extent to change and records each extent it sees in the context.
	fn list(edits: &Watch<u32>, edit: fn(u32) -> ListEdit) -> Engine<std::vec::Vec<LayoutExtent>> {
		let mut engine = Engine::with_context(std::vec::Vec::new());
		let edits = edits.clone();
		engine.mount(async move |ctx| {
			let mut subscriber = edits.subscribe();
			let mut list = ctx
				.element("list")
				.container(|c| {
					c.width(Sizing::pixels(50.0))
						.height(Sizing::pixels(LIST_HEIGHT))
						.padding(0.0, INSET)
						.flow(crate::ui::flow::column)
				})
				.await;
			let mut first = list.element(("row", 0)).container(row).await;
			for index in 1..5 {
				list.element(("row", index)).container(row).await;
			}
			let mut known = LayoutExtent::default();
			loop {
				known = list.extent_change(known).await;
				ctx.with(|seen| seen.push(known)).await;
				let step = *subscriber.changed().await;
				match edit(step) {
					ListEdit::Append => {
						list.element(("row", 5 + step as usize)).container(row).await;
					}
					ListEdit::Grow => first.update_container(|c| c.height(Sizing::pixels(ROW_HEIGHT * 2.0))).await,
					ListEdit::Scroll => {
						first
							.update_container(|c| c.transform(Transform::identity().translate_y(60.0)))
							.await
					}
					ListEdit::Absolute => {
						list.element("anchored")
							.container(|c| row(c).absolute_position(0.0, 500.0))
							.await;
						list.element("layer").container(|c| row(c).depth(Depth::absolute(1))).await;
					}
				}
			}
		});
		engine
	}

	/// A fixed container reports how far its flow children overflow it, and a child added or grown under an unchanged
	/// size completes the wait in the same evaluation.
	#[test]
	fn a_child_added_to_or_grown_in_a_fixed_container_completes_its_extent_change() {
		for edit in [|_| ListEdit::Append, |_| ListEdit::Grow] as [fn(u32) -> ListEdit; 2] {
			let edits = Watch::new(0);
			let mut engine = list(&edits, edit);
			evaluate(&mut engine);
			let extent = engine.ctx()[0];
			assert_eq!(extent.size, Size::new(50.0, LIST_HEIGHT));
			// The rows start inside the top padding, and the bottom padding counts past the last one.
			assert_eq!(extent.content, Size::new(50.0, INSET + ROW_HEIGHT * 5.0 + INSET));
			assert_eq!(
				extent.overflow(),
				Size::new(0.0, INSET * 2.0 + ROW_HEIGHT * 5.0 - LIST_HEIGHT)
			);
			edits.set(1);
			evaluate(&mut engine);
			assert_eq!(engine.ctx().len(), 2, "the edit's layout did not complete the wait");
			let (before, after) = (engine.ctx()[0], engine.ctx()[1]);
			assert_eq!(after.size, before.size);
			assert_eq!(after.content.y(), before.content.y() + ROW_HEIGHT);
		}
	}

	/// A child scrolled with a transform, or placed outside the flow by an absolute position or depth, leaves the
	/// content extent alone.
	#[test]
	fn transformed_children_and_children_outside_the_flow_leave_the_content_extent_alone() {
		for edit in [|_| ListEdit::Scroll, |_| ListEdit::Absolute] as [fn(u32) -> ListEdit; 2] {
			let edits = Watch::new(0);
			let mut engine = list(&edits, edit);
			evaluate(&mut engine);
			edits.set(1);
			evaluate(&mut engine);
			evaluate(&mut engine);
			assert_eq!(engine.ctx().len(), 1, "the edit changed the content extent");
		}
	}
}

#[cfg(test)]
mod reactive_tests {
	use super::*;
	use crate::ui::Watch;

	/// The application context of these tests: a value components follow, and what each run of a component saw.
	#[derive(Default)]
	struct App {
		value: u32,
		seen: Vec<u32>,
	}

	fn frame<C: 'static>(engine: &mut Engine<C>) {
		engine.evaluate(Size::new(100, 100), &bumpalo::Bump::new());
	}

	/// A polled value resolves at mount with the current value, and later only when a write changed what it reads. A
	/// write asks for one tick, and a component waiting only on polled values asks for none.
	#[test]
	fn a_polled_value_resolves_at_mount_and_then_only_when_the_read_differs() {
		let mut engine = Engine::with_context(App::default());
		engine.mount(async move |ctx| {
			let mut value = ctx.proactive(|app: &App| app.value);
			loop {
				let value = *value.next().await;
				ctx.with(move |app| app.seen.push(value)).await;
			}
		});
		engine.ctx_mut().value = 4;
		frame(&mut engine);
		assert_eq!(engine.next_tick(), None);
		frame(&mut engine);
		// A write that leaves the value as it was is not a change.
		engine.ctx_mut().value = 4;
		frame(&mut engine);
		engine.ctx_mut().value = 1;
		engine.ctx_mut().value = 2;
		assert!(engine.next_tick().is_some(), "an unread write asked for no tick");
		frame(&mut engine);
		assert_eq!(engine.ctx().seen, [4, 2]);
		assert_eq!(engine.next_tick(), None, "a read write still asks for ticks");
	}

	#[test]
	fn a_change_one_component_writes_reaches_another_in_the_same_evaluation() {
		let mut engine = Engine::with_context(App::default());
		engine.mount(async move |ctx| {
			ctx.element("writer")
				.component(async |ctx| {
					let mut seen = ctx.proactive(|app: &App| app.seen.len());
					// Each time the follower records a value, the writer moves the value on, up to 3.
					loop {
						let count = *seen.next().await;
						ctx.with(move |app| app.value = app.value.max(count as u32).min(3)).await;
					}
				})
				.await;
			let mut value = ctx.proactive(|app: &App| app.value);
			loop {
				let value = *value.next().await;
				ctx.with(move |app| app.seen.push(value)).await;
			}
		});
		frame(&mut engine);
		assert_eq!(engine.ctx().seen, [0, 1, 2, 3]);
		assert_eq!(engine.next_tick(), None);
	}

	#[test]
	fn a_watch_resolves_at_mount_and_then_once_for_writes_between_frames() {
		let watch = Watch::new(1u32);
		let mut engine = Engine::with_context(Vec::<u32>::new());
		let subscriber = watch.subscribe();
		engine.mount(async move |ctx| {
			let mut value = ctx.reactive(subscriber);
			loop {
				let value = *value.next().await;
				ctx.with(move |seen: &mut Vec<u32>| seen.push(value)).await;
			}
		});
		frame(&mut engine);
		watch.set(2);
		watch.set(3);
		frame(&mut engine);
		assert_eq!(*engine.ctx(), [1, 3]);
	}
}
