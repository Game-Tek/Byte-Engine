//! Futures used by mounted UI components.

use super::*;
use crate::core::execution::tasks::lent_state;

/// The `Read` struct reads one value from the engine's runtime while its task is polled.
///
/// Get one from [`EvaluationContext::geometry`], [`EvaluationContext::pointer`], or [`EvaluationContext::drag`] and
/// await it. It completes on its first poll, so awaiting it never yields to other tasks.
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
/// Get one from [`EvaluationContext::with`] and await it. It completes on its first poll with what `read` returned.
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
/// Get one from [`EvaluationContext::extent_change`] and await it, usually in a `select!` with
/// [`EvaluationContext::render`] while a driver animates the display size, or with the scroll events that move the
/// content. A wait on an element that isn't laid out stays pending.
pub type ExtentChangeFuture<C = ()> = ChangeFuture<C, LayoutExtent>;

/// The `FocusChangeFuture` type lets a component follow whether its element keeps the focus, such as a text field
/// that ends typing once a press elsewhere takes it, without checking the pointer every frame.
///
/// Get one from [`EvaluationContext::focus_change`] and await it beside the field's inputs.
pub type FocusChangeFuture<C = ()> = ChangeFuture<C, bool, Focused>;

/// The `PressChangeFuture` type lets a component follow whether its element is pressed, such as a button that sinks
/// while the pointer or the Enter key holds it and rises however the press ends.
///
/// Get one from [`EvaluationContext::press_change`] and await it beside [`EvaluationContext::on`] for
/// [`Events::Actuated`](crate::ui::Events::Actuated). See [Pressed state](/docs/reference/gui/interaction#pressed-state).
pub type PressChangeFuture<C = ()> = ChangeFuture<C, bool, Pressed>;

/// The `FocusBoxChangeFuture` type lets a component follow where the element keys reach is, such as a focus ring that
/// glides from one tile to the next.
///
/// Get one from [`EvaluationContext::focus_box_change`] and await it in a loop. See [Focus](/docs/reference/gui/focus).
pub type FocusBoxChangeFuture<C = ()> = ChangeFuture<C, Option<ElementGeometry>, FocusBox>;

/// The `ScrollChangeFuture` type lets a component follow a container's scroll, such as a scroll bar that tracks a
/// list or a header that fades as the content moves under it.
///
/// Get one from [`EvaluationContext::scroll_change`] and await it in a loop. Its target is the position, which hits follow, and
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
/// Get one from [`EvaluationContext::on`], [`EvaluationContext::on_key`], or [`EvaluationContext::on_text_edit`] and
/// await it, usually inside a loop or a `select!`. A wait counts only while its task keeps polling it, so an input
/// that arrives after the task stops awaiting the future is not kept for it.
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
