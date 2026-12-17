//! Tests of presses, clicks, drags, and finding elements by key.

use super::*;

/// Mounts a 20 by 20 source at the origin and records the drag it sees on every frame.
pub(super) fn drag_observer() -> Engine<Vec<Option<DragCapture>>> {
	let mut engine = Engine::with_context(Vec::new());
	engine.mount(async move |ctx| {
		let mut root = ctx.element("root").container(|c| c).await;
		root.element("source")
			.container(|c| c.absolute_position(0, 0).size(20.into()).hit_testable(true).draggable(true))
			.await;
		loop {
			let drag = ctx.drag().await;
			ctx.with(|observed| observed.push(drag)).await;
			ctx.render().await;
		}
	});
	engine
}

#[test]
pub(super) fn press_activates_after_the_threshold_and_release_yields_the_drop_once() {
	let frame_allocator = bumpalo::Bump::new();
	let mut engine = drag_observer();
	// Nothing can be grabbed before a frame supplies hit geometry.
	assert!(!engine.pointer_pressed(window(10.0, 10.0)));
	let _ = engine.evaluate(Size::new(128, 128), &frame_allocator);
	assert!(!engine.pointer_pressed(window(30.0, 30.0)));
	assert!(engine.pointer_pressed(window(10.0, 10.0)));
	assert!(!engine.pointer_pressed(window(10.0, 10.0)));
	assert!(engine.pointer_moved(window(12.0, 12.0)));
	engine.evaluate(Size::new(128, 128), &frame_allocator);
	let held = engine.ctx()[1].expect("expected test value");
	assert!(!held.dragging);
	assert_eq!(held.origin, UiPoint::new(10.0, 10.0));
	assert_eq!(held.position, UiPoint::new(12.0, 12.0));
	// The release itself can supply the motion that reaches the threshold.
	let dropped = engine.pointer_released(window(30.0, 10.0)).expect("expected test value");
	assert_eq!(dropped.source, engine.hit(window(10.0, 10.0)).expect("expected test value"));
	assert_eq!(dropped.position, UiPoint::new(30.0, 10.0));
	assert!(engine.drag().is_none());
	assert!(engine.pointer_released(window(30.0, 10.0)).is_none());
	assert!(!engine.pointer_moved(window(0.0, 0.0)));
}

#[test]
pub(super) fn cancel_restores_the_source_and_discards_queued_input() {
	let frame_allocator = bumpalo::Bump::new();
	let mut engine = drag_observer();
	let _ = engine.evaluate(Size::new(128, 128), &frame_allocator);
	let source = engine.hit(window(10.0, 10.0)).expect("expected test value");
	engine.pointer_pressed(window(10.0, 10.0));
	engine.pointer_moved(window(20.0, 10.0));
	assert_eq!(engine.cancel(), Some(source));
	assert_eq!(engine.cancel(), None);
	assert!(engine.pointer_released(window(20.0, 10.0)).is_none());
	engine.evaluate(Size::new(128, 128), &frame_allocator);
	assert_eq!(engine.ctx()[1], None);
	assert!(!engine.core.runtime.pointer.pressed);
	assert!(engine.pointer_pressed(window(10.0, 10.0)));

	// A resized viewport cancels the held source before evaluation.
	let _ = engine.evaluate(Size::new(128, 128), &frame_allocator);
	engine.evaluate(Size::new(64, 128), &frame_allocator);
	let observed = engine.ctx();
	assert!(observed[2].is_some());
	assert_eq!(observed[3], None);
}

/// Mounts two 40 by 40 buttons side by side, `left` at x 0, which can be dragged, and `right` at x 44, which can't,
/// inside a `bar` component, and counts each one's clicks.
pub(super) fn click_counter() -> Engine<[u32; 2]> {
	let mut engine = Engine::with_context([0u32; 2]);
	engine.mount(async move |ctx| {
		ctx.element("bar")
			.component(async move |ctx| {
				let mut left = ctx
					.element("left")
					.container(|c| c.absolute_position(0, 0).size(40.into()).hit_testable(true).draggable(true))
					.await;
				let mut right = ctx
					.element("right")
					.container(|c| c.absolute_position(44, 0).size(40.into()).hit_testable(true))
					.await;
				loop {
					let index = utils::r#async::select! {
						_ = left.on(Events::Actuated) => 0,
						_ = right.on(Events::Actuated) => 1,
					};
					ctx.with(move |clicks: &mut [u32; 2]| clicks[index] += 1).await;
				}
			})
			.await;
	});
	engine
}

/// The center of the element at `path` in normalized window coordinates of a 128 by 128 frame.
pub(super) fn center_of<C: 'static>(engine: &Engine<C>, path: &[&str]) -> UiPoint {
	let geometry = engine
		.find(path.iter().copied())
		.expect("the element at the path was laid out")
		.logical;
	window(geometry.x() + geometry.width() * 0.5, geometry.y() + geometry.height() * 0.5)
}

/// The application a collection test reads: the items, and how many item components ever started.
#[derive(Default)]
pub(super) struct Listing<T> {
	pub(super) items: Vec<T>,
	pub(super) started: u32,
}

/// The widths of the 10-tall rows a column lays out, top to bottom, which the collection tests give each item.
pub(super) fn row_widths<C>(engine: &Engine<C>) -> Vec<f32> {
	let mut rows: Vec<_> = engine
		.retained_layout
		.as_ref()
		.expect("a laid-out frame")
		.elements
		.iter()
		.filter(|element| element.size.y() == 10.0)
		.map(|element| (element.position.y(), element.size.x()))
		.collect();
	rows.sort_by(|a, b| a.0.total_cmp(&b.0));
	rows.into_iter().map(|(_, width)| width).collect()
}

/// A collection keeps one component per item key, in list order: `each` keys items by their hash, so equal items are
/// one, and `each_by` keeps an item's component while its key stays, whatever else changes.
#[test]
pub(super) fn collections_keep_one_component_per_item_key_in_list_order() {
	let frame_allocator = bumpalo::Bump::new();
	let mut engine = Engine::with_context(Listing {
		items: vec![10u32, 20, 30],
		started: 0,
	});
	engine.mount(async move |ctx| {
		let mut list = ctx.element("list").container(|c| c.flow(flow::column)).await;
		// A child the list declares itself keeps its place before the items.
		list.element("header")
			.container(|c| c.width(5.into()).height(10.into()))
			.await;
		list.each(
			|app: &Listing<u32>| &app.items,
			async |ctx, width: u32| {
				ctx.with(|app: &mut Listing<u32>| app.started += 1).await;
				ctx.element("row")
					.container(move |c| c.width(width.into()).height(10.into()))
					.await;
			},
		)
		.await;
	});
	let frame = |engine: &mut Engine<Listing<u32>>| {
		for _ in 0..2 {
			engine.evaluate(Size::new(100, 100), &frame_allocator);
		}
	};
	frame(&mut engine);
	assert_eq!(row_widths(&engine), [5.0, 10.0, 20.0, 30.0]);
	assert_eq!(engine.ctx().started, 3);

	// A reorder, a removal, and an insertion: only the new item starts a component.
	engine.ctx_mut().items = vec![30, 40, 10];
	frame(&mut engine);
	assert_eq!(row_widths(&engine), [5.0, 30.0, 40.0, 10.0]);
	assert_eq!(engine.ctx().started, 4);

	// Equal items are one item.
	engine.ctx_mut().items = vec![30, 30, 10];
	frame(&mut engine);
	assert_eq!(row_widths(&engine), [5.0, 30.0, 10.0]);
	assert_eq!(engine.ctx().started, 4);

	/// An item that doesn't hash: an id and a label that changes.
	#[derive(Clone)]
	struct Entry {
		id: u32,
		label: f32,
	}
	let entries = vec![Entry { id: 1, label: 10.0 }, Entry { id: 2, label: 20.0 }];
	let mut engine = Engine::with_context(Listing {
		items: entries,
		started: 0,
	});
	engine.mount(async move |ctx| {
		let mut list = ctx.element("list").container(|c| c.flow(flow::column)).await;
		list.each_by(
			|app: &Listing<Entry>| &app.items,
			|entry| entry.id,
			async |ctx, entry: Entry| {
				ctx.with(|app: &mut Listing<Entry>| app.started += 1).await;
				ctx.element("row")
					.container(move |c| c.width(entry.label.into()).height(10.into()))
					.await;
			},
		)
		.await;
	});
	let frame = |engine: &mut Engine<Listing<Entry>>| {
		for _ in 0..2 {
			engine.evaluate(Size::new(100, 100), &frame_allocator);
		}
	};
	frame(&mut engine);
	assert_eq!(row_widths(&engine), [10.0, 20.0]);

	// A changed label under a kept key keeps its component, which shows what it was given.
	engine.ctx_mut().items[0].label = 15.0;
	engine.ctx_mut().items.swap(0, 1);
	frame(&mut engine);
	assert_eq!(row_widths(&engine), [20.0, 10.0]);
	assert_eq!(engine.ctx().started, 2);

	// An empty list ends every item.
	engine.ctx_mut().items.clear();
	frame(&mut engine);
	assert_eq!(row_widths(&engine), Vec::<f32>::new());
}

/// A wrapping text takes the offered width and grows a line per break, a text field never wraps, and the text scale
/// lays out and draws every text at its font size times the scale.
#[test]
pub(super) fn texts_measure_to_their_wrap_width_and_text_scale() {
	let frame_allocator = bumpalo::Bump::new();
	let mut measure = TextSystem::new();
	let width = measure.measure("aa bb", None, 16.0, None).x() + 1.0;
	let mut engine = Engine::new();
	engine.mount(async move |ctx| {
		let mut card = ctx
			.element("card")
			.container(move |c| c.width(width.into()).height(200.into()))
			.await;
		card.element("message").text("aa bb cc", |t| t.wrap(true)).await;
		card.element("field").text_field("aa bb cc", |t| t.wrap(true)).await;
	});
	engine.evaluate(Size::new(400, 400), &frame_allocator);
	let message = engine.find(["card", "message"]).expect("the message is laid out").logical;
	assert_eq!(
		message.size,
		Size::new(width, measure.measure("aa bb\ncc", None, 16.0, None).y())
	);
	// A text field never wraps.
	let field = engine.find(["card", "field"]).expect("the field is laid out").logical;
	assert_eq!(field.size, measure.measure("aa bb cc", None, 16.0, None));

	let mut engine = Engine::new();
	engine.mount(async |ctx| {
		let mut card = ctx.element("card").container(|c| c.size(Sizing::Fit)).await;
		card.element("label").text("Settings", |t| t.font_size(12.0)).await;
		std::future::pending::<()>().await;
	});
	let label = |engine: &mut Engine| {
		engine.evaluate(Size::new(400, 400), &frame_allocator);
		let size = engine.find(["card", "label"]).expect("the label is laid out").logical.size;
		let drawn = engine.render().texts().map(|text| text.font_size).collect::<Vec<_>>();
		(size, drawn)
	};

	assert_eq!(
		label(&mut engine),
		(measure.measure("Settings", None, 12.0, None), vec![12.0])
	);
	// The label wasn't edited, so only the scale can make it measure and draw again.
	engine.set_text_scale(2.0);
	assert_eq!(
		label(&mut engine),
		(measure.measure("Settings", None, 24.0, None), vec![24.0])
	);
	let card = engine.find(["card"]).expect("the card is laid out").logical.size;
	assert_eq!(
		card,
		measure.measure("Settings", None, 24.0, None),
		"a fit container grows with its text"
	);
}

/// A release actuates the pressed surface when it lands there: for a draggable surface only short of a drag, and for
/// any other surface however far the pointer moved.
#[test]
pub(super) fn a_release_actuates_the_pressed_surface_only_when_it_lands_there_short_of_a_drag() {
	let frame_allocator = bumpalo::Bump::new();
	let mut engine = click_counter();
	engine.evaluate(Size::new(128, 128), &frame_allocator);
	let left = center_of(&engine, &["bar", "left"]);

	// Two clicks between evaluations each count.
	for _ in 0..2 {
		assert!(engine.pointer_pressed(left), "the button took the press");
		assert!(engine.pointer_released(left).is_none(), "a click drops nothing");
	}
	engine.evaluate(Size::new(128, 128), &frame_allocator);
	assert_eq!(*engine.ctx(), [2, 0]);

	// A release 4 units away, short of the drag threshold but over the other button, clicks neither.
	engine.pointer_pressed(window(38.0, 20.0));
	engine.pointer_released(window(46.0, 20.0));
	// A gesture that crossed the threshold stays a drag even when it comes back to its press point.
	engine.pointer_pressed(left);
	engine.pointer_moved(window(20.0, 60.0));
	assert!(engine.pointer_released(left).is_some(), "the returning gesture drops");
	engine.evaluate(Size::new(128, 128), &frame_allocator);
	assert_eq!(*engine.ctx(), [2, 0]);

	// A press on a surface that can't be dragged stays a click past the threshold, and away from it and back.
	engine.pointer_pressed(window(50.0, 5.0));
	assert!(engine.pointer_moved(window(50.0, 35.0)));
	assert!(engine.pointer_released(window(50.0, 35.0)).is_none(), "a click drops nothing");
	engine.pointer_pressed(window(50.0, 5.0));
	engine.pointer_moved(window(100.0, 100.0));
	engine.pointer_released(window(60.0, 20.0));
	engine.evaluate(Size::new(128, 128), &frame_allocator);
	assert_eq!(*engine.ctx(), [2, 2]);
	// One released elsewhere clicks nothing.
	engine.pointer_pressed(window(50.0, 5.0));
	engine.pointer_released(window(20.0, 20.0));
	engine.evaluate(Size::new(128, 128), &frame_allocator);
	assert_eq!(*engine.ctx(), [2, 2]);

	// A press on empty space is left to the host.
	assert!(!engine.pointer_pressed(window(100.0, 100.0)));
	engine.pointer_released(window(100.0, 100.0));
}

#[test]
pub(super) fn find_reaches_an_element_through_its_key_path_from_the_last_evaluated_frame() {
	let frame_allocator = bumpalo::Bump::new();
	let mut engine = click_counter();
	assert_eq!(
		engine.find(["bar", "right"]),
		None,
		"nothing is laid out before the first evaluation"
	);
	engine.evaluate(Size::new(128, 128), &frame_allocator);

	let right = engine.find(["bar", "right"]).expect("the right button is laid out");
	assert_eq!(right.logical.position, Location3::new(44, 0, right.logical.position.z()));
	assert_eq!(right.logical.size, Size::new(40, 40));
	assert_eq!(engine.find(["right"]), None, "a path skips no component");
	assert_eq!(engine.find(["bar", "middle"]), None);
	assert_eq!(engine.find(std::iter::empty::<&str>()), None);

	// Clicking where find points reaches the button.
	let center = center_of(&engine, &["bar", "right"]);
	engine.pointer_pressed(center);
	engine.pointer_released(center);
	engine.evaluate(Size::new(128, 128), &frame_allocator);
	assert_eq!(*engine.ctx(), [0, 1]);
}

/// What the board's components observed, in the order the source and target saw it.
#[derive(Default)]
pub(super) struct DragLog {
	/// The target, its inner child, and the source.
	pub(super) ids: Option<(Id, Id, Id)>,
	pub(super) grabbed: usize,
	pub(super) dragged: Vec<UiVector>,
	/// The surface each gesture ended on.
	pub(super) ended: Vec<Option<Id>>,
	pub(super) drops: Vec<Option<Id>>,
	/// The number of drops recorded when each end arrived.
	pub(super) drops_before_end: Vec<usize>,
}

/// Mounts a target with a hit-testable child and a source drawn over the target's corner.
pub(super) fn drag_board() -> Engine<DragLog> {
	let mut engine = Engine::with_context(DragLog::default());
	engine.mount(async move |ctx| {
		let mut root = ctx.element("root").container(|c| c).await;
		let mut target = root
			.element("target")
			.container(|c| c.absolute_position(0, 0).size(50.into()).hit_testable(true))
			.await;
		let inner = target
			.element("inner")
			.container(|c| c.absolute_position(30, 30).size(20.into()).hit_testable(true))
			.await;
		let mut source = root
			.element("source")
			.container(|c| c.absolute_position(0, 0).size(20.into()).hit_testable(true).draggable(true))
			.await;
		let ids = (target.id(), inner.id(), source.id());
		ctx.with(|log| log.ids = Some(ids)).await;
		loop {
			// A biased select takes the queued drop before the end, as a client would.
			utils::r#async::select_biased! {
				event = target.on(Events::Dropped) => ctx.with(|log| log.drops.push(event.source)).await,
				_ = source.on(Events::Grabbed) => ctx.with(|log| log.grabbed += 1).await,
				event = source.on(Events::Dragged) => ctx.with(|log| log.dragged.push(event.delta.expect("expected test value"))).await,
				event = source.on(Events::DragEnded) => {
					ctx.with(|log| {
						log.ended.push(event.source);
						let drops = log.drops.len();
						log.drops_before_end.push(drops);
					})
					.await;
				},
			}
		}
	});
	engine
}

#[test]
pub(super) fn drag_events_reach_the_source_and_the_surface_under_the_release() {
	let allocator = bumpalo::Bump::new();
	let mut engine = drag_board();
	let _ = engine.evaluate(Size::new(128, 128), &allocator);
	let (target, inner, source) = engine.ctx().ids.expect("expected test value");

	// Motion past the threshold starts the drag; the drop lands on the target's child and bubbles up.
	assert!(engine.pointer_pressed(window(10.0, 10.0)));
	assert!(engine.pointer_moved(window(40.0, 40.0)));
	let _ = engine.evaluate(Size::new(128, 128), &allocator);
	{
		let observed = engine.ctx();
		assert_eq!(observed.grabbed, 1);
		assert_eq!(observed.dragged, vec![UiVector::new(30.0, 30.0)]);
	}
	assert!(engine.pointer_released(window(40.0, 40.0)).is_some());
	let _ = engine.evaluate(Size::new(128, 128), &allocator);
	{
		let observed = engine.ctx();
		assert_eq!(observed.drops, vec![Some(source)]);
		assert_eq!(observed.ended, vec![Some(inner)]);
	}

	// A release whose motion activates the drag still drops, and a release over the
	// source itself drops onto the surface beneath it.
	assert!(engine.pointer_pressed(window(1.0, 1.0)));
	assert!(engine.pointer_released(window(19.0, 19.0)).is_some());
	let _ = engine.evaluate(Size::new(128, 128), &allocator);
	{
		let observed = engine.ctx();
		assert_eq!(observed.grabbed, 2);
		assert_eq!(observed.drops, vec![Some(source), Some(source)]);
		assert_eq!(observed.ended, vec![Some(inner), Some(target)]);
	}

	// A release outside every surface drops nowhere, and a click ends its grab without a drop.
	assert!(engine.pointer_pressed(window(10.0, 10.0)));
	assert!(engine.pointer_released(window(90.0, 90.0)).is_some());
	let _ = engine.evaluate(Size::new(128, 128), &allocator);
	assert!(engine.pointer_pressed(window(10.0, 10.0)));
	assert!(engine.pointer_released(window(12.0, 12.0)).is_none());
	engine.evaluate(Size::new(128, 128), &allocator);
	let observed = engine.ctx();
	assert_eq!(observed.grabbed, 4);
	assert_eq!(observed.drops.len(), 2);
	// Every grab ends once, and the target's drop is recorded before the source's end.
	assert_eq!(observed.ended, vec![Some(inner), Some(target), None, None]);
	assert_eq!(observed.drops_before_end, vec![1, 2, 2, 2]);
}

/// Drag motion reaches the source once per evaluation, only past the threshold, and in the units of the source's
/// parent, so a source inside a zoomed layer moves by the layer's units.
#[test]
pub(super) fn drag_motion_reaches_the_source_once_per_evaluation_in_its_parents_units() {
	let allocator = bumpalo::Bump::new();
	let mut engine = drag_board();
	let _ = engine.evaluate(Size::new(128, 128), &allocator);

	assert!(engine.pointer_pressed(window(10.0, 10.0)));
	assert!(engine.pointer_moved(window(12.0, 10.0)));
	let _ = engine.evaluate(Size::new(128, 128), &allocator);
	// Motion inside the threshold is not a drag.
	assert!(engine.ctx().dragged.is_empty());
	assert!(engine.pointer_moved(window(30.0, 10.0)));
	assert!(engine.pointer_moved(window(40.0, 10.0)));
	let _ = engine.evaluate(Size::new(128, 128), &allocator);
	let _ = engine.evaluate(Size::new(128, 128), &allocator);
	assert_eq!(engine.ctx().dragged, vec![UiVector::new(30.0, 0.0)]);
	assert!(engine.pointer_moved(window(40.0, 20.0)));
	engine.evaluate(Size::new(128, 128), &allocator);
	assert_eq!(
		engine.ctx().dragged,
		vec![UiVector::new(30.0, 0.0), UiVector::new(30.0, 10.0)]
	);

	let mut engine = Engine::with_context(DragLog::default());
	engine.mount(async move |ctx| {
		// A layer panned by 10 and zoomed to 2 about its top-left corner, as a canvas zooms its content.
		let mut layer = ctx
			.element("layer")
			.container(|c| {
				c.absolute_position(0, 0).size(40.into()).transform(
					crate::ui::Transform::identity()
						.origin(UiPoint::zero())
						.translate(10.0, 10.0)
						.scale(2.0),
				)
			})
			.await;
		let mut source = layer
			.element("source")
			.container(|c| c.absolute_position(0, 0).size(10.into()).hit_testable(true).draggable(true))
			.await;
		loop {
			let event = source.on(Events::Dragged).await;
			ctx.with(|log| log.dragged.push(event.delta.expect("expected test value")))
				.await;
		}
	});
	let _ = engine.evaluate(Size::new(128, 128), &allocator);

	// The source covers 10 to 30 on the screen; 20 pixels of motion are 10 of the layer's units.
	assert!(engine.pointer_pressed(window(15.0, 15.0)));
	assert!(engine.pointer_moved(window(35.0, 25.0)));
	engine.evaluate(Size::new(128, 128), &allocator);
	assert_eq!(engine.ctx().dragged, vec![UiVector::new(10.0, 5.0)]);
}

/// A cancel ends every grab without a drop, but a drop already released reaches its target and source despite a
/// cancel or a resize before the next evaluation.
#[test]
pub(super) fn a_cancel_ends_every_grab_but_never_a_released_drop() {
	let allocator = bumpalo::Bump::new();
	let mut engine = drag_board();
	let _ = engine.evaluate(Size::new(128, 128), &allocator);
	let (_, _, source) = engine.ctx().ids.expect("expected test value");

	assert!(engine.pointer_pressed(window(10.0, 10.0)));
	assert_eq!(engine.cancel(), Some(source));
	let _ = engine.evaluate(Size::new(128, 128), &allocator);
	assert!(engine.pointer_pressed(window(10.0, 10.0)));
	assert!(engine.pointer_moved(window(40.0, 40.0)));
	assert_eq!(engine.cancel(), Some(source));
	engine.evaluate(Size::new(128, 128), &allocator);
	let observed = engine.ctx();
	assert_eq!(observed.grabbed, 2);
	assert_eq!(observed.ended, vec![None, None]);
	assert!(observed.dragged.is_empty());
	assert!(observed.drops.is_empty());

	let mut engine = drag_board();
	let _ = engine.evaluate(Size::new(128, 128), &allocator);
	let (_, inner, source) = engine.ctx().ids.expect("expected test value");

	// A cancel between the release and the next evaluation finds nothing held.
	assert!(engine.pointer_pressed(window(10.0, 10.0)));
	assert!(engine.pointer_moved(window(40.0, 40.0)));
	assert!(engine.pointer_released(window(40.0, 40.0)).is_some());
	assert_eq!(engine.cancel(), None);
	let _ = engine.evaluate(Size::new(128, 128), &allocator);

	// A resize before the next evaluation cancels too.
	assert!(engine.pointer_pressed(window(10.0, 10.0)));
	assert!(engine.pointer_moved(window(40.0, 40.0)));
	assert!(engine.pointer_released(window(40.0, 40.0)).is_some());
	engine.evaluate(Size::new(256, 256), &allocator);

	let observed = engine.ctx();
	assert_eq!(observed.drops, vec![Some(source), Some(source)]);
	assert_eq!(observed.ended, vec![Some(inner), Some(inner)]);
	assert_eq!(observed.drops_before_end, vec![1, 2]);
}

#[test]
pub(super) fn reparent_appends_to_the_new_parent_and_refuses_cycles() {
	let allocator = bumpalo::Bump::new();
	let mut engine = Engine::with_context(None);
	engine.mount(async move |ctx| {
		let mut root = ctx.element("root").container(|c| c.flow(flow::column_with_gap(0))).await;
		let mut first = root.element("first").container(|c| c.size(10.into())).await;
		let mut second = root
			.element("second")
			.container(|c| c.size(10.into()).flow(flow::column_with_gap(0)))
			.await;
		second.element("inner").container(|c| c.size(5.into())).await;
		let ids = (first.id(), second.id());
		ctx.with(|log| *log = Some(ids)).await;
		ctx.render().await;
		first.reparent(second.id()).await;
		// A cycle is refused when applied, so `first` stays under `second`.
		second.reparent(first.id()).await;
		loop {
			ctx.render().await;
		}
	});
	let _ = engine.evaluate(Size::new(100, 100), &allocator);
	let (first, second) = engine.ctx().expect("expected test value");
	assert_eq!(engine.core.runtime.geometry[&first].geometry.logical.y(), 0.0);
	assert_eq!(engine.core.runtime.geometry[&second].geometry.logical.y(), 10.0);
	let _ = engine.evaluate(Size::new(100, 100), &allocator);
	engine.evaluate(Size::new(100, 100), &allocator);
	let runtime = &engine.core.runtime;
	assert_eq!(runtime.geometry[&second].geometry.logical.y(), 0.0);
	assert_eq!(runtime.geometry[&first].geometry.logical.y(), 5.0);
}

/// Evaluates and renders one frame, returning the revision and a copy of the damage.
pub(super) fn damage_frame<C: 'static>(
	engine: &mut Engine<C>,
	size: Size,
) -> (RenderRevision, Option<(RenderRevision, Vec<Geometry>)>) {
	let frame_allocator = bumpalo::Bump::new();
	engine.evaluate(size, &frame_allocator);
	let render = engine.render();
	(render.revision(), render.damage().map(|(base, rects)| (base, rects.to_vec())))
}
