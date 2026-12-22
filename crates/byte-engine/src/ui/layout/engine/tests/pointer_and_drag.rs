//! Tests of presses, clicks, drags, and finding elements by key.

use super::*;

fn drag_observer() -> Engine<Vec<Option<DragCapture>>> {
	mount(Vec::new(), async move |ctx| {
		let mut root = ctx.element("root").container(|c| c).await;
		root.element("source").container(|c| c.absolute_position(0, 0).size(20.into()).hit_testable(true).draggable(true)).await;
		loop {
			let drag = ctx.drag().await;
			ctx.with(|observed| observed.push(drag)).await;
			ctx.render().await;
		}
	})
}

#[test]
fn press_activates_after_the_threshold_and_release_yields_the_drop_once() {
	let mut engine = drag_observer();
	assert!(!engine.pointer_pressed(window(10.0, 10.0)));
	eval128(&mut engine);
	assert!(!engine.pointer_pressed(window(30.0, 30.0)));
	assert!(engine.pointer_pressed(window(10.0, 10.0)));
	assert!(!engine.pointer_pressed(window(10.0, 10.0)));
	assert!(engine.pointer_moved(window(12.0, 12.0)));
	eval128(&mut engine);
	let held = engine.ctx()[1].unwrap();
	assert!(!held.dragging);
	assert_eq!((held.origin, held.position), (UiPoint::new(10.0, 10.0), UiPoint::new(12.0, 12.0)));
	let dropped = engine.pointer_released(window(30.0, 10.0)).unwrap();
	assert_eq!(dropped.source, engine.hit(window(10.0, 10.0)).unwrap());
	assert_eq!(dropped.position, UiPoint::new(30.0, 10.0));
	assert!(engine.drag().is_none());
	assert!(engine.pointer_released(window(30.0, 10.0)).is_none());
	assert!(!engine.pointer_moved(window(0.0, 0.0)));
}

#[test]
fn cancel_restores_the_source_and_discards_queued_input() {
	let mut engine = drag_observer();
	eval128(&mut engine);
	let source = engine.hit(window(10.0, 10.0)).unwrap();
	engine.pointer_pressed(window(10.0, 10.0));
	engine.pointer_moved(window(20.0, 10.0));
	assert_eq!(engine.cancel(), Some(source));
	assert_eq!(engine.cancel(), None);
	assert!(engine.pointer_released(window(20.0, 10.0)).is_none());
	eval128(&mut engine);
	assert_eq!(engine.ctx()[1], None);
	assert!(!engine.core.runtime.pointer.pressed);
	assert!(engine.pointer_pressed(window(10.0, 10.0)));

	// A resized viewport cancels the held source before evaluation.
	eval128(&mut engine);
	eval(&mut engine, Size::new(64, 128));
	assert!(engine.ctx()[2].is_some());
	assert_eq!(engine.ctx()[3], None);
}

fn click_counter() -> Engine<[u32; 2]> {
	mount([0u32; 2], async move |ctx| {
		ctx.element("bar").component(async move |ctx| {
			let mut left = ctx.element("left").container(|c| c.absolute_position(0, 0).size(40.into()).hit_testable(true).draggable(true)).await;
			let mut right = ctx.element("right").container(|c| c.absolute_position(44, 0).size(40.into()).hit_testable(true)).await;
			loop {
				let index = utils::r#async::select! {
					_ = left.on(Events::Actuated) => 0,
					_ = right.on(Events::Actuated) => 1,
				};
				ctx.with(move |clicks: &mut [u32; 2]| clicks[index] += 1).await;
			}
		}).await;
	})
}

fn center_of<C: 'static>(engine: &Engine<C>, path: &[&str]) -> UiPoint {
	let g = engine.find(path.iter().copied()).unwrap().logical;
	window(g.x() + g.width() * 0.5, g.y() + g.height() * 0.5)
}

#[derive(Default)]
struct Listing<T> {
	items: Vec<T>,
	started: u32,
}

fn row_widths<C>(engine: &Engine<C>) -> Vec<f32> {
	let mut rows: Vec<_> = engine
		.layout
		.retained
		.as_ref()
		.unwrap()
		.elements
		.iter()
		.filter(|e| e.size.y() == 10.0)
		.map(|e| (e.position.y(), e.size.x()))
		.collect();
	rows.sort_by(|a, b| a.0.total_cmp(&b.0));
	rows.into_iter().map(|(_, w)| w).collect()
}

#[test]
fn collections_keep_one_component_per_item_key_in_list_order() {
	let mut engine = mount(Listing { items: vec![10u32, 20, 30], started: 0 }, async move |ctx| {
		let mut list = ctx.element("list").container(|c| c.flow(flow::column)).await;
		list.element("header").container(|c| c.width(5.into()).height(10.into())).await;
		list.each(
			|app: &Listing<u32>| &app.items,
			async |ctx, width: u32| {
				ctx.with(|app: &mut Listing<u32>| app.started += 1).await;
				ctx.element("row").container(move |c| c.width(width.into()).height(10.into())).await;
			},
		).await;
	});
	let step = |e: &mut Engine<Listing<u32>>| eval_n(e, Size::new(100, 100), 2);
	step(&mut engine);
	assert_eq!((row_widths(&engine), engine.ctx().started), (vec![5.0, 10.0, 20.0, 30.0], 3));

	engine.ctx_mut().items = vec![30, 40, 10];
	step(&mut engine);
	assert_eq!((row_widths(&engine), engine.ctx().started), (vec![5.0, 30.0, 40.0, 10.0], 4));

	engine.ctx_mut().items = vec![30, 30, 10];
	step(&mut engine);
	assert_eq!((row_widths(&engine), engine.ctx().started), (vec![5.0, 30.0, 10.0], 4));

	#[derive(Clone)]
	struct Entry {
		id: u32,
		label: f32,
	}
	let entries = vec![Entry { id: 1, label: 10.0 }, Entry { id: 2, label: 20.0 }];
	let mut engine = mount(Listing { items: entries, started: 0 }, async move |ctx| {
		let mut list = ctx.element("list").container(|c| c.flow(flow::column)).await;
		list.each_by(
			|app: &Listing<Entry>| &app.items,
			|entry| entry.id,
			async |ctx, entry: Entry| {
				ctx.with(|app: &mut Listing<Entry>| app.started += 1).await;
				ctx.element("row").container(move |c| c.width(entry.label.into()).height(10.into())).await;
			},
		).await;
	});
	let step = |e: &mut Engine<Listing<Entry>>| eval_n(e, Size::new(100, 100), 2);
	step(&mut engine);
	assert_eq!(row_widths(&engine), [10.0, 20.0]);

	engine.ctx_mut().items[0].label = 15.0;
	engine.ctx_mut().items.swap(0, 1);
	step(&mut engine);
	assert_eq!((row_widths(&engine), engine.ctx().started), (vec![20.0, 10.0], 2));

	engine.ctx_mut().items.clear();
	step(&mut engine);
	assert!(row_widths(&engine).is_empty());
}

#[test]
fn texts_measure_to_their_wrap_width_and_text_scale() {
	let mut measure = TextSystem::new();
	let width = measure.measure("aa bb", None, 16.0, None).x() + 1.0;
	let mut engine = mount_unit(async move |ctx| {
		let mut card = ctx.element("card").container(move |c| c.width(width.into()).height(200.into())).await;
		card.element("message").text("aa bb cc", |t| t.wrap(true)).await;
		card.element("field").text_field("aa bb cc", |t| t.wrap(true)).await;
	});
	eval(&mut engine, Size::new(400, 400));
	assert_eq!(
		engine.find(["card", "message"]).unwrap().logical.size,
		Size::new(width, measure.measure("aa bb\ncc", None, 16.0, None).y())
	);
	assert_eq!(engine.find(["card", "field"]).unwrap().logical.size, measure.measure("aa bb cc", None, 16.0, None));

	let mut engine = mount_unit(async |ctx| {
		let mut card = ctx.element("card").container(|c| c.size(Sizing::Fit)).await;
		card.element("label").text("Settings", |t| t.font_size(12.0)).await;
		std::future::pending::<()>().await;
	});
	let label = |engine: &mut Engine| {
		eval(engine, Size::new(400, 400));
		let size = engine.find(["card", "label"]).unwrap().logical.size;
		let drawn = engine.render().texts().map(|t| t.font_size).collect::<Vec<_>>();
		(size, drawn)
	};
	assert_eq!(label(&mut engine), (measure.measure("Settings", None, 12.0, None), vec![12.0]));
	engine.set_text_scale(2.0);
	assert_eq!(label(&mut engine), (measure.measure("Settings", None, 24.0, None), vec![24.0]));
	assert_eq!(engine.find(["card"]).unwrap().logical.size, measure.measure("Settings", None, 24.0, None));
}

#[test]
fn a_release_actuates_the_pressed_surface_only_when_it_lands_there_short_of_a_drag() {
	let mut engine = click_counter();
	eval128(&mut engine);
	let left = center_of(&engine, &["bar", "left"]);

	for _ in 0..2 {
		assert!(engine.pointer_pressed(left));
		assert!(engine.pointer_released(left).is_none());
	}
	eval128(&mut engine);
	assert_eq!(*engine.ctx(), [2, 0]);

	// Release over another button or returning after crossing drag threshold clicks neither.
	engine.pointer_pressed(window(38.0, 20.0));
	engine.pointer_released(window(46.0, 20.0));
	engine.pointer_pressed(left);
	engine.pointer_moved(window(20.0, 60.0));
	assert!(engine.pointer_released(left).is_some());
	eval128(&mut engine);
	assert_eq!(*engine.ctx(), [2, 0]);

	// Non-draggable surface clicks past the threshold and after leaving and returning.
	engine.pointer_pressed(window(50.0, 5.0));
	assert!(engine.pointer_moved(window(50.0, 35.0)));
	assert!(engine.pointer_released(window(50.0, 35.0)).is_none());
	engine.pointer_pressed(window(50.0, 5.0));
	engine.pointer_moved(window(100.0, 100.0));
	engine.pointer_released(window(60.0, 20.0));
	eval128(&mut engine);
	assert_eq!(*engine.ctx(), [2, 2]);

	engine.pointer_pressed(window(50.0, 5.0));
	engine.pointer_released(window(20.0, 20.0));
	eval128(&mut engine);
	assert_eq!(*engine.ctx(), [2, 2]);

	assert!(!engine.pointer_pressed(window(100.0, 100.0)));
	engine.pointer_released(window(100.0, 100.0));
}

#[test]
fn find_reaches_an_element_through_its_key_path_from_the_last_evaluated_frame() {
	let mut engine = click_counter();
	assert_eq!(engine.find(["bar", "right"]), None);
	eval128(&mut engine);

	let right = engine.find(["bar", "right"]).unwrap();
	assert_eq!(right.logical.position, Location3::new(44, 0, right.logical.position.z()));
	assert_eq!(right.logical.size, Size::new(40, 40));
	assert_eq!(engine.find(["right"]), None);
	assert_eq!(engine.find(["bar", "middle"]), None);
	assert_eq!(engine.find(std::iter::empty::<&str>()), None);

	let right = center_of(&engine, &["bar", "right"]);
	click(&mut engine, right);
	eval128(&mut engine);
	assert_eq!(*engine.ctx(), [0, 1]);
}

#[derive(Default)]
struct DragLog {
	ids: Option<(Id, Id, Id)>,
	grabbed: usize,
	dragged: Vec<UiVector>,
	ended: Vec<Option<Id>>,
	drops: Vec<Option<Id>>,
	drops_before_end: Vec<usize>,
}

fn drag_board() -> Engine<DragLog> {
	mount(DragLog::default(), async move |ctx| {
		let mut root = ctx.element("root").container(|c| c).await;
		let mut target = root.element("target").container(|c| c.absolute_position(0, 0).size(50.into()).hit_testable(true)).await;
		let inner = target.element("inner").container(|c| c.absolute_position(30, 30).size(20.into()).hit_testable(true)).await;
		let mut source = root.element("source").container(|c| c.absolute_position(0, 0).size(20.into()).hit_testable(true).draggable(true)).await;
		let ids = (target.id(), inner.id(), source.id());
		ctx.with(|log| log.ids = Some(ids)).await;
		loop {
			utils::r#async::select_biased! {
				event = target.on(Events::Dropped) => ctx.with(|log| log.drops.push(event.source)).await,
				_ = source.on(Events::Grabbed) => ctx.with(|log| log.grabbed += 1).await,
				event = source.on(Events::Dragged) => ctx.with(|log| log.dragged.push(event.delta.unwrap())).await,
				event = source.on(Events::DragEnded) => ctx.with(|log| {
					log.ended.push(event.source);
					let drops = log.drops.len();
					log.drops_before_end.push(drops);
				}).await,
			}
		}
	})
}

#[test]
fn drag_events_reach_the_source_and_the_surface_under_the_release() {
	let mut engine = drag_board();
	eval128(&mut engine);
	let (target, inner, source) = engine.ctx().ids.unwrap();

	assert!(engine.pointer_pressed(window(10.0, 10.0)));
	assert!(engine.pointer_moved(window(40.0, 40.0)));
	eval128(&mut engine);
	assert_eq!((engine.ctx().grabbed, &engine.ctx().dragged), (1, &vec![UiVector::new(30.0, 30.0)]));
	assert!(engine.pointer_released(window(40.0, 40.0)).is_some());
	eval128(&mut engine);
	assert_eq!((&engine.ctx().drops, &engine.ctx().ended), (&vec![Some(source)], &vec![Some(inner)]));

	// Release motion can activate the drag, and releasing over the source drops onto the surface beneath it.
	assert!(engine.pointer_pressed(window(1.0, 1.0)));
	assert!(engine.pointer_released(window(19.0, 19.0)).is_some());
	eval128(&mut engine);
	assert_eq!(engine.ctx().grabbed, 2);
	assert_eq!(engine.ctx().drops, [Some(source), Some(source)]);
	assert_eq!(engine.ctx().ended, [Some(inner), Some(target)]);

	// Release outside every surface drops nowhere; a click ends its grab without a drop.
	assert!(engine.pointer_pressed(window(10.0, 10.0)));
	assert!(engine.pointer_released(window(90.0, 90.0)).is_some());
	eval128(&mut engine);
	assert!(engine.pointer_pressed(window(10.0, 10.0)));
	assert!(engine.pointer_released(window(12.0, 12.0)).is_none());
	eval128(&mut engine);
	let observed = engine.ctx();
	assert_eq!((observed.grabbed, observed.drops.len()), (4, 2));
	assert_eq!(observed.ended, [Some(inner), Some(target), None, None]);
	assert_eq!(observed.drops_before_end, [1, 2, 2, 2]);
}

#[test]
fn drag_motion_reaches_the_source_once_per_evaluation_in_its_parents_units() {
	let mut engine = drag_board();
	eval128(&mut engine);

	assert!(engine.pointer_pressed(window(10.0, 10.0)));
	assert!(engine.pointer_moved(window(12.0, 10.0)));
	eval128(&mut engine);
	assert!(engine.ctx().dragged.is_empty());
	assert!(engine.pointer_moved(window(30.0, 10.0)));
	assert!(engine.pointer_moved(window(40.0, 10.0)));
	eval_n(&mut engine, Size::new(128, 128), 2);
	assert_eq!(engine.ctx().dragged, [UiVector::new(30.0, 0.0)]);
	assert!(engine.pointer_moved(window(40.0, 20.0)));
	eval128(&mut engine);
	assert_eq!(engine.ctx().dragged, [UiVector::new(30.0, 0.0), UiVector::new(30.0, 10.0)]);

	let mut engine = mount(DragLog::default(), async move |ctx| {
		let mut layer = ctx.element("layer").container(|c| {
			c.absolute_position(0, 0).size(40.into()).transform(
				crate::ui::Transform::identity().origin(UiPoint::zero()).translate(10.0, 10.0).scale(2.0),
			)
		}).await;
		let mut source = layer.element("source").container(|c| c.absolute_position(0, 0).size(10.into()).hit_testable(true).draggable(true)).await;
		loop {
			let event = source.on(Events::Dragged).await;
			ctx.with(|log| log.dragged.push(event.delta.unwrap())).await;
		}
	});
	eval128(&mut engine);
	assert!(engine.pointer_pressed(window(15.0, 15.0)));
	assert!(engine.pointer_moved(window(35.0, 25.0)));
	eval128(&mut engine);
	assert_eq!(engine.ctx().dragged, [UiVector::new(10.0, 5.0)]);
}

#[test]
fn a_cancel_ends_every_grab_but_never_a_released_drop() {
	let mut engine = drag_board();
	eval128(&mut engine);
	let (_, _, source) = engine.ctx().ids.unwrap();

	assert!(engine.pointer_pressed(window(10.0, 10.0)));
	assert_eq!(engine.cancel(), Some(source));
	eval128(&mut engine);
	assert!(engine.pointer_pressed(window(10.0, 10.0)));
	assert!(engine.pointer_moved(window(40.0, 40.0)));
	assert_eq!(engine.cancel(), Some(source));
	eval128(&mut engine);
	let observed = engine.ctx();
	assert_eq!((observed.grabbed, &observed.ended), (2, &vec![None, None]));
	assert!(observed.dragged.is_empty() && observed.drops.is_empty());

	let mut engine = drag_board();
	eval128(&mut engine);
	let (_, inner, source) = engine.ctx().ids.unwrap();

	for size in [Size::new(128, 128), Size::new(256, 256)] {
		assert!(engine.pointer_pressed(window(10.0, 10.0)));
		assert!(engine.pointer_moved(window(40.0, 40.0)));
		assert!(engine.pointer_released(window(40.0, 40.0)).is_some());
		if size == Size::new(128, 128) {
			assert_eq!(engine.cancel(), None);
		}
		eval(&mut engine, size);
	}
	let observed = engine.ctx();
	assert_eq!(observed.drops, [Some(source), Some(source)]);
	assert_eq!(observed.ended, [Some(inner), Some(inner)]);
	assert_eq!(observed.drops_before_end, [1, 2]);
}

#[test]
fn reparent_appends_to_the_new_parent_and_refuses_cycles() {
	let mut engine = mount(None, async move |ctx| {
		let mut root = ctx.element("root").container(|c| c.flow(flow::column_with_gap(0))).await;
		let mut first = root.element("first").container(|c| c.size(10.into())).await;
		let mut second = root.element("second").container(|c| c.size(10.into()).flow(flow::column_with_gap(0))).await;
		second.element("inner").container(|c| c.size(5.into())).await;
		let ids = (first.id(), second.id());
		ctx.with(|log| *log = Some(ids)).await;
		ctx.render().await;
		first.reparent(second.id()).await;
		second.reparent(first.id()).await;
		loop {
			ctx.render().await;
		}
	});
	eval100(&mut engine);
	let (first, second) = engine.ctx().unwrap();
	assert_eq!(engine.core.runtime.geometry[&first].geometry.logical.y(), 0.0);
	assert_eq!(engine.core.runtime.geometry[&second].geometry.logical.y(), 10.0);
	eval_n(&mut engine, Size::new(100, 100), 2);
	let runtime = &engine.core.runtime;
	assert_eq!(runtime.geometry[&second].geometry.logical.y(), 0.0);
	assert_eq!(runtime.geometry[&first].geometry.logical.y(), 5.0);
}
