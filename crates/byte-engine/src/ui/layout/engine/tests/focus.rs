//! Tests of focus, held keys, layers, and modals.

use super::*;

fn escape_presses(root: impl AsyncFnOnce(&mut EvaluationContext<(u32, u32)>) + 'static) -> (u32, u32) {
	let mut engine = mount((0, 0), root);
	for pressed in [false, true, false, true] {
		eval100(&mut engine);
		engine.update_key_state(Key::Escape, pressed);
	}
	eval100(&mut engine);
	*engine.ctx()
}

#[test]
fn keys_reach_the_focused_element_of_the_highest_focused_layer() {
	let one_per_layer = escape_presses(async move |ctx| {
		let mut frame = ctx.element("frame").container(|c| c).await;
		let mut first = frame.element("first").container(|c| c).await;
		let mut second = frame.element("second").container(|c| c).await;
		first.request_focus().await;
		second.request_focus().await;
		first.request_focus().await;
		first.on_key(Key::Escape).await;
		ctx.with(|(a, _)| *a += 1).await;
		first.release_focus().await;
		second.on_key(Key::Escape).await;
		ctx.with(|(_, b)| *b += 1).await;
	});
	assert_eq!(one_per_layer, (1, 0));

	let released_layer = escape_presses(async move |ctx| {
		let mut frame = ctx.element("frame").container(|c| c).await;
		frame.element("first").component(async move |ctx| {
			let mut first = ctx.element("button").container(|c| c).await;
			first.request_focus().await;
			first.on_key(Key::Escape).await;
			ctx.with(|(a, _)| *a += 1).await;
		}).await;
		frame.element("second").component(async move |ctx| {
			let mut second = ctx.element("button").container(|c| c.depth(Depth::absolute(1))).await;
			second.request_focus().await;
			second.release_focus().await;
			second.on_key(Key::Escape).await;
			ctx.with(|(_, b)| *b += 1).await;
		}).await;
	});
	assert_eq!(released_layer, (1, 0));

	let highest = escape_presses(async move |ctx| {
		let mut modal = ctx.element("modal").container(|c| c.depth(Depth::absolute(1))).await;
		let mut base = ctx.element("base").container(|c| c).await;
		modal.request_focus().await;
		base.request_focus().await;
		let mut modal_key = modal.on_key(Key::Escape);
		let mut base_key = base.on_key(Key::Escape);
		utils::r#async::select! {
			_ = modal_key => ctx.with(|(a, _)| *a += 1).await,
			_ = base_key => ctx.with(|(_, b)| *b += 1).await,
		}
	});
	assert_eq!(highest, (1, 0));
}

#[test]
fn a_press_takes_only_its_own_layers_focus_unless_it_lands_on_the_holder() {
	let mut engine = mount(Vec::<bool>::new(), async move |ctx| {
		let mut well = ctx.element("well").container(|c| c.size(Sizing::pixels(50)).hit_testable(true)).await;
		let _elsewhere = ctx.element("elsewhere").container(|c| c.size(Sizing::pixels(40)).absolute_position(60, 60).hit_testable(true)).await;
		let mut input = well.element("input").text_field("", |t| t).await;
		input.request_focus().await;
		let mut known = true;
		loop {
			known = input.focus_change(known).await;
			ctx.with(move |changes: &mut Vec<bool>| changes.push(known)).await;
		}
	});

	eval100(&mut engine);
	let press = |engine: &mut Engine<Vec<bool>>, x: f32, y: f32| {
		click(engine, pt100(x, y));
		eval_n(engine, Size::new(100, 100), 2);
	};
	press(&mut engine, 40.0, 40.0);
	assert!(engine.ctx().is_empty());
	press(&mut engine, 70.0, 70.0);
	assert_eq!(*engine.ctx(), [false]);

	let mut engine = mount((true, true), async move |ctx| {
		let mut base = ctx.element("base").container(|c| c.size(Sizing::pixels(10))).await;
		let mut modal = ctx.element("modal").container(|c| c.size(Sizing::pixels(50)).depth(Depth::absolute(1))).await;
		let mut field = modal.element("field").container(|c| c.size(Sizing::pixels(10))).await;
		let _button = modal.element("button").container(|c| c.size(Sizing::pixels(20)).absolute_position(20, 20).hit_testable(true)).await;
		base.request_focus().await;
		field.request_focus().await;
		let mut base_kept = base.focus_change(true);
		let mut field_kept = field.focus_change(true);
		loop {
			utils::r#async::select! {
				_ = base_kept => ctx.with(|(base, _)| *base = false).await,
				_ = field_kept => ctx.with(|(_, field)| *field = false).await,
				complete => break,
			}
		}
	});

	eval100(&mut engine);
	click(&mut engine, pt100(30.0, 30.0));
	eval100(&mut engine);
	assert_eq!(*engine.ctx(), (true, false));
	eval100(&mut engine);
	click(&mut engine, pt100(80.0, 80.0));
	eval100(&mut engine);
	assert_eq!(*engine.ctx(), (false, false));
}

#[test]
fn a_mounted_modal_blocks_its_caller_and_gives_focus_back_when_removed() {
	let frame_allocator = bumpalo::Bump::new();
	let mut engine = mount(None, async move |ctx| {
		let mut frame = ctx.element("frame").container(|c| c).await;
		let value = frame.element("modal").mount(async move |ctx| {
			let mut button = ctx.element("button").container(|c| c.hit_testable(true)).await;
			button.on(Events::Actuated).await;
			42
		}).await;
		ctx.with(|result| *result = Some(value)).await;
	});

	assert_eq!(engine.evaluate(Size::new(100, 100), &frame_allocator).elements.len(), 2);
	assert_eq!(*engine.ctx(), None);
	click(&mut engine, UiPoint::zero());
	eval100(&mut engine);
	assert_eq!(*engine.ctx(), Some(42));

	let mut engine = mount(0, async move |ctx| {
		let mut frame = ctx.element("frame").container(|c| c).await;
		frame.element("background").component(async move |ctx| {
			let mut background = ctx.element("button").container(|c| c).await;
			background.request_focus().await;
			background.on_key(Key::Escape).await;
			ctx.with(|hits| *hits += 1).await;
		}).await;
		let mut modal = frame.element("modal").mount(async move |ctx| {
			let mut modal = ctx.element("window").container(|c| c.depth(Depth::absolute(1))).await;
			modal.request_focus().await;
			modal.on_key(Key::Escape).await;
		});
		utils::r#async::select! {
			_ = modal => {}
			_ = ctx.render() => {}
		}
	});

	assert_eq!(engine.evaluate(Size::new(100, 100), &frame_allocator).elements.len(), 3);
	assert_eq!(engine.evaluate(Size::new(100, 100), &frame_allocator).elements.len(), 2);
	engine.update_key_state(Key::Escape, true);
	eval100(&mut engine);
	assert_eq!(*engine.ctx(), 1);
}

#[test]
fn render_orders_elements_by_resolved_depth() {
	let mut engine = mount_unit(async move |ctx| {
		let mut frame = ctx.element("frame").container(|c| c.clip(false)).await;
		let mut high = frame.element("high").container(|c| c.depth(10).size(20.into())).await;
		high.element("text").text("high", |t| t).await;
		let mut low = frame.element("low").container(|c| c.size(20.into())).await;
		low.element("text").text("low", |t| t).await;
		frame.element("tie").container(|c| c.size(20.into())).await.element("text").text("tie", |t| t).await;
		ctx.render().await;
		low.update_container(|c| c.opacity(0.5)).await;
		ctx.render().await;
		high.update_container(|c| c.depth(Depth::relative(0))).await;
	});

	fn texts(r: &Render) -> Vec<&str> { r.texts().map(|e| e.content.as_str()).collect() }
	let ids_of = |r: &Render| r.elements().map(|e| e.placement.id).collect::<Vec<_>>();

	eval100(&mut engine);
	let render = engine.render();
	assert_eq!(render.elements().map(|e| e.placement.position.z()).collect::<Vec<_>>(), [0, 1, 3, 5]);
	let ids = ids_of(render);
	assert_eq!(texts(render), ["low", "tie", "high"]);

	eval100(&mut engine);
	let render = engine.render();
	assert_eq!(ids_of(render), ids);
	assert_eq!(texts(render), ["low", "tie", "high"]);

	eval100(&mut engine);
	let render = engine.render();
	assert_eq!(ids_of(render), [ids[0], ids[3], ids[1], ids[2]]);
	assert_eq!(texts(render), ["high", "low", "tie"]);
}

async fn focusable_tile(
	parent: &mut EvaluationContext<Vec<&'static str>>,
	name: &'static str,
	pos: Option<[u32; 2]>,
	[width, height]: [u32; 2],
) {
	parent.element(name).component(async move |ctx| {
		let tile = ctx.element("tile").container(move |c| {
			let c = c.width(Sizing::pixels(width)).height(Sizing::pixels(height)).focusable(true);
			match pos {
				Some([x, y]) => c.absolute_position(x, y),
				None => c,
			}
		}).await;
		loop {
			tile.focus_change(false).await;
			ctx.with(move |log: &mut Vec<&'static str>| log.push(name)).await;
			tile.focus_change(true).await;
		}
	}).await;
}

fn moved(engine: &mut Engine<Vec<&'static str>>, direction: Direction) -> Option<&'static str> {
	engine.move_focus(direction);
	eval(engine, Size::new(1000, 400));
	engine.ctx().last().copied()
}

#[test]
fn directional_moves_go_to_the_nearest_focusable_container_in_line() {
	let mut engine = mount(Vec::<&'static str>::new(), async move |ctx| {
		let mut frame = ctx.element("frame").container(|c| c).await;
		focusable_tile(&mut frame, "feature", Some([0, 0]), [400, 200]).await;
		focusable_tile(&mut frame, "news", Some([420, 0]), [400, 200]).await;
		let _label = frame.element("label").container(|c| c.absolute_position(140, 205).width(Sizing::pixels(120)).height(Sizing::pixels(10))).await;
		for (name, x) in [("mail", 0), ("calendar", 140), ("options", 280), ("leagues", 420)] {
			focusable_tile(&mut frame, name, Some([x, 220]), [120, 80]).await;
		}
		std::future::pending::<()>().await;
	});
	eval(&mut engine, Size::new(1000, 400));

	assert_eq!(engine.ctx().last().copied(), Some("feature"));
	for (dir, expected) in [
		(Direction::Down, "calendar"),
		(Direction::Right, "options"),
		(Direction::Right, "leagues"),
		(Direction::Up, "news"),
		(Direction::Left, "feature"),
	] {
		assert_eq!(moved(&mut engine, dir), Some(expected));
	}
	let before = engine.ctx().len();
	moved(&mut engine, Direction::Up);
	assert_eq!(engine.ctx().len(), before);
}

#[test]
fn a_move_with_nowhere_to_go_sends_focus_blocked_up_the_tree() {
	let mut engine = mount(Vec::<&'static str>::new(), async move |ctx| {
		let mut frame = ctx.element("frame").container(|c| c).await;
		focusable_tile(&mut frame, "feature", Some([0, 0]), [400, 200]).await;
		focusable_tile(&mut frame, "news", Some([420, 0]), [400, 200]).await;
		loop {
			frame.on(Events::FocusBlocked).await;
			ctx.with(|log: &mut Vec<&'static str>| log.push("blocked")).await;
		}
	});
	eval(&mut engine, Size::new(1000, 400));

	assert_eq!(engine.ctx().last().copied(), Some("feature"));
	assert_eq!(moved(&mut engine, Direction::Up), Some("blocked"), "nothing above");
	assert_eq!(moved(&mut engine, Direction::Right), Some("news"), "a move that lands");
	engine.move_focus(Direction::Right);
	engine.move_focus(Direction::Right);
	eval(&mut engine, Size::new(1000, 400));
	assert_eq!(engine.ctx()[engine.ctx().len() - 2..], ["blocked", "blocked"], "one event per blocked move");
}

#[test]
fn a_close_request_reaches_the_root_component() {
	let mut engine = mount(0, async move |ctx| {
		loop {
			ctx.on(Events::CloseRequested).await;
			ctx.with(|requests: &mut u32| *requests += 1).await;
		}
	});
	eval(&mut engine, Size::new(100, 100));
	assert_eq!(*engine.ctx(), 0);
	engine.request_close();
	assert!(
		engine.next_tick().is_some(),
		"the interface asks for the evaluation that answers it"
	);
	eval(&mut engine, Size::new(100, 100));
	assert_eq!(*engine.ctx(), 1);
}

#[test]
fn directional_moves_stay_in_the_focused_layer() {
	let mut engine = mount(Vec::<&'static str>::new(), async move |ctx| {
		let mut frame = ctx.element("frame").container(|c| c).await;
		focusable_tile(&mut frame, "play", Some([0, 0]), [100, 100]).await;
		focusable_tile(&mut frame, "quit", Some([300, 0]), [100, 100]).await;
		let mut modal = frame.element("modal").container(|c| {
			c.absolute_position(0, 0).width(Sizing::pixels(1000)).height(Sizing::pixels(400)).depth(Depth::absolute(1))
		}).await;
		focusable_tile(&mut modal, "confirm", Some([120, 200]), [100, 50]).await;
		focusable_tile(&mut modal, "cancel", Some([250, 200]), [100, 50]).await;
		std::future::pending::<()>().await;
	});
	eval(&mut engine, Size::new(1000, 400));

	assert_eq!(engine.ctx().as_slice(), ["play", "confirm"]);
	assert_eq!(moved(&mut engine, Direction::Right), Some("cancel"));
	let before = engine.ctx().len();
	moved(&mut engine, Direction::Up);
	assert_eq!(engine.ctx().len(), before);
	assert_eq!(moved(&mut engine, Direction::Left), Some("confirm"));
}

async fn actuated_tile(parent: &mut EvaluationContext<Vec<&'static str>>, name: &'static str, x: u32) {
	parent.element(name).component(async move |ctx| {
		let mut tile = ctx.element("tile").container(|c| {
			c.absolute_position(x, 0).width(Sizing::pixels(100)).height(Sizing::pixels(100)).focusable(true)
		}).await;
		loop {
			tile.on(Events::Actuated).await;
			ctx.with(move |log: &mut Vec<&'static str>| log.push(name)).await;
		}
	}).await;
}

#[test]
fn enter_actuates_the_element_focused_from_press_to_release() {
	let mut engine = mount(Vec::<&'static str>::new(), async move |ctx| {
		let mut frame = ctx.element("frame").container(|c| c).await;
		actuated_tile(&mut frame, "left", 0).await;
		actuated_tile(&mut frame, "right", 200).await;
	});
	let size = Size::new(400, 100);
	let eval_log = |engine: &mut Engine<Vec<&'static str>>| {
		eval(engine, size);
		engine.ctx().clone()
	};
	eval_log(&mut engine);

	// Press, repeat, and release in one evaluation actuate once.
	engine.update_key_state(Key::Enter, true);
	engine.repeat_key(Key::Enter);
	engine.update_key_state(Key::Enter, false);
	assert_eq!(eval_log(&mut engine), ["left"]);

	// Focus moving while Enter is held cancels actuation.
	engine.update_key_state(Key::Enter, true);
	eval_log(&mut engine);
	engine.move_focus(Direction::Right);
	eval_log(&mut engine);
	engine.update_key_state(Key::Enter, false);
	assert_eq!(eval_log(&mut engine), ["left"]);

	// Release without press does nothing; press held across evaluations actuates on release.
	engine.update_key_state(Key::Enter, false);
	eval_log(&mut engine);
	engine.update_key_state(Key::Enter, true);
	eval_log(&mut engine);
	engine.update_key_state(Key::Enter, false);
	assert_eq!(eval_log(&mut engine), ["left", "right"]);

	// Cancel drops a held Enter.
	engine.update_key_state(Key::Enter, true);
	eval_log(&mut engine);
	engine.cancel();
	engine.update_key_state(Key::Enter, false);
	assert_eq!(eval_log(&mut engine), ["left", "right"]);
}

async fn pressed_tile(
	parent: &mut EvaluationContext<Vec<&'static str>>,
	name: &'static str,
	x: u32,
	draggable: bool,
	marks: (&'static str, &'static str),
) {
	parent.element(name).component(async move |ctx| {
		let tile = ctx.element("tile").container(|c| {
			c.absolute_position(x, 0).size(60.into()).hit_testable(true).focusable(true).draggable(draggable)
		}).await;
		let mut pressed = false;
		loop {
			pressed = tile.press_change(pressed).await;
			let mark = if pressed { marks.0 } else { marks.1 };
			ctx.with(move |log: &mut Vec<&'static str>| log.push(mark)).await;
		}
	}).await;
}

#[test]
fn an_element_is_pressed_while_a_release_would_actuate_it() {
	let mut engine = mount(Vec::<&'static str>::new(), async move |ctx| {
		let mut frame = ctx.element("frame").container(|c| c).await;
		pressed_tile(&mut frame, "left", 0, true, ("left+", "left-")).await;
		pressed_tile(&mut frame, "right", 64, false, ("right+", "right-")).await;
	});
	let step = |engine: &mut Engine<Vec<&'static str>>| {
		eval128(engine);
		std::mem::take(engine.ctx_mut())
	};
	assert!(step(&mut engine).is_empty());

	// Enter presses the focused tile until release; focus moving away lets go and returning presses again.
	engine.update_key_state(Key::Enter, true);
	assert_eq!(step(&mut engine), ["left+"]);
	engine.update_key_state(Key::Enter, false);
	assert_eq!(step(&mut engine), ["left-"]);

	engine.update_key_state(Key::Enter, true);
	assert_eq!(step(&mut engine), ["left+"]);
	engine.move_focus(Direction::Right);
	assert_eq!(step(&mut engine), ["left-"]);
	engine.move_focus(Direction::Left);
	assert_eq!(step(&mut engine), ["left+"]);
	engine.cancel();
	assert_eq!(step(&mut engine), ["left-"]);
	engine.update_key_state(Key::Enter, false);

	// Pointer press lets go while off the tile short of a drag, and presses again on return.
	engine.pointer_pressed(window(57.0, 30.0));
	assert_eq!(step(&mut engine), ["left+"]);
	engine.pointer_moved(window(62.0, 30.0));
	assert_eq!(step(&mut engine), ["left-"]);
	engine.pointer_moved(window(57.0, 30.0));
	assert_eq!(step(&mut engine), ["left+"]);
	engine.pointer_released(window(57.0, 30.0));
	assert_eq!(step(&mut engine), ["left-"]);

	// Drag of a draggable tile lets go for good, even back over the tile.
	engine.pointer_pressed(window(30.0, 30.0));
	assert_eq!(step(&mut engine), ["left+"]);
	engine.pointer_moved(window(30.0, 50.0));
	assert_eq!(step(&mut engine), ["left-"]);
	engine.pointer_moved(window(30.0, 30.0));
	assert!(step(&mut engine).is_empty());
	engine.pointer_released(window(30.0, 30.0));

	// Non-draggable tile stays pressed however far the pointer moves over it.
	engine.pointer_pressed(window(90.0, 5.0));
	assert_eq!(step(&mut engine), ["right+"]);
	engine.pointer_moved(window(90.0, 55.0));
	assert!(step(&mut engine).is_empty());
	engine.pointer_released(window(90.0, 55.0));
	assert_eq!(step(&mut engine), ["right-"]);

	// Press and release between evaluations never shows as pressed.
	click(&mut engine, window(90.0, 30.0));
	assert!(step(&mut engine).is_empty());
}

#[derive(Clone, Copy)]
enum OnEscape {
	Remove,
	Unfocusable,
}

async fn keyed_tile(parent: &mut EvaluationContext<Vec<&'static str>>, name: &'static str, x: u32, on_escape: OnEscape) {
	parent.element(name).component(async move |ctx| {
		let mut tile = ctx.element("tile").container(|c| {
			c.absolute_position(x, 0).size(Sizing::pixels(100)).focusable(true).hit_testable(true)
		}).await;
		let mut focused = false;
		loop {
			utils::r#async::select! {
				now = tile.focus_change(focused) => {
					focused = now;
					if now { ctx.with(move |log: &mut Vec<&'static str>| log.push(name)).await; }
				},
				_ = tile.on_key(Key::Escape) => match on_escape {
					OnEscape::Remove => { tile.remove().await; std::future::pending::<()>().await; }
					OnEscape::Unfocusable => tile.update_container(|c| c.focusable(false)).await,
				},
			}
		}
	}).await;
}

#[test]
fn kept_focus_hands_focus_to_the_nearest_focusable_container() {
	let mut engine = mount(Vec::<&'static str>::new(), async move |ctx| {
		let mut frame = ctx.element("frame").container(|c| c).await;
		keyed_tile(&mut frame, "first", 0, OnEscape::Remove).await;
		keyed_tile(&mut frame, "second", 400, OnEscape::Unfocusable).await;
		keyed_tile(&mut frame, "third", 560, OnEscape::Remove).await;
		std::future::pending::<()>().await;
	});
	let size = Size::new(1000, 400);
	eval(&mut engine, size);
	assert_eq!(*engine.ctx(), ["first"]);

	assert_eq!(moved(&mut engine, Direction::Right), Some("second"));
	for expected in ["third", "first"] {
		engine.update_key_state(Key::Escape, true);
		engine.update_key_state(Key::Escape, false);
		eval_n(&mut engine, size, 2);
		assert_eq!(engine.ctx().last().copied(), Some(expected));
	}
}

#[test]
fn a_press_keeps_a_focusable_containers_focus() {
	let mut engine = mount(Vec::<&'static str>::new(), async move |ctx| {
		let mut frame = ctx.element("frame").container(|c| c).await;
		focusable_tile(&mut frame, "tile", Some([0, 0]), [100, 100]).await;
		let _other = frame.element("other").container(|c| c.absolute_position(300, 0).size(Sizing::pixels(100)).hit_testable(true)).await;
		std::future::pending::<()>().await;
	});
	let size = Size::new(1000, 400);
	eval(&mut engine, size);
	for (x, y) in [(350.0, 50.0), (700.0, 300.0)] {
		click(&mut engine, pt(size, x, y));
		eval_n(&mut engine, size, 2);
	}
	assert_eq!(*engine.ctx(), ["tile"]);
}

#[test]
fn a_move_into_another_row_enters_it_at_its_first_tile_in_line() {
	let mut engine = mount(Vec::<&'static str>::new(), async move |ctx| {
		let mut column = ctx.element("column").container(|c| c.flow(flow::column_with_gap(20))).await;
		let mut top = column.element("top").container(|c| c.width(Sizing::fit()).height(Sizing::fit()).flow(flow::row_with_gap(20))).await;
		focusable_tile(&mut top, "feature", None, [640, 200]).await;
		focusable_tile(&mut top, "news", None, [200, 200]).await;
		let mut bottom = column.element("bottom").container(|c| c.width(Sizing::fit()).height(Sizing::fit()).flow(flow::row_with_gap(20))).await;
		for name in ["mail", "calendar", "options", "leagues"] {
			focusable_tile(&mut bottom, name, None, [200, 100]).await;
		}
		std::future::pending::<()>().await;
	});
	eval(&mut engine, Size::new(1000, 400));
	assert_eq!(*engine.ctx(), ["feature"]);

	for (dir, expected) in [
		(Direction::Down, "mail"),
		(Direction::Right, "calendar"),
		(Direction::Right, "options"),
		(Direction::Right, "leagues"),
		(Direction::Up, "news"),
		(Direction::Down, "leagues"),
		(Direction::Left, "options"),
		(Direction::Up, "feature"),
	] {
		assert_eq!(moved(&mut engine, dir), Some(expected));
	}
}
