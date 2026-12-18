//! Tests of focus, held keys, layers, and modals.

use super::*;

/// Mounts `root`, which counts the Escape presses two elements hear, and presses Escape twice, releasing it between.
pub(super) fn escape_presses(root: impl AsyncFnOnce(&mut EvaluationContext<(u32, u32)>) + 'static) -> (u32, u32) {
	let frame_allocator = bumpalo::Bump::new();
	let mut engine = Engine::with_context((0, 0));
	engine.mount(root);
	for pressed in [false, true, false, true] {
		let _ = engine.evaluate(Size::new(100, 100), &frame_allocator);
		engine.update_key_state(Key::Escape, pressed);
	}
	engine.evaluate(Size::new(100, 100), &frame_allocator);
	*engine.ctx()
}

/// A layer keeps one focused element, so a release leaves it without one; releasing a layer's focus gives keys to
/// the layer under it; and keys go to the highest layer with focus whatever order the requests came in.
#[test]
pub(super) fn keys_reach_the_focused_element_of_the_highest_focused_layer() {
	let one_per_layer = escape_presses(async move |ctx| {
		let mut frame = ctx.element("frame").container(|c| c).await;
		let mut first = frame.element("first").container(|c| c).await;
		let mut second = frame.element("second").container(|c| c).await;
		first.request_focus().await;
		second.request_focus().await;
		first.request_focus().await;
		first.on_key(Key::Escape).await;
		ctx.with(|(first_hits, _)| *first_hits += 1).await;
		first.release_focus().await;
		// The second element lost the focus to the first, so it hears nothing once the first lets it go.
		second.on_key(Key::Escape).await;
		ctx.with(|(_, second_hits)| *second_hits += 1).await;
	});
	assert_eq!(one_per_layer, (1, 0));

	let released_layer = escape_presses(async move |ctx| {
		let mut frame = ctx.element("frame").container(|c| c).await;
		frame
			.element("first")
			.component(async move |ctx| {
				let mut first = ctx.element("button").container(|c| c).await;
				first.request_focus().await;
				first.on_key(Key::Escape).await;
				ctx.with(|(first_hits, _)| *first_hits += 1).await;
			})
			.await;
		frame
			.element("second")
			.component(async move |ctx| {
				let mut second = ctx.element("button").container(|c| c.depth(Depth::absolute(1))).await;
				second.request_focus().await;
				second.release_focus().await;
				second.on_key(Key::Escape).await;
				ctx.with(|(_, second_hits)| *second_hits += 1).await;
			})
			.await;
	});
	assert_eq!(released_layer, (1, 0));

	let highest = escape_presses(async move |ctx| {
		let mut modal = ctx.element("modal").container(|c| c.depth(Depth::absolute(1))).await;
		let mut base = ctx.element("base").container(|c| c).await;
		modal.request_focus().await;
		// The base layer takes focus after the modal, but the modal paints above it and keeps the keys.
		base.request_focus().await;
		let mut modal_key = modal.on_key(Key::Escape);
		let mut base_key = base.on_key(Key::Escape);
		utils::r#async::select! {
			_ = modal_key => ctx.with(|(modal_hits, _)| *modal_hits += 1).await,
			_ = base_key => ctx.with(|(_, base_hits)| *base_hits += 1).await,
		}
	});
	assert_eq!(highest, (1, 0));
}

/// A press elsewhere in a layer takes its focus and a press on the holder keeps it, and a press on another layer or on
/// nothing takes only that layer's focus.
#[test]
pub(super) fn a_press_takes_only_its_own_layers_focus_unless_it_lands_on_the_holder() {
	let frame_allocator = bumpalo::Bump::new();
	let mut engine = Engine::with_context(Vec::<bool>::new());

	engine.mount(async move |ctx| {
		let mut well = ctx
			.element("well")
			.container(|c| c.size(Sizing::pixels(50)).hit_testable(true))
			.await;
		let _elsewhere = ctx
			.element("elsewhere")
			.container(|c| c.size(Sizing::pixels(40)).absolute_position(60, 60).hit_testable(true))
			.await;
		let mut input = well.element("input").text_field("", |t| t).await;
		input.request_focus().await;
		let mut known = true;
		loop {
			known = input.focus_change(known).await;
			ctx.with(move |changes: &mut Vec<bool>| changes.push(known)).await;
		}
	});

	let size = Size::new(100, 100);
	let _ = engine.evaluate(size, &frame_allocator);
	// Presses at layout units in the 100 by 100 window, which the cursor takes in normalized window coordinates.
	let press = |engine: &mut Engine<Vec<bool>>, x: f32, y: f32| {
		engine.pointer_pressed(UiPoint::new(x / 50.0 - 1.0, 1.0 - y / 50.0));
		engine.pointer_released(UiPoint::new(x / 50.0 - 1.0, 1.0 - y / 50.0));
		let _ = engine.evaluate(size, &frame_allocator);
		let _ = engine.evaluate(size, &frame_allocator);
	};

	press(&mut engine, 40.0, 40.0);
	assert!(
		engine.ctx().is_empty(),
		"a press on the well that holds the field keeps its focus"
	);
	press(&mut engine, 70.0, 70.0);
	assert_eq!(*engine.ctx(), [false], "a press elsewhere in the layer takes it");

	let mut engine = Engine::with_context((true, true));

	engine.mount(async move |ctx| {
		let mut base = ctx.element("base").container(|c| c.size(Sizing::pixels(10))).await;
		let mut modal = ctx
			.element("modal")
			.container(|c| c.size(Sizing::pixels(50)).depth(Depth::absolute(1)))
			.await;
		let mut field = modal.element("field").container(|c| c.size(Sizing::pixels(10))).await;
		let _button = modal
			.element("button")
			.container(|c| c.size(Sizing::pixels(20)).absolute_position(20, 20).hit_testable(true))
			.await;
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

	let _ = engine.evaluate(size, &frame_allocator);
	// The cursor takes normalized window coordinates: (30, 30) and (80, 80) in the 100 by 100 window.
	engine.pointer_pressed(UiPoint::new(-0.4, 0.4));
	engine.pointer_released(UiPoint::new(-0.4, 0.4));
	let _ = engine.evaluate(size, &frame_allocator);
	assert_eq!(
		*engine.ctx(),
		(true, false),
		"a press on a button in the modal takes only the modal's focus"
	);
	let _ = engine.evaluate(size, &frame_allocator);
	engine.pointer_pressed(UiPoint::new(0.6, -0.6));
	engine.pointer_released(UiPoint::new(0.6, -0.6));
	let _ = engine.evaluate(size, &frame_allocator);
	assert_eq!(*engine.ctx(), (false, false), "a press on nothing takes the base layer's");
}

/// An awaited modal blocks its caller until its component returns a value, and removing a focused mounted modal gives
/// the keys back to the element focused before it.
#[test]
pub(super) fn a_mounted_modal_blocks_its_caller_and_gives_focus_back_when_removed() {
	let frame_allocator = bumpalo::Bump::new();
	let mut engine = Engine::with_context(None);

	engine.mount(async move |ctx| {
		let mut frame = ctx.element("frame").container(|c| c).await;
		let value = frame
			.element("modal")
			.mount(async move |ctx| {
				let mut button = ctx.element("button").container(|c| c.hit_testable(true)).await;
				button.on(Events::Actuated).await;
				42
			})
			.await;
		let value = Some(value);
		ctx.with(|result| *result = value).await;
	});

	let first = engine.evaluate(Size::new(100, 100), &frame_allocator);

	assert_eq!(first.elements.len(), 2);
	assert_eq!(*engine.ctx(), None);

	engine.pointer_pressed(UiPoint::zero());
	engine.pointer_released(UiPoint::zero());
	engine.evaluate(Size::new(100, 100), &frame_allocator);

	assert_eq!(*engine.ctx(), Some(42));

	let mut engine = Engine::with_context(0);

	engine.mount(async move |ctx| {
		let mut frame = ctx.element("frame").container(|c| c).await;
		frame
			.element("background")
			.component(async move |ctx| {
				let mut background = ctx.element("button").container(|c| c).await;
				background.request_focus().await;
				background.on_key(Key::Escape).await;
				ctx.with(|background_hits| *background_hits += 1).await;
			})
			.await;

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

	let first = engine.evaluate(Size::new(100, 100), &frame_allocator);

	assert_eq!(first.elements.len(), 3);

	let second = engine.evaluate(Size::new(100, 100), &frame_allocator);

	assert_eq!(second.elements.len(), 2);

	engine.update_key_state(Key::Escape, true);
	engine.evaluate(Size::new(100, 100), &frame_allocator);

	assert_eq!(*engine.ctx(), 1);
}

#[test]
pub(super) fn render_orders_elements_by_resolved_depth() {
	let frame_allocator = bumpalo::Bump::new();
	let mut engine = Engine::new();

	engine.mount(async move |ctx| {
		let mut frame = ctx.element("frame").container(|c| c.clip(false)).await;
		let mut high = frame.element("high").container(|c| c.depth(10).size(20.into())).await;
		high.element("text").text("high", |t| t).await;
		let mut low = frame.element("low").container(|c| c.size(20.into())).await;
		low.element("text").text("low", |t| t).await;
		frame
			.element("tie")
			.container(|c| c.size(20.into()))
			.await
			.element("text")
			.text("tie", |t| t)
			.await;
		ctx.render().await;
		low.update_container(|c| c.opacity(0.5)).await;
		ctx.render().await;
		high.update_container(|c| c.depth(Depth::relative(0))).await;
	});

	engine.evaluate(Size::new(100, 100), &frame_allocator);
	let render = engine.render();
	let depths = render
		.elements()
		.map(|element| element.placement.position.z())
		.collect::<Vec<_>>();

	// Depth is the rank in the paint order, and each container is followed by its text.
	assert_eq!(depths, vec![0, 1, 3, 5]);
	let ids = render.elements().map(|element| element.placement.id).collect::<Vec<_>>();
	assert_eq!(
		render.texts().map(|element| element.content.as_str()).collect::<Vec<_>>(),
		["low", "tie", "high"]
	);

	engine.evaluate(Size::new(100, 100), &frame_allocator);
	let render = engine.render();
	assert_eq!(render.elements().map(|element| element.placement.id).collect::<Vec<_>>(), ids);
	assert_eq!(
		render.texts().map(|element| element.content.as_str()).collect::<Vec<_>>(),
		["low", "tie", "high"]
	);

	engine.evaluate(Size::new(100, 100), &frame_allocator);
	let render = engine.render();
	assert_eq!(
		render.elements().map(|element| element.placement.id).collect::<Vec<_>>(),
		[ids[0], ids[3], ids[1], ids[2]]
	);
	assert_eq!(
		render.texts().map(|element| element.content.as_str()).collect::<Vec<_>>(),
		["high", "low", "tie"]
	);
}

/// Mounts a focusable container named `name` at `[x, y, width, height]` under `parent`, which appends its name to the
/// context each time it gains focus.
async fn focusable_tile(
	parent: &mut EvaluationContext<Vec<&'static str>>,
	name: &'static str,
	[x, y, width, height]: [u32; 4],
) {
	parent
		.element(name)
		.component(async move |ctx| {
			let tile = ctx
				.element("tile")
				.container(|c| {
					c.absolute_position(x, y)
						.width(Sizing::pixels(width))
						.height(Sizing::pixels(height))
						.focusable(true)
				})
				.await;
			loop {
				tile.focus_change(false).await;
				ctx.with(move |log: &mut Vec<&'static str>| log.push(name)).await;
				tile.focus_change(true).await;
			}
		})
		.await;
}

/// Queues `direction` and evaluates, then returns the element that last gained focus.
fn moved(
	engine: &mut Engine<Vec<&'static str>>,
	direction: Direction,
	frame_allocator: &bumpalo::Bump,
) -> Option<&'static str> {
	engine.move_focus(direction);
	let _ = engine.evaluate(Size::new(1000, 400), frame_allocator);
	engine.ctx().last().copied()
}

/// Kept focus starts on the first focusable container; each move goes to the nearest focusable container in line
/// with the focused one, skips containers that aren't focusable, and stays put when nothing lies that way.
#[test]
pub(super) fn directional_moves_go_to_the_nearest_focusable_container_in_line() {
	let frame_allocator = bumpalo::Bump::new();
	let mut engine = Engine::with_context(Vec::<&'static str>::new());
	engine.mount(async move |ctx| {
		let mut frame = ctx.element("frame").container(|c| c).await;
		focusable_tile(&mut frame, "feature", [0, 0, 400, 200]).await;
		focusable_tile(&mut frame, "news", [420, 0, 400, 200]).await;
		// Straight below the feature's middle, nearer than any tile, but not focusable.
		let _label = frame
			.element("label")
			.container(|c| {
				c.absolute_position(140, 205)
					.width(Sizing::pixels(120))
					.height(Sizing::pixels(10))
			})
			.await;
		focusable_tile(&mut frame, "mail", [0, 220, 120, 80]).await;
		focusable_tile(&mut frame, "calendar", [140, 220, 120, 80]).await;
		focusable_tile(&mut frame, "options", [280, 220, 120, 80]).await;
		focusable_tile(&mut frame, "leagues", [420, 220, 120, 80]).await;
		std::future::pending::<()>().await;
	});
	let _ = engine.evaluate(Size::new(1000, 400), &frame_allocator);

	assert_eq!(engine.ctx().last().copied(), Some("feature"), "kept focus: the first");
	assert_eq!(
		moved(&mut engine, Direction::Down, &frame_allocator),
		Some("calendar"),
		"the tile under the middle"
	);
	assert_eq!(moved(&mut engine, Direction::Right, &frame_allocator), Some("options"));
	assert_eq!(moved(&mut engine, Direction::Right, &frame_allocator), Some("leagues"));
	assert_eq!(
		moved(&mut engine, Direction::Up, &frame_allocator),
		Some("news"),
		"the card in the tile's beam"
	);
	assert_eq!(moved(&mut engine, Direction::Left, &frame_allocator), Some("feature"));
	let before = engine.ctx().len();
	moved(&mut engine, Direction::Up, &frame_allocator);
	assert_eq!(engine.ctx().len(), before, "nothing above: focus stays");
}

/// A move that leaves focus where it is tells the focused element's ancestors once per move, while a move that goes
/// somewhere doesn't.
#[test]
pub(super) fn a_move_with_nowhere_to_go_sends_focus_blocked_up_the_tree() {
	let frame_allocator = bumpalo::Bump::new();
	let mut engine = Engine::with_context(Vec::<&'static str>::new());
	engine.mount(async move |ctx| {
		let mut frame = ctx.element("frame").container(|c| c).await;
		focusable_tile(&mut frame, "feature", [0, 0, 400, 200]).await;
		focusable_tile(&mut frame, "news", [420, 0, 400, 200]).await;
		loop {
			frame.on(Events::FocusBlocked).await;
			ctx.with(|log: &mut Vec<&'static str>| log.push("blocked")).await;
		}
	});
	let _ = engine.evaluate(Size::new(1000, 400), &frame_allocator);

	assert_eq!(engine.ctx().last().copied(), Some("feature"));
	assert_eq!(
		moved(&mut engine, Direction::Up, &frame_allocator),
		Some("blocked"),
		"nothing above"
	);
	assert_eq!(
		moved(&mut engine, Direction::Right, &frame_allocator),
		Some("news"),
		"a move that lands"
	);
	engine.move_focus(Direction::Right);
	engine.move_focus(Direction::Right);
	let _ = engine.evaluate(Size::new(1000, 400), &frame_allocator);
	assert_eq!(
		engine.ctx()[engine.ctx().len() - 2..],
		["blocked", "blocked"],
		"one event per blocked move"
	);
}

/// Moves stay inside the focused element's layer, which keys reach: the frontmost one with a focused element.
#[test]
pub(super) fn directional_moves_stay_in_the_focused_layer() {
	let frame_allocator = bumpalo::Bump::new();
	let mut engine = Engine::with_context(Vec::<&'static str>::new());
	engine.mount(async move |ctx| {
		let mut frame = ctx.element("frame").container(|c| c).await;
		focusable_tile(&mut frame, "play", [0, 0, 100, 100]).await;
		focusable_tile(&mut frame, "quit", [300, 0, 100, 100]).await;
		let mut modal = frame
			.element("modal")
			.container(|c| {
				c.absolute_position(0, 0)
					.width(Sizing::pixels(1000))
					.height(Sizing::pixels(400))
					.depth(Depth::absolute(1))
			})
			.await;
		focusable_tile(&mut modal, "confirm", [120, 200, 100, 50]).await;
		focusable_tile(&mut modal, "cancel", [250, 200, 100, 50]).await;
		std::future::pending::<()>().await;
	});
	let _ = engine.evaluate(Size::new(1000, 400), &frame_allocator);

	assert_eq!(engine.ctx().as_slice(), ["play", "confirm"], "kept focus: each layer's first");
	assert_eq!(moved(&mut engine, Direction::Right, &frame_allocator), Some("cancel"));
	let before = engine.ctx().len();
	moved(&mut engine, Direction::Up, &frame_allocator);
	assert_eq!(engine.ctx().len(), before, "the base layer's tiles above are out of reach");
	assert_eq!(moved(&mut engine, Direction::Left, &frame_allocator), Some("confirm"));
}

/// Mounts a focusable tile that logs its name each time it's actuated.
async fn actuated_tile(parent: &mut EvaluationContext<Vec<&'static str>>, name: &'static str, x: u32) {
	parent
		.element(name)
		.component(async move |ctx| {
			let mut tile = ctx
				.element("tile")
				.container(|c| {
					c.absolute_position(x, 0)
						.width(Sizing::pixels(100))
						.height(Sizing::pixels(100))
						.focusable(true)
				})
				.await;
			loop {
				tile.on(Events::Actuated).await;
				ctx.with(move |log: &mut Vec<&'static str>| log.push(name)).await;
			}
		})
		.await;
}

/// An Enter release actuates the element its press found focused, once however often the key repeats, whether both
/// arrive in one evaluation or the press is held across several; it actuates nothing when focus moved while held,
/// without a press, or after a cancel.
#[test]
pub(super) fn enter_actuates_the_element_focused_from_press_to_release() {
	let frame_allocator = bumpalo::Bump::new();
	let mut engine = Engine::with_context(Vec::<&'static str>::new());
	engine.mount(async move |ctx| {
		let mut frame = ctx.element("frame").container(|c| c).await;
		actuated_tile(&mut frame, "left", 0).await;
		actuated_tile(&mut frame, "right", 200).await;
	});
	let size = Size::new(400, 100);
	let evaluate = |engine: &mut Engine<Vec<&'static str>>| {
		let _ = engine.evaluate(size, &frame_allocator);
		engine.ctx().clone()
	};
	// Kept focus starts on the left tile.
	evaluate(&mut engine);

	// A press, a repeat, and the release in one evaluation actuate the focused tile once.
	engine.update_key_state(Key::Enter, true);
	engine.repeat_key(Key::Enter);
	engine.update_key_state(Key::Enter, false);
	assert_eq!(evaluate(&mut engine), ["left"]);

	// Focus moving while Enter is held cancels the actuation. Moves route before accepts in one evaluation, so the
	// press routes first.
	engine.update_key_state(Key::Enter, true);
	evaluate(&mut engine);
	engine.move_focus(Direction::Right);
	evaluate(&mut engine);
	engine.update_key_state(Key::Enter, false);
	assert_eq!(evaluate(&mut engine), ["left"]);

	// A release without a press does nothing; a press held across evaluations actuates on its release.
	engine.update_key_state(Key::Enter, false);
	evaluate(&mut engine);
	engine.update_key_state(Key::Enter, true);
	evaluate(&mut engine);
	engine.update_key_state(Key::Enter, false);
	assert_eq!(evaluate(&mut engine), ["left", "right"]);

	// A cancel drops a held Enter.
	engine.update_key_state(Key::Enter, true);
	evaluate(&mut engine);
	engine.cancel();
	engine.update_key_state(Key::Enter, false);
	assert_eq!(evaluate(&mut engine), ["left", "right"]);
}

/// Mounts a focusable, hit-testable 60 by 60 container named `name` at `x` under `parent`, which a press can drag when
/// `draggable` is on, and which appends `marks.0` to the context each time it's pressed and `marks.1` each time it
/// lets go.
async fn pressed_tile(
	parent: &mut EvaluationContext<Vec<&'static str>>,
	name: &'static str,
	x: u32,
	draggable: bool,
	marks: (&'static str, &'static str),
) {
	parent
		.element(name)
		.component(async move |ctx| {
			let tile = ctx
				.element("tile")
				.container(|c| {
					c.absolute_position(x, 0)
						.size(60.into())
						.hit_testable(true)
						.focusable(true)
						.draggable(draggable)
				})
				.await;
			let mut pressed = false;
			loop {
				pressed = tile.press_change(pressed).await;
				let mark = if pressed { marks.0 } else { marks.1 };
				ctx.with(move |log: &mut Vec<&'static str>| log.push(mark)).await;
			}
		})
		.await;
}

/// An element is pressed while a release would actuate it: by Enter while it keeps the focus, and by the pointer
/// while it's over the element short of a drag. The state lets go however the press ends and comes back when the
/// focus or the pointer does.
#[test]
pub(super) fn an_element_is_pressed_while_a_release_would_actuate_it() {
	let frame_allocator = bumpalo::Bump::new();
	let mut engine = Engine::with_context(Vec::<&'static str>::new());
	engine.mount(async move |ctx| {
		let mut frame = ctx.element("frame").container(|c| c).await;
		pressed_tile(&mut frame, "left", 0, true, ("left+", "left-")).await;
		pressed_tile(&mut frame, "right", 64, false, ("right+", "right-")).await;
	});
	let step = |engine: &mut Engine<Vec<&'static str>>| {
		let _ = engine.evaluate(Size::new(128, 128), &frame_allocator);
		std::mem::take(engine.ctx_mut())
	};
	// Kept focus starts on the left tile.
	assert!(step(&mut engine).is_empty());

	// Enter presses the focused tile until its release.
	engine.update_key_state(Key::Enter, true);
	assert_eq!(step(&mut engine), ["left+"]);
	engine.update_key_state(Key::Enter, false);
	assert_eq!(step(&mut engine), ["left-"]);

	// Focus moving away lets go, and coming back while Enter is held presses again.
	engine.update_key_state(Key::Enter, true);
	assert_eq!(step(&mut engine), ["left+"]);
	engine.move_focus(Direction::Right);
	assert_eq!(step(&mut engine), ["left-"], "the right tile was never pressed");
	engine.move_focus(Direction::Left);
	assert_eq!(step(&mut engine), ["left+"]);
	engine.cancel();
	assert_eq!(step(&mut engine), ["left-"], "a cancel lets go");
	engine.update_key_state(Key::Enter, false);

	// The pointer presses the tile under it, lets go while it's off the tile short of a drag, and presses again on
	// its return.
	engine.pointer_pressed(window(57.0, 30.0));
	assert_eq!(step(&mut engine), ["left+"]);
	engine.pointer_moved(window(62.0, 30.0));
	assert_eq!(step(&mut engine), ["left-"]);
	engine.pointer_moved(window(57.0, 30.0));
	assert_eq!(step(&mut engine), ["left+"]);
	engine.pointer_released(window(57.0, 30.0));
	assert_eq!(step(&mut engine), ["left-"]);

	// A drag of a draggable tile lets go for good, even over the tile.
	engine.pointer_pressed(window(30.0, 30.0));
	assert_eq!(step(&mut engine), ["left+"]);
	engine.pointer_moved(window(30.0, 50.0));
	assert_eq!(step(&mut engine), ["left-"]);
	engine.pointer_moved(window(30.0, 30.0));
	assert!(step(&mut engine).is_empty());
	engine.pointer_released(window(30.0, 30.0));

	// A tile that can't be dragged stays pressed however far the pointer moves over it.
	engine.pointer_pressed(window(90.0, 5.0));
	assert_eq!(step(&mut engine), ["right+"]);
	engine.pointer_moved(window(90.0, 55.0));
	assert!(step(&mut engine).is_empty());
	engine.pointer_released(window(90.0, 55.0));
	assert_eq!(step(&mut engine), ["right-"]);

	// A press and release between two evaluations never shows as pressed.
	engine.pointer_pressed(window(90.0, 30.0));
	engine.pointer_released(window(90.0, 30.0));
	assert!(step(&mut engine).is_empty());
}

/// What a [`keyed_tile`] does when it hears Escape, which reaches it only while it's focused.
#[derive(Clone, Copy)]
enum OnEscape {
	/// Removes the tile.
	Remove,
	/// Turns its focusable flag off.
	Unfocusable,
}

/// Mounts a focusable container named `name` at `[x, y, width, height]` under `parent`, which appends its name to the
/// context each time it gains focus, and does `on_escape` once when it hears Escape.
async fn keyed_tile(
	parent: &mut EvaluationContext<Vec<&'static str>>,
	name: &'static str,
	[x, y, width, height]: [u32; 4],
	on_escape: OnEscape,
) {
	parent
		.element(name)
		.component(async move |ctx| {
			let mut tile = ctx
				.element("tile")
				.container(|c| {
					c.absolute_position(x, y)
						.width(Sizing::pixels(width))
						.height(Sizing::pixels(height))
						.focusable(true)
						.hit_testable(true)
				})
				.await;
			let mut focused = false;
			loop {
				utils::r#async::select! {
					now = tile.focus_change(focused) => {
						focused = now;
						if now {
							ctx.with(move |log: &mut Vec<&'static str>| log.push(name)).await;
						}
					},
					_ = tile.on_key(Key::Escape) => match on_escape {
						OnEscape::Remove => {
							tile.remove().await;
							std::future::pending::<()>().await;
						}
						OnEscape::Unfocusable => tile.update_container(|c| c.focusable(false)).await,
					},
				}
			}
		})
		.await;
}

/// Presses and releases Escape, then evaluates twice, so the tile that heard it acts and the engine answers it.
fn escape(engine: &mut Engine<Vec<&'static str>>, frame_allocator: &bumpalo::Bump) {
	engine.update_key_state(Key::Escape, true);
	engine.update_key_state(Key::Escape, false);
	let _ = engine.evaluate(Size::new(1000, 400), frame_allocator);
	let _ = engine.evaluate(Size::new(1000, 400), frame_allocator);
}

/// A layer with focusable containers starts on the first, and a focused container that's removed or stops being
/// focusable hands focus to the focusable container nearest where it was.
#[test]
pub(super) fn kept_focus_hands_focus_to_the_nearest_focusable_container() {
	let frame_allocator = bumpalo::Bump::new();
	let mut engine = Engine::with_context(Vec::<&'static str>::new());
	engine.mount(async move |ctx| {
		let mut frame = ctx.element("frame").container(|c| c).await;
		keyed_tile(&mut frame, "first", [0, 0, 100, 100], OnEscape::Remove).await;
		keyed_tile(&mut frame, "second", [400, 0, 100, 100], OnEscape::Unfocusable).await;
		keyed_tile(&mut frame, "third", [560, 0, 100, 100], OnEscape::Remove).await;
		std::future::pending::<()>().await;
	});
	let _ = engine.evaluate(Size::new(1000, 400), &frame_allocator);
	assert_eq!(*engine.ctx(), ["first"], "the first in layout order");

	engine.move_focus(Direction::Right);
	let _ = engine.evaluate(Size::new(1000, 400), &frame_allocator);
	assert_eq!(engine.ctx().last().copied(), Some("second"));

	// The second stops being focusable; the third is nearer to it than the first.
	escape(&mut engine, &frame_allocator);
	assert_eq!(engine.ctx().last().copied(), Some("third"));

	// The third is removed, and the first is the only focusable container left.
	escape(&mut engine, &frame_allocator);
	assert_eq!(engine.ctx().last().copied(), Some("first"));
}

/// A press on empty space or another surface keeps a focusable container's focus, so a gamepad still has something to
/// move from after a click.
#[test]
pub(super) fn a_press_keeps_a_focusable_containers_focus() {
	let frame_allocator = bumpalo::Bump::new();
	let mut engine = Engine::with_context(Vec::<&'static str>::new());
	engine.mount(async move |ctx| {
		let mut frame = ctx.element("frame").container(|c| c).await;
		focusable_tile(&mut frame, "tile", [0, 0, 100, 100]).await;
		let _other = frame
			.element("other")
			.container(|c| c.absolute_position(300, 0).size(Sizing::pixels(100)).hit_testable(true))
			.await;
		std::future::pending::<()>().await;
	});
	let size = Size::new(1000, 400);
	let _ = engine.evaluate(size, &frame_allocator);
	for (x, y) in [(350.0, 50.0), (700.0, 300.0)] {
		let point = UiPoint::new(x / 500.0 - 1.0, 1.0 - y / 200.0);
		engine.pointer_pressed(point);
		engine.pointer_released(point);
		let _ = engine.evaluate(size, &frame_allocator);
		let _ = engine.evaluate(size, &frame_allocator);
	}
	assert_eq!(*engine.ctx(), ["tile"], "focus never left, so it was never gained again");
}

/// Mounts a focusable container named `name`, `width` by `height`, that a flow places under `parent`, which appends
/// its name to the context each time it gains focus.
async fn flowed_tile(parent: &mut EvaluationContext<Vec<&'static str>>, name: &'static str, width: u32, height: u32) {
	parent
		.element(name)
		.component(async move |ctx| {
			let tile = ctx
				.element("tile")
				.container(|c| c.width(Sizing::pixels(width)).height(Sizing::pixels(height)).focusable(true))
				.await;
			loop {
				tile.focus_change(false).await;
				ctx.with(move |log: &mut Vec<&'static str>| log.push(name)).await;
				tile.focus_change(true).await;
			}
		})
		.await;
}

/// A move that leaves a row enters the next row at its first tile in line with the focused one, whatever lies straight
/// ahead, and a move inside a row goes to its neighbour.
#[test]
pub(super) fn a_move_into_another_row_enters_it_at_its_first_tile_in_line() {
	let frame_allocator = bumpalo::Bump::new();
	let mut engine = Engine::with_context(Vec::<&'static str>::new());
	engine.mount(async move |ctx| {
		let mut column = ctx
			.element("column")
			.container(|c| c.flow(crate::ui::flow::column_with_gap(20)))
			.await;
		let mut top = column
			.element("top")
			.container(|c| {
				c.width(Sizing::fit())
					.height(Sizing::fit())
					.flow(crate::ui::flow::row_with_gap(20))
			})
			.await;
		// The feature's middle is straight above the calendar, and the news is straight above the leagues.
		flowed_tile(&mut top, "feature", 640, 200).await;
		flowed_tile(&mut top, "news", 200, 200).await;
		let mut bottom = column
			.element("bottom")
			.container(|c| {
				c.width(Sizing::fit())
					.height(Sizing::fit())
					.flow(crate::ui::flow::row_with_gap(20))
			})
			.await;
		for name in ["mail", "calendar", "options", "leagues"] {
			flowed_tile(&mut bottom, name, 200, 100).await;
		}
		std::future::pending::<()>().await;
	});
	let _ = engine.evaluate(Size::new(1000, 400), &frame_allocator);
	assert_eq!(*engine.ctx(), ["feature"], "kept focus: the first");

	assert_eq!(
		moved(&mut engine, Direction::Down, &frame_allocator),
		Some("mail"),
		"the next row's first tile, not the one under the feature's middle"
	);
	assert_eq!(moved(&mut engine, Direction::Right, &frame_allocator), Some("calendar"));
	assert_eq!(moved(&mut engine, Direction::Right, &frame_allocator), Some("options"));
	assert_eq!(moved(&mut engine, Direction::Right, &frame_allocator), Some("leagues"));
	assert_eq!(
		moved(&mut engine, Direction::Up, &frame_allocator),
		Some("news"),
		"the row above's tile in line with the leagues"
	);
	assert_eq!(moved(&mut engine, Direction::Down, &frame_allocator), Some("leagues"));
	assert_eq!(moved(&mut engine, Direction::Left, &frame_allocator), Some("options"));
	assert_eq!(
		moved(&mut engine, Direction::Up, &frame_allocator),
		Some("feature"),
		"the options sit under the feature's right end"
	);
}
