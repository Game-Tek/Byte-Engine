//! Tests of hover, pointer shapes, event waits, and hit testing along curves.

use super::*;

/// An event that fires while its component is not awaiting it is discarded, even when that component
/// awaited the same event before and dropped the wait, as a losing `select!` branch does.
#[test]
pub(super) fn dropping_an_event_wait_discards_events_until_the_next_wait() {
	let allocator = bumpalo::Bump::new();
	let mut engine = Engine::with_context(std::vec::Vec::new());
	engine.mount(async move |ctx| {
		let mut root = ctx.element("root").container(|c| c).await;
		let mut target = root
			.element("target")
			.container(|c| c.absolute_position(0, 0).size(50.into()).hit_testable(true))
			.await;
		// Wait for one click, start and abandon a second wait, then look away for frames.
		let _ = target.on(Events::Actuated).await;
		ctx.with(|log| log.push("first")).await;
		let mut abandoned = target.on(Events::Actuated);
		let unexpected = utils::r#async::select! {
			_ = abandoned => true,
			_ = ctx.render() => false,
		};
		if unexpected {
			ctx.with(|log| log.push("unexpected")).await;
		}
		// Nothing polls the second wait again, so it's abandoned here.
		for _ in 0..3 {
			ctx.render().await;
		}
		let _ = target.on(Events::Actuated).await;
		ctx.with(|log| log.push("second")).await;
	});
	let frame = |engine: &mut Engine<std::vec::Vec<&'static str>>, click: bool| {
		engine.pointer_moved(UiPoint::new(-0.5, 0.5));
		if click {
			engine.pointer_pressed(UiPoint::new(-0.5, 0.5));
			engine.pointer_released(UiPoint::new(-0.5, 0.5));
		}
		engine.evaluate(Size::new(100, 100), &allocator);
	};
	frame(&mut engine, false);
	frame(&mut engine, true);
	assert_eq!(*engine.ctx(), vec!["first"]);
	// The abandoned wait ends this frame; clicks during the look-away frames must not replay later.
	frame(&mut engine, false);
	frame(&mut engine, true);
	frame(&mut engine, true);
	frame(&mut engine, false);
	frame(&mut engine, false);
	assert_eq!(*engine.ctx(), vec!["first"], "a click fired while no wait was live was kept");
	frame(&mut engine, true);
	assert_eq!(*engine.ctx(), vec!["first", "second"]);
}

/// While a source is held, the pointer still enters and leaves other surfaces, including ones that
/// appear or move under it during the gesture, as a menu opened by the press does. A sector that
/// grows open frame by frame is hit as it is now, not as it was when the element was placed.
#[test]
pub(super) fn hover_follows_the_pointer_while_a_source_is_held() {
	for (hold, sector) in [(false, false), (false, true), (true, false), (true, true)] {
		held_hover_probe(hold, sector);
	}
}

pub(super) fn held_hover_probe(hold: bool, sector: bool) {
	let allocator = bumpalo::Bump::new();
	let mut engine = Engine::with_context(HoverLog::default());
	engine.mount(async move |ctx| {
		let mut root = ctx.element("root").container(|c| c).await;
		let mut source = root
			.element("source")
			.container(|c| c.absolute_position(0, 0).size(20.into()).hit_testable(true))
			.await;
		// A dial parked out of the way until the press moves it under the pointer's path, holding a
		// sector petal that grows open over the frames after the press.
		let mut dial = root
			.element("dial")
			.container(|c| {
				c.depth(Depth::absolute(3))
					.absolute_position(500, 500)
					.size(100.into())
					.clip(false)
			})
			.await;
		let mut target = dial
			.element("target")
			.container(|target| {
				if sector {
					target
						.absolute_position(0, 0)
						.size(100.into())
						.clip(false)
						.hit_testable(true)
						.sector(crate::ui::Sector::new(0.0, 0.0, 0.3))
				} else {
					target
						.absolute_position(50, 50)
						.size(50.into())
						.clip(false)
						.hit_testable(true)
				}
			})
			.await;
		if hold {
			let _ = source.on(Events::Grabbed).await;
		} else {
			let _ = source.on(Events::Actuated).await;
		}
		dial.update_container(|c| c.position((0, 0))).await;
		let mut step = 0;
		loop {
			let event = utils::r#async::select! {
				event = target.on(Events::PointerEntered) => Some(event.kind),
				event = target.on(Events::PointerExited) => Some(event.kind),
				_ = ctx.render() => None,
			};
			match event {
				Some(kind) => ctx.with(|log| log.push(("target", kind))).await,
				None if sector && step < 4 => {
					step += 1;
					let sweep = std::f32::consts::FRAC_PI_2 * step as f32 / 4.0;
					target
						.update_container(|c| {
							c.sector(Some(crate::ui::Sector::new(
								std::f32::consts::FRAC_PI_4 - sweep * 0.5,
								sweep,
								0.3,
							)))
						})
						.await;
				}
				None => {}
			}
		}
	});
	let window = |x: f32, y: f32| UiPoint::new(x / 50.0 - 1.0, 1.0 - y / 50.0);
	let frame = |engine: &mut Engine<HoverLog>, position: UiPoint| {
		engine.pointer_moved(position);
		for _ in 0..2 {
			engine.evaluate(Size::new(100, 100), &allocator);
			let _ = engine.render();
		}
		std::mem::take(engine.ctx_mut())
	};
	frame(&mut engine, window(10.0, 10.0));
	if hold {
		assert!(engine.pointer_pressed(window(10.0, 10.0)), "the source is under the press");
	} else {
		engine.pointer_pressed(window(10.0, 10.0));
		engine.pointer_released(window(10.0, 10.0));
	}
	for _ in 0..4 {
		frame(&mut engine, window(10.0, 10.0));
	}
	// The petal sweeps the lower-right quadrant of the dial centered at (50, 50).
	assert_eq!(
		frame(&mut engine, window(80.0, 80.0)),
		vec![("target", Events::PointerEntered)],
		"the held pointer entered the petal that opened under it"
	);
	assert_eq!(
		frame(&mut engine, window(20.0, 80.0)),
		vec![("target", Events::PointerExited)],
		"the held pointer left the petal"
	);
}

#[test]
pub(super) fn pointer_enter_and_exit_follow_the_hovered_surface_and_its_ancestors() {
	let allocator = bumpalo::Bump::new();
	let mut engine = Engine::with_context(HoverLog::default());
	engine.mount(async move |ctx| {
		let mut root = ctx.element("root").container(|c| c).await;
		let mut panel = root
			.element("panel")
			.container(|c| c.absolute_position(0, 0).width(100.into()).height(50.into()).flow(flow::row))
			.await;
		hover_log(&mut panel, "panel").await;
		let mut left = panel
			.element("left")
			.container(|c| c.size(50.into()).hit_testable(true))
			.await;
		hover_log(&mut left, "left").await;
		let mut right = panel
			.element("right")
			.container(|c| c.size(50.into()).hit_testable(true))
			.await;
		hover_log(&mut right, "right").await;
	});
	let window = |x: f32, y: f32| UiPoint::new(x / 50.0 - 1.0, 1.0 - y / 50.0);
	let mut frame = |position: UiPoint| {
		engine.pointer_moved(position);
		let _ = engine.evaluate(Size::new(100, 100), &allocator);
		engine.evaluate(Size::new(100, 100), &allocator);
		std::mem::take(engine.ctx_mut())
	};

	// The first frames only register the waiters.
	frame(window(200.0, 200.0));
	assert_eq!(
		frame(window(10.0, 10.0)),
		vec![("left", Events::PointerEntered), ("panel", Events::PointerEntered)]
	);
	// Moving between siblings leaves the shared ancestor alone.
	assert_eq!(
		frame(window(60.0, 10.0)),
		vec![("left", Events::PointerExited), ("right", Events::PointerEntered)]
	);
	assert_eq!(frame(window(60.0, 20.0)), vec![], "Motion inside a surface produced events.");
	assert_eq!(
		frame(window(200.0, 200.0)),
		vec![("right", Events::PointerExited), ("panel", Events::PointerExited)]
	);
}

/// The pointer shape comes from the hovered surface or its nearest ancestor that asks for one, and a held source
/// keeps its shape beyond its bounds until the release.
#[test]
pub(super) fn the_pointer_shape_comes_from_the_hovered_surface_or_its_nearest_ancestor() {
	let allocator = bumpalo::Bump::new();
	let mut engine = Engine::new();
	// A 100 by 50 panel that asks for a hand, holding a splitter that asks for a column arrow and a label that
	// asks for nothing.
	engine.mount(async move |ctx| {
		let mut panel = ctx
			.element("panel")
			.container(|c| {
				c.absolute_position(0, 0)
					.width(100.into())
					.height(50.into())
					.flow(flow::row)
					.pointer(Pointer::Hand)
			})
			.await;
		panel
			.element("splitter")
			.container(|c| c.size(50.into()).hit_testable(true).pointer(Pointer::ResizeColumn))
			.await;
		panel
			.element("label")
			.container(|c| c.size(50.into()).hit_testable(true))
			.await;
		std::future::pending::<()>().await;
	});
	let window = |x: f32, y: f32| UiPoint::new(x / 50.0 - 1.0, 1.0 - y / 50.0);
	let frame = |engine: &mut Engine, position: UiPoint| {
		engine.pointer_moved(position);
		let _ = engine.evaluate(Size::new(100, 100), &allocator);
		engine.take_pointer_change()
	};

	assert_eq!(
		frame(&mut engine, window(200.0, 200.0)),
		None,
		"The default shape counted as a change."
	);
	assert_eq!(frame(&mut engine, window(10.0, 10.0)), Some(Pointer::ResizeColumn));
	assert_eq!(
		frame(&mut engine, window(20.0, 10.0)),
		None,
		"An unchanged shape was reported again."
	);
	assert_eq!(
		frame(&mut engine, window(60.0, 10.0)),
		Some(Pointer::Hand),
		"The label lost its shape."
	);
	assert_eq!(frame(&mut engine, window(200.0, 200.0)), Some(Pointer::Default));

	assert!(engine.pointer_pressed(window(10.0, 10.0)));
	assert_eq!(frame(&mut engine, window(200.0, 200.0)), Some(Pointer::ResizeColumn));
	engine.pointer_released(window(200.0, 200.0));
	let _ = engine.evaluate(Size::new(100, 100), &allocator);
	assert_eq!(engine.take_pointer_change(), Some(Pointer::Default));
}

#[test]
pub(super) fn a_held_source_is_skipped_so_the_surface_beneath_it_is_hovered_and_previewed() {
	let allocator = bumpalo::Bump::new();
	let mut engine = Engine::with_context(HoverLog::default());
	engine.mount(async move |ctx| {
		let mut root = ctx.element("root").container(|c| c).await;
		let mut target = root
			.element("target")
			.container(|c| {
				c.absolute_position(50, 0)
					.width(50.into())
					.height(100.into())
					.hit_testable(true)
			})
			.await;
		hover_log(&mut target, "target").await;
		root.element("card")
			.container(|c| {
				c.absolute_position(0, 0)
					.size(40.into())
					.depth(Depth::absolute(1))
					.hit_testable(true)
			})
			.await;
	});
	let window = |x: f32, y: f32| UiPoint::new(x / 50.0 - 1.0, 1.0 - y / 50.0);
	// Start over the card, which logs nothing, so only the target's events are observed.
	engine.pointer_moved(window(10.0, 10.0));
	let _ = engine.evaluate(Size::new(100, 100), &allocator);
	let card = engine.hit(window(10.0, 10.0)).unwrap();
	let target = engine.hit(window(75.0, 50.0)).unwrap();
	assert!(engine.pointer_pressed(window(10.0, 10.0)));
	// The card stays under the pointer, but the held source is skipped.
	assert!(engine.pointer_moved(window(20.0, 20.0)));
	let _ = engine.evaluate(Size::new(100, 100), &allocator);
	assert_eq!(engine.hovered(), None);
	assert_eq!(engine.drag().unwrap().over, None);
	assert_eq!(engine.drag().unwrap().source, card);

	engine.pointer_moved(window(75.0, 50.0));
	let _ = engine.evaluate(Size::new(100, 100), &allocator);
	engine.evaluate(Size::new(100, 100), &allocator);
	assert_eq!(engine.hovered(), Some(target));
	assert_eq!(engine.drag().unwrap().over, Some(target));
	assert_eq!(std::mem::take(engine.ctx_mut()), vec![("target", Events::PointerEntered)]);
}

#[test]
pub(super) fn anchored_children_keep_negative_positions_through_transforms_and_hits() {
	let allocator = bumpalo::Bump::new();
	let mut engine = Engine::new();
	engine.mount(async move |ctx| {
		let mut root = ctx.element("root").container(|c| c).await;
		let mut canvas = root
			.element("canvas")
			.container(|c| {
				c.absolute_position(0, 0)
					.clip(false)
					.transform(Transform::identity().origin(UiPoint::zero()).translate(-30.0, 0.0))
			})
			.await;
		canvas
			.element("node")
			.container(|c| {
				c.absolute_position(-20, -10)
					.width(80.into())
					.height(40.into())
					.hit_testable(true)
			})
			.await;
	});
	engine.evaluate(Size::new(100, 100), &allocator);
	let render = engine.render();
	let node = render
		.elements()
		.find(|element| element.placement.size == Size::new(80, 40))
		.unwrap();
	assert_eq!((node.placement.position.x(), node.placement.position.y()), (-50.0, -10.0));
	// Only the part inside the viewport can be hit.
	assert!(engine.hit(UiPoint::new(10.0 / 50.0 - 1.0, 1.0 - 10.0 / 50.0)).is_some());
	assert!(engine.hit(UiPoint::new(40.0 / 50.0 - 1.0, 1.0 - 10.0 / 50.0)).is_none());
}

#[test]
pub(super) fn hit_testable_curves_are_found_along_their_stroke_and_scale_with_ancestors() {
	let allocator = bumpalo::Bump::new();
	let mut engine = Engine::new();
	engine.mount(async move |ctx| {
		let mut root = ctx.element("root").container(|c| c).await;
		let mut frame = root
			.element("frame")
			.container(|c| {
				c.absolute_position(0, 0)
					.size(100.into())
					.flow(flow::center)
					.hit_testable(true)
			})
			.await;
		frame
			.element("decorative")
			.curve(|c| c.size(100.into()).line((0.0, 90.0), (100.0, 90.0)))
			.await;
		frame
			.element("wire")
			.curve(|c| c.size(100.into()).line((0.0, 0.0), (100.0, 100.0)).hit_width(8.0))
			.await;
		let mut zoomed = root
			.element("zoomed")
			.container(|c| {
				c.absolute_position(100, 0)
					.size(50.into())
					.clip(false)
					.transform(Transform::identity().origin(UiPoint::zero()).scale(2.0))
			})
			.await;
		zoomed
			.element("wire")
			.curve(|c| c.size(50.into()).line((0.0, 50.0), (50.0, 0.0)).hit_width(4.0))
			.await;
	});
	let window = |x: f32, y: f32| UiPoint::new(x / 100.0 - 1.0, 1.0 - y / 100.0);
	engine.evaluate(Size::new(200, 200), &allocator);
	let frame = engine.hit(window(90.0, 10.0)).unwrap();
	let wire = engine.hit(window(50.0, 50.0)).unwrap();
	assert_ne!(wire, frame, "The wire was not hit on its stroke.");
	assert_eq!(
		engine.hit(window(50.0, 53.0)),
		Some(wire),
		"A point within the hit width missed."
	);
	assert_eq!(
		engine.hit(window(50.0, 58.0)),
		Some(frame),
		"A point beyond the hit width hit the wire."
	);
	assert_eq!(
		engine.hit(window(50.0, 90.0)),
		Some(frame),
		"A curve without a hit width was hit."
	);

	// The zoomed wire runs from (100, 100) to (200, 0) in layout units.
	let zoomed = engine.hit(window(150.0, 50.0)).expect("the scaled wire accepts the pointer");
	assert!(zoomed != wire && zoomed != frame);
	assert_eq!(engine.hit(window(150.0, 55.0)), Some(zoomed), "The hit width did not scale.");
	assert_eq!(engine.hit(window(150.0, 60.0)), None);
}
