//! Tests of hover, pointer shapes, event waits, and hit testing along curves.

use super::*;

type HoverLog = Vec<(&'static str, Events)>;

async fn hover_log(ctx: &mut EvaluationContext<HoverLog>, name: &'static str) {
	ctx.element("hover").component(async move |ctx| {
		loop {
			let event = utils::r#async::select! {
				event = ctx.on(Events::PointerEntered) => event,
				event = ctx.on(Events::PointerExited) => event,
			};
			ctx.with(|log| log.push((name, event.kind))).await;
		}
	}).await;
}

#[test]
fn dropping_an_event_wait_discards_events_until_the_next_wait() {
	let mut engine = mount(Vec::new(), async move |ctx| {
		let mut root = ctx.element("root").container(|c| c).await;
		let mut target = root.element("target").container(|c| c.absolute_position(0, 0).size(50.into()).hit_testable(true)).await;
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
		for _ in 0..3 {
			ctx.render().await;
		}
		let _ = target.on(Events::Actuated).await;
		ctx.with(|log| log.push("second")).await;
	});
	let step = |engine: &mut Engine<Vec<&'static str>>, do_click: bool| {
		let p = UiPoint::new(-0.5, 0.5);
		engine.pointer_moved(p);
		if do_click {
			click(engine, p);
		}
		eval100(engine);
	};
	step(&mut engine, false);
	step(&mut engine, true);
	assert_eq!(*engine.ctx(), ["first"]);
	for do_click in [false, true, true, false, false] {
		step(&mut engine, do_click);
	}
	assert_eq!(*engine.ctx(), ["first"]);
	step(&mut engine, true);
	assert_eq!(*engine.ctx(), ["first", "second"]);
}

#[test]
fn hover_follows_the_pointer_while_a_source_is_held() {
	for (hold, sector) in [(false, false), (false, true), (true, false), (true, true)] {
		let mut engine = mount(HoverLog::default(), async move |ctx| {
			let mut root = ctx.element("root").container(|c| c).await;
			let mut source = root.element("source").container(|c| c.absolute_position(0, 0).size(20.into()).hit_testable(true)).await;
			let mut dial = root.element("dial").container(|c| {
				c.depth(Depth::absolute(3)).absolute_position(500, 500).size(100.into()).clip(false)
			}).await;
			let mut target = dial.element("target").container(|t| {
				if sector {
					t.absolute_position(0, 0).size(100.into()).clip(false).hit_testable(true).sector(crate::ui::Sector::new(0.0, 0.0, 0.3))
				} else {
					t.absolute_position(50, 50).size(50.into()).clip(false).hit_testable(true)
				}
			}).await;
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
						target.update_container(|c| {
							c.sector(Some(crate::ui::Sector::new(std::f32::consts::FRAC_PI_4 - sweep * 0.5, sweep, 0.3)))
						}).await;
					}
					None => {}
				}
			}
		});
		let frame = |engine: &mut Engine<HoverLog>, pos: UiPoint| {
			engine.pointer_moved(pos);
			for _ in 0..2 {
				eval100(engine);
				let _ = engine.render();
			}
			std::mem::take(engine.ctx_mut())
		};
		frame(&mut engine, pt100(10.0, 10.0));
		if hold {
			assert!(engine.pointer_pressed(pt100(10.0, 10.0)));
		} else {
			click(&mut engine, pt100(10.0, 10.0));
		}
		for _ in 0..4 {
			frame(&mut engine, pt100(10.0, 10.0));
		}
		assert_eq!(frame(&mut engine, pt100(80.0, 80.0)), [("target", Events::PointerEntered)]);
		assert_eq!(frame(&mut engine, pt100(20.0, 80.0)), [("target", Events::PointerExited)]);
	}
}

#[test]
fn pointer_enter_and_exit_follow_the_hovered_surface_and_its_ancestors() {
	let mut engine = mount(HoverLog::default(), async move |ctx| {
		let mut root = ctx.element("root").container(|c| c).await;
		let mut panel = root.element("panel").container(|c| c.absolute_position(0, 0).width(100.into()).height(50.into()).flow(flow::row)).await;
		hover_log(&mut panel, "panel").await;
		for name in ["left", "right"] {
			let mut side = panel.element(name).container(|c| c.size(50.into()).hit_testable(true)).await;
			hover_log(&mut side, name).await;
		}
	});
	let mut frame = |pos: UiPoint| {
		engine.pointer_moved(pos);
		eval_n(&mut engine, Size::new(100, 100), 2);
		std::mem::take(engine.ctx_mut())
	};

	frame(pt100(200.0, 200.0));
	assert_eq!(frame(pt100(10.0, 10.0)), [("left", Events::PointerEntered), ("panel", Events::PointerEntered)]);
	assert_eq!(frame(pt100(60.0, 10.0)), [("left", Events::PointerExited), ("right", Events::PointerEntered)]);
	assert_eq!(frame(pt100(60.0, 20.0)), []);
	assert_eq!(frame(pt100(200.0, 200.0)), [("right", Events::PointerExited), ("panel", Events::PointerExited)]);
}

#[test]
fn the_pointer_shape_comes_from_the_hovered_surface_or_its_nearest_ancestor() {
	let mut engine = mount_unit(async move |ctx| {
		let mut panel = ctx.element("panel").container(|c| {
			c.absolute_position(0, 0).width(100.into()).height(50.into()).flow(flow::row).pointer(Pointer::Hand)
		}).await;
		panel.element("splitter").container(|c| c.size(50.into()).hit_testable(true).pointer(Pointer::ResizeColumn)).await;
		panel.element("label").container(|c| c.size(50.into()).hit_testable(true)).await;
		std::future::pending::<()>().await;
	});
	let frame = |engine: &mut Engine, pos: UiPoint| {
		engine.pointer_moved(pos);
		eval100(engine);
		engine.take_pointer_change()
	};

	for (pos, expected) in [
		(pt100(200.0, 200.0), None),
		(pt100(10.0, 10.0), Some(Pointer::ResizeColumn)),
		(pt100(20.0, 10.0), None),
		(pt100(60.0, 10.0), Some(Pointer::Hand)),
		(pt100(200.0, 200.0), Some(Pointer::Default)),
	] {
		assert_eq!(frame(&mut engine, pos), expected);
	}

	assert!(engine.pointer_pressed(pt100(10.0, 10.0)));
	assert_eq!(frame(&mut engine, pt100(200.0, 200.0)), Some(Pointer::ResizeColumn));
	engine.pointer_released(pt100(200.0, 200.0));
	eval100(&mut engine);
	assert_eq!(engine.take_pointer_change(), Some(Pointer::Default));
}

#[test]
fn a_held_source_is_skipped_so_the_surface_beneath_it_is_hovered_and_previewed() {
	let mut engine = mount(HoverLog::default(), async move |ctx| {
		let mut root = ctx.element("root").container(|c| c).await;
		let mut target = root.element("target").container(|c| c.absolute_position(50, 0).width(50.into()).height(100.into()).hit_testable(true)).await;
		hover_log(&mut target, "target").await;
		root.element("card").container(|c| c.absolute_position(0, 0).size(40.into()).depth(Depth::absolute(1)).hit_testable(true)).await;
	});
	engine.pointer_moved(pt100(10.0, 10.0));
	eval100(&mut engine);
	let card = engine.hit(pt100(10.0, 10.0)).unwrap();
	let target = engine.hit(pt100(75.0, 50.0)).unwrap();
	assert!(engine.pointer_pressed(pt100(10.0, 10.0)));
	assert!(engine.pointer_moved(pt100(20.0, 20.0)));
	eval100(&mut engine);
	assert_eq!(engine.hovered(), None);
	assert_eq!((engine.drag().unwrap().over, engine.drag().unwrap().source), (None, card));

	engine.pointer_moved(pt100(75.0, 50.0));
	eval_n(&mut engine, Size::new(100, 100), 2);
	assert_eq!(engine.hovered(), Some(target));
	assert_eq!(engine.drag().unwrap().over, Some(target));
	assert_eq!(std::mem::take(engine.ctx_mut()), [("target", Events::PointerEntered)]);
}

#[test]
fn anchored_children_keep_negative_positions_through_transforms_and_hits() {
	let mut engine = mount_unit(async move |ctx| {
		let mut root = ctx.element("root").container(|c| c).await;
		let mut canvas = root.element("canvas").container(|c| {
			c.absolute_position(0, 0).clip(false).transform(Transform::identity().origin(UiPoint::zero()).translate(-30.0, 0.0))
		}).await;
		canvas.element("node").container(|c| c.absolute_position(-20, -10).width(80.into()).height(40.into()).hit_testable(true)).await;
	});
	eval100(&mut engine);
	let node = engine.render().elements().find(|e| e.placement.size == Size::new(80, 40)).unwrap();
	assert_eq!((node.placement.position.x(), node.placement.position.y()), (-50.0, -10.0));
	assert!(engine.hit(pt100(10.0, 10.0)).is_some());
	assert!(engine.hit(pt100(40.0, 10.0)).is_none());
}

#[test]
fn hit_testable_curves_are_found_along_their_stroke_and_scale_with_ancestors() {
	let mut engine = mount_unit(async move |ctx| {
		let mut root = ctx.element("root").container(|c| c).await;
		let mut frame = root.element("frame").container(|c| c.absolute_position(0, 0).size(100.into()).flow(flow::center).hit_testable(true)).await;
		frame.element("decorative").curve(|c| c.size(100.into()).line((0.0, 90.0), (100.0, 90.0))).await;
		frame.element("wire").curve(|c| c.size(100.into()).line((0.0, 0.0), (100.0, 100.0)).hit_width(8.0)).await;
		let mut zoomed = root.element("zoomed").container(|c| {
			c.absolute_position(100, 0).size(50.into()).clip(false).transform(Transform::identity().origin(UiPoint::zero()).scale(2.0))
		}).await;
		zoomed.element("wire").curve(|c| c.size(50.into()).line((0.0, 50.0), (50.0, 0.0)).hit_width(4.0)).await;
	});
	let size = Size::new(200, 200);
	eval(&mut engine, size);
	let frame = engine.hit(pt(size, 90.0, 10.0)).unwrap();
	let wire = engine.hit(pt(size, 50.0, 50.0)).unwrap();
	assert_ne!(wire, frame);
	assert_eq!(engine.hit(pt(size, 50.0, 53.0)), Some(wire));
	assert_eq!(engine.hit(pt(size, 50.0, 58.0)), Some(frame));
	assert_eq!(engine.hit(pt(size, 50.0, 90.0)), Some(frame));

	let zoomed = engine.hit(pt(size, 150.0, 50.0)).unwrap();
	assert!(zoomed != wire && zoomed != frame);
	assert_eq!(engine.hit(pt(size, 150.0, 55.0)), Some(zoomed));
	assert_eq!(engine.hit(pt(size, 150.0, 60.0)), None);
}
