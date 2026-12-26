//! Tests of the damage that moved, edited, and removed elements report.

use super::*;

fn damage_frame<C: 'static>(
	engine: &mut Engine<C>,
	size: Size,
) -> (RenderRevision, Option<(RenderRevision, Vec<Geometry>)>) {
	eval(engine, size);
	let render = engine.render();
	(render.revision(), render.damage().map(|(base, rects)| (base, rects.to_vec())))
}

fn damage_covers(damage: &[Geometry], x: f32, y: f32, width: f32, height: f32) -> bool {
	damage.iter().any(|r| {
		r.x() <= x + 0.01 && r.y() <= y + 0.01 && r.right() >= x + width - 0.01 && r.bottom() >= y + height - 0.01
	})
}

#[derive(Default)]
struct BoxState {
	position: (i32, i32),
	red: f32,
}

fn mount_box() -> Engine<BoxState> {
	mount(BoxState { position: (0, 0), red: 1.0 }, async move |ctx| {
		let mut root = ctx.element("root").container(|c| c).await;
		let mut r#box = root.element("box").container(|c| c.size(10.into()).absolute_position(0, 0)).await;
		let (mut last_pos, mut last_red) = ((0, 0), 1.0f32);
		loop {
			let (pos, red) = ctx.with(|s| (s.position, s.red)).await;
			if pos != last_pos {
				last_pos = pos;
				r#box.update_container(|c| c.position(last_pos)).await;
			}
			if red != last_red {
				last_red = red;
				r#box.update_container(|c| c.style(ConcreteLayer::default().color(RGBA::new(last_red, 0.0, 0.0, 1.0).into()))).await;
			}
			ctx.render().await;
		}
	})
}

#[test]
fn moved_and_transformed_elements_damage_their_old_and_new_bounds_only() {
	let mut engine = mount_box();
	let (first, damage) = damage_frame(&mut engine, Size::new(100, 100));
	assert!(damage.is_none());
	assert_eq!(engine.render().painted(), None);
	let (second, damage) = damage_frame(&mut engine, Size::new(120, 100));
	assert_ne!(first, second);
	assert!(damage.is_none());

	engine.ctx_mut().position = (50, 50);
	engine.ctx_mut().red = 0.5;
	let (third, damage) = damage_frame(&mut engine, Size::new(120, 100));
	let (base, damage) = damage.unwrap();
	assert_ne!(second, third);
	assert_eq!(base, second);
	assert!(damage_covers(&damage, 0.0, 0.0, 10.0, 10.0), "{damage:?}");
	assert!(damage_covers(&damage, 50.0, 50.0, 10.0, 10.0), "{damage:?}");
	assert!(!damage_covers(&damage, 0.0, 0.0, 100.0, 100.0), "{damage:?}");
	let painted = engine.render().painted().unwrap();
	assert_eq!([painted.x(), painted.y(), painted.right(), painted.bottom()], [50.0, 50.0, 60.0, 60.0]);
}

#[test]
fn transparent_and_offscreen_elements_do_not_expand_painted_bounds() {
	let mut engine = mount((), async move |ctx| {
		let mut root = ctx.element("root").container(|c| c.clip(false)).await;
		let fill = ConcreteLayer::default().color(RGBA::white().into());
		root.element("visible")
			.container(|c| c.size(10.into()).absolute_position(40, 40).style(fill.clone()))
			.await;
		root.element("hidden")
			.container(|c| c.size(20.into()).absolute_position(80, 80).opacity(0.0).style(fill.clone()))
			.await;
		root.element("offscreen")
			.container(|c| c.size(20.into()).absolute_position(-40, 0).style(fill))
			.await;
		std::future::pending::<()>().await;
	});
	damage_frame(&mut engine, Size::new(100, 100));
	let painted = engine.render().painted().unwrap();
	assert_eq!([painted.x(), painted.y(), painted.right(), painted.bottom()], [40.0, 40.0, 50.0, 50.0]);
}

#[test]
fn moved_subtree_damages_old_and_new_bounds() {
	let mut engine = mount(0.0f32, async move |ctx| {
		let mut root = ctx.element("root").container(|c| c).await;
		for slot in 0..12 {
			root.element(("static", slot as usize)).container(|c| c.size(10.into()).absolute_position(80, 80 + slot)).await;
		}
		let mut moved = root.element("moved").container(|c| c.size(10.into()).absolute_position(0, 0).clip(false)).await;
		moved.element("child").container(|c| c.size(10.into()).absolute_position(20, 20)).await;
		let mut applied = 0.0f32;
		loop {
			let offset = ctx.with(|o| *o).await;
			if offset != applied {
				applied = offset;
				moved.update_container(|c| c.transform(Transform::identity().translate(applied, applied))).await;
			}
			ctx.render().await;
		}
	});
	let (first, _) = damage_frame(&mut engine, Size::new(100, 100));
	*engine.ctx_mut() = 50.0;
	let (second, damage) = damage_frame(&mut engine, Size::new(100, 100));
	let (base, damage) = damage.unwrap();
	assert_ne!(first, second);
	assert_eq!(base, first);
	for (x, y) in [(0.0, 0.0), (50.0, 50.0), (20.0, 20.0), (70.0, 70.0)] {
		assert!(damage_covers(&damage, x, y, 10.0, 10.0), "{damage:?}");
	}
	assert!(!damage.iter().any(|r| r.right() > 80.0 && r.bottom() > 80.0 && r.x() < 80.0), "{damage:?}");

	// Second move repairs the previous motion blur too; third move repairs only the second's blur.
	*engine.ctx_mut() = 20.0;
	let (third, damage) = damage_frame(&mut engine, Size::new(100, 100));
	let (base, damage) = damage.unwrap();
	assert_eq!(base, second);
	assert!(damage_covers(&damage, 0.0, 0.0, 60.0, 60.0), "{damage:?}");
	assert!(damage_covers(&damage, 20.0, 20.0, 10.0, 10.0), "{damage:?}");

	*engine.ctx_mut() = 30.0;
	let (_, damage) = damage_frame(&mut engine, Size::new(100, 100));
	let (base, damage) = damage.unwrap();
	assert_eq!(base, third);
	assert!(damage_covers(&damage, 20.0, 20.0, 40.0, 40.0), "{damage:?}");
	assert!(!damage_covers(&damage, 0.0, 0.0, 10.0, 10.0), "{damage:?}");
}

fn motion_engine() -> Engine<(f32, f32, bool)> {
	mount((0.0f32, 20.0f32, false), async move |ctx| {
		let mut root = ctx.element("root").container(|c| c).await;
		let mut moved = root.element("moved").container(|c| c.size(20.into()).absolute_position(10, 10)).await;
		let mut wanted = ctx.proactive(|w: &(f32, f32, bool)| *w);
		let mut applied = (0.0f32, 20.0f32, false);
		loop {
			let next = *wanted.next().await;
			if next != applied {
				applied = next;
				let (x, width, relayout) = next;
				if relayout {
					moved.update_container(|c| c.absolute_position(10 + x as u32, 10).width((width as u32).into())).await;
				} else {
					moved.update_container(|c| c.transform(Transform::identity().translate(x, 0.0))).await;
				}
			}
		}
	})
}

fn moved_motion<C: 'static>(engine: &mut Engine<C>) -> Option<super::super::super::RenderMotion> {
	let render = engine.render();
	render
		.elements()
		.filter(|e| e.placement.size.x() > 0.0 && e.placement.size.x() < 100.0)
		.find_map(|e| render.motion(&e.placement).copied())
}

#[test]
fn visual_edits_report_where_the_element_was_drawn_and_layout_replays_draw_still() {
	let mut engine = motion_engine();
	eval100(&mut engine);
	assert_eq!(moved_motion(&mut engine), None);

	engine.advance_clock(step());
	*engine.ctx_mut() = (30.0, 20.0, false);
	eval100(&mut engine);
	let motion = moved_motion(&mut engine).unwrap();
	assert_eq!((motion.position, motion.size), ([10.0, 10.0], [20.0, 20.0]));
	assert!((engine.render().motion_interval() - 0.016).abs() < 0.0005);

	*engine.ctx_mut() = (30.0, 40.0, true);
	eval100(&mut engine);
	assert_eq!(moved_motion(&mut engine), None);

	// Restyle beside a custom flow in the same evaluation still reports transform motion.
	let mut engine = mount(0.0f32, async move |ctx| {
		let mut root = ctx.element("root").container(|c| {
			c.flow(|input: crate::ui::flow::FlowInput| crate::ui::flow::FlowOutput::new(input.cursor(), input.cursor()))
		}).await;
		let mut canvas = root.element("canvas").container(|c| c.size(80.into()).style([ConcreteLayer::default().color(RGBA::white().into())])).await;
		let mut moved = canvas.element("moved").container(|c| c.size(20.into()).absolute_position(10, 10)).await;
		let mut wanted = ctx.proactive(|x: &f32| *x);
		loop {
			let x = *wanted.next().await;
			moved.update_container(|c| c.transform(Transform::identity().translate(x, 0.0))).await;
			canvas.update_container(|c| c.style([ConcreteLayer::default().color(RGBA::new(x / 100.0, 0.0, 0.0, 1.0).into())])).await;
		}
	});
	eval100(&mut engine);
	engine.render();
	engine.advance_clock(step());
	*engine.ctx_mut() = 30.0;
	eval100(&mut engine);
	assert_eq!(moved_motion(&mut engine).unwrap().position, [10.0, 10.0]);

	// Scale edit starts motion from the unscaled box.
	let mut engine = mount(1.0f32, async move |ctx| {
		let mut root = ctx.element("root").container(|c| c).await;
		let mut scaled = root.element("scaled").container(|c| c.size(20.into()).absolute_position(10, 10)).await;
		let mut wanted = ctx.proactive(|s: &f32| *s);
		loop {
			let scale = *wanted.next().await;
			scaled.update_container(|c| c.transform(Transform::identity().scale(scale))).await;
		}
	});
	eval100(&mut engine);
	assert_eq!(moved_motion(&mut engine), None);
	engine.advance_clock(step());
	*engine.ctx_mut() = 2.0;
	eval100(&mut engine);
	assert_eq!(moved_motion(&mut engine).unwrap().size, [20.0, 20.0]);
}

#[test]
fn new_curve_points_move_the_curve_while_its_segments_match() {
	// How far right the wire reaches, and whether it has a second segment.
	let mut engine = mount((40.0f32, false), async move |ctx| {
		let mut root = ctx.element("root").container(|c| c).await;
		let mut wire = root
			.element("wire")
			.curve(|c| {
				c.size(80.into())
					.line((0.0, 0.0), (40.0, 0.0))
					.style(ConcreteLayer::default().stroke(2.0))
			})
			.await;
		let mut wanted = ctx.proactive(|w: &(f32, bool)| *w);
		loop {
			let (x, split) = *wanted.next().await;
			wire.update_curve(|c| {
				let c = c.clear_segments().line((0.0, 0.0), (x, 0.0));
				if split { c.line((x, 0.0), (x, 40.0)) } else { c }
			})
			.await;
		}
	});
	let mut bend = |wanted: (f32, bool), hold: bool| {
		// A consumer that still holds the last render keeps the next one from reusing its entries.
		let held = hold.then(|| engine.render().clone());
		*engine.ctx_mut() = wanted;
		engine.advance_clock(step());
		eval100(&mut engine);
		let render = engine.render();
		let wire = render.curves().next().unwrap();
		let motion = render
			.motion(&wire.placement)
			.map(|motion| (motion.bend, wire.before.clone()));
		drop(held);
		motion
	};
	let line = |x: f32| {
		vec![CurveSegment::Line {
			from: (0.0, 0.0).into(),
			to: (x, 0.0).into(),
		}]
	};
	assert_eq!(bend((40.0, false), false), None);
	assert_eq!(bend((60.0, false), false), Some((20.0, line(40.0))));
	assert_eq!(bend((70.0, false), true), Some((10.0, line(60.0))));
	assert_eq!(bend((70.0, false), false), None, "it settles");
	assert_eq!(bend((50.0, true), false), None, "another segment has nothing to match");
}

#[test]
fn a_moving_render_asks_for_one_more_render_that_draws_still() {
	let mut engine = motion_engine();
	for _ in 0..5 {
		eval100(&mut engine);
		engine.render();
	}
	let idle = |engine: &Engine<_>| {
		engine.next_tick().is_none_or(|tick| tick > std::time::Instant::now() + Duration::from_secs(1))
	};
	assert!(idle(&engine));
	*engine.ctx_mut() = (30.0, 20.0, false);
	eval100(&mut engine);
	let moving = engine.render().revision();
	assert!(moved_motion(&mut engine).is_some());
	assert!(engine.next_tick().is_some_and(|tick| tick <= std::time::Instant::now()));
	assert_eq!(engine.render().revision(), moving);

	let (settled, damage) = damage_frame(&mut engine, Size::new(100, 100));
	assert_ne!(settled, moving);
	assert_eq!(moved_motion(&mut engine), None);
	let (base, damage) = damage.unwrap();
	assert_eq!(base, moving);
	assert!(damage_covers(&damage, 10.0, 10.0, 50.0, 20.0), "{damage:?}");
	assert!(idle(&engine));
}

#[test]
fn added_removed_and_moved_subtrees_damage_their_bounds_and_long_lists_collapse() {
	let mut engine = mount(false, async move |ctx| {
		let mut root = ctx.element("root").container(|c| c).await;
		let (mut shown, mut node) = (false, None);
		loop {
			let visible = ctx.with(|v| *v).await;
			if visible != shown {
				shown = visible;
				if shown {
					node = Some(root.element("node").container(|c| c.size(20.into()).absolute_position(30, 40)).await);
				} else if let Some(mut node) = node.take() {
					node.remove().await;
				}
			}
			ctx.render().await;
		}
	});
	let _ = damage_frame(&mut engine, Size::new(100, 100));
	*engine.ctx_mut() = true;
	let (_, damage) = damage_frame(&mut engine, Size::new(100, 100));
	let (_, damage) = damage.unwrap();
	assert!(damage_covers(&damage, 30.0, 40.0, 20.0, 20.0), "{damage:?}");
	*engine.ctx_mut() = false;
	let (_, damage) = damage_frame(&mut engine, Size::new(100, 100));
	let (_, damage) = damage.unwrap();
	assert!(damage_covers(&damage, 30.0, 40.0, 20.0, 20.0), "{damage:?}");
	assert!(!damage_covers(&damage, 0.0, 0.0, 100.0, 100.0), "{damage:?}");

	let mut engine = mount(0, async move |ctx| {
		let mut root = ctx.element("root").container(|c| c).await;
		let mut panel = root.element("panel").container(|c| c.size(50.into()).absolute_position(0, 0)).await;
		for index in 0..12 {
			panel.element(format!("child{index}")).container(|c| c.size(4.into()).absolute_position(index * 4, 0)).await;
		}
		let mut last = 0;
		loop {
			let offset = ctx.with(|o| *o).await;
			if offset != last {
				last = offset;
				panel.update_container(|c| c.position((last, last))).await;
			}
			ctx.render().await;
		}
	});
	let _ = damage_frame(&mut engine, Size::new(100, 100));
	*engine.ctx_mut() = 20;
	let (_, damage) = damage_frame(&mut engine, Size::new(100, 100));
	let (_, damage) = damage.unwrap();
	assert_eq!(damage.len(), 1, "{damage:?}");
	assert!(damage_covers(&damage, 0.0, 0.0, 70.0, 70.0), "{damage:?}");
}
