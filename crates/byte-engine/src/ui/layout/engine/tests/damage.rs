//! Tests of the damage that moved, edited, and removed elements report.

use super::*;

/// Reports whether one damage rectangle contains the given layout-unit box.
pub(super) fn damage_covers(damage: &[Geometry], x: f32, y: f32, width: f32, height: f32) -> bool {
	damage.iter().any(|rect| {
		rect.x() <= x + 0.01 && rect.y() <= y + 0.01 && rect.right() >= x + width - 0.01 && rect.bottom() >= y + height - 0.01
	})
}

/// The `BoxState` struct lets a test drive the box that [`mount_box`] mounts through the engine context.
#[derive(Default)]
pub(super) struct BoxState {
	pub(super) position: (i32, i32),
	pub(super) red: f32,
}

/// Mounts a root with one absolutely positioned box whose position and color follow the engine's [`BoxState`].
pub(super) fn mount_box() -> Engine<BoxState> {
	let mut engine = Engine::with_context(BoxState {
		position: (0, 0),
		red: 1.0,
	});
	engine.mount(async move |ctx| {
		let mut root = ctx.element("root").container(|c| c).await;
		let mut r#box = root
			.element("box")
			.container(|c| c.size(10.into()).absolute_position(0, 0))
			.await;
		let (mut last_position, mut last_red) = ((0, 0), 1.0f32);
		loop {
			let (position, red) = ctx.with(|state| (state.position, state.red)).await;
			if position != last_position {
				last_position = position;
				r#box.update_container(|c| c.position(last_position)).await;
			}
			if red != last_red {
				last_red = red;
				r#box
					.update_container(|c| c.style(ConcreteLayer::default().color(RGBA::new(last_red, 0.0, 0.0, 1.0).into())))
					.await;
			}
			ctx.render().await;
		}
	});
	engine
}

/// The first render and a viewport change damage everything. A moved element, through layout or a transform, damages
/// its old and new bounds and nothing of its untouched siblings, and the painted rectangle holds only elements that
/// draw.
#[test]
pub(super) fn moved_and_transformed_elements_damage_their_old_and_new_bounds_only() {
	let mut engine = mount_box();
	let (first, damage) = damage_frame(&mut engine, Size::new(100, 100));
	assert!(damage.is_none(), "The first render has no base to be relative to.");
	assert_eq!(engine.render().painted(), None, "Neither container has a layer yet.");
	let (second, damage) = damage_frame(&mut engine, Size::new(120, 100));
	assert_ne!(first, second);
	assert!(damage.is_none(), "A viewport change invalidates every pixel.");

	engine.ctx_mut().position = (50, 50);
	engine.ctx_mut().red = 0.5;
	let (third, damage) = damage_frame(&mut engine, Size::new(120, 100));
	let (base, damage) = damage.expect("a third render is relative to the second");
	assert_ne!(second, third);
	assert_eq!(base, second);
	assert!(damage_covers(&damage, 0.0, 0.0, 10.0, 10.0), "old bounds: {damage:?}");
	assert!(damage_covers(&damage, 50.0, 50.0, 10.0, 10.0), "new bounds: {damage:?}");
	assert!(
		!damage_covers(&damage, 0.0, 0.0, 100.0, 100.0),
		"the unchanged root is not damaged: {damage:?}"
	);
	let painted = engine.render().painted().expect("The box has a color now.");
	assert_eq!(
		[painted.x(), painted.y(), painted.right(), painted.bottom()],
		[50.0, 50.0, 60.0, 60.0]
	);

	let mut engine = Engine::with_context(0.0f32);
	engine.mount(async move |ctx| {
		let mut root = ctx.element("root").container(|c| c).await;
		// Enough untouched siblings that the moved subtree is a small share of the tree.
		for slot in 0..12 {
			root.element(("static", slot as usize))
				.container(|c| c.size(10.into()).absolute_position(80, 80 + slot))
				.await;
		}
		let mut moved = root
			.element("moved")
			.container(|c| c.size(10.into()).absolute_position(0, 0).clip(false))
			.await;
		// Its child sits apart from the parent's own bounds, so its damage is separate.
		moved
			.element("child")
			.container(|c| c.size(10.into()).absolute_position(20, 20))
			.await;
		let mut applied = 0.0f32;
		loop {
			let offset = ctx.with(|offset| *offset).await;
			if offset != applied {
				applied = offset;
				moved
					.update_container(|c| c.transform(Transform::identity().translate(applied, applied)))
					.await;
			}
			ctx.render().await;
		}
	});
	let (first, _) = damage_frame(&mut engine, Size::new(100, 100));
	*engine.ctx_mut() = 50.0;
	let (second, damage) = damage_frame(&mut engine, Size::new(100, 100));
	let (base, damage) = damage.expect("a second render is relative to the first");
	assert_ne!(first, second);
	assert_eq!(base, first);
	assert!(damage_covers(&damage, 0.0, 0.0, 10.0, 10.0), "old bounds: {damage:?}");
	assert!(damage_covers(&damage, 50.0, 50.0, 10.0, 10.0), "new bounds: {damage:?}");
	assert!(damage_covers(&damage, 20.0, 20.0, 10.0, 10.0), "old child bounds: {damage:?}");
	assert!(damage_covers(&damage, 70.0, 70.0, 10.0, 10.0), "new child bounds: {damage:?}");
	assert!(
		!damage
			.iter()
			.any(|rect| rect.right() > 80.0 && rect.bottom() > 80.0 && rect.x() < 80.0),
		"the untouched sibling is not damaged: {damage:?}"
	);
	// The second render blurred the element from its first bounds, so a second move repairs that blur too.
	*engine.ctx_mut() = 20.0;
	let (third, damage) = damage_frame(&mut engine, Size::new(100, 100));
	let (base, damage) = damage.expect("relative damage");
	assert_eq!(base, second);
	assert!(damage_covers(&damage, 0.0, 0.0, 60.0, 60.0), "previous blur: {damage:?}");
	assert!(damage_covers(&damage, 20.0, 20.0, 10.0, 10.0), "next bounds: {damage:?}");
	// A third move repairs only the second move's blur, so damage never gathers older places.
	*engine.ctx_mut() = 30.0;
	let (_, damage) = damage_frame(&mut engine, Size::new(100, 100));
	let (base, damage) = damage.expect("relative damage");
	assert_eq!(base, third);
	assert!(damage_covers(&damage, 20.0, 20.0, 40.0, 40.0), "previous blur: {damage:?}");
	assert!(!damage_covers(&damage, 0.0, 0.0, 10.0, 10.0), "first bounds: {damage:?}");
}

/// Mounts one element that follows the context's (x, width) with a transform, or with a layout edit when the
/// third value is set.
pub(super) fn motion_engine() -> Engine<(f32, f32, bool)> {
	let mut engine = Engine::with_context((0.0f32, 20.0f32, false));
	engine.mount(async move |ctx| {
		let mut root = ctx.element("root").container(|c| c).await;
		let mut moved = root
			.element("moved")
			.container(|c| c.size(20.into()).absolute_position(10, 10))
			.await;
		let mut wanted = ctx.proactive(|wanted: &(f32, f32, bool)| *wanted);
		let mut applied = (0.0f32, 20.0f32, false);
		loop {
			let next = *wanted.next().await;
			if next != applied {
				applied = next;
				let (x, width, relayout) = next;
				if relayout {
					moved
						.update_container(|c| c.absolute_position(10 + x as u32, 10).width((width as u32).into()))
						.await;
				} else {
					moved
						.update_container(|c| c.transform(Transform::identity().translate(x, 0.0)))
						.await;
				}
			}
		}
	});
	engine
}

/// The moved element's motion in the engine's latest render.
pub(super) fn moved_motion<C: 'static>(engine: &mut Engine<C>) -> Option<super::super::super::RenderMotion> {
	let render = engine.render();
	render
		.elements()
		.filter(|element| element.placement.size.x() > 0.0 && element.placement.size.x() < 100.0)
		.find_map(|element| render.motion(&element.placement).copied())
}

/// A visual edit reports where the element was drawn, from its unscaled box, even with a restyle beside a custom flow
/// in the same evaluation, while a layout replay of the same placement draws still.
#[test]
pub(super) fn visual_edits_report_where_the_element_was_drawn_and_layout_replays_draw_still() {
	let allocator = bumpalo::Bump::new();
	let mut engine = motion_engine();
	engine.evaluate(Size::new(100, 100), &allocator);
	assert_eq!(moved_motion(&mut engine), None, "a first render draws still");

	engine.advance_clock(crate::simulation::time::MediaTime::from_millis(16));
	*engine.ctx_mut() = (30.0, 20.0, false);
	engine.evaluate(Size::new(100, 100), &allocator);
	let motion = moved_motion(&mut engine).expect("a transform edit moves the element");
	assert_eq!((motion.position, motion.size), ([10.0, 10.0], [20.0, 20.0]));
	assert!((engine.render().motion_interval() - 0.016).abs() < 0.0005);

	// The same placement changed through layout replays it, which draws still.
	*engine.ctx_mut() = (30.0, 40.0, true);
	engine.evaluate(Size::new(100, 100), &allocator);
	assert_eq!(moved_motion(&mut engine), None, "a layout replay draws still");

	let mut engine = Engine::with_context(0.0f32);
	engine.mount(async move |ctx| {
		let mut root = ctx
			.element("root")
			.container(|c| {
				c.flow(|input: crate::ui::flow::FlowInput| crate::ui::flow::FlowOutput::new(input.cursor(), input.cursor()))
			})
			.await;
		let mut canvas = root
			.element("canvas")
			.container(|c| {
				c.size(80.into())
					.style([ConcreteLayer::default().color(RGBA::white().into())])
			})
			.await;
		let mut moved = canvas
			.element("moved")
			.container(|c| c.size(20.into()).absolute_position(10, 10))
			.await;
		let mut wanted = ctx.proactive(|x: &f32| *x);
		loop {
			let x = *wanted.next().await;
			moved
				.update_container(|c| c.transform(Transform::identity().translate(x, 0.0)))
				.await;
			canvas
				.update_container(|c| c.style([ConcreteLayer::default().color(RGBA::new(x / 100.0, 0.0, 0.0, 1.0).into())]))
				.await;
		}
	});
	engine.evaluate(Size::new(100, 100), &allocator);
	engine.render();
	engine.advance_clock(crate::simulation::time::MediaTime::from_millis(16));
	*engine.ctx_mut() = 30.0;
	engine.evaluate(Size::new(100, 100), &allocator);
	let motion = moved_motion(&mut engine).expect("the transform edit moves the element");
	assert_eq!(motion.position, [10.0, 10.0]);

	let mut engine = Engine::with_context(1.0f32);
	engine.mount(async move |ctx| {
		let mut root = ctx.element("root").container(|c| c).await;
		let mut scaled = root
			.element("scaled")
			.container(|c| c.size(20.into()).absolute_position(10, 10))
			.await;
		let mut wanted = ctx.proactive(|scale: &f32| *scale);
		loop {
			let scale = *wanted.next().await;
			scaled
				.update_container(|c| c.transform(Transform::identity().scale(scale)))
				.await;
		}
	});
	engine.evaluate(Size::new(100, 100), &allocator);
	assert_eq!(moved_motion(&mut engine), None, "a first render draws still");
	engine.advance_clock(crate::simulation::time::MediaTime::from_millis(16));
	*engine.ctx_mut() = 2.0;
	engine.evaluate(Size::new(100, 100), &allocator);
	let motion = moved_motion(&mut engine).expect("a scale edit moves the element");
	assert_eq!(motion.size, [20.0, 20.0], "the motion starts from the unscaled box");
}

#[test]
pub(super) fn a_moving_render_asks_for_one_more_render_that_draws_still() {
	let allocator = bumpalo::Bump::new();
	let mut engine = motion_engine();
	engine.evaluate(Size::new(100, 100), &allocator);
	engine.render();
	// Let the mount settle so only the motion asks for ticks.
	for _ in 0..4 {
		engine.evaluate(Size::new(100, 100), &allocator);
		engine.render();
	}
	let idle = |engine: &Engine<_>| {
		engine
			.next_tick()
			.is_none_or(|tick| tick > std::time::Instant::now() + std::time::Duration::from_secs(1))
	};
	assert!(idle(&engine), "a still interface asks for no tick");
	*engine.ctx_mut() = (30.0, 20.0, false);
	engine.evaluate(Size::new(100, 100), &allocator);
	let moving = engine.render().revision();
	assert!(moved_motion(&mut engine).is_some());
	assert!(
		engine.next_tick().is_some_and(|tick| tick <= std::time::Instant::now()),
		"a moving render asks for the render that draws it still"
	);
	// Reading the render again before that evaluation keeps the motion.
	assert_eq!(engine.render().revision(), moving);

	engine.evaluate(Size::new(100, 100), &allocator);
	let (settled, damage) = {
		let render = engine.render();
		(render.revision(), render.damage().map(|(base, rects)| (base, rects.to_vec())))
	};
	assert_ne!(settled, moving);
	assert_eq!(moved_motion(&mut engine), None);
	let (base, damage) = damage.expect("the settling render is relative to the moving one");
	assert_eq!(base, moving);
	assert!(
		damage_covers(&damage, 10.0, 10.0, 50.0, 20.0),
		"the blur is repaired: {damage:?}"
	);
	assert!(idle(&engine), "a settled render asks for no tick");
}

/// Added and removed elements damage their bounds, a moved parent damages its children, and a damage list longer
/// than the cap collapses into its union.
#[test]
pub(super) fn added_removed_and_moved_subtrees_damage_their_bounds_and_long_lists_collapse() {
	let mut engine = Engine::with_context(false);
	engine.mount(async move |ctx| {
		let mut root = ctx.element("root").container(|c| c).await;
		let mut shown = false;
		let mut node = None;
		loop {
			let visible = ctx.with(|visible| *visible).await;
			if visible != shown {
				shown = visible;
				if shown {
					node = Some(
						root.element("node")
							.container(|c| c.size(20.into()).absolute_position(30, 40))
							.await,
					);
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
	let (_, damage) = damage.expect("relative damage");
	assert!(damage_covers(&damage, 30.0, 40.0, 20.0, 20.0), "added: {damage:?}");
	*engine.ctx_mut() = false;
	let (_, damage) = damage_frame(&mut engine, Size::new(100, 100));
	let (_, damage) = damage.expect("relative damage");
	assert!(damage_covers(&damage, 30.0, 40.0, 20.0, 20.0), "removed: {damage:?}");
	assert!(!damage_covers(&damage, 0.0, 0.0, 100.0, 100.0), "root untouched: {damage:?}");

	let mut engine = Engine::with_context(0);
	engine.mount(async move |ctx| {
		let mut root = ctx.element("root").container(|c| c).await;
		let mut panel = root
			.element("panel")
			.container(|c| c.size(50.into()).absolute_position(0, 0))
			.await;
		for index in 0..12 {
			panel
				.element(format!("child{index}"))
				.container(|c| c.size(4.into()).absolute_position(index * 4, 0))
				.await;
		}
		let mut last = 0;
		loop {
			let offset = ctx.with(|offset| *offset).await;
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
	let (_, damage) = damage.expect("relative damage");
	// Twelve children plus the panel exceed the cap, so one union remains.
	assert_eq!(damage.len(), 1, "{damage:?}");
	assert!(damage_covers(&damage, 0.0, 0.0, 70.0, 70.0), "{damage:?}");
}

/// The `ScopeCounters` struct lets a test observe and close the scopes that [`counting_scope`] mounts.
#[derive(Default)]
pub(super) struct ScopeCounters {
	pub(super) ticks: [u32; 2],
	pub(super) open: [bool; 2],
}
