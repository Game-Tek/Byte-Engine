//! Tests of clipping, sizes, roots, anchors, and timers.

use super::*;

#[test]
pub(super) fn display_size_paints_and_clips_while_logical_size_places_and_hits() {
	let frame_allocator = bumpalo::Bump::new();
	let mut engine = Engine::with_context((0usize, None::<ElementGeometry>));

	engine.mount(async move |ctx| {
		let mut panel = ctx
			.element("panel")
			.container(|c| c.size(100.into()).display_width(40.into()).hit_testable(true).flow(flow::row))
			.await;
		for key in ["first", "second", "third"] {
			panel.element(key).container(|c| c.width(30.into()).height(20.into())).await;
		}
		panel.render().await;
		let geometry = panel.geometry().await;
		ctx.with(|(_, read)| *read = geometry).await;
		loop {
			panel.on(Events::Actuated).await;
			ctx.with(|(hits, _)| *hits += 1).await;
		}
	});

	engine.evaluate(Size::new(100, 100), &frame_allocator);
	engine.evaluate(Size::new(100, 100), &frame_allocator);
	let render = engine.render();
	let entry = |serial| render.elements().find(|element| element.placement.id == serial);
	// The panel paints at its display width.
	assert_eq!(entry(1).expect("the panel paints").placement.size, Size::new(40, 100));
	// Children keep the logical flow and clip to the display box: the third one, at x 60, is clipped away.
	let second = entry(3).expect("the second child overlaps the display box");
	assert_eq!(second.placement.position.x(), 30.0);
	assert_eq!(second.placement.clip.map(|clip| clip.size), Some(Size::new(40, 100)));
	assert!(entry(4).is_none());

	let geometry = engine.ctx().1.expect("the panel was laid out");
	assert_eq!(geometry.logical.size, Size::new(100, 100));
	assert_eq!(geometry.display.size, Size::new(40, 100));
	assert_eq!(geometry.display.position, geometry.logical.position);

	// A press at x 70 lands outside the display box but inside the logical one, which hits test against.
	engine.pointer_pressed(UiPoint::new(0.4, 0.0));
	engine.pointer_released(UiPoint::new(0.4, 0.0));
	engine.evaluate(Size::new(100, 100), &frame_allocator);
	assert_eq!(engine.ctx().0, 1);
}

#[test]
pub(super) fn retained_hits_preserve_clipping_and_ignore_decoration_after_frame_reset() {
	let mut allocator = bumpalo::Bump::new();
	let mut engine = Engine::new();
	engine.mount(async move |ctx| {
		let mut root = ctx.element("root").container(|c| c).await;
		let mut parent = root
			.element("parent")
			.container(|c| c.absolute_position(10, 10).size(40.into()))
			.await;
		let _child = parent
			.element("child")
			.container(|c| c.absolute_position(25, 25).size(40.into()).hit_testable(true))
			.await;
		let _decoration = root
			.element("decoration")
			.container(|c| c.absolute_position(0, 0).size(100.into()).hit_testable(false))
			.await;
		loop {
			ctx.render().await;
		}
	});
	let inside = UiPoint::new(-0.2, 0.2);
	let outside = UiPoint::new(0.2, -0.2);
	let target = {
		let snapshot = engine.evaluate(Size::new(100, 100), &allocator);
		assert_eq!(snapshot.hit(outside, None), None);
		snapshot
			.hit(inside, None)
			.expect("the child's visible area should accept clicks")
	};
	allocator.reset();
	assert_eq!(engine.hit(inside), Some(target));
	assert_eq!(engine.hit(outside), None);
}

#[test]
pub(super) fn every_root_is_laid_out_from_the_viewport_and_later_roots_paint_over_earlier_ones() {
	let frame_allocator = bumpalo::Bump::new();
	let mut engine = Engine::with_context(Vec::new());
	engine.mount(async move |ctx| {
		let corner = ctx
			.element("corner")
			.container(|c| c.size(20.into()).hit_testable(true))
			.await;
		let placed = ctx
			.element("placed")
			.container(|c| c.absolute_position(70, 80).size(20.into()).hit_testable(true))
			.await;
		// Overlaps the corner root, and is declared after it.
		let cover = ctx
			.element("cover")
			.container(|c| c.absolute_position(10, 10).size(20.into()).hit_testable(true))
			.await;
		ctx.with(|ids: &mut Vec<Id>| ids.extend([corner.id(), placed.id(), cover.id()]))
			.await;
		loop {
			ctx.render().await;
		}
	});
	// Another mount's elements are roots of the same viewport.
	engine.mount(async move |ctx| {
		let other = ctx
			.element("other")
			.container(|c| c.absolute_position(100, 100).size(20.into()).hit_testable(true))
			.await;
		ctx.with(|ids: &mut Vec<Id>| ids.push(other.id())).await;
		loop {
			ctx.render().await;
		}
	});
	let _ = engine.evaluate(Size::new(128, 128), &frame_allocator);
	let &[corner, placed, cover, other] = engine.ctx().as_slice() else {
		panic!("expected four roots");
	};

	assert_eq!(engine.hit(window(5.0, 5.0)), Some(corner));
	assert_eq!(engine.hit(window(25.0, 25.0)), Some(cover));
	assert_eq!(engine.hit(window(15.0, 15.0)), Some(cover));
	assert_eq!(engine.hit(window(75.0, 85.0)), Some(placed));
	assert_eq!(engine.hit(window(110.0, 110.0)), Some(other));
	assert_eq!(engine.hit(window(50.0, 50.0)), None);
}

#[test]
pub(super) fn anchored_positions_follow_the_parent_box_and_the_evaluation_size() {
	let frame_allocator = bumpalo::Bump::new();
	let mut engine = Engine::with_context(Vec::new());
	engine.mount(async move |ctx| {
		let corner = ctx
			.element("corner")
			.container(|c| {
				c.position(Position::anchored(Anchor::End(8.0), Anchor::End(8.0)))
					.size(20.into())
					.hit_testable(true)
			})
			.await;
		let mut panel = ctx
			.element("panel")
			.container(|c| c.absolute_position(0, 0).size(60.into()))
			.await;
		let centered = panel
			.element("centered")
			.container(|c| {
				c.position(Position::anchored(Anchor::Center(0.0), Anchor::Center(5.0)))
					.size(20.into())
					.hit_testable(true)
			})
			.await;
		ctx.with(|ids: &mut Vec<Id>| ids.extend([corner.id(), centered.id()])).await;
		loop {
			ctx.render().await;
		}
	});
	// Converts layout units to normalized window coordinates for a square viewport of `extent` units.
	let at = |x: f32, y: f32, extent: f32| UiPoint::new(x / extent * 2.0 - 1.0, 1.0 - y / extent * 2.0);

	let _ = engine.evaluate(Size::new(128, 128), &frame_allocator);
	let &[corner, centered] = engine.ctx().as_slice() else {
		panic!("expected two anchored containers");
	};
	// 128 - 8 - 20 puts the corner container at 100 through 120 on both axes.
	assert_eq!(engine.hit(at(101.0, 101.0, 128.0)), Some(corner));
	assert_eq!(engine.hit(at(119.0, 119.0, 128.0)), Some(corner));
	assert_eq!(engine.hit(at(121.0, 121.0, 128.0)), None);
	// Centered in the 60 unit panel at 20 through 40, then moved down 5.
	assert_eq!(engine.hit(at(21.0, 26.0, 128.0)), Some(centered));
	assert_eq!(engine.hit(at(39.0, 44.0, 128.0)), Some(centered));
	assert_eq!(engine.hit(at(30.0, 23.0, 128.0)), None);

	// A larger evaluation size moves the root anchored to the end with it.
	let _ = engine.evaluate(Size::new(200, 200), &frame_allocator);
	assert_eq!(engine.hit(at(110.0, 110.0, 200.0)), None);
	assert_eq!(engine.hit(at(173.0, 173.0, 200.0)), Some(corner));
}

/// A UI timer resumes its task after its duration, and a pending one schedules the engine's next tick for when it
/// ends.
#[test]
pub(super) fn a_ui_timer_resumes_its_task_after_its_duration_and_schedules_the_next_tick() {
	let frame_allocator = bumpalo::Bump::new();
	let mut engine = Engine::with_context(0);

	engine.mount(async move |ctx| {
		ctx.wait(Duration::from_millis(5)).await;
		ctx.with(|hits| *hits += 1).await;
	});

	let _ = engine.evaluate(Size::new(100, 100), &frame_allocator);

	assert_eq!(*engine.ctx(), 0);

	std::thread::sleep(Duration::from_millis(20));
	engine.evaluate(Size::new(100, 100), &frame_allocator);

	assert_eq!(*engine.ctx(), 1);

	let allocator = bumpalo::Bump::new();
	let mut engine = Engine::new();
	engine.mount(async move |ctx| {
		let mut frame = ctx.element("frame").container(|c| c).await;
		ctx.wait(std::time::Duration::from_secs(3600)).await;
		frame.on(Events::Actuated).await;
	});
	engine.evaluate(Size::new(100, 100), &allocator);

	let tick = engine.next_tick().expect("A pending UI timer did not schedule a tick.");
	let now = std::time::Instant::now();
	assert!(tick > now + std::time::Duration::from_secs(3500));
	assert!(tick <= now + std::time::Duration::from_secs(3600));
}

/// A key's press and each of its repeats press the focused element; its release doesn't.
#[test]
pub(super) fn a_held_key_presses_the_focused_element_again_on_each_repeat() {
	let frame_allocator = bumpalo::Bump::new();
	let mut engine = Engine::with_context(0u32);

	engine.mount(async move |ctx| {
		let mut field = ctx.element("field").container(|c| c).await;
		field.request_focus().await;
		loop {
			field.on_key(Key::Backspace).await;
			ctx.with(|presses: &mut u32| *presses += 1).await;
		}
	});

	let _ = engine.evaluate(Size::new(100, 100), &frame_allocator);
	engine.update_key_state(Key::Backspace, false);
	engine.evaluate(Size::new(100, 100), &frame_allocator);
	assert_eq!(*engine.ctx(), 0, "a release presses nothing");
	engine.update_key_state(Key::Backspace, true);
	engine.evaluate(Size::new(100, 100), &frame_allocator);
	for _ in 0..2 {
		engine.repeat_key(Key::Backspace);
		engine.evaluate(Size::new(100, 100), &frame_allocator);
	}

	assert_eq!(*engine.ctx(), 3, "the press and its two repeats");
}
