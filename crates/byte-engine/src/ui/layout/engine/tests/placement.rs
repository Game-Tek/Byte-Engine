//! Tests of clipping, sizes, roots, anchors, and timers.

use super::*;

#[test]
fn display_size_paints_and_clips_while_logical_size_places_and_hits() {
	let mut engine = mount((0usize, None::<ElementGeometry>), async move |ctx| {
		let mut panel = ctx.element("panel").container(|c| c.size(100.into()).display_width(40.into()).hit_testable(true).flow(flow::row)).await;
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

	eval_n(&mut engine, Size::new(100, 100), 2);
	let render = engine.render();
	let entry = |serial| render.elements().find(|e| e.placement.id == serial);
	assert_eq!(entry(1).unwrap().placement.size, Size::new(40, 100));
	let second = entry(3).unwrap();
	assert_eq!((second.placement.position.x(), second.placement.clip.map(|c| c.size)), (30.0, Some(Size::new(40, 100))));
	assert!(entry(4).is_none());

	let g = engine.ctx().1.unwrap();
	assert_eq!((g.logical.size, g.display.size, g.display.position), (Size::new(100, 100), Size::new(40, 100), g.logical.position));

	click(&mut engine, UiPoint::new(0.4, 0.0));
	eval100(&mut engine);
	assert_eq!(engine.ctx().0, 1);
}

#[test]
fn retained_hits_preserve_clipping_and_ignore_decoration_after_frame_reset() {
	let mut allocator = bumpalo::Bump::new();
	let mut engine = mount_unit(async move |ctx| {
		let mut root = ctx.element("root").container(|c| c).await;
		let mut parent = root.element("parent").container(|c| c.absolute_position(10, 10).size(40.into())).await;
		let _child = parent.element("child").container(|c| c.absolute_position(25, 25).size(40.into()).hit_testable(true)).await;
		let _decoration = root.element("decoration").container(|c| c.absolute_position(0, 0).size(100.into()).hit_testable(false)).await;
		loop {
			ctx.render().await;
		}
	});
	let (inside, outside) = (UiPoint::new(-0.2, 0.2), UiPoint::new(0.2, -0.2));
	let target = {
		let snapshot = engine.evaluate(Size::new(100, 100), &allocator);
		assert_eq!(snapshot.hit(outside, None), None);
		snapshot.hit(inside, None).unwrap()
	};
	allocator.reset();
	assert_eq!(engine.hit(inside), Some(target));
	assert_eq!(engine.hit(outside), None);
}

#[test]
fn every_root_is_laid_out_from_the_viewport_and_later_roots_paint_over_earlier_ones() {
	let mut engine = mount(Vec::new(), async move |ctx| {
		let corner = ctx.element("corner").container(|c| c.size(20.into()).hit_testable(true)).await;
		let placed = ctx.element("placed").container(|c| c.absolute_position(70, 80).size(20.into()).hit_testable(true)).await;
		let cover = ctx.element("cover").container(|c| c.absolute_position(10, 10).size(20.into()).hit_testable(true)).await;
		ctx.with(|ids: &mut Vec<Id>| ids.extend([corner.id(), placed.id(), cover.id()])).await;
		loop {
			ctx.render().await;
		}
	});
	engine.mount(async move |ctx| {
		let other = ctx.element("other").container(|c| c.absolute_position(100, 100).size(20.into()).hit_testable(true)).await;
		ctx.with(|ids: &mut Vec<Id>| ids.push(other.id())).await;
		loop {
			ctx.render().await;
		}
	});
	eval128(&mut engine);
	let &[corner, placed, cover, other] = engine.ctx().as_slice() else { panic!("expected four roots") };
	for (x, y, expected) in [
		(5.0, 5.0, Some(corner)),
		(25.0, 25.0, Some(cover)),
		(15.0, 15.0, Some(cover)),
		(75.0, 85.0, Some(placed)),
		(110.0, 110.0, Some(other)),
		(50.0, 50.0, None),
	] {
		assert_eq!(engine.hit(window(x, y)), expected);
	}
}

#[test]
fn anchored_positions_follow_the_parent_box_and_the_evaluation_size() {
	let mut engine = mount(Vec::new(), async move |ctx| {
		let corner = ctx.element("corner").container(|c| {
			c.position(Position::anchored(Anchor::End(8.0), Anchor::End(8.0))).size(20.into()).hit_testable(true)
		}).await;
		let mut panel = ctx.element("panel").container(|c| c.absolute_position(0, 0).size(60.into())).await;
		let centered = panel.element("centered").container(|c| {
			c.position(Position::anchored(Anchor::Center(0.0), Anchor::Center(5.0))).size(20.into()).hit_testable(true)
		}).await;
		ctx.with(|ids: &mut Vec<Id>| ids.extend([corner.id(), centered.id()])).await;
		loop {
			ctx.render().await;
		}
	});
	eval128(&mut engine);
	let &[corner, centered] = engine.ctx().as_slice() else { panic!("expected two anchored containers") };
	for (x, y, expected) in [
		(101.0, 101.0, Some(corner)),
		(119.0, 119.0, Some(corner)),
		(121.0, 121.0, None),
		(21.0, 26.0, Some(centered)),
		(39.0, 44.0, Some(centered)),
		(30.0, 23.0, None),
	] {
		assert_eq!(engine.hit(window(x, y)), expected);
	}

	let big = Size::new(200, 200);
	eval(&mut engine, big);
	assert_eq!(engine.hit(pt(big, 110.0, 110.0)), None);
	assert_eq!(engine.hit(pt(big, 173.0, 173.0)), Some(corner));
}

#[test]
fn a_ui_timer_resumes_its_task_after_its_duration_and_schedules_the_next_tick() {
	let mut engine = mount(0, async move |ctx| {
		ctx.wait(Duration::from_millis(5)).await;
		ctx.with(|hits| *hits += 1).await;
	});
	eval100(&mut engine);
	assert_eq!(*engine.ctx(), 0);
	std::thread::sleep(Duration::from_millis(20));
	eval100(&mut engine);
	assert_eq!(*engine.ctx(), 1);

	let mut engine = mount_unit(async move |ctx| {
		let mut frame = ctx.element("frame").container(|c| c).await;
		ctx.wait(Duration::from_secs(3600)).await;
		frame.on(Events::Actuated).await;
	});
	eval100(&mut engine);
	let tick = engine.next_tick().unwrap();
	let now = std::time::Instant::now();
	assert!(tick > now + Duration::from_secs(3500) && tick <= now + Duration::from_secs(3600));
}

#[test]
fn a_held_key_presses_the_focused_element_again_on_each_repeat() {
	let mut engine = mount(0u32, async move |ctx| {
		let mut field = ctx.element("field").container(|c| c).await;
		field.request_focus().await;
		loop {
			field.on_key(Key::Backspace).await;
			ctx.with(|presses: &mut u32| *presses += 1).await;
		}
	});
	eval100(&mut engine);
	engine.update_key_state(Key::Backspace, false);
	eval100(&mut engine);
	assert_eq!(*engine.ctx(), 0);
	engine.update_key_state(Key::Backspace, true);
	eval100(&mut engine);
	for _ in 0..2 {
		engine.repeat_key(Key::Backspace);
		eval100(&mut engine);
	}
	assert_eq!(*engine.ctx(), 3);
}

/// Mounts a 40 by 20 note against the bottom-right corner of a 100 by 100 window, with `fallbacks` to try, that stays
/// clear of where the pointer stood when it was declared. Returns the note's top-left corner and the place it read.
fn note_clear_of_pointer(pointer: (f32, f32), fallbacks: &'static [(Anchor, Anchor)]) -> ((f32, f32), Option<u8>) {
	let mut engine = mount(None::<u8>, async move |ctx| {
		let pointer = ctx.pointer().await.position;
		let position = fallbacks
			.iter()
			.fold(Position::anchored(Anchor::End(0.0), Anchor::End(0.0)), |position, &(x, y)| position.or(x, y))
			.clear_of(pointer);
		let note = ctx.element("note").container(move |c| c.position(position).width(40.into()).height(20.into())).await;
		note.extent_change(LayoutExtent::default()).await;
		let choice = note.position_choice().await;
		ctx.with(move |read| *read = choice).await;
	});
	engine.pointer_moved(pt100(pointer.0, pointer.1));
	eval100(&mut engine);
	let logical = engine.find(["note"]).unwrap().logical;
	((logical.x(), logical.y()), *engine.ctx())
}

#[test]
fn a_position_takes_its_first_place_clear_of_the_keep_out_box() {
	const TOP_RIGHT: (Anchor, Anchor) = (Anchor::End(0.0), Anchor::Start(0.0));
	const TOP_LEFT: (Anchor, Anchor) = (Anchor::Start(0.0), Anchor::Start(0.0));
	const SAME_PLACE: (Anchor, Anchor) = (Anchor::End(0.0), Anchor::End(0.0));
	// The pointer is elsewhere, so the note keeps its own place.
	assert_eq!(note_clear_of_pointer((10.0, 50.0), &[TOP_RIGHT]), ((60.0, 80.0), Some(0)));
	// The pointer is where the note would land, so it takes the fallback.
	assert_eq!(note_clear_of_pointer((80.0, 90.0), &[TOP_RIGHT]), ((60.0, 0.0), Some(1)));
	// Fallbacks are tried in order, past one that is under the pointer too.
	assert_eq!(note_clear_of_pointer((80.0, 90.0), &[SAME_PLACE, TOP_LEFT]), ((0.0, 0.0), Some(2)));
	// No place is clear, so the note stays where it was asked to be.
	assert_eq!(note_clear_of_pointer((80.0, 90.0), &[SAME_PLACE]), ((60.0, 80.0), Some(0)));
	assert_eq!(note_clear_of_pointer((80.0, 90.0), &[]), ((60.0, 80.0), Some(0)));
}

#[test]
fn a_placed_container_stays_when_the_pointer_moves_onto_it() {
	let mut engine = mount_unit(async move |ctx| {
		let pointer = ctx.pointer().await.position;
		let position = Position::anchored(Anchor::End(0.0), Anchor::End(0.0))
			.or(Anchor::End(0.0), Anchor::Start(0.0))
			.clear_of(pointer);
		ctx.element("note").container(move |c| c.position(position).width(40.into()).height(20.into())).await;
	});
	engine.pointer_moved(pt100(10.0, 10.0));
	eval100(&mut engine);
	engine.pointer_moved(pt100(80.0, 90.0));
	eval_n(&mut engine, Size::new(100, 100), 2);
	let logical = engine.find(["note"]).unwrap().logical;
	assert_eq!((logical.x(), logical.y()), (60.0, 80.0));
}

#[test]
fn a_keep_out_box_overlaps_by_area_and_not_by_touching() {
	// A 40 by 20 note against the bottom-right corner of a 100 by 100 window covers x 60 to 100 and y 80 to 100.
	for (keep_out, top) in [
		(Geometry::new(Location3::new(20, 80, 0), Size::new(40, 20)), 80.0),
		(Geometry::new(Location3::new(20, 80, 0), Size::new(41, 20)), 0.0),
	] {
		let mut engine = mount_unit(async move |ctx| {
			let position = Position::anchored(Anchor::End(0.0), Anchor::End(0.0))
				.or(Anchor::End(0.0), Anchor::Start(0.0))
				.clear_of(keep_out);
			ctx.element("note").container(move |c| c.position(position).width(40.into()).height(20.into())).await;
		});
		eval100(&mut engine);
		assert_eq!(engine.find(["note"]).unwrap().logical.y(), top);
	}
}
