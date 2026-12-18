//! Tests of placement springs; see [Placement motion](/docs/reference/gui/layout#placement-motion).

use super::*;
use crate::{accessibility::MotionPreference, simulation::time::MediaTime, ui::Spring};

/// Mounts a row with a placement spring holding `a`, as wide as the context says, then `b`, 20 wide, which holds
/// `inner`. Every element is hit testable. The component waits only on the width, so it never asks for frames itself.
fn row() -> Engine<f32> {
	let mut engine = Engine::with_context(30.0f32);
	engine.mount(async move |ctx| {
		let mut panel = ctx
			.element("panel")
			.container(|c| c.size(128.into()).flow(flow::row).placement(Spring::default()))
			.await;
		let mut a = panel
			.element("a")
			.container(|c| c.width(30.into()).height(20.into()).hit_testable(true))
			.await;
		let mut b = panel
			.element("b")
			.container(|c| c.width(20.into()).height(20.into()).hit_testable(true))
			.await;
		b.element("inner")
			.container(|c| c.size(10.into()).hit_testable(true))
			.await;
		let mut width = ctx.proactive(|width: &f32| *width);
		loop {
			let width = *width.next().await;
			a.update_container(|c| c.width(Sizing::pixels(width))).await;
		}
	});
	engine
}

/// Evaluates and renders one frame `elapsed` after the last, and returns where `serial` is drawn and its paint clip.
fn frame(engine: &mut Engine<f32>, elapsed: MediaTime, serial: u32) -> (f32, Option<Geometry>) {
	let allocator = bumpalo::Bump::new();
	engine.advance_clock(elapsed);
	engine.evaluate(Size::new(128, 128), &allocator);
	let render = engine.render();
	let entry = render
		.elements()
		.find(|element| element.placement.id == serial)
		.expect("the element is drawn");
	(entry.placement.position.x(), entry.placement.clip)
}

const B: u32 = 3;
const INNER: u32 = 4;
/// One frame at 60 frames a second, near enough.
fn step() -> MediaTime {
	MediaTime::from_millis(16)
}

#[test]
fn a_moved_child_is_drawn_from_where_it_stood_and_springs_to_its_place() {
	let mut engine = row();
	assert_eq!(frame(&mut engine, MediaTime::ZERO, B).0, 30.0, "a first layout draws every child in place");

	*engine.ctx_mut() = 60.0;
	assert_eq!(frame(&mut engine, step(), B).0, 30.0, "the frame that places it draws it where it stood");
	assert_eq!(engine.find(["panel", "b"]).unwrap().logical.x(), 60.0);
	assert_eq!(engine.find(["panel", "b"]).unwrap().display.x(), 30.0);
	assert!(engine.next_tick().is_some_and(|tick| tick <= std::time::Instant::now()));

	let moving = frame(&mut engine, step(), B).0;
	assert!(moving > 30.0 && moving < 60.0, "the spring moves it toward its place: {moving}");

	for _ in 0..400 {
		frame(&mut engine, step(), B);
	}
	assert_eq!(frame(&mut engine, step(), B).0, 60.0);
	assert_eq!(engine.next_tick(), None, "a settled spring asks for no frame");
}

#[test]
fn hits_use_where_the_flow_placed_a_child_while_it_is_drawn_elsewhere() {
	let mut engine = row();
	frame(&mut engine, MediaTime::ZERO, B);
	*engine.ctx_mut() = 60.0;
	frame(&mut engine, step(), B);

	// `b` is drawn from x 30 but placed at 60, and its inner child at 60 to 70.
	let at = |engine: &Engine<f32>, x: f32| {
		let hit = engine.hit(window(x, 5.0)).expect("something is under the pointer");
		engine.geometry(hit).unwrap().logical
	};
	assert_eq!(at(&engine, 35.0).size.x(), 60.0, "a, now 60 wide, is under x 35");
	let inner = at(&engine, 65.0);
	assert_eq!((inner.x(), inner.size.x()), (60.0, 10.0), "inner, at its target, is under x 65");
	assert_eq!(at(&engine, 75.0).x(), 60.0, "b, at its target, is under x 75");
}

#[test]
fn a_subtree_moves_with_its_shifted_parent_and_its_clip_follows_the_drawing() {
	let mut engine = row();
	frame(&mut engine, MediaTime::ZERO, B);
	*engine.ctx_mut() = 60.0;
	let (x, clip) = frame(&mut engine, step(), INNER);
	assert_eq!(x, 30.0, "inner is drawn where its parent is");
	assert_eq!(clip.map(|clip| clip.x()), Some(30.0), "b's clip moves with b's drawing");
}

#[test]
fn reduced_motion_puts_a_child_in_place_on_the_next_frame() {
	let mut engine = row();
	engine.set_motion(MotionPreference::Reduced);
	frame(&mut engine, MediaTime::ZERO, B);
	*engine.ctx_mut() = 60.0;
	assert_eq!(frame(&mut engine, step(), B).0, 30.0);
	assert_eq!(frame(&mut engine, step(), B).0, 60.0);
	// The jump drew with motion blur, which one more render draws still; then nothing moves.
	frame(&mut engine, step(), B);
	assert_eq!(engine.next_tick(), None);
}
