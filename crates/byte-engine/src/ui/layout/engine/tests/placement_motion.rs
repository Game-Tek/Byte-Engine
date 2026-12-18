//! Tests of placement springs.

use super::*;
use crate::{accessibility::MotionPreference, ui::Spring};

fn row() -> Engine<f32> {
	mount(30.0f32, async move |ctx| {
		let mut panel = ctx.element("panel").container(|c| c.size(128.into()).flow(flow::row).placement(Spring::default())).await;
		let mut a = panel.element("a").container(|c| c.width(30.into()).height(20.into()).hit_testable(true)).await;
		let mut b = panel.element("b").container(|c| c.width(20.into()).height(20.into()).hit_testable(true)).await;
		b.element("inner").container(|c| c.size(10.into()).hit_testable(true)).await;
		let mut width = ctx.proactive(|w: &f32| *w);
		loop {
			let width = *width.next().await;
			a.update_container(|c| c.width(Sizing::pixels(width))).await;
		}
	})
}

fn frame(engine: &mut Engine<f32>, elapsed: MediaTime, serial: u32) -> (f32, Option<Geometry>) {
	let entry = tick_frame(engine, Size::new(128, 128), elapsed)
		.elements()
		.find(|e| e.placement.id == serial)
		.unwrap();
	(entry.placement.position.x(), entry.placement.clip)
}

const B: u32 = 3;
const INNER: u32 = 4;

#[test]
fn a_moved_child_is_drawn_from_where_it_stood_and_springs_to_its_place() {
	let mut engine = row();
	assert_eq!(frame(&mut engine, MediaTime::ZERO, B).0, 30.0);

	*engine.ctx_mut() = 60.0;
	assert_eq!(frame(&mut engine, step(), B).0, 30.0);
	let b = engine.find(["panel", "b"]).unwrap();
	assert_eq!((b.logical.x(), b.display.x()), (60.0, 30.0));
	assert!(engine.next_tick().is_some_and(|tick| tick <= std::time::Instant::now()));

	let moving = frame(&mut engine, step(), B).0;
	assert!(moving > 30.0 && moving < 60.0, "{moving}");

	for _ in 0..400 {
		frame(&mut engine, step(), B);
	}
	assert_eq!(frame(&mut engine, step(), B).0, 60.0);
	assert_eq!(engine.next_tick(), None);
}

#[test]
fn hits_use_where_the_flow_placed_a_child_while_it_is_drawn_elsewhere() {
	let mut engine = row();
	frame(&mut engine, MediaTime::ZERO, B);
	*engine.ctx_mut() = 60.0;
	frame(&mut engine, step(), B);

	let at = |x: f32| engine.geometry(engine.hit(window(x, 5.0)).unwrap()).unwrap().logical;
	assert_eq!(at(35.0).size.x(), 60.0);
	let inner = at(65.0);
	assert_eq!((inner.x(), inner.size.x()), (60.0, 10.0));
	assert_eq!(at(75.0).x(), 60.0);
}

#[test]
fn a_subtree_moves_with_its_shifted_parent_and_its_clip_follows_the_drawing() {
	let mut engine = row();
	frame(&mut engine, MediaTime::ZERO, B);
	*engine.ctx_mut() = 60.0;
	let (x, clip) = frame(&mut engine, step(), INNER);
	assert_eq!((x, clip.map(|c| c.x())), (30.0, Some(30.0)));
}

#[test]
fn reduced_motion_puts_a_child_in_place_on_the_next_frame() {
	let mut engine = row();
	engine.set_motion(MotionPreference::Reduced);
	frame(&mut engine, MediaTime::ZERO, B);
	*engine.ctx_mut() = 60.0;
	assert_eq!(frame(&mut engine, step(), B).0, 30.0);
	assert_eq!(frame(&mut engine, step(), B).0, 60.0);
	frame(&mut engine, step(), B);
	assert_eq!(engine.next_tick(), None);
}
