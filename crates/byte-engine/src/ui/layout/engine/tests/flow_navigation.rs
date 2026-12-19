//! Tests of how flows guide focus: sequences, wrapping, reveal, and focus box.

use super::*;
use crate::ui::{
	ElementGeometry, Scroll,
	flow::{FlowInput, FlowOutput},
};

#[derive(Default)]
struct Log {
	focused: Vec<&'static str>,
	focus_box: Option<ElementGeometry>,
}

fn shelf(
	flow: impl crate::ui::flow::FlowFunction + 'static,
	setup: impl Fn(Properties<'_, Container>) -> Properties<'_, Container> + 'static,
) -> Engine<Log> {
	mount(Log::default(), async move |ctx| {
		let mut shelf = ctx.element("shelf").container(move |c| setup(c.width(300.into()).height(100.into()).clip(true).flow(flow))).await;
		for name in ["c0", "c1", "c2", "c3", "c4"] {
			shelf.element(name).component(async move |ctx| {
				let card = ctx.element("card").container(|c| c.width(100.into()).height(40.into()).focusable(true)).await;
				loop {
					card.focus_change(false).await;
					ctx.with(move |log: &mut Log| log.focused.push(name)).await;
					card.focus_change(true).await;
				}
			}).await;
		}
		let ring = ctx.element("ring").container(|c| c.depth(Depth::absolute(1))).await;
		let mut known = None;
		loop {
			known = ring.focus_box_change(known).await;
			ctx.with(move |log: &mut Log| log.focus_box = known).await;
		}
	})
}

fn settle(engine: &mut Engine<Log>) {
	settle_in(engine, Size::new(400, 200));
}

fn moved(engine: &mut Engine<Log>, direction: Direction) -> Option<&'static str> {
	engine.move_focus(direction);
	settle(engine);
	engine.ctx().focused.last().copied()
}

fn card(engine: &Engine<Log>, name: &str) -> Geometry {
	engine.find(["shelf", name, "card"]).unwrap().logical
}

fn zigzag(input: FlowInput) -> FlowOutput {
	let cursor = input.cursor();
	let lifted = (cursor.x() / 100.0).round() as i32 % 2 == 1;
	FlowOutput::new(
		Offset::new(cursor.x(), if lifted { 60.0 } else { 0.0 }),
		Offset::new(cursor.x() + input.child_size().x(), cursor.y()),
	)
}

#[test]
fn a_move_along_a_sequence_walks_its_children_in_order() {
	let mut engine = shelf(zigzag, |c| c);
	settle(&mut engine);
	assert_eq!(engine.ctx().focused.as_slice(), ["c0"]);
	for expected in ["c1", "c2", "c3", "c4"] {
		assert_eq!(moved(&mut engine, Direction::Right), Some(expected));
	}
	let before = engine.ctx().focused.len();
	moved(&mut engine, Direction::Right);
	assert_eq!(engine.ctx().focused.len(), before);
	assert_eq!(moved(&mut engine, Direction::Left), Some("c3"));
}

#[test]
fn a_sequence_with_focus_wraps_loops_past_its_ends() {
	let mut engine = shelf(flow::row, |c| c.focus_wraps(true));
	settle(&mut engine);
	assert_eq!(moved(&mut engine, Direction::Left), Some("c4"));
	assert_eq!(moved(&mut engine, Direction::Right), Some("c0"));
}

#[test]
fn focus_scrolls_the_focused_element_into_view_by_the_nearest_edge() {
	let mut engine = shelf(flow::row, |c| c.scroll(Scroll::x()));
	settle(&mut engine);
	for _ in 0..3 {
		moved(&mut engine, Direction::Right);
	}
	assert_eq!(engine.ctx().focused.last().copied(), Some("c3"));
	assert_eq!(card(&engine, "c3").x(), 200.0);
	moved(&mut engine, Direction::Left);
	assert_eq!(card(&engine, "c2").x(), 100.0);
	moved(&mut engine, Direction::Left);
	moved(&mut engine, Direction::Left);
	assert_eq!(card(&engine, "c0").x(), 0.0);
	assert_eq!(engine.ctx().focus_box.unwrap().logical, card(&engine, "c0"));
}

#[test]
fn focus_in_a_snapping_container_rests_on_a_snap_point_that_shows_it() {
	let mut engine = shelf(flow::row_with_gap(20), |c| c.scroll(Scroll::x().snap()));
	settle(&mut engine);
	for _ in 0..3 {
		moved(&mut engine, Direction::Right);
	}
	assert_eq!(engine.ctx().focused.last().copied(), Some("c3"));
	assert_eq!(card(&engine, "c3").x(), 120.0);
}

#[test]
fn the_focus_box_follows_focus_moves() {
	let mut engine = shelf(flow::row, |c| c);
	settle(&mut engine);
	assert_eq!(engine.ctx().focus_box.map(|b| b.logical), Some(card(&engine, "c0")));
	moved(&mut engine, Direction::Right);
	assert_eq!(engine.ctx().focus_box.map(|b| b.logical), Some(card(&engine, "c1")));
}
