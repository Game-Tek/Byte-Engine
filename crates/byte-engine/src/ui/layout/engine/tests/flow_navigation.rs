//! Tests of how flows guide focus: moves along a sequence, wrapping, revealing the focused element in a container with
//! a scroll, and following the focused element's box. See [Sequences](/docs/reference/gui/focus#sequences) and
//! [Reveal](/docs/reference/gui/focus#reveal).

use super::*;
use crate::{
	simulation::time::MediaTime,
	ui::{ElementGeometry, Scroll, flow::{FlowInput, FlowOutput}},
};

/// What the cards and the ring tell the test.
#[derive(Default)]
struct Log {
	/// Each card's name, each time it gains focus.
	focused: Vec<&'static str>,
	/// The focus box the ring's last wait resolved with.
	focus_box: Option<ElementGeometry>,
}

const NAMES: [&str; 5] = ["c0", "c1", "c2", "c3", "c4"];

/// Mounts `shelf`, a 300 by 100 row at the origin set up by `shelf`, holding five focusable 100 by 40 cards `c0` to
/// `c4` placed by `flow`, each in a component of its own, and a ring that follows the focus box.
fn shelf(
	flow: impl crate::ui::flow::FlowFunction + 'static,
	setup: impl Fn(Properties<'_, Container>) -> Properties<'_, Container> + 'static,
) -> Engine<Log> {
	let mut engine = Engine::with_context(Log::default());
	engine.mount(async move |ctx| {
		let mut shelf = ctx
			.element("shelf")
			.container(move |c| setup(c.width(300.into()).height(100.into()).clip(true).flow(flow)))
			.await;
		for name in NAMES {
			shelf
				.element(name)
				.component(async move |ctx| {
					let card = ctx
						.element("card")
						.container(|c| c.width(100.into()).height(40.into()).focusable(true))
						.await;
					loop {
						card.focus_change(false).await;
						ctx.with(move |log: &mut Log| log.focused.push(name)).await;
						card.focus_change(true).await;
					}
				})
				.await;
		}
		let ring = ctx.element("ring").container(|c| c.depth(Depth::absolute(1))).await;
		let mut known = None;
		loop {
			known = ring.focus_box_change(known).await;
			ctx.with(move |log: &mut Log| log.focus_box = known).await;
		}
	});
	engine
}

/// Evaluates and renders one frame 16 ms after the last.
fn frame(engine: &mut Engine<Log>) {
	let allocator = bumpalo::Bump::new();
	engine.advance_clock(MediaTime::from_millis(16));
	engine.evaluate(Size::new(400, 200), &allocator);
	engine.render();
}

/// Queues `direction`, renders frames until nothing asks for one, and returns the card that last gained focus.
fn moved(engine: &mut Engine<Log>, direction: Direction) -> Option<&'static str> {
	engine.move_focus(direction);
	settle(engine);
	engine.ctx().focused.last().copied()
}

/// Renders frames until nothing asks for one, failing after two seconds of frames.
fn settle(engine: &mut Engine<Log>) {
	for _ in 0..120 {
		frame(engine);
		if engine.next_tick().is_none() {
			return;
		}
	}
	panic!("The engine still asks for frames after two seconds of them.");
}

/// The logical box of the card `name`, which hits and moves use.
fn card(engine: &Engine<Log>, name: &str) -> crate::ui::Geometry {
	engine.find(["shelf", name, "card"]).expect("the card is laid out").logical
}

/// Places each card 100 across from the last, and lifts every second one 60 down, so a card's neighbors in the
/// row lie outside its beam while the next card but one lies in it.
fn zigzag(input: FlowInput) -> FlowOutput {
	let cursor = input.cursor();
	let lifted = (cursor.x() / 100.0).round() as i32 % 2 == 1;
	let offset = Offset::new(cursor.x(), if lifted { 60.0 } else { 0.0 });
	FlowOutput::new(offset, Offset::new(cursor.x() + input.child_size().x(), cursor.y()))
}

/// A row is a sequence, so a move along it goes to the next card in order: the lifted neighbor rather than the
/// card in line, and a clipped card past the shelf's edge. Past the last card focus stays, and a move back walks
/// the other way.
#[test]
fn a_move_along_a_sequence_walks_its_children_in_order() {
	let mut engine = shelf(zigzag, |c| c);
	settle(&mut engine);
	assert_eq!(engine.ctx().focused.as_slice(), ["c0"], "kept focus: the first card");
	assert_eq!(moved(&mut engine, Direction::Right), Some("c1"), "the next card, out of the first one's beam");
	assert_eq!(moved(&mut engine, Direction::Right), Some("c2"));
	assert_eq!(moved(&mut engine, Direction::Right), Some("c3"), "a card the shelf clips");
	assert_eq!(moved(&mut engine, Direction::Right), Some("c4"));
	let before = engine.ctx().focused.len();
	moved(&mut engine, Direction::Right);
	assert_eq!(engine.ctx().focused.len(), before, "past the last card focus stays");
	assert_eq!(moved(&mut engine, Direction::Left), Some("c3"));
}

/// A sequence with focus wraps comes back at its first card past its last, and the other way.
#[test]
fn a_sequence_with_focus_wraps_loops_past_its_ends() {
	let mut engine = shelf(flow::row, |c| c.focus_wraps(true));
	settle(&mut engine);
	assert_eq!(moved(&mut engine, Direction::Left), Some("c4"), "back past the first card");
	assert_eq!(moved(&mut engine, Direction::Right), Some("c0"), "on past the last card");
}

/// Focus that lands on a card outside a scrolling shelf scrolls the shelf by as little as shows it, and a card that
/// already shows moves nothing. Hits and the focus box follow the content.
#[test]
fn focus_scrolls_the_focused_element_into_view_by_the_nearest_edge() {
	let mut engine = shelf(flow::row, |c| c.scroll(Scroll::x()));
	settle(&mut engine);
	for _ in 0..3 {
		moved(&mut engine, Direction::Right);
	}
	assert_eq!(engine.ctx().focused.last().copied(), Some("c3"));
	assert_eq!(card(&engine, "c3").x(), 200.0, "the card's end meets the shelf's end");
	moved(&mut engine, Direction::Left);
	assert_eq!(card(&engine, "c2").x(), 100.0, "a card that shows moves nothing");
	moved(&mut engine, Direction::Left);
	moved(&mut engine, Direction::Left);
	assert_eq!(card(&engine, "c0").x(), 0.0, "the card's start meets the shelf's start");
	let focus_box = engine.ctx().focus_box.expect("a card is focused");
	assert_eq!(focus_box.logical, card(&engine, "c0"), "the ring saw where the focused card ended");
}

/// A shelf with snap rests at the snap point nearest the nearest-edge position among those that show the whole
/// card, not at the nearest-edge position itself.
#[test]
fn focus_in_a_snapping_container_rests_on_a_snap_point_that_shows_it() {
	let mut engine = shelf(flow::row_with_gap(20), |c| c.scroll(Scroll::x().snap()));
	settle(&mut engine);
	for _ in 0..3 {
		moved(&mut engine, Direction::Right);
	}
	assert_eq!(engine.ctx().focused.last().copied(), Some("c3"));
	// Cards start at 0, 120, 240, 360, and 480, so the range ends at 280 and the third card's nearest edge is 160.
	// The snap points that show the card [360, 460] are 240 and 280; 240 is nearer 160.
	assert_eq!(card(&engine, "c3").x(), 120.0, "the shelf rests at 240");
}

/// The focus box follows a move at once, as the logical box a geometry read reports.
#[test]
fn the_focus_box_follows_focus_moves() {
	let mut engine = shelf(flow::row, |c| c);
	settle(&mut engine);
	assert_eq!(engine.ctx().focus_box.map(|focus_box| focus_box.logical), Some(card(&engine, "c0")));
	moved(&mut engine, Direction::Right);
	assert_eq!(engine.ctx().focus_box.map(|focus_box| focus_box.logical), Some(card(&engine, "c1")));
}
