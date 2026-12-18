//! Tests of containers that scroll; see [Scrolling](/docs/reference/gui/layout#scrolling).

use super::*;
use crate::{
	accessibility::MotionPreference,
	simulation::time::MediaTime,
	ui::{Offset, Scroll, Values},
};

/// What the list component tells the test, and what the test asks of it.
#[derive(Default)]
struct Feed {
	/// How many times the second row actuated.
	clicks: u32,
	/// The panel's scroll as its last scroll-change wait saw it.
	seen: Option<Values<Offset>>,
	/// Where the test asks the panel to scroll.
	to: Option<Offset>,
}

/// One row of the list: 128 by 40 and hit testable.
fn row(c: Properties<'_, Container>) -> Properties<'_, Container> {
	c.width(128.into()).height(40.into()).hit_testable(true)
}

/// Mounts `panel`, 128 by 60 at the origin, holding five hit-testable rows `r0` to `r4`, 128 by 40, in a column, so
/// its content is 200 tall and it scrolls down 140 at most; and `bar`, a strip placed absolutely at its right edge.
fn list(scroll: Scroll) -> Engine<Feed> {
	let mut engine = Engine::with_context(Feed::default());
	engine.mount(async move |ctx| {
		let mut panel = ctx
			.element("panel")
			.container(move |c| c.width(128.into()).height(60.into()).flow(flow::column).scroll(scroll))
			.await;
		panel.element("r0").container(row).await;
		let mut clicked = panel.element("r1").container(row).await;
		for key in ["r2", "r3", "r4"] {
			panel.element(key).container(row).await;
		}
		panel
			.element("bar")
			.container(|c| c.absolute_position(120, 0).width(8.into()).height(60.into()))
			.await;
		enum Woke {
			Click,
			Seen(Values<Offset>),
			To(Option<Offset>),
		}
		let mut to = ctx.proactive(|feed: &Feed| feed.to);
		let mut known = Values {
			target: Offset::new(0, 0),
			current: Offset::new(0, 0),
		};
		loop {
			let woke = utils::r#async::select! {
				_ = clicked.on(Events::Actuated) => Woke::Click,
				seen = panel.scroll_change(known) => Woke::Seen(seen),
				to = to.next() => Woke::To(*to),
			};
			match woke {
				Woke::Click => ctx.with(|feed: &mut Feed| feed.clicks += 1).await,
				Woke::Seen(seen) => {
					known = seen;
					ctx.with(move |feed: &mut Feed| feed.seen = Some(seen)).await;
				}
				Woke::To(Some(offset)) => panel.scroll_to(offset).await,
				Woke::To(None) => {}
			}
		}
	});
	engine
}

/// One frame at 60 frames a second, near enough.
fn step() -> MediaTime {
	MediaTime::from_millis(16)
}

/// Evaluates and renders one frame `elapsed` after the last.
fn frame(engine: &mut Engine<Feed>, elapsed: MediaTime) {
	let allocator = bumpalo::Bump::new();
	engine.advance_clock(elapsed);
	engine.evaluate(Size::new(128, 128), &allocator);
	engine.render();
}

/// Renders frames until nothing asks for one, at most `frames`, and reports whether it got there.
fn settle(engine: &mut Engine<Feed>, frames: usize) -> bool {
	for _ in 0..frames {
		if engine.next_tick().is_none() {
			return true;
		}
		frame(engine, step());
	}
	engine.next_tick().is_none()
}

/// Where the first row is placed, which hits use, and where it's drawn, as y.
fn first_row(engine: &Engine<Feed>) -> (f32, f32) {
	let geometry = engine.find(["panel", "r0"]).expect("the first row is laid out");
	(geometry.logical.y(), geometry.display.y())
}

/// Presses at `from`, moves down the `path` one frame apart, and releases at the last point, all at x 10, then
/// renders the frame that applies the release.
fn drag(engine: &mut Engine<Feed>, from: f32, path: &[f32]) {
	assert!(engine.pointer_pressed(window(10.0, from)));
	for &y in path {
		engine.pointer_moved(window(10.0, y));
		frame(engine, step());
	}
	engine.pointer_released(window(10.0, *path.last().expect("a drag has a path")));
	frame(engine, step());
}

#[test]
fn a_scroll_delta_moves_the_flow_children_and_hits_follow() {
	let mut engine = list(Scroll::y());
	frame(&mut engine, MediaTime::ZERO);
	engine.pointer_moved(window(10.0, 10.0));
	engine.update_scroll_state(UiVector::new(0.0, -30.0));
	frame(&mut engine, step());
	assert_eq!(first_row(&engine), (-30.0, -30.0), "the content moved up by the delta at once");
	let second = engine.find(["panel", "r1"]).unwrap().logical;
	let hit = engine.hit(window(10.0, 15.0)).expect("a row is under the pointer");
	assert_eq!(engine.geometry(hit).unwrap().logical, second, "the second row, moved to y 10, takes the hit");
	assert_eq!(engine.find(["panel", "bar"]).unwrap().logical.y(), 0.0, "an absolute child stays put");

	engine.update_scroll_state(UiVector::new(0.0, -1000.0));
	frame(&mut engine, step());
	assert_eq!(first_row(&engine).0, -140.0, "the position stops at the end of the range");
	engine.update_scroll_state(UiVector::new(0.0, 1000.0));
	frame(&mut engine, step());
	assert_eq!(first_row(&engine).0, 0.0);
	assert!(settle(&mut engine, 10), "a delta leaves nothing moving");
}

#[test]
fn a_drag_scrolls_and_its_release_flings_until_the_fling_stops() {
	let mut engine = list(Scroll::y());
	frame(&mut engine, MediaTime::ZERO);
	// The press lands on the second row; the first move passes the threshold, so the content follows from y 42.
	drag(&mut engine, 50.0, &[42.0, 40.0, 38.0, 36.0, 34.0, 32.0]);
	let released = first_row(&engine).0;
	assert!(released < -10.0, "the content followed the pointer, then the fling moved it on: {released}");
	assert!(settle(&mut engine, 2000), "a fling stops");
	let (placed, drawn) = first_row(&engine);
	assert!(placed < released && placed > -140.0, "it glided on within the range: {placed}");
	assert_eq!(placed, drawn);
	assert_eq!(engine.ctx().clicks, 0, "a press that scrolls never actuates");
}

#[test]
fn a_drag_across_a_scroll_that_only_goes_down_stays_a_click() {
	let mut engine = list(Scroll::y());
	frame(&mut engine, MediaTime::ZERO);
	assert!(engine.pointer_pressed(window(10.0, 50.0)));
	engine.pointer_moved(window(30.0, 51.0));
	frame(&mut engine, step());
	engine.pointer_released(window(30.0, 51.0));
	frame(&mut engine, step());
	assert_eq!(first_row(&engine), (0.0, 0.0));
	assert_eq!(engine.ctx().clicks, 1);
}

#[test]
fn content_dragged_past_an_end_stretches_and_springs_back_after_the_release() {
	let mut engine = list(Scroll::y());
	frame(&mut engine, MediaTime::ZERO);
	assert!(engine.pointer_pressed(window(10.0, 10.0)));
	engine.pointer_moved(window(10.0, 20.0));
	frame(&mut engine, step());
	engine.pointer_moved(window(10.0, 80.0));
	frame(&mut engine, step());
	// 60 past the start of a 60 tall panel places it (1 − 1 / 1.55) × 60 down.
	let stretched = first_row(&engine).0;
	assert!((stretched - (1.0 - 1.0 / 1.55) * 60.0).abs() < 1e-3, "{stretched}");

	engine.pointer_released(window(10.0, 80.0));
	frame(&mut engine, step());
	let (placed, drawn) = first_row(&engine);
	assert_eq!(placed, 0.0, "hits use the end at once");
	assert!(drawn > 0.0, "the drawing is still past the end: {drawn}");
	assert!(settle(&mut engine, 2000));
	assert_eq!(first_row(&engine), (0.0, 0.0));
}

#[test]
fn a_snapping_release_heads_to_a_snap_point_that_hits_use_at_once() {
	let mut engine = list(Scroll::y().snap());
	frame(&mut engine, MediaTime::ZERO);
	drag(&mut engine, 50.0, &[42.0, 40.0, 38.0, 36.0, 34.0, 32.0]);
	let (placed, drawn) = first_row(&engine);
	assert!([0.0, -40.0, -80.0, -120.0, -140.0].contains(&placed), "{placed}");
	assert!(placed < 0.0, "the projected end is past the first snap point");
	assert_ne!(placed, drawn, "the drawing springs there");
	assert!(settle(&mut engine, 2000));
	assert_eq!(first_row(&engine), (placed, placed));
}

#[test]
fn a_press_on_flinging_content_stops_it_and_never_actuates() {
	let mut engine = list(Scroll::y());
	frame(&mut engine, MediaTime::ZERO);
	drag(&mut engine, 50.0, &[42.0, 40.0, 38.0, 36.0, 34.0, 32.0]);
	frame(&mut engine, step());
	assert!(engine.next_tick().is_some(), "the fling is still going");

	let second = engine.find(["panel", "r1"]).unwrap().logical;
	let on_second = window(10.0, second.y() + 20.0);
	assert!(engine.pointer_pressed(on_second));
	frame(&mut engine, step());
	let stopped = first_row(&engine).0;
	engine.pointer_released(on_second);
	assert!(settle(&mut engine, 20));
	assert_eq!(first_row(&engine), (stopped, stopped), "the content stays where the press stopped it");
	assert_eq!(engine.ctx().clicks, 0);
}

#[test]
fn scroll_to_moves_hits_at_once_and_a_wait_sees_the_drawing_catch_up() {
	let mut engine = list(Scroll::y());
	frame(&mut engine, MediaTime::ZERO);
	engine.ctx_mut().to = Some(Offset::new(0, 80));
	frame(&mut engine, step());
	let (placed, drawn) = first_row(&engine);
	assert_eq!(placed, -80.0);
	assert!(drawn > -80.0 && drawn <= 0.0, "the drawing springs from where it was: {drawn}");
	let seen = engine.ctx().seen.expect("the wait saw the scroll");
	assert_eq!(seen.target, Offset::new(0, 80));

	assert!(settle(&mut engine, 2000));
	assert_eq!(
		engine.ctx().seen,
		Some(Values {
			target: Offset::new(0, 80),
			current: Offset::new(0, 80),
		})
	);

	// A request past the range stops at its end.
	engine.ctx_mut().to = Some(Offset::new(0, 500));
	frame(&mut engine, step());
	assert_eq!(first_row(&engine).0, -140.0);
}

#[test]
fn reduced_motion_draws_a_scroll_to_in_place_at_once() {
	let mut engine = list(Scroll::y());
	engine.set_motion(MotionPreference::Reduced);
	frame(&mut engine, MediaTime::ZERO);
	engine.ctx_mut().to = Some(Offset::new(0, 80));
	frame(&mut engine, step());
	assert_eq!(first_row(&engine), (-80.0, -80.0));
}

#[test]
fn a_snapping_scroll_snaps_once_the_deltas_stop_for_100_ms() {
	let mut engine = list(Scroll::y().snap());
	frame(&mut engine, MediaTime::ZERO);
	engine.pointer_moved(window(10.0, 10.0));
	engine.update_scroll_state(UiVector::new(0.0, -30.0));
	frame(&mut engine, step());
	assert_eq!(first_row(&engine).0, -30.0, "a delta moves the content at once");
	for _ in 0..6 {
		frame(&mut engine, step());
	}
	assert_eq!(first_row(&engine).0, -30.0, "96 ms after the delta it still waits");
	frame(&mut engine, step());
	assert_eq!(first_row(&engine).0, -40.0, "112 ms after it, past the wait, it heads to the nearest snap point");
	assert!(settle(&mut engine, 2000));
	assert_eq!(first_row(&engine), (-40.0, -40.0));
}

#[test]
fn a_cancel_ends_a_scroll_where_the_content_stands() {
	let mut engine = list(Scroll::y());
	frame(&mut engine, MediaTime::ZERO);
	assert!(engine.pointer_pressed(window(10.0, 50.0)));
	for y in [42.0, 32.0, 22.0] {
		engine.pointer_moved(window(10.0, y));
		frame(&mut engine, step());
	}
	assert_eq!(first_row(&engine).0, -20.0);
	engine.cancel();
	assert!(settle(&mut engine, 20), "a cancel gives no fling");
	assert_eq!(first_row(&engine), (-20.0, -20.0));
	assert_eq!(engine.ctx().clicks, 0);
}
