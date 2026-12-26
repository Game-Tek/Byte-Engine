//! Tests of containers that scroll.

use super::*;
use crate::{
	accessibility::MotionPreference,
	ui::{Offset, Scroll, Values},
};

#[derive(Default)]
struct Feed {
	clicks: u32,
	seen: Option<Values<Offset>>,
	to: Option<Offset>,
}

fn row(c: Properties<'_, Container>) -> Properties<'_, Container> {
	c.width(128.into()).height(40.into()).hit_testable(true)
}

fn list(scroll: Scroll) -> Engine<Feed> {
	mount(Feed::default(), async move |ctx| {
		let mut panel = ctx.element("panel").container(move |c| c.width(128.into()).height(60.into()).flow(flow::column).scroll(scroll)).await;
		panel.element("r0").container(row).await;
		let mut clicked = panel.element("r1").container(row).await;
		for key in ["r2", "r3", "r4"] {
			panel.element(key).container(row).await;
		}
		panel.element("bar").container(|c| c.absolute_position(120, 0).width(8.into()).height(60.into())).await;
		enum Woke { Click, Seen(Values<Offset>), To(Option<Offset>) }
		let mut to = ctx.proactive(|feed: &Feed| feed.to);
		let mut known = Values { target: Offset::new(0, 0), current: Offset::new(0, 0) };
		loop {
			match utils::r#async::select! {
				_ = clicked.on(Events::Actuated) => Woke::Click,
				seen = panel.scroll_change(known) => Woke::Seen(seen),
				to = to.next() => Woke::To(*to),
			} {
				Woke::Click => ctx.with(|f: &mut Feed| f.clicks += 1).await,
				Woke::Seen(seen) => {
					known = seen;
					ctx.with(move |f: &mut Feed| f.seen = Some(seen)).await;
				}
				Woke::To(Some(offset)) => panel.scroll_to(offset).await,
				Woke::To(None) => {}
			}
		}
	})
}

fn frame(engine: &mut Engine<Feed>, elapsed: MediaTime) {
	tick_frame(engine, Size::new(128, 128), elapsed);
}

fn settle(engine: &mut Engine<Feed>, frames: usize) -> bool {
	for _ in 0..frames {
		if engine.next_tick().is_none() {
			return true;
		}
		frame(engine, step());
	}
	engine.next_tick().is_none()
}

fn first_row(engine: &Engine<Feed>) -> (f32, f32) {
	let g = engine.find(["panel", "r0"]).unwrap();
	(g.logical.y(), g.display.y())
}

fn drag(engine: &mut Engine<Feed>, from: f32, path: &[f32]) {
	assert!(engine.pointer_pressed(window(10.0, from)));
	for &y in path {
		engine.pointer_moved(window(10.0, y));
		frame(engine, step());
	}
	engine.pointer_released(window(10.0, *path.last().unwrap()));
	frame(engine, step());
}

#[test]
fn a_scroll_delta_moves_the_flow_children_and_hits_follow() {
	let mut engine = list(Scroll::y());
	frame(&mut engine, MediaTime::ZERO);
	engine.pointer_moved(window(10.0, 10.0));
	engine.update_scroll_state(UiVector::new(0.0, -30.0));
	frame(&mut engine, step());
	assert_eq!(first_row(&engine), (-30.0, -30.0));
	let second = engine.find(["panel", "r1"]).unwrap().logical;
	let hit = engine.hit(window(10.0, 15.0)).unwrap();
	assert_eq!(engine.geometry(hit).unwrap().logical, second);
	assert_eq!(engine.find(["panel", "bar"]).unwrap().logical.y(), 0.0);

	for (delta, expected) in [(-1000.0, -140.0), (1000.0, 0.0)] {
		engine.update_scroll_state(UiVector::new(0.0, delta));
		frame(&mut engine, step());
		assert_eq!(first_row(&engine).0, expected);
	}
	assert!(settle(&mut engine, 10));
}

#[test]
fn a_drag_scrolls_and_its_release_flings_until_the_fling_stops() {
	let mut engine = list(Scroll::y());
	frame(&mut engine, MediaTime::ZERO);
	drag(&mut engine, 50.0, &[42.0, 40.0, 38.0, 36.0, 34.0, 32.0]);
	let released = first_row(&engine).0;
	assert!(released < -10.0, "{released}");
	assert!(settle(&mut engine, 2000));
	let (placed, drawn) = first_row(&engine);
	assert!(placed < released && placed > -140.0, "{placed}");
	assert_eq!((placed, engine.ctx().clicks), (drawn, 0));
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
	assert_eq!((first_row(&engine), engine.ctx().clicks), ((0.0, 0.0), 1));
}

#[test]
fn content_dragged_past_an_end_stretches_and_springs_back_after_the_release() {
	let mut engine = list(Scroll::y());
	frame(&mut engine, MediaTime::ZERO);
	assert!(engine.pointer_pressed(window(10.0, 10.0)));
	for y in [20.0, 80.0] {
		engine.pointer_moved(window(10.0, y));
		frame(&mut engine, step());
	}
	let stretched = first_row(&engine).0;
	assert!((stretched - (1.0 - 1.0 / 1.55) * 60.0).abs() < 1e-3, "{stretched}");

	engine.pointer_released(window(10.0, 80.0));
	frame(&mut engine, step());
	let (placed, drawn) = first_row(&engine);
	assert_eq!(placed, 0.0);
	assert!(drawn > 0.0, "{drawn}");
	assert!(settle(&mut engine, 2000));
	assert_eq!(first_row(&engine), (0.0, 0.0));
}

#[test]
fn a_snapping_release_heads_to_a_snap_point_that_hits_use_at_once() {
	let mut engine = list(Scroll::y().snap());
	frame(&mut engine, MediaTime::ZERO);
	drag(&mut engine, 50.0, &[42.0, 40.0, 38.0, 36.0, 34.0, 32.0]);
	let (placed, drawn) = first_row(&engine);
	assert!([0.0, -40.0, -80.0, -120.0, -140.0].contains(&placed) && placed < 0.0 && placed != drawn, "{placed}, {drawn}");
	assert!(settle(&mut engine, 2000));
	assert_eq!(first_row(&engine), (placed, placed));
}

#[test]
fn a_press_on_flinging_content_stops_it_and_never_actuates() {
	let mut engine = list(Scroll::y());
	frame(&mut engine, MediaTime::ZERO);
	drag(&mut engine, 50.0, &[42.0, 40.0, 38.0, 36.0, 34.0, 32.0]);
	frame(&mut engine, step());
	assert!(engine.next_tick().is_some());

	let on_second = window(10.0, engine.find(["panel", "r1"]).unwrap().logical.y() + 20.0);
	assert!(engine.pointer_pressed(on_second));
	frame(&mut engine, step());
	let stopped = first_row(&engine).0;
	engine.pointer_released(on_second);
	assert!(settle(&mut engine, 20));
	assert_eq!((first_row(&engine), engine.ctx().clicks), ((stopped, stopped), 0));
}

#[test]
fn scroll_to_moves_hits_at_once_and_a_wait_sees_the_drawing_catch_up() {
	let mut engine = list(Scroll::y());
	frame(&mut engine, MediaTime::ZERO);
	engine.ctx_mut().to = Some(Offset::new(0, 80));
	frame(&mut engine, step());
	let (placed, drawn) = first_row(&engine);
	assert_eq!(placed, -80.0);
	assert!(drawn > -80.0 && drawn <= 0.0, "{drawn}");
	assert_eq!(engine.ctx().seen.unwrap().target, Offset::new(0, 80));

	assert!(settle(&mut engine, 2000));
	assert_eq!(engine.ctx().seen, Some(Values { target: Offset::new(0, 80), current: Offset::new(0, 80) }));

	engine.ctx_mut().to = Some(Offset::new(0, 500));
	frame(&mut engine, step());
	assert_eq!(first_row(&engine).0, -140.0);
}

#[test]
fn a_scroll_to_before_the_first_layout_starts_the_content_there() {
	let mut engine = list(Scroll::y());
	engine.ctx_mut().to = Some(Offset::new(0, 80));
	frame(&mut engine, MediaTime::ZERO);
	assert_eq!(first_row(&engine), (-80.0, -80.0));
	assert!(settle(&mut engine, 5));

	// Past the end, it starts at the end.
	let mut engine = list(Scroll::y());
	engine.ctx_mut().to = Some(Offset::new(0, 500));
	frame(&mut engine, MediaTime::ZERO);
	assert_eq!(first_row(&engine), (-140.0, -140.0));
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
	assert_eq!(first_row(&engine).0, -30.0);
	for _ in 0..6 {
		frame(&mut engine, step());
	}
	assert_eq!(first_row(&engine).0, -30.0);
	frame(&mut engine, step());
	assert_eq!(first_row(&engine).0, -40.0);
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
	assert!(settle(&mut engine, 20));
	assert_eq!((first_row(&engine), engine.ctx().clicks), ((-20.0, -20.0), 0));
}

/// A press, a wheel, and a focus inside a layer opened from a list never move the list the layer covers.
#[test]
fn scrolling_inside_a_layer_leaves_the_list_that_holds_it() {
	let mut engine = mount(Feed::default(), async |ctx| {
		let mut panel = ctx.element("panel").container(|c| c.width(128.into()).height(60.into()).flow(flow::column).scroll(Scroll::y())).await;
		let mut first = panel.element("r0").container(row).await;
		for key in ["r1", "r2", "r3"] {
			panel.element(key).container(row).await;
		}
		let mut layer = first.element("layer").container(|c| {
			row(c).height(100.into()).depth(crate::ui::Depth::absolute(1))
		}).await;
		layer.request_focus().await;
	});
	frame(&mut engine, MediaTime::ZERO);
	engine.pointer_moved(window(10.0, 90.0));
	engine.update_scroll_state(UiVector::new(0.0, -30.0));
	frame(&mut engine, step());
	assert!(settle(&mut engine, 2000));
	drag(&mut engine, 50.0, &[42.0, 34.0]);
	assert!(settle(&mut engine, 2000));
	assert_eq!(first_row(&engine), (0.0, 0.0));
}

#[test]
fn an_adjustment_bubbles_with_its_delta_and_scrolls_nothing() {
	let mut engine = mount(Feed::default(), async |ctx| {
		let mut panel = ctx.element("panel").container(|c| c.width(128.into()).height(60.into()).flow(flow::column).scroll(Scroll::y())).await;
		for key in ["r0", "r1", "r2"] {
			panel.element(key).container(row).await;
		}
		let delta = panel.on(Events::Adjusted).await.delta.unwrap();
		ctx.with(move |feed: &mut Feed| feed.to = Some(Offset::new(delta.x, delta.y))).await;
	});
	frame(&mut engine, MediaTime::ZERO);
	engine.pointer_moved(window(10.0, 10.0));
	engine.adjust(UiVector::new(0.0, -30.0));
	frame(&mut engine, step());
	assert_eq!(engine.ctx().to, Some(Offset::new(0.0, -30.0)));
	assert_eq!(first_row(&engine), (0.0, 0.0));
}
