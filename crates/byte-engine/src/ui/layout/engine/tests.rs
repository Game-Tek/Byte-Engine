use std::time::Duration;

use super::*;
use crate::{
	simulation::time::MediaTime,
	ui::{
		Anchor, ContainerContext, Context, Depth, ElementContext, Geometry, Position, Sizing,
		components::curve::CurveSegment,
		flow::{self, Location3},
		primitive::TextEdit,
		style::{ConcreteLayer, ConcreteStyle, EdgeFeather},
	},
};

/// Converts layout units in a 128 by 128 frame to normalized window coordinates exactly.
fn window(x: f32, y: f32) -> UiPoint {
	UiPoint::new(x / 64.0 - 1.0, 1.0 - y / 64.0)
}

/// One frame at 60 frames a second, near enough.
fn step() -> MediaTime {
	MediaTime::from_millis(16)
}

/// Evaluates and renders one frame of `size`, `elapsed` after the last.
fn tick_frame<C: 'static>(engine: &mut Engine<C>, size: Size, elapsed: MediaTime) -> &Render {
	let allocator = bumpalo::Bump::new();
	engine.advance_clock(elapsed);
	engine.evaluate(size, &allocator);
	engine.render()
}

/// Renders frames of `size` until nothing asks for one, failing after two seconds of frames.
fn settle_in<C: 'static>(engine: &mut Engine<C>, size: Size) {
	for _ in 0..120 {
		tick_frame(engine, size, step());
		if engine.next_tick().is_none() {
			return;
		}
	}
	panic!("The engine still asks for frames after two seconds of them.");
}

mod accessibility;
mod coverage;
mod damage;
mod focus;
mod hover;
mod placement;
mod placement_motion;
mod pointer_and_drag;
mod rendering;
mod scopes;
mod flow_navigation;
mod scrolling;

use damage::*;
use pointer_and_drag::*;
use rendering::*;
