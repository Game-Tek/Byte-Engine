use std::time::Duration;

use super::*;
use crate::{
	simulation::time::MediaTime,
	ui::{
		Anchor, Depth, Geometry, Position, Sizing,
		components::curve::CurveSegment,
		flow::{self, Location3},
		primitive::TextEdit,
		style::{ConcreteLayer, ConcreteStyle, EdgeFeather},
	},
};

fn pt(size: Size, x: f32, y: f32) -> UiPoint {
	UiPoint::new(x * 2.0 / size.x() - 1.0, 1.0 - y * 2.0 / size.y())
}

fn window(x: f32, y: f32) -> UiPoint {
	pt(Size::new(128, 128), x, y)
}

fn pt100(x: f32, y: f32) -> UiPoint {
	pt(Size::new(100, 100), x, y)
}

fn mount<C: 'static>(ctx: C, root: impl AsyncFnOnce(&mut EvaluationContext<C>) + 'static) -> Engine<C> {
	let mut engine = Engine::with_context(ctx);
	engine.mount(root);
	engine
}

fn mount_unit(root: impl AsyncFnOnce(&mut EvaluationContext) + 'static) -> Engine {
	let mut engine = Engine::new();
	engine.mount(root);
	engine
}

fn eval<C: 'static>(engine: &mut Engine<C>, size: Size) {
	let allocator = bumpalo::Bump::new();
	let _ = engine.evaluate(size, &allocator);
}

fn eval_n<C: 'static>(engine: &mut Engine<C>, size: Size, count: usize) {
	let mut allocator = bumpalo::Bump::new();
	for _ in 0..count {
		allocator.reset();
		let _ = engine.evaluate(size, &allocator);
	}
}

fn eval100<C: 'static>(engine: &mut Engine<C>) {
	eval(engine, Size::new(100, 100));
}

fn eval128<C: 'static>(engine: &mut Engine<C>) {
	eval(engine, Size::new(128, 128));
}

fn click<C: 'static>(engine: &mut Engine<C>, point: UiPoint) {
	engine.pointer_pressed(point);
	engine.pointer_released(point);
}

fn step() -> MediaTime {
	MediaTime::from_millis(16)
}

fn tick_frame<C: 'static>(engine: &mut Engine<C>, size: Size, elapsed: MediaTime) -> &Render {
	let allocator = bumpalo::Bump::new();
	engine.advance_clock(elapsed);
	engine.evaluate(size, &allocator);
	engine.render()
}

fn settle_in<C: 'static>(engine: &mut Engine<C>, size: Size) {
	for _ in 0..120 {
		tick_frame(engine, size, step());
		if engine.next_tick().is_none() {
			return;
		}
	}
	panic!("engine still asks for frames after two seconds");
}

mod accessibility;
mod coverage;
mod damage;
mod flow_navigation;
mod focus;
mod hover;
mod interactions;
mod placement;
mod placement_motion;
mod pointer_and_drag;
mod rendering;
mod scopes;
mod scrolling;
