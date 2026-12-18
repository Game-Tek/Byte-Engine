use std::time::Duration;

use super::*;
use crate::ui::{
	Anchor, ContainerContext, Context, Depth, ElementContext, Geometry, Position, Sizing,
	components::curve::CurveSegment,
	flow::{self, Location3},
	primitive::TextEdit,
	style::{ConcreteLayer, ConcreteStyle, EdgeFeather},
};

/// Converts layout units in a 128 by 128 frame to normalized window coordinates exactly.
fn window(x: f32, y: f32) -> UiPoint {
	UiPoint::new(x / 64.0 - 1.0, 1.0 - y / 64.0)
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
