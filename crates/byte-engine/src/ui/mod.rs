//! Retained UI components, layout evaluation, styling, and rendering.
//!
//! Implement an async component function to describe a UI tree and evaluate it with
//! [`layout::engine::Engine`]. Components declare [`Container`], [`Text`], and
//! other elements through the layout context and set their properties with
//! [`Properties`] setters; the engine creates and owns the elements. Convert the resulting
//! [`layout::engine::Render`] with [`render_pass::AdoptedRender`] and give it to
//! [`render_pass::UiRenderPass`] when integrating UI into a graphics application.
//! For pointer gestures, capture a hit-tested source with
//! [`layout::engine::Engine::pointer_pressed`] and validate the released [`DragDrop`]
//! against an application-owned drop target.
//!
//! See [Build a user interface](/docs/use/gui)
//! for component, layout, event, focus, and rendering guidance.

pub mod animation;
pub mod components;
// Prints a watched entity's transform on screen, drawn with the retained UI.
pub(crate) mod debug_overlay;
mod drag;
pub mod element;
pub mod flow;
pub(crate) mod font;
pub mod geometry;
pub mod layout;
pub mod material;
pub mod primitive;
pub mod render_pass;
pub mod scroll;
pub mod style;
pub mod watch;

pub use accesskit::{self, Role};
pub use animation::{
	Animatable, Animation, Easing, EasingState, Ending, Motion, Smoothing, Spring, SpringState, Values, back_out, ease_in,
	ease_in_out, ease_out, ease_out_cubic, ease_out_quart, emphasized_out,
};
pub use components::{
	container::{Container, Sector, Slant, Trapezoid},
	curve::{Curve, CurvePath, CurvePoint, CurveSegment},
	image::{Image, ImageSource},
	path::{FillRule, Path},
	text::Text,
};
pub use drag::{DragCapture, DragDrop};
pub use element::Id;
pub use flow::{FlowFunction, FlowInput, FlowOutput, Location, Location3, Offset, Size};
pub use font::{Fonts, load_font};
pub use geometry::point::{UiPoint, UiVector};
pub use geometry::transform::Transform;
pub use geometry::vector::{Vector, VectorLayer, VectorView, draw_vector, load_vector};
pub use geometry::{Anchor, Depth, Geometry, Position, Sizing};
pub use layout::{
	ElementGeometry, ElementKey, LayoutExtent,
	engine::{
		AnimationFrame, AnimationHandle, ContainerContext, Context, ElementContext, ElementKind, ElementSlot, Engine,
		EvaluationContext, ExtentChangeFuture, FocusChangeFuture, MountedComponentFuture, PointerState, PressChangeFuture,
		FocusBoxChangeFuture, ScrollChangeFuture,
		Properties, Render, RenderRevision, Runtime, Setup, UiEvent, UiKeyEvent, UiTextEditEvent,
		reactive::{Next, Polled, Reactive, Source},
		timer::WaitFuture,
	},
	navigation::Direction,
};
pub use primitive::{Events, Key, Primitives, TextEdit};
pub use render_pass::UiRenderPass;
pub use scroll::Scroll;
pub use style::{Color, ConcreteLayer, ConcreteStyle, EdgeFeather, LayerKind, LinearGradient, Material, MaterialValue, Shadow};
pub use watch::{Subscriber, Watch};
