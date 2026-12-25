//! Fluent in-place element property setters ([`Properties`], [`Setup`]) writing directly into the retained tree during poll.
//! Reuses pooled buffers from [`Spares`] so declarations and edits avoid intermediate allocations.

use std::fmt::Write as _;

use super::*;
use crate::ui::{
	components::{
		container::{ContainerShape, Sector, Trapezoid},
		curve::{CurvePath, CurvePoint, CurveSegment},
		image::ImageSource,
		path::{FillRule, Path},
	},
	flow::{FlowFunction, FlowInput, FlowOutput},
	geometry::{Position, Sizing},
	style::{Color, ConcreteLayer, LayerKind},
};

/// Built-in UI element kind (e.g. [`Container`], [`Text`]) addressable by [`Properties`].
pub trait ElementKind: Sized {
	fn from_primitive(primitive: &mut Primitives) -> Option<&mut Self>;

	#[doc(hidden)]
	fn warns_on_material(_kind: &LayerKind) -> bool {
		false
	}
}

// Materials only render on container fills; strokes, shadows, curves, and paths warn when given one.
impl ElementKind for Container {
	fn from_primitive(primitive: &mut Primitives) -> Option<&mut Self> {
		match primitive {
			Primitives::Container(element) => Some(element),
			_ => None,
		}
	}

	fn warns_on_material(kind: &LayerKind) -> bool {
		!matches!(kind, LayerKind::Fill)
	}
}

impl ElementKind for Curve {
	fn from_primitive(primitive: &mut Primitives) -> Option<&mut Self> {
		match primitive {
			Primitives::Curve(element) => Some(element),
			_ => None,
		}
	}

	fn warns_on_material(_kind: &LayerKind) -> bool {
		true
	}
}

impl ElementKind for Path {
	fn from_primitive(primitive: &mut Primitives) -> Option<&mut Self> {
		match primitive {
			Primitives::Path(element) => Some(element),
			_ => None,
		}
	}

	fn warns_on_material(_kind: &LayerKind) -> bool {
		true
	}
}

impl ElementKind for Image {
	fn from_primitive(primitive: &mut Primitives) -> Option<&mut Self> {
		match primitive {
			Primitives::Image(element) => Some(element),
			_ => None,
		}
	}
}

impl ElementKind for Text {
	fn from_primitive(primitive: &mut Primitives) -> Option<&mut Self> {
		match primitive {
			Primitives::Text(element) => Some(element),
			_ => None,
		}
	}
}

impl<K: ElementKind> Properties<'_, K> {
	/// Replaces style layers in order (accepts a [`ConcreteLayer`], array, or [`crate::ui::ConcreteStyle`]), reusing storage.
	pub fn style(self, layers: impl IntoIterator<Item = ConcreteLayer>) -> Self {
		let layers = layers.into_iter();
		let style = &mut self.style.layers;
		style.clear();
		self.spares.fit_layers(style, layers.size_hint().0);
		style.extend(layers);
		style.iter().for_each(warn_undrawn_material::<K>);
		self
	}

	/// Appends a layer on top of the current style (call [`Self::style`] first to clear the default white fill).
	pub fn layer(self, layer: ConcreteLayer) -> Self {
		let style = &mut self.style.layers;
		self.spares.fit_layers(style, style.len() + 1);
		warn_undrawn_material::<K>(&layer);
		style.push(layer);
		self
	}

	pub fn transform(self, transform: impl Into<Transform>) -> Self {
		*self.transform = transform.into();
		self
	}

	pub fn opacity(self, opacity: f32) -> Self {
		*self.opacity = opacity;
		self
	}
}

/// Logs once at set-time when a material is assigned to a layer kind the UI pass does not draw.
fn warn_undrawn_material<K: ElementKind>(layer: &ConcreteLayer) {
	if matches!(layer.color, Color::Material(_)) && K::warns_on_material(&layer.kind) {
		log::warn!(
			"A UI layer paints with a material, but it isn't a container's fill, so it isn't drawn. The most likely cause is a material given to a stroke, a shadow, a curve, or a path. Paint those with a color or a gradient, and give the material to a container's fill layer. See {}.",
			crate::online_docs_url("reference/assets/bemx#ui-domain")
		);
	}
}

/// Setup closure `FnOnce(Properties<'_, K>) -> Properties<'_, K>` shared across element declarations and edits; see [`Properties`].
pub trait Setup<K>: for<'s> FnOnce(Properties<'s, K>) -> Properties<'s, K> {}

impl<K, F: for<'s> FnOnce(Properties<'s, K>) -> Properties<'s, K>> Setup<K> for F {}

/// Lends `element` to setup as the properties of a `K` element, or returns `None` when it is of another kind.
pub(super) fn properties<'a, K: ElementKind>(
	element: &'a mut IdedElement,
	spares: &'a mut Spares,
) -> Option<Properties<'a, K>> {
	let IdedElement {
		style,
		transform,
		opacity,
		primitive,
		..
	} = element;
	Some(Properties {
		target: K::from_primitive(primitive)?,
		style,
		transform,
		opacity,
		spares,
	})
}

/// Fluent in-place property writer borrowing a retained `K` element directly inside the tree (usable for both declaration and edits).
pub struct Properties<'a, K> {
	/// The kind-specific state of the element.
	target: &'a mut K,
	/// The look every kind shares, which the tree keeps on the element's node.
	style: &'a mut ConcreteStyle,
	transform: &'a mut Transform,
	opacity: &'a mut f32,
	/// Storage of removed elements, which setters take instead of allocating.
	spares: &'a mut Spares,
}

/// Setters for elements that fill a box. Each kind names the path from the element to its width and height.
macro_rules! box_setters {
	($($kind:ty => [$($path:ident)*];)*) => {$(
		impl Properties<'_, $kind> {
			pub fn width(self, width: Sizing) -> Self {
				self.target $(.$path)* .width = width;
				self
			}

			pub fn height(self, height: Sizing) -> Self {
				self.target $(.$path)* .height = height;
				self
			}

			/// Sets the width and the height to the same sizing.
			pub fn size(self, sizing: Sizing) -> Self {
				self.width(sizing).height(sizing)
			}
		}
	)*};
}

box_setters! {
	Container => [];
	Image => [];
	Curve => [path];
	Path => [path];
}

impl Properties<'_, Container> {
	/// Sets painted/clipped width relative to logical [`Self::width`] for reflow-free animation (e.g. [`crate::ui::EvaluationContext::animation`]; [`Sizing::full`] restores match).
	pub fn display_width(self, width: Sizing) -> Self {
		self.target.display_width = width;
		self
	}

	/// Sets the display height; see [`Self::display_width`].
	pub fn display_height(self, height: Sizing) -> Self {
		self.target.display_height = height;
		self
	}

	/// Sets the display width and height to the same sizing; see [`Self::display_width`].
	pub fn display_size(self, sizing: Sizing) -> Self {
		self.display_width(sizing).display_height(sizing)
	}

	/// Insets flow children by `across` horizontally and `down` vertically on each side (included in [`Sizing::fit`]).
	pub fn padding(self, across: f32, down: f32) -> Self {
		self.target.padding = crate::ui::flow::Size::new(across.max(0.0), down.max(0.0));
		self
	}

	/// Rounds every corner by `corner_radius` layout units.
	pub fn corner_radius(self, corner_radius: f32) -> Self {
		self.corner_radii([corner_radius; 4])
	}

	/// Sets per-corner radii `[TL, TR, BR, BL]`; overlapping radii scale down proportionally like CSS.
	pub fn corner_radii(self, corner_radii: [f32; 4]) -> Self {
		self.target.corner_radii = corner_radii;
		self
	}

	pub fn corner_exponent(self, corner_exponent: f32) -> Self {
		self.target.corner_exponent = corner_exponent;
		self
	}

	/// Enables pointer hit testing (clicks, hovers, drags, drops); defaults off so containers pass events through.
	pub fn hit_testable(self, enabled: bool) -> Self {
		self.target.set_hit_testable(enabled);
		self
	}

	/// Allows directional focus ([`crate::ui::Engine::move_focus`]) to land on this container; observe via [`crate::ui::EvaluationContext::focus_change`].
	pub fn focusable(self, enabled: bool) -> Self {
		self.target.set_focusable(enabled);
		self
	}

	/// Wraps directional focus between first and last child in sequential flows (row/column); defaults off.
	pub fn focus_wraps(self, enabled: bool) -> Self {
		self.target.set_focus_wraps(enabled);
		self
	}

	/// Sets accessibility role (e.g. [`crate::ui::Role::Button`]); `None` omits unlabeled/non-interactive containers from the tree (pair with [`Self::label`]).
	pub fn role(self, role: impl Into<Option<crate::ui::Role>>) -> Self {
		self.target.set_role(role.into());
		self
	}

	/// Sets accessibility toggled state for switches/toggle buttons (`None` if non-toggleable).
	pub fn toggled(self, toggled: impl Into<Option<bool>>) -> Self {
		self.target.set_toggled(toggled.into());
		self
	}

	/// Sets screen-reader label (empty clears to `None`; unlabeled buttons fall back to child text).
	pub fn label(self, label: impl Into<std::borrow::Cow<'static, str>>) -> Self {
		let label = label.into();
		self.target.set_label((!label.is_empty()).then_some(label));
		self
	}

	/// Sets screen-reader value text for sliders/pickers (empty clears to `None`).
	pub fn value(self, value: impl Into<std::borrow::Cow<'static, str>>) -> Self {
		let value = value.into();
		self.target.set_value((!value.is_empty()).then_some(value));
		self
	}

	/// Allows presses to become drags ([`crate::ui::Events::Dragged`] / [`crate::ui::Events::DragEnded`]); defaults off so buttons stay clicks.
	pub fn draggable(self, enabled: bool) -> Self {
		self.target.set_draggable(enabled);
		self
	}

	/// Overrides cursor shape while hovered or held (`None` inherits parent; read via [`crate::ui::Engine::take_pointer_change`]).
	pub fn pointer(self, pointer: impl Into<Option<crate::rendering::Pointer>>) -> Self {
		self.target.set_pointer(pointer.into());
		self
	}

	/// Shapes this container as an annular sector, or as a rounded rectangle again with `None`. See [`Sector`].
	pub fn sector(self, sector: impl Into<Option<Sector>>) -> Self {
		self.target.set_shape(sector.into().map(ContainerShape::Sector));
		self
	}

	/// Shapes this container as a trapezoid, or as a rounded rectangle again with `None`. See [`Trapezoid`].
	pub fn trapezoid(self, trapezoid: impl Into<Option<Trapezoid>>) -> Self {
		self.target.set_shape(trapezoid.into().map(ContainerShape::Trapezoid));
		self
	}

	pub fn depth(self, depth: impl Into<Depth>) -> Self {
		self.target.depth = depth.into();
		self
	}

	pub fn position(self, position: impl Into<Position>) -> Self {
		self.target.position = position.into();
		self
	}

	/// Places this container out of flow at `(x, y)` from parent's top-left; use [`Self::position`] with [`Position::anchored`] for other anchors.
	pub fn absolute_position(self, x: impl Into<f64>, y: impl Into<f64>) -> Self {
		self.position(Position::absolute(x, y))
	}

	pub fn clip(self, enabled: bool) -> Self {
		self.target.set_clip(enabled);
		self
	}

	/// Lays out this container's children with `flow`, such as [`crate::ui::flow::row_with_gap`].
	pub fn flow(self, flow: impl FlowFunction + 'static) -> Self {
		self.target.flow = utils::InlineCopyFn::<FlowInput, FlowOutput>::new(flow);
		self.target.flow_writes = self.target.flow_writes.wrapping_add(1);
		self
	}

	/// Springs children's drawn positions to their flow slots without delaying hit/focus/geometry updates (`None` snaps).
	pub fn placement(self, spring: impl Into<Option<crate::ui::Spring>>) -> Self {
		self.target.set_placement(spring.into());
		self
	}

	/// Enables wheel/drag/fling scrolling (implies hit-testable; observe via [`Context::scroll_change`](crate::ui::EvaluationContext::scroll_change)); `None` disables and resets.
	pub fn scroll(self, scroll: impl Into<Option<crate::ui::Scroll>>) -> Self {
		self.target.set_scroll(scroll.into());
		self
	}

	/// Optical alignment fraction `(0..1, 0..1)` used by centering flows instead of box midpoint (set by [`crate::ui::draw_vector`]).
	pub fn visual_center(self, center: impl Into<Option<[f32; 2]>>) -> Self {
		self.target
			.set_visual_center(center.into().filter(|[x, y]| x.is_finite() && y.is_finite()));
		self
	}
}

/// Setters for text elements: static labels and text fields.
impl Properties<'_, Text> {
	/// Formats `content` directly into the element's string buffer to avoid allocating when capacity fits.
	pub fn content(self, content: impl std::fmt::Display) -> Self {
		self.target.content.clear();
		// Writing to a string fails only when `content`'s own formatting fails, which leaves what it wrote.
		let _ = write!(self.target.content, "{content}");
		self
	}

	pub fn font_size(self, font_size: f32) -> Self {
		self.target.settings.font_size = font_size;
		self
	}

	/// Selects a registered font from [`Fonts`](crate::ui::Fonts); unknown names warn once and fall back to default.
	pub fn font(self, font: &'static str) -> Self {
		self.target.settings.font = Some(font);
		self
	}

	/// Wraps lines at word boundaries to the parent's offered width (ignored on editable text fields).
	pub fn wrap(self, wrap: bool) -> Self {
		self.target.settings.wrap = wrap;
		self
	}

	/// Stacks the characters upright, one under another, so the text reads from top to bottom in a box as narrow as its
	/// widest character (ignored on editable text fields). See
	/// [Vertical text](/docs/reference/gui#vertical-text).
	pub fn vertical(self, vertical: bool) -> Self {
		self.target.settings.vertical = vertical;
		self
	}

	/// Selects whether this text only decorates, such as a picture drawn in characters, so a screen reader skips it.
	/// Texts start with it off. See [Accessibility tree](/docs/reference/gui/accessibility).
	pub fn decorative(self, decorative: bool) -> Self {
		self.target.decorative = decorative;
		self
	}
}

/// Setters for elements drawn from curve segments: stroked curves and filled paths.
macro_rules! segment_setters {
	($($kind:ty),*) => {$(
		impl Properties<'_, $kind> {
			/// Replaces the segments and the size with those of `path`, reusing the element's segment storage.
			pub fn outline(self, path: CurvePath) -> Self {
				let target = &mut self.target.path;
				target.width = path.width;
				target.height = path.height;
				if target.segments.capacity() < path.segments.len() {
					target.segments = path.segments;
				} else {
					target.segments.clear();
					target.segments.extend(path.segments);
				}
				self.target.outline_changed();
				self
			}

			/// Removes every segment while keeping the segment storage, so re-routing allocates nothing.
			pub fn clear_segments(self) -> Self {
				self.target.path.segments.clear();
				self.target.outline_changed();
				self
			}

			/// Replaces the segments, reusing the element's segment storage.
			pub fn segments(self, segments: impl IntoIterator<Item = CurveSegment>) -> Self {
				let properties = self.clear_segments();
				properties.target.path.segments.extend(segments);
				properties
			}

			/// Appends one segment.
			pub fn segment(self, segment: CurveSegment) -> Self {
				self.target.path.segments.push(segment);
				self.target.outline_changed();
				self
			}

			pub fn line(self, from: impl Into<CurvePoint>, to: impl Into<CurvePoint>) -> Self {
				self.segment(CurveSegment::Line {
					from: from.into(),
					to: to.into(),
				})
			}

			pub fn quadratic(
				self,
				from: impl Into<CurvePoint>,
				control: impl Into<CurvePoint>,
				to: impl Into<CurvePoint>,
			) -> Self {
				self.segment(CurveSegment::Quadratic {
					from: from.into(),
					control: control.into(),
					to: to.into(),
				})
			}

			pub fn cubic(
				self,
				from: impl Into<CurvePoint>,
				control0: impl Into<CurvePoint>,
				control1: impl Into<CurvePoint>,
				to: impl Into<CurvePoint>,
			) -> Self {
				self.segment(CurveSegment::Cubic {
					from: from.into(),
					control0: control0.into(),
					control1: control1.into(),
					to: to.into(),
				})
			}
		}
	)*};
}

segment_setters!(Curve, Path);

impl Properties<'_, Curve> {
	/// Enables pointer hit testing within `width` pre-scale layout units of the stroke (`None` disables).
	pub fn hit_width(self, width: impl Into<Option<f32>>) -> Self {
		self.target.hit_width = width.into().filter(|width| width.is_finite() && *width > 0.0);
		self
	}
}

impl Properties<'_, Path> {
	/// Maps `[width, height]` path units onto the element's box. With `None`, points are layout units.
	pub fn view_box(self, view_box: impl Into<Option<[f32; 2]>>) -> Self {
		self.target.view_box = view_box.into();
		self
	}

	pub fn fill_rule(self, fill_rule: FillRule) -> Self {
		self.target.fill_rule = fill_rule;
		self
	}
}

impl Properties<'_, Image> {
	/// Replaces image with `width × height` RGBA bytes (`width * height * 4`) or a GPU image (e.g. [`crate::rendering::RenderImageReady`]).
	#[track_caller]
	pub fn source(self, width: u32, height: u32, source: impl Into<ImageSource>) -> Self {
		let source = source.into();
		assert_rgba_len(width, height, &source);
		self.target.set_source(width, height, source);
		self
	}
}

/// Panics at the caller when a source's RGBA data does not match its dimensions. A GPU image has no data to check.
#[track_caller]
pub(super) fn assert_rgba_len(width: u32, height: u32, source: &ImageSource) {
	if let Some(pixels) = source.pixels() {
		let expected = (width as usize)
			.checked_mul(height as usize)
			.and_then(|texels| texels.checked_mul(4))
			.expect(
				"RGBA image dimensions overflowed byte length. The most likely cause is an invalid width or height. Pass dimensions whose width * height * 4 fits in memory.",
			);
		assert_eq!(
			pixels.len(),
			expected,
			"RGBA image data must contain exactly width * height * 4 bytes"
		);
	}
}

/// Builds a standalone `Container` for layout unit tests (style, transform, and opacity live on the tree node).
#[cfg(test)]
pub(in super::super) fn detached_container(setup: impl Setup<Container>) -> Container {
	let mut element = IdedElement::new(Id::MIN, 0, 0, Primitives::Container(Container::default()));
	let _ = setup(properties(&mut element, &mut Spares::default()).expect("the element is a container"));
	let Primitives::Container(container) = element.primitive else {
		unreachable!("the element was made as a container");
	};
	container
}

#[cfg(test)]
mod tests {
	use super::assert_rgba_len;
	use crate::ui::components::image::ImageSource;

	#[test]
	fn assert_rgba_len_detects_dimension_overflow_instead_of_wrapping() {
		let source = ImageSource::from(Vec::<u8>::new());
		// On 64-bit, `u32::MAX * u32::MAX * 4` fits in usize (~7.3e19 > u64::MAX = 1.8e19 -> OVERFLOWS u64!).
		let overflow = std::panic::catch_unwind(|| assert_rgba_len(u32::MAX, u32::MAX, &source));
		assert!(overflow.is_err());
		// 0x0 with empty slice matches cleanly.
		assert_rgba_len(0, 0, &source);
	}
}
