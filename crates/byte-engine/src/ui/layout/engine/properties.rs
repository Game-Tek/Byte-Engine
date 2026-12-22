//! Fluent element properties written straight into the engine's retained elements.
//!
//! Declaring or editing an element returns a future that completes on its first poll. During that poll the engine
//! lends its tree to the task, so the future creates the element in the tree's own storage and runs the component's
//! [`Setup`] function on it. Every [`Properties`] setter is a plain field write into the element
//! in its final place: no element value or property list is built on the component's side, moved, or sent. The heap
//! buffers of removed elements are kept in [`Spares`], so a new element reuses them instead of allocating.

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

/// The `ElementKind` trait names the element kinds a component can declare, such as [`Container`] and [`Text`].
///
/// It lets [`Properties`] and the declaration futures reach the element of that kind inside the engine's tree. The
/// engine implements it for every built-in element; you only use it as a type parameter.
pub trait ElementKind: Sized {
	fn from_primitive(primitive: &mut Primitives) -> Option<&mut Self>;
}

/// Implements [`ElementKind`] and the setters every element has.
///
/// `$undrawn_material` tells, from a layer's kind, whether the UI pass leaves a material on that layer undrawn, so the
/// style setters report it.
macro_rules! element_kinds {
	($($kind:ident: $undrawn_material:expr),*) => {$(
		impl ElementKind for $kind {
			fn from_primitive(primitive: &mut Primitives) -> Option<&mut Self> {
				match primitive {
					Primitives::$kind(element) => Some(element),
					_ => None,
				}
			}
		}

		impl Properties<'_, $kind> {
			/// Replaces the element's style layers, keeping the element's layer storage.
			///
			/// Pass one [`ConcreteLayer`], an array of layers, or a [`crate::ui::ConcreteStyle`]. Layers paint in order.
			pub fn style(self, layers: impl IntoIterator<Item = ConcreteLayer>) -> Self {
				let layers = layers.into_iter();
				let style = &mut self.style.layers;
				style.clear();
				self.spares.fit_layers(style, layers.size_hint().0);
				style.extend(layers);
				style.iter().for_each(|layer| warn_undrawn_material(layer, $undrawn_material));
				self
			}

			/// Adds one layer on top of the element's current style. A new element starts with one white fill layer,
			/// so call [`Self::style`] first to start from an empty style.
			pub fn layer(self, layer: ConcreteLayer) -> Self {
				let style = &mut self.style.layers;
				self.spares.fit_layers(style, style.len() + 1);
				warn_undrawn_material(&layer, $undrawn_material);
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
	)*};
}

// A material computes a container fill's color. Strokes, shadows, curves, and paths have no material pipeline, and image
// and text elements draw no style colors at all.
element_kinds!(
	Container: |kind: &LayerKind| !matches!(kind, LayerKind::Fill),
	Curve: |_: &LayerKind| true,
	Path: |_: &LayerKind| true,
	Image: |_: &LayerKind| false,
	Text: |_: &LayerKind| false
);

/// Warns when `layer` paints with a material that `undrawn` says its element leaves undrawn.
///
/// The style setters call it, so the warning comes once per declaration or edit that sets the layer, not once per
/// frame the UI pass skips it.
fn warn_undrawn_material(layer: &ConcreteLayer, undrawn: impl Fn(&LayerKind) -> bool) {
	if matches!(layer.color, Color::Material(_)) && undrawn(&layer.kind) {
		log::warn!(
			"A UI layer paints with a material, but it isn't a container's fill, so it isn't drawn. The most likely cause is a material given to a stroke, a shadow, a curve, or a path. Paint those with a color or a gradient, and give the material to a container's fill layer. See {}.",
			crate::online_docs_url("reference/assets/bemx#ui-domain")
		);
	}
}

/// The `Setup` trait is a function that sets the properties of a `K` element, such as
/// `|frame| frame.width(240.into()).clip(false)`.
///
/// Declarations and edits take one. Every function from [`Properties`] to [`Properties`] is one, so a plain function
/// can hold a reusable look; see [`Properties`].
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

/// The `Properties` struct lets a component set the properties of one element with chained calls.
///
/// A declaration's or an edit's setup function receives one, such as `|frame| frame.width(240.into()).clip(false)`.
/// It borrows the element inside the engine's tree, so each setter writes the value straight into its final place.
/// The type parameter is the element kind, so only the setters that kind supports are available. Because the proxy
/// knows nothing about the application context or whether it declares or edits, a plain function can hold a reusable
/// look and apply it in both places:
///
/// ```ignore
/// fn card(card: Properties<'_, Container>) -> Properties<'_, Container> {
///     card.corner_radius(8.0).clip(false)
/// }
///
/// let mut panel = ctx.element("panel").container(|panel| card(panel).width(240.into())).await;
/// panel.update_container(|panel| card(panel).opacity(0.5)).await;
/// ```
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
	/// Sets the width the container is painted and clips its descendants at, resolved against its logical width.
	///
	/// The logical [`width`](Self::width) still places the container, sizes its children, and takes pointer hits, so
	/// animate this one, such as with [`crate::ui::EvaluationContext::animation`], to resize what is seen without reflowing. Pass
	/// [`Sizing::full`] to match the logical width again.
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

	/// Keeps `across` layout units free inside the left and right edges and `down` inside the top and bottom ones,
	/// before the flow children, such as the room around a button's label. A [`Sizing::fit`] axis counts it.
	pub fn padding(self, across: f32, down: f32) -> Self {
		self.target.padding = crate::ui::flow::Size::new(across.max(0.0), down.max(0.0));
		self
	}

	/// Rounds every corner by `corner_radius` layout units.
	pub fn corner_radius(self, corner_radius: f32) -> Self {
		self.corner_radii([corner_radius; 4])
	}

	/// Rounds each corner by its own radius, top left, top right, bottom right, then bottom left, such as a tab rounded
	/// only on top. Radii that overlap on a side scale down together, as CSS does.
	pub fn corner_radii(self, corner_radii: [f32; 4]) -> Self {
		self.target.corner_radii = corner_radii;
		self
	}

	pub fn corner_exponent(self, corner_exponent: f32) -> Self {
		self.target.corner_exponent = corner_exponent;
		self
	}

	/// Selects whether this surface takes pointer input: clicks, hovers, drags, and drops. Containers start with it
	/// off, so the pointer passes through them; turn it on for a button, a drag source, or a drop target. Children
	/// keep their own policy.
	pub fn hit_testable(self, enabled: bool) -> Self {
		self.target.hit_testable = enabled;
		self
	}

	/// Selects whether a directional focus move can focus this container, such as a menu tile a gamepad's D-pad moves
	/// between. Containers start with it off. Children keep their own policy. Next, have the host call
	/// [`crate::ui::Engine::move_focus`] for each direction pressed, and await
	/// [`crate::ui::EvaluationContext::focus_change`] to draw the focused state. See
	/// [Directional moves](/docs/reference/gui/focus#directional-moves).
	pub fn focusable(self, enabled: bool) -> Self {
		self.target.focusable = enabled;
		self
	}

	/// Selects whether a directional move past the last child of this container comes back at its first, and the
	/// other way, such as a carousel or a menu that loops. It applies when the container's flow is a sequence, such as
	/// a row or a column; containers start with it off. See [Sequences](/docs/reference/gui/focus#sequences).
	pub fn focus_wraps(self, enabled: bool) -> Self {
		self.target.focus_wraps = enabled;
		self
	}

	/// Selects what this container is to a screen reader, such as [`crate::ui::Role::Button`] or
	/// [`crate::ui::Role::List`]. `None`, the default, makes it a group, and leaves a container without a label, focus,
	/// or scroll out of the tree. Give it a name with [`Self::label`]. See
	/// [Accessibility tree](/docs/reference/gui/accessibility).
	pub fn role(self, role: impl Into<Option<crate::ui::Role>>) -> Self {
		self.target.role = role.into();
		self
	}

	/// Selects whether this container, a control that's on or off such as a switch or a tool button that stays
	/// pressed, is on now, so a screen reader reads its state. `None`, the default, is a control that isn't either.
	/// Change it with [`crate::ui::EvaluationContext::update_container`] as the state changes. See
	/// [Accessibility tree](/docs/reference/gui/accessibility).
	pub fn toggled(self, toggled: impl Into<Option<bool>>) -> Self {
		self.target.toggled = toggled.into();
		self
	}

	/// Sets the name a screen reader reads for this container, such as a button's action or a list's title. An empty
	/// label is none, which containers start with; a button without one takes its name from the text inside it. See
	/// [Accessibility tree](/docs/reference/gui/accessibility).
	pub fn label(self, label: impl Into<std::borrow::Cow<'static, str>>) -> Self {
		let label = label.into();
		self.target.label = (!label.is_empty()).then_some(label);
		self
	}

	/// Sets what this container, a control that holds a setting such as a slider or a picker, is set to now, in the
	/// words a screen reader reads, such as `High`. An empty value is none, which containers start with. Change it with
	/// [`crate::ui::EvaluationContext::update_container`] as the setting changes. See
	/// [Accessibility tree](/docs/reference/gui/accessibility).
	pub fn value(self, value: impl Into<std::borrow::Cow<'static, str>>) -> Self {
		let value = value.into();
		self.target.value = (!value.is_empty()).then_some(value);
		self
	}

	/// Selects whether a press on this container can become a drag, such as a slider's thumb, a card a player moves,
	/// or a canvas that pans. Containers start with it off, so a press on a button stays a click however far the
	/// pointer moves over it. Children keep their own policy. Next, await [`crate::ui::Events::Dragged`] for the
	/// motion and [`crate::ui::Events::DragEnded`] for the end. See
	/// [Press, click, and drag](/docs/reference/gui/interaction#press-click-and-drag).
	pub fn draggable(self, enabled: bool) -> Self {
		self.target.draggable = enabled;
		self
	}

	/// Shows `pointer` while the pointer is over this container or a descendant that sets none, or while the container
	/// is held, such as a two-headed arrow over a splitter that stays while it is dragged. `None` takes the parent's
	/// shape again. The host sends the shape to the window; see [`crate::ui::Engine::take_pointer_change`].
	pub fn pointer(self, pointer: impl Into<Option<crate::rendering::Pointer>>) -> Self {
		self.target.pointer = pointer.into();
		self
	}

	/// Shapes this container as an annular sector, or as a rounded rectangle again with `None`. See [`Sector`].
	pub fn sector(self, sector: impl Into<Option<Sector>>) -> Self {
		self.target.shape = sector.into().map(ContainerShape::Sector);
		self
	}

	/// Shapes this container as a trapezoid, or as a rounded rectangle again with `None`. See [`Trapezoid`].
	pub fn trapezoid(self, trapezoid: impl Into<Option<Trapezoid>>) -> Self {
		self.target.shape = trapezoid.into().map(ContainerShape::Trapezoid);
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

	/// Places this container at an offset from its parent's top-left corner
	/// instead of in the parent's flow. To pin it to another edge or the
	/// center, pass [`Position::anchored`] to [`Self::position`].
	pub fn absolute_position(self, x: impl Into<f64>, y: impl Into<f64>) -> Self {
		self.position(Position::absolute(x, y))
	}

	pub fn clip(self, enabled: bool) -> Self {
		self.target.clip = enabled;
		self
	}

	/// Lays out this container's children with `flow`, such as [`crate::ui::flow::row_with_gap`].
	pub fn flow(self, flow: impl FlowFunction + 'static) -> Self {
		self.target.flow = utils::InlineCopyFn::<FlowInput, FlowOutput>::new(flow);
		self.target.flow_writes = self.target.flow_writes.wrapping_add(1);
		self
	}

	/// Moves the children to where the flow places them with `spring`, such as list items that slide into a new order
	/// or make room for a new item, instead of jumping there. `None` makes them jump again. Hits, focus moves, and
	/// geometry reads use where the flow placed a child at once; only the drawing glides. See
	/// [Placement motion](/docs/reference/gui/layout#placement-motion).
	pub fn placement(self, spring: impl Into<Option<crate::ui::Spring>>) -> Self {
		self.target.placement = spring.into();
		self
	}

	/// Lets the player and components scroll the flow children along `scroll`'s axes, such as a list longer than its
	/// panel: the wheel, a drag, and a fling move them, with momentum and an elastic edge. `None` keeps them in place
	/// and forgets the position. A scroll makes the container hit testable. Next, follow the position with
	/// [`Context::scroll_change`](crate::ui::EvaluationContext::scroll_change). See
	/// [Scrolling](/docs/reference/gui/layout#scrolling).
	pub fn scroll(self, scroll: impl Into<Option<crate::ui::Scroll>>) -> Self {
		self.target.scroll = scroll.into();
		self
	}

	/// Makes centering flows line up `center` instead of the middle of the box: a point given as fractions of the
	/// width and height from the top-left corner, such as the optical center of the icon the container holds. `None`
	/// lines up the middle again. [`crate::ui::draw_vector`] sets it from a vector image's optical shift. See
	/// [Visual center](/docs/reference/gui/layout#visual-center).
	pub fn visual_center(self, center: impl Into<Option<[f32; 2]>>) -> Self {
		self.target.visual_center = center.into().filter(|[x, y]| x.is_finite() && y.is_finite());
		self
	}
}

/// Setters for text elements: static labels and text fields.
impl Properties<'_, Text> {
	/// Replaces the text by formatting `content` into the element's own string storage, so a label that fits
	/// allocates nothing. Pass a `&str`, a number, or `format_args!` instead of a formatted `String`.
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

	/// Draws the text with the font named `font`, such as `"Inter-SemiBold.ttf"`, to set its weight or family.
	///
	/// The name must be one of the [`Fonts`](crate::ui::Fonts) given to the engine and the render pass; any other
	/// name draws with the default font and logs a warning once.
	pub fn font(self, font: &'static str) -> Self {
		self.target.settings.font = Some(font);
		self
	}

	/// Breaks the text's lines at spaces to fit the width its parent offers, such as a message in a toast, and makes
	/// the text that wide. A text field never wraps. See [Wrapping](/docs/reference/gui#wrapping).
	pub fn wrap(self, wrap: bool) -> Self {
		self.target.settings.wrap = wrap;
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
	/// Lets the pointer find this curve within `width` layout units of its stroke,
	/// so a wire can be clicked, hovered, and dropped on like a container.
	/// `None` makes the curve ignore the pointer again.
	///
	/// The width is measured before any inherited scale. Pass a width wider than
	/// the stroke for a comfortable target.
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
	/// Replaces the picture with `source`, `width` by `height` pixels: RGBA pixels, copied into the engine's storage,
	/// which must hold exactly `width * height * 4` bytes, or a GPU image, such as the one a
	/// [`crate::rendering::RenderImageReady`] names.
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
		assert_eq!(
			pixels.len(),
			width as usize * height as usize * 4,
			"RGBA image data must contain exactly width * height * 4 bytes"
		);
	}
}

/// Builds a container outside any engine from `setup`'s properties, for tests that lay out elements directly.
///
/// Only the container's own properties are kept: style, transform, and opacity belong to the tree node.
#[cfg(test)]
pub(in super::super) fn detached_container(setup: impl Setup<Container>) -> Container {
	let mut element = IdedElement::new(Id::MIN, 0, 0, Primitives::Container(Container::default()));
	let _ = setup(properties(&mut element, &mut Spares::default()).expect("the element is a container"));
	let Primitives::Container(container) = element.primitive else {
		unreachable!("the element was made as a container");
	};
	container
}
