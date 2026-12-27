#![expect(
	clippy::disallowed_types,
	reason = "Not given one owner yet; see \"Give the remaining shared state one owner\" in todo.md"
)]
pub mod engine;
pub mod intersection;
mod key;
pub(crate) mod navigation;
mod retained_tree;
pub mod snapshot;
mod visual_transform;

use std::num::NonZeroU32;

pub use key::{ElementKey, PathKey};
pub(crate) use key::slot_path;
use utils::RGBA;

use super::{
	element::{self, Id},
	flow::{self, FlowInput, FlowOutput, Location, Location3, Offset, Size},
};
use crate::ui::{
	components::{
		container::{Container, ContainerShape},
		curve::CurveSegment,
	},
	font::TextSystem,
	geometry::transform::Transform,
	geometry::{Depth, Geometry, Position, Sizing},
	primitive::Primitives,
	style::{ConcreteStyle, EdgeFeather},
};

/// The `LayoutElement` struct stores an element positioned and sized for a viewport.
#[derive(Debug, Clone, Copy, PartialEq)]
pub(crate) struct LayoutElement {
	pub(crate) id: Id,
	/// Tree index (see [`retained_tree::RetainedTree::index_of`]) so snapshot walks avoid ID hashing.
	pub(crate) index: usize,
	pub(crate) position: Location3,
	/// The logical size: what the parent's flow placed, what hits test against, and what transform origins follow.
	pub(crate) size: Size,
	/// Painted/clip/damage size from the same top-left corner; differs from [`Self::size`] only via [`Container::display_width`].
	pub(crate) display_size: Size,
	/// Pre-transform extent of flow children (equals logical size for leaves and fit axes).
	pub(crate) content: Size,
	/// Screen-space shift from [`Self::position`] during placement spring motion.
	pub(crate) display_offset: Offset,
	pub(crate) hit_testable: bool,
	/// Chosen absolute-position fallback index (0 for primary, 1..=3 for fallbacks).
	pub(crate) position_choice: u8,
}

impl LayoutElement {
	/// The box the element is seen as, which painting, descendant clipping, and damage use.
	pub(crate) fn display_geometry(&self) -> Geometry {
		Geometry::new(self.position, self.display_size).translated(self.display_offset)
	}

	/// Unshifted display box at logical top-left, used to clip descendant hit tests.
	pub(crate) fn unshifted_display_geometry(&self) -> Geometry {
		Geometry::new(self.position, self.display_size)
	}

	/// Both of the element's boxes, as a geometry read reports them.
	pub(crate) fn geometry(&self) -> ElementGeometry {
		ElementGeometry {
			logical: Geometry::new(self.position, self.size),
			display: self.display_geometry(),
		}
	}
}

/// Last-frame transformed boxes for an element (via [`crate::ui::EvaluationContext::geometry`]): [`Self::logical`] for hits/anchoring, [`Self::display`] for visuals.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct ElementGeometry {
	/// The box at the element's logical size, which pointer hits test against.
	pub logical: Geometry,
	/// The box at the element's display size, which is painted and clips its descendants.
	pub display: Geometry,
}

/// Pre-transform logical and content sizes (via [`crate::ui::EvaluationContext::extent_change`]) for fit sizing and overflow/scrollbars.
#[derive(Debug, Clone, Copy, PartialEq, Default)]
pub struct LayoutExtent {
	/// The logical size layout resolved, which the parent's flow placed.
	pub size: Size,
	/// Reach of flow children plus far padding.
	pub content: Size,
}

impl LayoutExtent {
	/// Clamped positive content overflow per axis (maximum scroll extent).
	pub fn overflow(&self) -> Size {
		Size::new(
			(self.content.x() - self.size.x()).max(0.0),
			(self.content.y() - self.size.y()).max(0.0),
		)
	}
}

/// Common placement/appearance header on every [`engine::Render`] entry so geometry-only updates patch in place.
#[derive(Debug, Clone, Copy, PartialEq)]
pub(crate) struct RenderPlacement {
	/// The element's compact render order; see [`IdedElement::serial`].
	pub(crate) id: u32,
	pub(crate) position: Location3,
	pub(crate) size: Size,
	pub(crate) clip: Option<Geometry>,
	/// 1-based index into [`engine::Render::clip_masks`], or `None` when unmasked.
	pub(crate) clip_mask: Option<NonZeroU32>,
	/// The turn this element draws with; its position, size, clip, and mask are unrotated.
	pub(crate) rotation: Option<crate::ui::geometry::transform::Rotation>,
	/// The inherited opacity, already multiplied through the element's ancestors.
	pub(crate) opacity: f32,
	/// The inherited visual scale, which curve points, stroke widths, glyph sizes, and unboxed paths follow.
	pub(crate) scale: [f32; 2],
	/// One more than the index of this entry's [`RenderMotion`] in the render, or 0 when it didn't move.
	pub(crate) motion: u32,
}

/// Previous-frame unrotated layout box/clip/mask for motion blur; see [`engine::Render::motion`].
#[derive(Debug, Clone, Copy, PartialEq)]
pub(crate) struct RenderMotion {
	/// The previous display box.
	pub(crate) position: [f32; 2],
	pub(crate) size: [f32; 2],
	/// The previous turn.
	pub(crate) rotation: Option<crate::ui::geometry::transform::Rotation>,
	/// The previous clip, which the blur moves the current clip back to.
	pub(crate) clip: Option<Geometry>,
	/// The previous mask box, which the blur moves the current mask back to.
	pub(crate) mask: Option<Geometry>,
	/// The farthest any point of a curve moved inside the element, or 0 when its points stayed. They moved from
	/// [`RenderCurveElement::before`].
	pub(crate) bend: f32,
}

/// The `RenderElement` struct stores a rectangle, sector, or trapezoid prepared for rendering.
#[derive(Clone)]
pub(crate) struct RenderElement {
	pub(crate) placement: RenderPlacement,
	pub(crate) style: ConcreteStyle,
	/// Container corner radii `[TL, TR, BR, BL]`, clamped to box size by the render pass.
	pub(crate) corner_radii: [f32; 4],
	pub(crate) corner_exponent: f32,
	pub(crate) shape: Option<ContainerShape>,
}

#[derive(Clone)]
pub(crate) struct RenderTextElement {
	pub(crate) placement: RenderPlacement,
	pub(crate) color: RGBA,
	/// The unscaled font size; glyphs are placed at it times the smaller placement scale.
	pub(crate) font_size: f32,
	/// The name of the font to draw with, or `None` for the default.
	pub(crate) font: Option<&'static str>,
	/// The width lines break to, in multiples of the font size, or `None` for a text that doesn't wrap.
	pub(crate) wrap: Option<f32>,
	/// Whether the characters stand upright one under another.
	pub(crate) vertical: bool,
	pub(crate) content: String,
}

#[derive(Clone)]
pub(crate) struct RenderImageElement {
	pub(crate) placement: RenderPlacement,
	pub(crate) image_id: u64,
	pub(crate) version: u64,
	pub(crate) source_width: u32,
	pub(crate) source_height: u32,
	pub(crate) source: crate::ui::components::image::ImageSource,
}

#[derive(Clone)]
pub(crate) struct RenderPathElement {
	/// Its scale applies only when the path has no view box.
	pub(crate) placement: RenderPlacement,
	pub(crate) path_id: u64,
	pub(crate) version: u64,
	pub(crate) fill_rule: crate::ui::components::path::FillRule,
	pub(crate) view_box: Option<[f32; 2]>,
	pub(crate) style: ConcreteStyle,
	/// Unscaled segments in path units, shared with the draw list; the pass packs them once per content key.
	// Shared across unchanged renders and draw layers (fill/shadow/blur) to avoid cloning on every frame.
	pub(crate) segments: std::sync::Arc<[CurveSegment]>,
}

#[derive(Clone)]
pub(crate) struct RenderCurveElement {
	pub(crate) placement: RenderPlacement,
	pub(crate) style: ConcreteStyle,
	/// Segments in the curve's own units; the placement scale applies to their points and stroke width.
	pub(crate) segments: Vec<CurveSegment>,
	/// The segments of the previous render, one for each of these. Holds nothing to read unless the curve's
	/// [`RenderMotion::bend`] is above 0.
	pub(crate) before: Vec<CurveSegment>,
}

#[derive(Debug, Clone, Copy, PartialEq)]
pub(crate) struct ClipMask {
	pub(crate) geometry: Geometry,
	pub(crate) feather: EdgeFeather,
	/// Per-corner `[rx, ry]` radii `[TL, TR, BR, BL]` (elliptical when borders differ; see [`crate::ui::components::container::inner_corners`]).
	pub(crate) corners: [[f32; 2]; 4],
	pub(crate) corner_exponent: f32,
}

/// Retained tree node holding identity, shared visual properties, and kind-specific [`Primitives`] (edited via [`engine::Properties`]).
pub struct IdedElement {
	pub(crate) id: Id,
	/// Compact creation-order render serial used by render caches instead of the 64-bit id.
	pub(crate) serial: u32,
	/// Last mutation of this node, used by its measurement cache.
	pub(crate) revision: u64,
	/// The layers the element paints, in order.
	pub(crate) style: ConcreteStyle,
	/// The visual transform, applied after placement; it never moves the flow cursor.
	pub(crate) transform: Transform,
	/// The element's own opacity, which multiplies its ancestors'.
	pub(crate) opacity: f32,
	/// The motion the engine moves the element with; components never write it.
	pub(crate) motion: EngineMotion,
	pub(crate) primitive: Primitives,
}

/// Engine-driven visual offsets applied only in the visual pass so motion never replays layout.
#[derive(Debug, Clone, Copy, PartialEq, Default)]
pub(crate) struct EngineMotion {
	/// Parent-space offset from flow position during placement spring motion.
	pub(crate) placement_shift: Offset,
	/// Container scroll target (hit-tested) and spring-interpolated drawn offset.
	pub(crate) scroll: crate::ui::Values<Offset>,
}

impl IdedElement {
	/// Creates a node with default visuals (containers start unstyled so layout-only wrappers paint nothing).
	pub(crate) fn new(id: Id, serial: u32, revision: u64, primitive: Primitives) -> Self {
		let style = match primitive {
			Primitives::Container(_) => ConcreteStyle::new(),
			_ => ConcreteStyle::default(),
		};
		Self {
			id,
			serial,
			revision,
			style,
			transform: Transform::default(),
			opacity: 1.0,
			motion: EngineMotion::default(),
			primitive,
		}
	}
}

// Cache keys include the node revision and parent space, so size changes naturally propagate.
type Measurement = Option<(u64, Size, Size)>;

/// Resolves and caches an element's measured size (scaling text fonts by `text_scale`).
fn measure_element(
	element: &IdedElement,
	available: Size,
	text: &mut TextSystem,
	text_scale: f32,
	cached: &mut Measurement,
) -> Size {
	if let Some((revision, parent_space, size)) = *cached
		&& revision == element.revision
		&& parent_space == available
	{
		return size;
	}
	let size = match (&element.primitive, sizings(&element.primitive)) {
		(_, Some((width, height))) => box_size(width, height, available),
		(Primitives::Text(value), None) => {
			let settings = value.settings();
			let font_size = settings.font_size * text_scale;
			// A wrapping text takes the offered width, and breaks its lines against it in multiples of its font size.
			match text_wrap(value, available.x(), text_scale) {
				Some(wrap) => Size::new(
					available.x(),
					text.measure(value.content(), settings.font, font_size, Some(wrap)).y(),
				),
				None if value.vertical() => text.measure_vertical(value.content(), settings.font, font_size),
				None => text.measure(value.content(), settings.font, font_size, None),
			}
		}
		(_, None) => unreachable!("every element but text has sizings"),
	};
	*cached = Some((element.revision, available, size));
	size
}

/// Returns `text` wrap width in ems (at `font_size * text_scale`), or `None` when non-wrapping.
pub(crate) fn text_wrap(text: &crate::ui::Text, width: f32, text_scale: f32) -> Option<f32> {
	(text.settings().wrap && !text.editable && !text.vertical()).then(|| width / (text.settings().font_size * text_scale).max(1.0))
}

/// Resolves a box's `width` and `height` sizings against the space its parent offers.
pub(crate) fn box_size(width: Sizing, height: Sizing, available: Size) -> Size {
	Size::new(width.calculate(available.x()), height.calculate(available.y()))
}

/// Replaces fit axes of `size` with `fit` (so relative children measure against offered space, not unresolved fit size).
fn on_fit_axes(container: &Container, size: Size, fit: Size) -> Size {
	let pick = |sizing: Sizing, fit: f32, size: f32| if sizing == Sizing::Fit { fit } else { size };
	Size::new(
		pick(container.width, fit.x(), size.x()),
		pick(container.height, fit.y(), size.y()),
	)
}

/// Whether `element` takes part in its parent's flow: everything but containers with an absolute position or depth.
pub(crate) fn in_flow(element: &IdedElement) -> bool {
	match &element.primitive {
		Primitives::Container(container) => {
			!matches!(container.depth, Depth::Absolute(_)) && !matches!(container.position, Position::Absolute { .. })
		}
		_ => true,
	}
}

/// The width and height sizings of an element that has them; text sizes to its content.
fn sizings(primitive: &Primitives) -> Option<(Sizing, Sizing)> {
	match primitive {
		Primitives::Container(container) => Some((container.width, container.height)),
		Primitives::Curve(curve) => Some((curve.path.width, curve.path.height)),
		Primitives::Path(path) => Some((path.path.width, path.path.height)),
		Primitives::Image(image) => Some((image.width, image.height)),
		Primitives::Text(_) => None,
	}
}

/// The space a flow child is offered: `offered`, with each axis the child fills replaced by that axis's share.
fn offer_share(child: &IdedElement, offered: Size, shares: [Option<f32>; 2]) -> Size {
	let Some((width, height)) = sizings(&child.primitive).filter(|_| shares != [None; 2]) else {
		return offered;
	};
	let pick = |sizing: Sizing, share: Option<f32>, offered: f32| match share {
		Some(share) if sizing == Sizing::Fill => share,
		_ => offered,
	};
	Size::new(pick(width, shares[0], offered.x()), pick(height, shares[1], offered.y()))
}

/// Maximum nesting depth traversed during UI measurement, placement, and paint ranking so deeply nested trees
/// degrade cleanly instead of overflowing the call stack.
const MAX_LAYOUT_DEPTH: usize = 256;

/// Single-pass sizer: uses persistent cache for fixed/leaf nodes and per-pass [`Self::fits`] for fit containers.
struct Measure<'t, 'a> {
	tree: &'t retained_tree::RetainedTree,
	text: &'t mut TextSystem,
	/// The factor every text's font size is multiplied by.
	text_scale: f32,
	measurements: &'t mut [Measurement],
	/// The space each fit container was offered and the size its content pass resolved, by tree index.
	fits: Vec<Option<(Size, Size)>, &'a bumpalo::Bump>,
}

impl Measure<'_, '_> {
	/// Resolves the size of the element at `index` against the space its parent offers.
	fn size(&mut self, index: usize, available: Size, depth: usize) -> Size {
		if depth >= MAX_LAYOUT_DEPTH {
			return Size::new(0.0, 0.0);
		}
		let element = &self.tree.elements[index];
		let container = match &element.primitive {
			Primitives::Container(container) if container.width == Sizing::Fit || container.height == Sizing::Fit => container,
			_ => return measure_element(element, available, self.text, self.text_scale, &mut self.measurements[index]),
		};
		if let Some((offered, size)) = self.fits[index]
			&& offered == available
		{
			return size;
		}
		let size = self.content(index, container, available, depth);
		self.fits[index] = Some((available, size));
		size
	}

	/// Measures a fit container's flow children from zero to resolve its fit axes.
	fn content(&mut self, index: usize, container: &Container, available: Size, depth: usize) -> Size {
		// Fit axes start at 0 so centering flows pack tightly instead of spreading across unknown space.
		let resolve = |sizing: Sizing, available: f32| {
			if sizing == Sizing::Fit {
				0.0
			} else {
				sizing.calculate(available)
			}
		};
		let resolved = Size::new(
			resolve(container.width, available.x()),
			resolve(container.height, available.y()),
		);
		let offered = container.inner_size(on_fit_axes(container, resolved, available));
		let inner = container.inner_size(resolved);
		// The flow starts inside the padding, and an empty container is as large as its padding on both sides.
		let padding = container.padding;
		let shares = self.fill_shares(index, container, inner, offered, depth);
		let (right, bottom) = self.extent(index, container, inner, offered, shares, padding.x(), padding.y(), depth);
		on_fit_axes(container, resolved, Size::new(right + padding.x(), bottom + padding.y()))
	}

	/// Runs `container`'s flow from `(x, y)` over its flow children and returns their max `(right, bottom)` reach.
	#[allow(clippy::too_many_arguments)]
	fn extent(
		&mut self,
		index: usize,
		container: &Container,
		inner: Size,
		offered: Size,
		shares: [Option<f32>; 2],
		x: f32,
		y: f32,
		depth: usize,
	) -> (f32, f32) {
		if depth + 1 >= MAX_LAYOUT_DEPTH {
			return (x, y);
		}
		let tree = self.tree;
		let mut cursor = Offset::new(x, y);
		let (mut right, mut bottom) = (x, y);
		for &child_index in &tree.children[index] {
			let child = &tree.elements[child_index];
			// Absolutely positioned and absolute-depth children don't take part in flow, so they don't size it.
			if !in_flow(child) {
				continue;
			}
			let child_size = self.size(child_index, offer_share(child, offered, shares), depth + 1);
			let output = container.flow.call(FlowInput::new(
				inner,
				cursor,
				child_size,
				self.visual_center(child_index, child_size),
			));
			// The extent ends at the far edge of each child, never at the next cursor, so trailing gaps don't count.
			right = right.max(output.child_offset().x() + child_size.x());
			bottom = bottom.max(output.child_offset().y() + child_size.y());
			cursor = output.next_cursor();
		}
		(right, bottom)
	}

	/// Computes equal main-axis free-space shares for `Sizing::Fill` flow children (`None` off the main axis).
	fn fill_shares(
		&mut self,
		index: usize,
		container: &Container,
		inner: Size,
		offered: Size,
		depth: usize,
	) -> [Option<f32>; 2] {
		let tree = self.tree;
		let mut fills = [0u32; 2];
		for &child_index in &tree.children[index] {
			let child = &tree.elements[child_index];
			if let (true, Some((width, height))) = (in_flow(child), sizings(&child.primitive)) {
				fills[0] += u32::from(width == Sizing::Fill);
				fills[1] += u32::from(height == Sizing::Fill);
			}
		}
		if fills == [0, 0] {
			return [None; 2];
		}
		let past = crate::ui::flow::probe(&container.flow, inner);
		let main = [past.x() != 0.0, past.y() != 0.0];
		let filled = [main[0] && fills[0] > 0, main[1] && fills[1] > 0];
		if filled == [false, false] {
			return [None; 2];
		}
		// A probe pass places the flow with every fill child at 0 on its filled axes; what's left is the free space.
		let probe = [filled[0].then_some(0.0), filled[1].then_some(0.0)];
		let (right, bottom) = self.extent(index, container, inner, offered, probe, 0.0, 0.0, depth);
		let share =
			|filled: bool, inner: f32, extent: f32, count: u32| filled.then(|| (inner - extent).max(0.0) / count as f32);
		[
			share(filled[0], inner.x(), right, fills[0]),
			share(filled[1], inner.y(), bottom, fills[1]),
		]
	}

	/// Returns the space the container at `index`, laid out at `size`, offers its flow children, inside its padding.
	fn offered_to_children(&self, index: usize, container: &Container, size: Size) -> Size {
		let space = self.fits[index].map_or(size, |(offered, _)| on_fit_axes(container, size, offered));
		container.inner_size(space)
	}

	/// Returns the container's visual center point (defaulting to box midpoint) for centering flows.
	fn visual_center(&self, index: usize, size: Size) -> Offset {
		let [x, y] = match &self.tree.elements[index].primitive {
			Primitives::Container(container) => container.visual_center().unwrap_or([0.5, 0.5]),
			_ => [0.5, 0.5],
		};
		Offset::new(size.x() * x, size.y() * y)
	}
}

/// Replays flow placement while remeasuring only changed elements or parent spaces.
fn layout_elements<'a>(
	tree: &retained_tree::RetainedTree,
	available_space: Size,
	text_system: &mut TextSystem,
	text_scale: f32,
	measurements: &mut Vec<Measurement>,
	frame_allocator: &'a bumpalo::Bump,
) -> Vec<LayoutElement, &'a bumpalo::Bump> {
	let mut elements = Vec::with_capacity_in(tree.elements.len(), frame_allocator);
	measurements.resize(tree.elements.len(), None);
	if tree.elements.is_empty() {
		return elements;
	}
	let mut measure = Measure {
		tree,
		text: text_system,
		text_scale,
		measurements,
		fits: Vec::with_capacity_in(tree.elements.len(), frame_allocator),
	};
	measure.fits.resize(tree.elements.len(), None);

	// Placement uses pre-measured sizes; visual transforms run later and never affect flow.
	#[allow(clippy::too_many_arguments)]
	fn place(
		tree: &retained_tree::RetainedTree,
		index: usize,
		size: Size,
		root_size: Size,
		offset: Offset,
		depth: usize,
		measure: &mut Measure,
		slots: &mut [usize],
		output: &mut Vec<LayoutElement, &bumpalo::Bump>,
	) {
		let element = &tree.elements[index];
		// Children follow parent coordinates (even negative, e.g. panned canvas); z-depth is assigned in the paint walk below.
		let position = Location3::new(offset.x(), offset.y(), 0);
		slots[index] = output.len();
		output.push(LayoutElement {
			id: element.id,
			index,
			position,
			size,
			// The visual pass resolves the display size, so a display edit never needs placement replayed.
			display_size: size,
			// A container replaces it once its children are placed.
			content: size,
			display_offset: Offset::new(0, 0),
			hit_testable: element.primitive.hit_testable(),
			// The parent's placement loop writes the place it took.
			position_choice: 0,
		});
		if depth + 1 >= MAX_LAYOUT_DEPTH {
			return;
		}
		let Primitives::Container(container) = &element.primitive else {
			return;
		};
		let origin: Offset = Into::<Location>::into(position).into();
		// Flow children start inside the padding and see the box within it; absolute positions use the whole box.
		let mut cursor = Offset::new(origin.x() + container.padding.x(), origin.y() + container.padding.y());
		let inner = container.inner_size(size);
		let offered = measure.offered_to_children(index, container, size);
		let shares = measure.fill_shares(index, container, inner, offered, depth);
		// Track flow children's far reach (matching fit extent) so components can detect overflow.
		let (mut right, mut bottom) = (container.padding.x(), container.padding.y());
		// Absolute-depth layers start from the viewport after ordinary flow children.
		for reset_layer in [false, true] {
			for &child_index in &tree.children[index] {
				let child = &tree.elements[child_index];
				let child_container = match &child.primitive {
					Primitives::Container(value) => Some(value),
					_ => None,
				};
				let reset = child_container.is_some_and(|value| matches!(value.depth, Depth::Absolute(_)));
				if reset != reset_layer {
					continue;
				}
				let anchored = matches!(child_container.map(|value| &value.position), Some(Position::Absolute { .. }));
				let available = match (reset, anchored) {
					(true, _) => root_size,
					(false, true) => offered,
					(false, false) => offer_share(child, offered, shares),
				};
				let child_size = measure.size(child_index, available, depth + 1);
				// Absolute positions are anchored to the parent's box, at the first of their places that is clear.
				let absolute = child_container.and_then(|value| value.position.resolve(origin, size, child_size));
				let flow_output = match absolute {
					Some((offset, _)) => FlowOutput::new(offset, cursor),
					_ if reset => FlowOutput::new(Offset::new(0.0, 0.0), cursor),
					_ => container.flow.call(FlowInput::new(
						inner,
						cursor,
						child_size,
						measure.visual_center(child_index, child_size),
					)),
				};
				place(
					tree,
					child_index,
					child_size,
					root_size,
					flow_output.child_offset(),
					depth + 1,
					measure,
					slots,
					output,
				);
				if let Some((_, choice)) = absolute {
					output[slots[child_index]].position_choice = choice;
				}
				if !reset {
					cursor = flow_output.next_cursor();
					if !anchored {
						let child_offset = flow_output.child_offset();
						right = right.max(child_offset.x() - origin.x() + child_size.x());
						bottom = bottom.max(child_offset.y() - origin.y() + child_size.y());
					}
				}
			}
		}
		// A fit axis already took its children's extent, which the content pass measured, so it can't overflow.
		let reached = Size::new(right + container.padding.x(), bottom + container.padding.y());
		output[slots[index]].content = on_fit_axes(container, reached, size);
	}

	/// Lists `children` by relative depth at the end of `siblings`, and queues the absolute-depth ones in `layers`.
	fn queue(
		tree: &retained_tree::RetainedTree,
		children: &[usize],
		siblings: &mut Vec<(i32, usize), &bumpalo::Bump>,
		layers: &mut Layers<'_>,
	) {
		let start = siblings.len();
		for &child in children {
			match &tree.elements[child].primitive {
				Primitives::Container(container) => match container.depth {
					Depth::Relative(depth) => siblings.push((depth, child)),
					Depth::Absolute(depth) => layers.push(depth, child),
				},
				_ => siblings.push((1, child)),
			}
		}
		// Stable sort preserves declaration order; skip when already sorted (common case) to avoid scratch allocation.
		let level = &mut siblings[start..];
		if !level.is_sorted_by_key(|&(depth, _)| depth) {
			level.sort_by_key(|&(depth, _)| depth);
		}
	}

	// Assigns contiguous z-paint ranks per subtree (parent before children, sorted by relative depth).
	#[allow(clippy::too_many_arguments)]
	fn rank(
		tree: &retained_tree::RetainedTree,
		index: usize,
		depth: usize,
		next: &mut u32,
		slots: &[usize],
		siblings: &mut Vec<(i32, usize), &bumpalo::Bump>,
		layers: &mut Layers<'_>,
		output: &mut [LayoutElement],
	) {
		let slot = slots[index];
		if slot == usize::MAX || depth >= MAX_LAYOUT_DEPTH {
			return;
		}
		let position = &mut output[slot].position;
		*position = Location3::new(position.x(), position.y(), *next);
		*next += 1;
		if depth + 1 >= MAX_LAYOUT_DEPTH || !matches!(tree.elements[index].primitive, Primitives::Container(_)) {
			return;
		}
		// Every level sorts its own tail of the shared scratch list.
		let start = siblings.len();
		queue(tree, &tree.children[index], siblings, layers);
		let end = siblings.len();
		for sibling in start..end {
			let child = siblings[sibling].1;
			rank(tree, child, depth + 1, next, slots, siblings, layers, output);
		}
		siblings.truncate(start);
	}

	/// Frame-allocated min-heap of pending absolute-depth layers ordered by `(depth, discovery_order)`.
	struct Layers<'a> {
		/// Each layer's depth, the order it was found in, and its element.
		heap: Vec<(i32, usize, usize), &'a bumpalo::Bump>,
		found: usize,
	}

	impl Layers<'_> {
		fn push(&mut self, depth: i32, index: usize) {
			self.heap.push((depth, self.found, index));
			self.found += 1;
			let heap = &mut self.heap;
			let mut child = heap.len() - 1;
			while child > 0 {
				let parent = (child - 1) / 2;
				if heap[parent] <= heap[child] {
					break;
				}
				heap.swap(parent, child);
				child = parent;
			}
		}

		/// Removes the lowest layer and returns its element.
		fn pop(&mut self) -> Option<usize> {
			let heap = &mut self.heap;
			let last = heap.len().checked_sub(1)?;
			heap.swap(0, last);
			let (_, _, lowest) = heap.pop()?;
			let mut parent = 0;
			loop {
				let left = parent * 2 + 1;
				if left >= heap.len() {
					break;
				}
				let right = left + 1;
				let child = if right < heap.len() && heap[right] < heap[left] {
					right
				} else {
					left
				};
				if heap[parent] <= heap[child] {
					break;
				}
				heap.swap(parent, child);
				parent = child;
			}
			Some(lowest)
		}
	}

	// Viewport parents all root elements without flow, so roots overlap from `(0, 0)`.
	let mut roots = Vec::new_in(frame_allocator);
	roots.extend((0..tree.elements.len()).filter(|&index| tree.parent(index).is_none()));
	let mut slots = Vec::with_capacity_in(tree.elements.len(), frame_allocator);
	slots.resize(tree.elements.len(), usize::MAX);
	// Roots are placed apart from `place`'s child loop, which stays as small as the hot recursion needs.
	for &root in &roots {
		let element = &tree.elements[root];
		let size = measure.size(root, available_space, 0);
		// A root's parent box is the viewport.
		let absolute = match &element.primitive {
			Primitives::Container(container) => container.position.resolve(Offset::new(0.0, 0.0), available_space, size),
			_ => None,
		};
		let (offset, choice) = absolute.unwrap_or((Offset::new(0.0, 0.0), 0));
		place(
			tree,
			root,
			size,
			available_space,
			offset,
			0,
			&mut measure,
			&mut slots,
			&mut elements,
		);
		elements[slots[root]].position_choice = choice;
	}

	let mut next = 0;
	let mut siblings = Vec::new_in(frame_allocator);
	let mut layers = Layers {
		heap: Vec::new_in(frame_allocator),
		found: 0,
	};
	// Roots order among themselves like siblings: by relative depth, then in tree order.
	queue(tree, &roots, &mut siblings, &mut layers);
	for sibling in 0..siblings.len() {
		let root = siblings[sibling].1;
		rank(tree, root, 0, &mut next, &slots, &mut siblings, &mut layers, &mut elements);
	}
	// Rank absolute-depth layers above ordinary content in `(depth, discovery)` order; nested layers queue after their host.
	while let Some(index) = layers.pop() {
		rank(tree, index, 0, &mut next, &slots, &mut siblings, &mut layers, &mut elements);
	}
	elements
}

#[cfg(test)]
mod tests {
	use super::super::{
		components::container::Container,
		element::Id,
		flow::{self, Location3, Size},
		geometry::{Depth, Position, Sizing},
	};
	use super::LayoutElement;
	use super::engine::properties::detached_container;
	use crate::ui::{font::TextSystem, layout::IdedElement, primitive::Primitives};

	/// Lays out test containers by array-index parent/child pairs; [`LayoutElement::index`] equals input index.
	fn layout(
		containers: impl IntoIterator<Item = Container>,
		relations: &[(usize, usize)],
		viewport: Size,
	) -> std::vec::Vec<LayoutElement> {
		let mut tree = super::retained_tree::RetainedTree::new();
		tree.elements = containers
			.into_iter()
			.enumerate()
			.map(|(index, container)| {
				let id = Id::MIN.checked_add(index as u64).expect("a fixture id");
				IdedElement::new(id, id.get() as u32, 0, Primitives::Container(container))
			})
			.collect();
		tree.parents.resize(tree.elements.len(), usize::MAX);
		tree.children.resize_with(tree.elements.len(), Vec::new);
		for &(parent, child) in relations {
			tree.parents[child] = parent;
			tree.children[parent].push(child);
		}
		let frame_allocator = bumpalo::Bump::new();
		super::layout_elements(
			&tree,
			viewport,
			&mut TextSystem::new(),
			1.0,
			&mut Vec::new(),
			&frame_allocator,
		)
		.into_iter()
		.collect()
	}

	fn assert_layout(element: &LayoutElement, size: Size, position: Location3) {
		assert_eq!(element.size, size);
		assert_eq!(element.position, position);
	}

	#[test]
	fn layout_half_children() {
		let half = || detached_container(|c| c.size(Sizing::Relative(1, 2)));
		let elements = layout(
			[Container::default(), half(), half(), half(), half()],
			&[(0, 1), (1, 2), (2, 3), (3, 4)],
			Size::new(1024, 1024),
		);

		let expected_sizes = [1024, 512, 256, 128, 64];
		for (index, size) in expected_sizes.into_iter().enumerate() {
			assert_layout(&elements[index], Size::new(size, size), Location3::new(0, 0, index as u32));
		}
	}

	#[test]
	fn layout_column() {
		let child = || detached_container(|c| c.size(Sizing::pixels(64)));
		let root = detached_container(|c| c.flow(flow::column));
		let elements = layout(
			[root, child(), child(), child(), child()],
			&[(0, 1), (0, 2), (0, 3), (0, 4)],
			Size::new(1024, 1024),
		);

		assert_layout(&elements[0], Size::new(1024, 1024), Location3::new(0, 0, 0));
		for (index, y) in [0, 64, 128, 192].into_iter().enumerate() {
			assert_layout(
				&elements[index + 1],
				Size::new(64, 64),
				Location3::new(0, y, index as u32 + 1),
			);
		}
	}

	/// Returns resolved size of `fit` with `children` inside a 400×300 root.
	fn fit_size(fit: Container, children: impl IntoIterator<Item = Container>) -> Size {
		let children: std::vec::Vec<Container> = children.into_iter().collect();
		let relations: std::vec::Vec<(usize, usize)> = std::iter::once((0, 1))
			.chain((0..children.len()).map(|child| (1, child + 2)))
			.collect();
		let containers = [Container::default(), fit].into_iter().chain(children);
		layout(containers, &relations, Size::new(400, 300))[1].size
	}

	fn pixels(width: u32, height: u32) -> Container {
		detached_container(|c| c.width(Sizing::pixels(width)).height(Sizing::pixels(height)))
	}

	#[test]
	fn a_fill_child_takes_what_its_siblings_and_gaps_leave_on_the_flows_main_axis() {
		let root = detached_container(|c| c.flow(flow::column_with_gap(10)).padding(5.0, 5.0));
		let list = detached_container(|c| c.height(Sizing::fill()).width(Sizing::fill()));
		let elements = layout(
			[root, pixels(100, 40), list, pixels(100, 30)],
			&[(0, 1), (0, 2), (0, 3)],
			Size::new(400, 300),
		);
		// 290 inside the padding, less 40, 30, and two gaps of 10. Across, off the main axis, fill is full.
		assert_eq!(elements[2].size, Size::new(390, 200));
		assert_eq!(elements[2].position.y(), 55.0);
		assert_eq!(elements[3].position.y(), 265.0);
	}

	#[test]
	fn fill_children_share_the_free_space_equally_and_only_on_a_main_axis() {
		let row = detached_container(|c| c.flow(flow::row));
		let fill = || detached_container(|c| c.width(Sizing::fill()).height(Sizing::pixels(10)));
		let elements = layout(
			[row, fill(), pixels(100, 10), fill()],
			&[(0, 1), (0, 2), (0, 3)],
			Size::new(400, 300),
		);
		assert_eq!(elements[1].size.x(), 150.0);
		assert_eq!(elements[3].size.x(), 150.0);
		assert_eq!(elements[3].position.x(), 250.0);

		// A centering flow never moves its cursor, so it has no main axis and fill is full.
		let center = detached_container(|c| c.flow(flow::center));
		let elements = layout([center, fill(), pixels(100, 10)], &[(0, 1), (0, 2)], Size::new(400, 300));
		assert_eq!(elements[1].size.x(), 400.0);
	}

	#[test]
	fn a_fit_container_takes_the_extent_of_its_flow_children() {
		let fill = detached_container(|c| c.width(Sizing::fill()).height(Sizing::pixels(10)));
		let anchored = detached_container(|c| c.size(Sizing::pixels(90)).absolute_position(100, 100));
		let layer = detached_container(|c| c.size(Sizing::pixels(90)).depth(Depth::absolute(1)));
		for (container, children, expected) in [
			// A fill child gets nothing on a fit axis.
			(
				detached_container(|c| c.width(Sizing::fit()).height(Sizing::pixels(20)).flow(flow::row)),
				vec![pixels(30, 10), fill],
				Size::new(30, 20),
			),
			// A row is as wide as its children and as tall as the tallest.
			(
				detached_container(|c| c.size(Sizing::fit()).flow(flow::row)),
				vec![pixels(20, 10), pixels(30, 25)],
				Size::new(50, 25),
			),
			// The gap after the last child is left out.
			(
				detached_container(|c| c.size(Sizing::fit()).flow(flow::row_with_gap(8))),
				vec![pixels(20, 10), pixels(20, 10)],
				Size::new(48, 10),
			),
			// A centered flow packs its children.
			(
				detached_container(|c| c.size(Sizing::fit()).flow(flow::centered_row)),
				vec![pixels(20, 10), pixels(20, 40)],
				Size::new(40, 40),
			),
			// A fit axis only follows the children on that axis.
			(
				detached_container(|c| c.width(Sizing::fit()).height(Sizing::Relative(1, 2)).flow(flow::column)),
				vec![pixels(20, 10), pixels(35, 10)],
				Size::new(35, 150),
			),
			// Absolutely placed children don't count.
			(
				detached_container(|c| c.size(Sizing::fit()).flow(flow::row)),
				vec![pixels(20, 10), anchored, layer],
				Size::new(20, 10),
			),
			(detached_container(|c| c.size(Sizing::fit())), vec![], Size::new(0, 0)),
			// Padding counts on both sides.
			(
				detached_container(|c| c.size(Sizing::fit()).padding(6.0, 4.0).flow(flow::row_with_gap(8))),
				vec![pixels(20, 10), pixels(20, 10)],
				Size::new(60, 18),
			),
			(
				detached_container(|c| c.size(Sizing::fit()).padding(6.0, 4.0)),
				vec![],
				Size::new(12, 8),
			),
		] {
			assert_eq!(fit_size(container, children), expected);
		}
	}

	#[test]
	fn a_relative_child_on_a_fit_axis_is_a_share_of_the_space_the_fit_container_was_offered() {
		let fit = detached_container(|c| c.size(Sizing::fit()));
		let half = detached_container(|c| c.size(Sizing::Relative(1, 2)));
		let elements = layout([Container::default(), fit, half], &[(0, 1), (1, 2)], Size::new(400, 300));
		assert_eq!(elements[1].size, Size::new(200, 150));
		// Placement offers the child the same space, so it keeps the size the content pass measured.
		assert_eq!(elements[2].size, Size::new(200, 150));
	}

	#[test]
	fn nested_fit_containers_hug_their_innermost_children() {
		let outer = detached_container(|c| c.size(Sizing::fit()).flow(flow::column));
		let inner = || detached_container(|c| c.size(Sizing::fit()).flow(flow::row));
		let elements = layout(
			[
				Container::default(),
				outer,
				inner(),
				pixels(10, 5),
				pixels(15, 5),
				inner(),
				pixels(40, 8),
			],
			&[(0, 1), (1, 2), (2, 3), (2, 4), (1, 5), (5, 6)],
			Size::new(400, 300),
		);
		assert_eq!(elements[2].size, Size::new(25, 5));
		assert_eq!(elements[5].size, Size::new(40, 8));
		assert_eq!(elements[1].size, Size::new(40, 13));
		assert_eq!(elements[5].position, Location3::new(0, 5, elements[5].position.z()));
	}

	#[test]
	fn padding_moves_flow_children_in_and_shrinks_their_space_but_not_an_absolute_childs() {
		let padded = detached_container(|c| c.size(Sizing::pixels(100)).padding(10.0, 20.0).flow(flow::center));
		let full = Container::default();
		let centered = pixels(20, 20);
		let anchored = detached_container(|c| c.size(Sizing::pixels(10)).absolute_position(0, 0));
		let elements = layout(
			[Container::default(), padded, full, centered, anchored],
			&[(0, 1), (1, 2), (1, 3), (1, 4)],
			Size::new(400, 300),
		);
		assert_eq!(
			elements[2].size,
			Size::new(80, 60),
			"a full child fills the box inside the padding"
		);
		assert_eq!(elements[2].position, Location3::new(10, 20, elements[2].position.z()));
		// A centering flow centers in the box inside the padding, which shares the box's center.
		assert_eq!(elements[3].position, Location3::new(40, 40, elements[3].position.z()));
		assert_eq!(elements[4].position, Location3::new(0, 0, elements[4].position.z()));
	}

	/// Returns each container's depth, in the order the containers were given to `layout`.
	fn depths(containers: impl IntoIterator<Item = Container>, relations: &[(usize, usize)]) -> std::vec::Vec<u32> {
		let placed = layout(containers, relations, Size::new(100, 100));
		let mut depths = vec![0; placed.len()];
		for element in placed {
			depths[element.index] = element.position.z();
		}
		depths
	}

	#[test]
	fn layout_depth_orders_painting() {
		let plain = Container::default;
		let relative = |depth| detached_container(move |c| c.depth(Depth::relative(depth)));
		let absolute = |depth| detached_container(move |c| c.depth(Depth::absolute(depth)));
		// The containers, their parent and child pairs, and the depth each one paints at.
		for (containers, relations, expected) in [
			// Raised sibling paints after regular sibling; raised child follows its parent.
			(
				vec![plain(), relative(2), plain(), plain()],
				&[(0, 1), (1, 2), (0, 3)][..],
				&[0, 2, 3, 1][..],
			),
			// Relative depth stays scoped inside its component subtree.
			(
				vec![plain(), plain(), relative(8), plain(), plain(), plain()],
				&[(0, 1), (1, 2), (2, 3), (0, 4), (4, 5)],
				&[0, 1, 2, 3, 4, 5],
			),
			// Absolute depth paints above later components regardless of their relative depth.
			(
				vec![plain(), plain(), absolute(1), plain(), plain(), relative(8), plain()],
				&[(0, 1), (1, 2), (2, 3), (0, 4), (4, 5), (5, 6)],
				&[0, 1, 5, 6, 2, 3, 4],
			),
			// Absolute layers stack by value and above their host.
			(
				vec![plain(), absolute(4), absolute(1), absolute(1), absolute(1)],
				&[(0, 1), (0, 2), (2, 3), (1, 4)],
				&[0, 3, 1, 2, 4],
			),
		] {
			assert_eq!(depths(containers, relations), expected);
		}
	}

	#[test]
	fn absolute_children_leave_their_parents_flow_cursor_alone() {
		let square = |size| detached_container(move |c| c.size(Sizing::pixels(size)));
		let row = || detached_container(|c| c.flow(flow::row));
		let relations = [(0, 1), (0, 2), (0, 3)];

		// An absolute position places the child there, and the next sibling takes the space it would have.
		let positioned = detached_container(|c| c.size(Sizing::pixels(30)).position(Position::absolute(70, 12)));
		let elements = layout([row(), square(20), positioned, square(20)], &relations, Size::new(100, 100));
		assert_eq!(
			[1, 2, 3].map(|index| elements[index].position),
			[Location3::new(0, 0, 1), Location3::new(70, 12, 2), Location3::new(20, 0, 3)]
		);

		// An absolute depth takes its absolute position in root space, and its child follows it.
		let dropdown = detached_container(|c| c.size(Sizing::pixels(30)).depth(Depth::absolute(1)).absolute_position(24, 32));
		let elements = layout(
			[row(), square(20), dropdown, square(10)],
			&[(0, 1), (0, 2), (2, 3)],
			Size::new(100, 100),
		);
		assert_eq!(
			[1, 2, 3].map(|index| elements[index].position),
			[Location3::new(0, 0, 1), Location3::new(24, 32, 2), Location3::new(24, 32, 3)]
		);

		// An absolute depth without a position sits at its parent's origin and paints last.
		let gapped = detached_container(|c| c.flow(flow::row_with_gap(10)));
		let modal = detached_container(|c| c.size(Sizing::pixels(30)).depth(Depth::absolute(1)));
		let elements = layout([gapped, square(20), modal, square(20)], &relations, Size::new(100, 100));
		assert_eq!(elements[2].position, Location3::new(30, 0, 2));
		assert_eq!((elements[3].index, elements[3].position), (2, Location3::new(0, 0, 3)));
	}

	#[test]
	fn centering_flows_center_their_children() {
		type Flow = fn(flow::FlowInput) -> flow::FlowOutput;
		// The flow, the viewport, and each of two children's size and position.
		for (centering, viewport, children) in [
			(
				flow::centered_column as Flow,
				Size::new(100, 100),
				[((64, 32), (18, 0)), ((20, 16), (40, 32))],
			),
			// A row keeps its children on the same line.
			(
				flow::centered_row,
				Size::new(100, 80),
				[((20, 10), (0, 35)), ((20, 10), (20, 35))],
			),
			(flow::center, Size::new(100, 80), [((20, 10), (40, 35)), ((40, 20), (30, 30))]),
		] {
			let root = detached_container(move |c| c.flow(centering));
			let elements = layout(
				[
					root,
					pixels(children[0].0.0, children[0].0.1),
					pixels(children[1].0.0, children[1].0.1),
				],
				&[(0, 1), (0, 2)],
				viewport,
			);
			for (index, (size, (x, y))) in children.into_iter().enumerate() {
				assert_eq!(elements[index + 1].size, Size::new(size.0, size.1));
				assert_eq!(elements[index + 1].position, Location3::new(x, y, index as u32 + 1));
			}
		}
	}

	#[test]
	fn a_centering_flow_lines_up_a_containers_visual_center() {
		// Visual center 1.5px left of midpoint shifts a centered 24px box right by 1.5px.
		for (center, x) in [(Some([0.4375, 0.5]), 39.5), (None, 38.0)] {
			let icon = detached_container(|c| c.size(Sizing::pixels(24)).visual_center(center));
			let root = detached_container(|c| c.flow(flow::center));
			let placed = layout([root, icon], &[(0, 1)], Size::new(100, 80));
			assert!((placed[1].position.x() - x).abs() < 1e-3, "{:?}", placed[1].position);
			assert!((placed[1].position.y() - 28.0).abs() < 1e-3, "{:?}", placed[1].position);
		}
	}

	#[test]
	fn deeply_nested_tree_caps_recursion_depth_without_stack_overflow() {
		const DEPTH: usize = 2_000;
		let containers = (0..DEPTH).map(|_| detached_container(|c| c.size(Sizing::fit())));
		let relations: std::vec::Vec<(usize, usize)> = (0..DEPTH - 1).map(|i| (i, i + 1)).collect();
		let placed = layout(containers, &relations, Size::new(800, 600));
		assert!(!placed.is_empty());
		assert!(placed.len() <= super::MAX_LAYOUT_DEPTH);
	}
}
