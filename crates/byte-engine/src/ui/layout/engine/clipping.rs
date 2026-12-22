//! Clipping, clip-mask, and visual-transform preparation.

use std::num::NonZeroU32;

use super::*;
use crate::ui::components::container::{ContainerShape, fitted_radii, inner_corners};

#[derive(Clone, Copy)]
pub(super) enum EffectiveClip {
	Unbounded,
	Empty,
	Rect(Geometry),
}

/// The `VisualState` struct carries inherited appearance in retained element order.
///
/// Clips and masks are where they'd be without placement shifts, which is where hit testing needs them. Painting moves
/// them by the shift of the container that made them; see [`Self::paint_clip`] and
/// [Placement motion](/docs/reference/gui/layout#placement-motion).
#[derive(Clone, Copy)]
pub(super) struct VisualState {
	pub(super) clip: EffectiveClip,
	descendant_clip: EffectiveClip,
	/// 1-based index into `LayoutCache::visual_masks`, or `None` when unmasked.
	mask: Option<NonZeroU32>,
	/// 1-based index into `LayoutCache::visual_masks` inherited by descendants, or `None`.
	descendant_mask: Option<NonZeroU32>,
	/// The placement shift of the container that made `clip` and `mask`, which painting moves them by.
	clip_shift: Offset,
	descendant_clip_shift: Offset,
	opacity: Option<f32>,
	/// The product of every ancestor's and this element's visual scale, so curve
	/// points and glyph sizes follow a zoomed subtree the way its rectangles do.
	pub(super) scale: [f32; 2],
}

impl Default for VisualState {
	fn default() -> Self {
		Self {
			clip: EffectiveClip::Unbounded,
			descendant_clip: EffectiveClip::Unbounded,
			mask: None,
			descendant_mask: None,
			clip_shift: Offset::new(0, 0),
			descendant_clip_shift: Offset::new(0, 0),
			opacity: None,
			scale: [1.0, 1.0],
		}
	}
}

impl VisualState {
	/// The clip the element is painted with: its clip moved by the placement shift of the container that made it.
	pub(super) fn paint_clip(&self) -> EffectiveClip {
		match self.clip {
			EffectiveClip::Rect(geometry) => EffectiveClip::Rect(geometry.translated(self.clip_shift)),
			other => other,
		}
	}

	/// The mask the element is painted with, moved as [`Self::paint_clip`] is.
	pub(super) fn paint_mask(&self, masks: &[ClipMask]) -> Option<ClipMask> {
		self.mask.and_then(|index| {
			let mask = *masks.get(index.get() as usize - 1)?;
			Some(ClipMask {
				geometry: mask.geometry.translated(self.clip_shift),
				..mask
			})
		})
	}
}


impl EffectiveClip {
	pub(super) fn apply(self, geometry: Geometry) -> Option<Geometry> {
		match self {
			EffectiveClip::Unbounded => Some(geometry),
			EffectiveClip::Empty => None,
			EffectiveClip::Rect(clip) => geometry.intersect(clip),
		}
	}

	pub(super) fn clip_descendants(self, geometry: Geometry) -> Self {
		match self.apply(geometry) {
			Some(geometry) => EffectiveClip::Rect(geometry),
			None => EffectiveClip::Empty,
		}
	}

	pub(super) fn as_rect(self) -> Option<Geometry> {
		match self {
			EffectiveClip::Rect(geometry) => Some(geometry),
			EffectiveClip::Unbounded | EffectiveClip::Empty => None,
		}
	}
}

/// Resolves clip and mask inheritance together without allocating per-element maps.
pub(super) fn prepare_visual_state(
	elements: &[LayoutElement],
	tree: &RetainedTree,
	states: &mut Vec<VisualState>,
	masks: &mut Vec<ClipMask>,
) {
	states.clear();
	states.resize(tree.elements.len(), VisualState::default());
	masks.clear();
	for element in elements {
		let Some(index) = tree.index_of(element) else {
			continue;
		};
		states[index] = inherited_visual_state(element, index, tree, states, masks);
	}
}

/// Derives an element's state from its parent's already resolved state and its own geometry.
pub(super) fn inherited_visual_state(
	element: &LayoutElement,
	index: usize,
	tree: &RetainedTree,
	states: &[VisualState],
	masks: &mut Vec<ClipMask>,
) -> VisualState {
	// On incremental updates, reuse this element's own mask slot so repeated animations never grow `masks`.
	let previous_own_mask = states[index]
		.descendant_mask
		.filter(|&slot| Some(slot) != states[index].mask);
	let mut inherited = tree.parent(index).map(|parent| states[parent]).unwrap_or_default();
	let node = &tree.elements[index];
	let primitive = &node.primitive;
	// Transforms compose through absolute-depth layers even though clipping restarts there.
	let scale = composed_scale(inherited.scale, &node.transform);
	if matches!(primitive, Primitives::Container(container) if matches!(container.depth, Depth::Absolute(_))) {
		inherited = VisualState::default();
	}
	let clip = inherited.descendant_clip;
	let mask = inherited.descendant_mask;
	let clip_shift = inherited.descendant_clip_shift;
	let mut state = VisualState {
		clip,
		descendant_clip: clip,
		mask,
		descendant_mask: mask,
		clip_shift,
		descendant_clip_shift: clip_shift,
		opacity: None,
		scale,
	};
	if let Primitives::Container(container) = primitive
		&& container.clip()
	{
		// Descendants clip to the border's inner edge, so they never paint over an inset stroke. The display box
		// already follows the inherited scale, and the border, corners, and feather follow it as the paint does.
		let [top, right, bottom, left] = border_widths(node.style.layers());
		let border = [top * scale[1], right * scale[0], bottom * scale[1], left * scale[0]];
		// Clips stay where they'd be without the placement shift, for hit testing; painting moves them by it.
		let outer = element.unshifted_display_geometry();
		let geometry = inset(outer, border);
		let uniform = crate::ui::style::uniform_scale(scale);
		let radii = fitted_radii(
			container.corner_radii.map(|radius| radius * uniform),
			outer.width(),
			outer.height(),
		);
		let corners = inner_corners(radii, border);
		// The inherited clip moves by its own maker's shift, so it's compared with this one where both are painted.
		state.descendant_clip = clip.clip_descendants(geometry);
		state.descendant_clip_shift = element.display_offset;
		// A rounded container masks its descendants even without a feather; the rectangle clip cannot round.
		let own_feather = crate::ui::style::first_layer_feather(node.style.layers()).map(|feather| feather.scaled(scale));
		let rounded = corners.iter().flatten().any(|radius| *radius > 0.0);
		if own_feather.is_some() || rounded {
			let new_mask = ClipMask {
				geometry,
				feather: own_feather.unwrap_or_else(EdgeFeather::none),
				corners,
				corner_exponent: container.corner_exponent,
			};
			if let Some(slot) = previous_own_mask
				&& let Some(entry) = masks.get_mut(slot.get() as usize - 1)
			{
				*entry = new_mask;
				state.descendant_mask = Some(slot);
			} else {
				masks.push(new_mask);
				state.descendant_mask = NonZeroU32::new(masks.len() as u32);
			}
		}
	}
	state
}

/// Composes an element's visual scale onto its parent's, matching [`Affine2::from_transform`].
fn composed_scale(parent: [f32; 2], transform: &Transform) -> [f32; 2] {
	let sanitize = |value: f32| if value.is_finite() { value.max(0.0) } else { 1.0 };
	[
		parent[0] * sanitize(transform.scale_x),
		parent[1] * sanitize(transform.scale_y),
	]
}

/// Resolves opacity from the current tree, including parents changed after layout by input callbacks.
pub(super) fn effective_opacity(index: usize, tree: &RetainedTree, states: &mut [VisualState]) -> f32 {
	if let Some(opacity) = states[index].opacity {
		return opacity;
	}
	let parent = tree
		.parent(index)
		.map(|parent| effective_opacity(parent, tree, states))
		.unwrap_or(1.0);
	let local = sanitize_opacity(tree.elements[index].opacity);
	let opacity = (parent * local).clamp(0.0, 1.0);
	states[index].opacity = Some(opacity);
	opacity
}

/// Widest stroke among the layers on each side, top, right, bottom, left, in layout units. Containers stroke inward,
/// so their border's inner edge lies this far in.
pub(super) fn border_widths(layers: &[crate::ui::style::ConcreteLayer]) -> [f32; 4] {
	layers
		.iter()
		.filter_map(|layer| layer.kind.stroke_widths())
		.fold([0.0; 4], |widest, widths| {
			std::array::from_fn(|side| widest[side].max(widths[side]))
		})
}

/// Widest stroke among the layers on any side, in layout units, which a curve strokes outward.
pub(super) fn border_width(layers: &[crate::ui::style::ConcreteLayer]) -> f32 {
	border_widths(layers).into_iter().fold(0.0, f32::max)
}

/// `geometry` moved in by `widths` on its top, right, bottom, and left sides, never to a negative size.
fn inset(geometry: Geometry, widths: [f32; 4]) -> Geometry {
	let [top, right, bottom, left] = widths;
	let width = (geometry.width() - left - right).max(0.0);
	let height = (geometry.height() - top - bottom).max(0.0);
	Geometry::new(
		Location3::new(geometry.x() + left, geometry.y() + top, geometry.z()),
		Size::new(width, height),
	)
}

/// Hit geometry for one frame: clipped bounds, plus the polylines curves are hit along.
pub(super) struct HitGeometry<'a> {
	pub(super) elements: Vec<QueryElement, &'a bumpalo::Bump>,
	/// Tree index corresponding to each entry of `elements`, or `usize::MAX` when absent.
	pub(super) tree_indices: Vec<usize, &'a bumpalo::Bump>,
	pub(super) curves: Vec<HitCurve, &'a bumpalo::Bump>,
	pub(super) points: Vec<Location, &'a bumpalo::Bump>,
}

/// Keeps visible geometry for hit testing while preserving layout depth.
///
/// A hit-testable curve is flattened in layout units, with its inherited scale,
/// and bounded by its points widened by half its hit width, so a wire routed
/// beyond its declared size stays clickable along its whole length.
pub(super) fn clipped_hit_elements<'a>(
	elements: &[LayoutElement],
	tree: &RetainedTree,
	states: &[VisualState],
	curves: &mut HashMap<Id, crate::ui::components::curve::FlattenedCurve>,
	frame_allocator: &'a bumpalo::Bump,
) -> HitGeometry<'a> {
	let mut hit = HitGeometry {
		elements: Vec::new_in(frame_allocator),
		tree_indices: Vec::new_in(frame_allocator),
		curves: Vec::new_in(frame_allocator),
		points: Vec::new_in(frame_allocator),
	};
	let mut flattened = Vec::new_in(frame_allocator);
	curves.retain(|id, _| tree.element_indices.contains_key(id));

	// Every hit-testable element keeps an entry, empty when clipped away, so a stable
	// topology maps tree indices to the same entries across transform edits.
	for element in elements.iter().filter(|element| element.hit_testable) {
		let index = tree.index_of(element);
		let entry = hit_entry(element, index, tree, states, curves, &mut flattened);
		let curve = entry.half_width.map(|half_width| {
			let curve_index = hit.curves.len() as u32;
			hit.curves.push(HitCurve {
				id: element.id.get(),
				half_width,
				first: hit.points.len() as u32,
				count: flattened.len() as u32,
			});
			hit.points.extend_from_slice(&flattened);
			curve_index
		});
		// Placement is reused across shape edits, so the shape is read from the tree as it is now.
		let shape = index.and_then(|index| match &tree.elements[index].primitive {
			Primitives::Container(container) => container.shape().map(|shape| match shape {
				ContainerShape::Sector(sector) => ContainerShape::Sector(sector),
				ContainerShape::Trapezoid(trapezoid) => ContainerShape::Trapezoid(trapezoid.scaled(states[index].scale)),
			}),
			_ => None,
		});
		hit.tree_indices.push(index.unwrap_or(usize::MAX));
		hit.elements.push(QueryElement {
			id: element.id.get(),
			position: entry.position,
			size: entry.size,
			curve,
			shape,
		});
	}

	hit
}

/// One element's clipped hit bounds; `half_width` is set for a curve, whose polyline
/// is left in `flattened` in layout units.
struct HitEntry {
	position: Location3,
	size: Size,
	half_width: Option<f32>,
}

fn hit_entry(
	element: &LayoutElement,
	index: Option<usize>,
	tree: &RetainedTree,
	states: &[VisualState],
	curves: &mut HashMap<Id, crate::ui::components::curve::FlattenedCurve>,
	flattened: &mut Vec<Location, &bumpalo::Bump>,
) -> HitEntry {
	flattened.clear();
	let clip = index.map(|index| states[index].clip).unwrap_or(EffectiveClip::Unbounded);
	let curve = index.and_then(|index| match &tree.elements[index].primitive {
		Primitives::Curve(curve) => curve
			.hit_width()
			.map(|width| (curve, width, states[index].scale, tree.elements[index].revision)),
		_ => None,
	});
	// A curve is bounded by its flattened points; the half width is in scaled layout units.
	let (bounds, half_width) = match curve {
		Some((curve, width, scale, revision)) => {
			let origin = (element.position.x(), element.position.y());
			let cached = curves.entry(element.id).or_default();
			flattened.extend(cached.locations(revision, curve.path().segments(), scale, origin));
			let half_width = width * scale[0].min(scale[1]) * 0.5;
			let bounds = polyline_bounds(flattened, half_width).map(|bounds| {
				Geometry::new(
					Location3::new(bounds.0, bounds.1, element.position.z()),
					Size::new(bounds.2, bounds.3),
				)
			});
			(bounds, Some(half_width))
		}
		None => (Some(Geometry::new(element.position, element.size)), None),
	};
	let geometry = bounds
		.and_then(|bounds| clip.apply(bounds))
		.filter(|geometry| !geometry.is_empty());
	match geometry {
		Some(geometry) => HitEntry {
			position: Location3::new(geometry.x(), geometry.y(), element.position.z()),
			size: geometry.size,
			half_width,
		},
		None => HitEntry {
			position: Location3::new(0.0, 0.0, element.position.z()),
			size: Size::new(0.0, 0.0),
			half_width,
		},
	}
}

/// Refreshes the retained hit entries of moved elements instead of rebuilding the index.
///
/// Returns `false` when the index must be rebuilt: a curve's polyline changed length,
/// an entry moved past the grid, or the index was not retained for this topology.
pub(super) fn refresh_hit_entries(
	layout: &mut LayoutCache,
	elements: &[LayoutElement],
	tree: &RetainedTree,
	frame_allocator: &bumpalo::Bump,
) -> bool {
	let Some(retained) = layout.retained.as_mut() else {
		return false;
	};
	let acceleration = &mut retained.acceleration;
	let mut flattened = Vec::new_in(frame_allocator);
	for &index in &layout.dirty {
		let hit_offset = layout.hit_offsets[index];
		if hit_offset == u32::MAX {
			continue;
		}
		let entry = hit_entry(
			&elements[layout.placement_indices[index]],
			Some(index),
			tree,
			&layout.visual_state,
			&mut layout.hit_curves,
			&mut flattened,
		);
		let curve = entry.half_width.map(|half_width| (half_width, flattened.as_slice()));
		if !acceleration.patch(hit_offset as usize, entry.position, entry.size, curve) {
			return false;
		}
	}
	acceleration.commit();
	true
}

/// Bounds of a polyline widened by `half_width`, as (x, y, width, height).
fn polyline_bounds(points: &[Location], half_width: f32) -> Option<(f32, f32, f32, f32)> {
	let mut min = (f32::INFINITY, f32::INFINITY);
	let mut max = (f32::NEG_INFINITY, f32::NEG_INFINITY);
	for point in points {
		min = (min.0.min(point.x()), min.1.min(point.y()));
		max = (max.0.max(point.x()), max.1.max(point.y()));
	}
	if points.is_empty() || !half_width.is_finite() {
		return None;
	}
	Some((
		min.0 - half_width,
		min.1 - half_width,
		max.0 - min.0 + half_width * 2.0,
		max.1 - min.1 + half_width * 2.0,
	))
}

/// The `MovedBox` struct records where a visual edit first found an element since the last render, so that render's
/// successor can report the element's motion; see [`super::super::RenderMotion`].
///
/// The engine keeps one per tree index, so recording and looking one up never searches or sorts.
#[derive(Debug, Clone, Copy)]
pub(super) struct MovedBox {
	/// The render generation the record belongs to. A record from an older generation means the element didn't move.
	pub(super) generation: u64,
	/// The display box and turn before the first edit.
	pub(super) geometry: Geometry,
	pub(super) rotation: Rotation,
}

impl MovedBox {
	/// A record of no generation, which fills slots no edit has written.
	pub(super) fn stale() -> Self {
		Self {
			generation: 0,
			geometry: Geometry::new(Location3::new(0.0, 0.0, 0), Size::new(0.0, 0.0)),
			rotation: Rotation::IDENTITY,
		}
	}
}

/// Updates one visual subtree from its retained, untransformed placement.
/// Parent transforms outside this boundary remain valid after a local edit.
///
/// Every placed element it visits is appended to `layout.dirty`, parents before children,
/// for the stages that refresh appearance, hit geometry, and render entries in place.
/// When `record_moved` is true, each visited element's box and turn from before the update are kept in its slot, unless an
/// earlier edit of the same generation already kept them.
pub(super) fn update_visual_subtree(
	index: usize,
	tree: &RetainedTree,
	layout: &mut LayoutCache,
	elements: &mut [LayoutElement],
	record_moved: bool,
) {
	layout.transform_work.clear();
	layout.transform_work.push(index);
	while let Some(index) = layout.transform_work.pop() {
		let offset = layout.placement_indices[index];
		if offset == usize::MAX {
			continue;
		}
		layout.dirty.push(index);
		let local = layout.placement[offset];
		let node = &tree.elements[index];
		let parent = tree.parent(index).map_or_else(Affine2::identity, |parent| {
			let owner = &tree.elements[parent];
			// A scrolling parent moves its flow children, never the ones it places absolutely.
			if owner.motion.scroll != crate::ui::Values::default() && crate::ui::layout::in_flow(node) {
				layout.transforms[parent].compose(Affine2::scroll(owner.motion.scroll))
			} else {
				layout.transforms[parent]
			}
		});
		// The transform origin follows the logical size, so animating the display size never moves the pivot.
		let transform = parent.compose(Affine2::from_transform(node.transform, &local, node.motion.placement_shift));
		let display = match &node.primitive {
			Primitives::Container(container) => {
				super::super::box_size(container.display_width, container.display_height, local.size)
			}
			_ => local.size,
		};
		// Both boxes share the logical top-left corner, so the display box grows from where the logical one starts.
		let (position, size) = transform.transform_rect(local.position, local.size);
		let (_, display_size) = transform.transform_rect(local.position, display);
		if record_moved {
			let slot = &mut layout.moved_boxes[index];
			if slot.generation != layout.moved_generation {
				*slot = MovedBox {
					generation: layout.moved_generation,
					geometry: elements[offset].display_geometry(),
					rotation: layout.transforms[index].rotation,
				};
			}
		}
		elements[offset].position = position;
		elements[offset].size = size;
		elements[offset].display_size = display_size;
		elements[offset].display_offset = Offset::new(transform.shift.0, transform.shift.1);
		layout.transforms[index] = transform;
		layout.transform_work.extend(tree.children[index].iter().rev().copied());
	}
}
