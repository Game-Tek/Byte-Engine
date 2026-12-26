//! UI draw-list records, GPU primitive/mask/paint tables, and motion-blur kernels (`blur`, `damage`, `snapshot` live in sibling modules).

#![expect(
	clippy::disallowed_types,
	reason = "Not given one owner yet; see \"Give the remaining shared state one owner\" in todo.md"
)]

use std::{num::NonZeroU32, sync::Arc};

use super::*;
use crate::ui::components::container::{ContainerShape, fitted_radii};
use crate::ui::components::image::ImageSource;

/// The UI layer keeps premultiplied coverage in alpha for compositing over the scene.
pub(super) const MAIN_ATTACHMENT_FORMAT: ghi::Formats = ghi::Formats::RGBA16F;
/// The pipeline that blends the layer over `main`, built for the layer's format unless a request names another.
pub(super) const LAYER_OVER_PIPELINE: &str = "byte_engine/rendering/ui/layer-over.pipeline";
/// Descriptor-set layer for the UI ubershader (`ui/layouts/ui.besl`).
pub(super) const UI_LAYER: &str = "::byte_engine::rendering::ui::layouts::ui::Ui";
/// The layer that declares the descriptor set of the composite pass, in `ui/layouts/composite.besl`.
pub(super) const UI_COMPOSITE_LAYER: &str = "::byte_engine::rendering::ui::layouts::composite::Composite";
/// The layer that declares the descriptor set of the composite pass on a sink without a scene.
pub(super) const UI_LAYER_COMPOSITE_LAYER: &str = "::byte_engine::rendering::ui::layouts::composite::LayerComposite";
/// The layer that declares the descriptor set of the draw that blends the layer onto `main` in place.
pub(super) const UI_LAYER_OVER_LAYER: &str = "::byte_engine::rendering::ui::layouts::composite::LayerOver";
/// The layer that declares the descriptor set of one backdrop blur stage, in `ui/layouts/backdrop_blur.besl`.
pub(super) const UI_BLUR_LAYER: &str = "::byte_engine::rendering::ui::layouts::backdrop_blur::BackdropBlur";
/// Elements of the ubershader's texture array. Slot 0 is reserved; images occupy the rest.
pub(super) const UI_TEXTURE_SLOTS: u32 = 32;
pub(super) const UI_FIRST_IMAGE_TEXTURE_SLOT: u32 = 1;
pub(super) const UI_BLUR_HALF_DOWNSCALE: u32 = 2;
/// The most integer taps a Gaussian reaches on each side of its center, which the strongest blur needs.
pub(super) const UI_BLUR_GAUSSIAN_SUPPORT: u32 = 22;
/// Gaussian cutoff in standard deviations (OpenCV float rule; retains 99.9% variance).
pub(super) const UI_BLUR_GAUSSIAN_SIGMAS: f32 = 4.0;
pub(super) const UI_BLUR_GAUSSIAN_PAIR_COUNT: usize = 11;
pub(super) const UI_BLUR_SIGMA_SCALE: f32 = crate::ui::style::BACKDROP_BLUR_SIGMA_SCALE;
pub(super) const UI_BLUR_FULL_ONLY_SIGMA: f32 = 4.0;
pub(super) const UI_BLUR_HALF_ONLY_SIGMA: f32 = 6.0;
pub(super) const UI_BLUR_HALF_RESAMPLING_VARIANCE: f32 = 2.75;
/// Pixels added around every damaged rectangle for anti-aliasing and glyph atlas padding.
pub(super) const UI_DAMAGE_MARGIN_PIXELS: f32 = 4.0;
/// Every draw is repeated once per damage region, so keep the list short.
pub(super) const MAX_UI_DAMAGE_REGIONS: usize = 4;
/// Damage covering this share of the viewport becomes one full redraw.
pub(super) const UI_FULL_REDRAW_AREA_SHARE: f32 = 0.6;
/// Shared compute workgroup edge for composite and backdrop-blur shaders ([`super::dispatch_region`]).
pub(super) const UI_REGION_WORKGROUP: u32 = 16;

/// Vertices the ubershader pulls per primitive: two triangles with no index buffer.
pub(super) const UI_VERTICES_PER_PRIMITIVE: u32 = 6;
/// Records in the primitive buffer. Rectangle layers, glyphs, images, blurs, and curve pieces all share it.
pub(super) const MAX_UI_PRIMITIVES: usize = 1 << 17;
/// Distinct clip and mask combinations one frame can reference.
pub(super) const MAX_UI_MASKS: usize = 1 << 12;
/// The most material parameter entries one frame's material fills can hold; see [`UiMaterialPlacement`].
pub(super) const MAX_UI_MATERIAL_PARAMETERS: usize = 1 << 12;
/// Largest distance between a slice of a cubic and the quadratic drawn in its place.
pub(super) const CURVE_QUADRATIC_TOLERANCE_PIXELS: f32 = 0.05;
/// Largest distance a curve piece may bulge from its chord, which keeps its bounding box tight.
pub(super) const CURVE_PIECE_BULGE_PIXELS: f32 = 4.0;
pub(super) const MAX_SEGMENT_PIECES: u32 = 64;
/// The most pieces one curve is drawn in, which [`curve_bits`] has room for.
pub(super) const MAX_CURVE_PIECES: usize = u16::MAX as usize;
pub(super) const CURVE_AA_WIDTH_PIXELS: f32 = 1.0;

/// Shared painter-order placement, layout box, and clip/mask for all draw-list entry kinds.
#[derive(Debug, Clone, Copy, Default, PartialEq)]
pub(super) struct UiDrawPlace {
	pub(super) depth: u32,
	pub(super) order: u32,
	pub(super) position: [f32; 2],
	pub(super) size: [f32; 2],
	pub(super) clip: Option<DrawClip>,
	/// 1-based index into [`UiDrawList::clip_masks`], or `None` when unmasked/unrotated/still.
	pub(super) clip_mask: Option<NonZeroU32>,
}

impl UiDrawPlace {
	/// Places an entry where the render entry `placement` draws, under the shared `clip_mask`.
	pub(super) fn of(placement: &crate::ui::layout::RenderPlacement, clip_mask: Option<NonZeroU32>) -> Self {
		Self {
			depth: placement.position.z(),
			order: placement.id,
			position: [placement.position.x(), placement.position.y()],
			size: [placement.size.x(), placement.size.y()],
			clip: draw_clip_from_geometry(placement.clip),
			clip_mask,
		}
	}

	/// The entry's place in painter order: by depth, then by element.
	pub(super) fn order_key(&self) -> (u32, u32) {
		(self.depth, self.order)
	}

	/// The pixels the box covers, grown by `margin` and turned like its element, which damage tests against.
	#[inline]
	pub(super) fn damage_bounds(&self, clip_masks: &[DrawClipMask], sx: f32, sy: f32, margin: f32) -> [f32; 4] {
		let pixel_size = [self.size[0] * sx, self.size[1] * sy];
		turned_bounds(
			element_bounds(self.position, pixel_size, sx, sy, margin),
			resolve_clip_mask(clip_masks, self.clip_mask),
			sx,
			sy,
		)
	}

	/// Reports whether [`Self::damage_bounds`] touch `damage`.
	#[inline]
	pub(super) fn damaged(
		&self,
		clip_masks: &[DrawClipMask],
		damage: Option<&[UiPixelRegion]>,
		sx: f32,
		sy: f32,
		margin: f32,
	) -> bool {
		damage_intersects(damage, self.damage_bounds(clip_masks, sx, sy, margin))
	}
}

/// Resolves an optional 1-based clip mask index against `clip_masks`.
#[inline]
pub(super) fn resolve_clip_mask(clip_masks: &[DrawClipMask], index: Option<NonZeroU32>) -> Option<DrawClipMask> {
	index.and_then(|i| clip_masks.get(i.get() as usize - 1).copied())
}

#[derive(Debug, Clone, Copy, PartialEq)]
pub(super) struct UiDrawElement {
	pub(super) place: UiDrawPlace,
	/// The gradient axis is in layout units from the element's origin.
	pub(super) paint: UiPaint,
	/// The corner radii in layout units, top left, top right, bottom right, bottom left, before they're fitted to the box.
	pub(super) corner_radii: [f32; 4],
	pub(super) corner_exponent: f32,
	pub(super) shape: Option<ContainerShape>,
	pub(super) layer_kind: LayerKind,
	/// The layer's own feather, which fades its paint inward from the element's edges.
	pub(super) fade: EdgeFeather,
}

#[derive(Debug, Clone)]
pub(super) struct UiBlurDrawElement {
	pub(super) place: UiDrawPlace,
	/// A shadow's color. A backdrop blur paints no color, so only its alpha counts: the element's opacity.
	pub(super) color: [f32; 4],
	/// The corner radii in layout units, as [`UiDrawElement::corner_radii`].
	pub(super) corner_radii: [f32; 4],
	pub(super) corner_exponent: f32,
	pub(super) shape: Option<ContainerShape>,
	/// The backdrop layer's own feather, which fades the blur inward from the element's edges. Paths and shadows have none.
	pub(super) fade: EdgeFeather,
	pub(super) radius: f32,
	/// A path outline instead of the rectangle or sector; the path geometry pass builds its primitive.
	pub(super) path: Option<UiPathShape>,
	/// Blurs the shape itself as a shadow caster instead of the backdrop (`radius` is 0; `color` is shadow color).
	pub(super) shadow: Option<UiShapeShadow>,
}

impl UiBlurDrawElement {
	/// Offscreen-blurred outer shadow for a sector, trapezoid, or path.
	pub(super) fn shadow(
		place: UiDrawPlace,
		color: [f32; 4],
		shape: Option<ContainerShape>,
		path: Option<UiPathShape>,
		shadow: UiShapeShadow,
	) -> Self {
		Self {
			place,
			color,
			corner_radii: [0.0; 4],
			corner_exponent: 2.0,
			shape,
			fade: EdgeFeather::none(),
			radius: 0.0,
			path,
			shadow: Some(shadow),
		}
	}

	/// Backdrop blur behind a container shape or path outline.
	pub(super) fn backdrop(
		place: UiDrawPlace,
		color: [f32; 4],
		radius: f32,
		fade: EdgeFeather,
		shape: Option<ContainerShape>,
		path: Option<UiPathShape>,
	) -> Self {
		Self {
			place,
			color,
			corner_radii: [0.0; 4],
			corner_exponent: 2.0,
			shape,
			fade,
			radius,
			path,
			shadow: None,
		}
	}

	/// Sets rounded-rectangle corner parameters for container backdrop blurs.
	pub(super) fn with_corners(mut self, corner_radii: [f32; 4], corner_exponent: f32) -> Self {
		self.corner_radii = corner_radii;
		self.corner_exponent = corner_exponent;
		self
	}
}

/// Offscreen-blurred outer shadow for sectors/paths (no closed-form blur; `sigma` capped by blur filter, no `spread`).
#[derive(Debug, Clone, Copy, PartialEq)]
pub(super) struct UiShapeShadow {
	pub(super) offset: [f32; 2],
	pub(super) sigma: f32,
}

#[derive(Debug, PartialEq)]
pub(super) struct UiTextDrawElement {
	pub(super) place: UiDrawPlace,
	pub(super) color: RGBA,
	pub(super) font_size: f32,
	/// The name of the font to draw with, or `None` for the default.
	pub(super) font: Option<&'static str>,
	/// The width lines break to, in multiples of the font size, or `None` for a text that doesn't wrap.
	pub(super) wrap: Option<f32>,
	/// Whether the characters stand upright one under another.
	pub(super) vertical: bool,
	pub(super) text: String,
}

impl Clone for UiTextDrawElement {
	fn clone(&self) -> Self {
		Self {
			place: self.place,
			color: self.color,
			font_size: self.font_size,
			font: self.font,
			wrap: self.wrap,
			vertical: self.vertical,
			text: self.text.clone(),
		}
	}
	/// Reuses the string's storage when a surface changes.
	fn clone_from(&mut self, source: &Self) {
		self.place = source.place;
		self.color = source.color;
		self.font_size = source.font_size;
		self.font = source.font;
		self.wrap = source.wrap;
		self.vertical = source.vertical;
		self.text.clone_from(&source.text);
	}
}

#[derive(Debug, Clone)]
pub(super) struct UiImageDrawElement {
	pub(super) place: UiDrawPlace,
	pub(super) image_id: u64,
	pub(super) version: u64,
	pub(super) source_width: u32,
	pub(super) source_height: u32,
	pub(super) source: ImageSource,
	pub(super) opacity: f32,
}

#[derive(Debug, PartialEq)]
pub(super) struct UiCurveDrawElement {
	pub(super) place: UiDrawPlace,
	/// The gradient axis is in layout units from the curve's origin, scaled like its points.
	pub(super) paint: UiPaint,
	pub(super) stroke_width: f32,
	/// The curve's segments and, after them when `bends` is set, where each one was in the previous render.
	pub(super) segments: Vec<CurveSegment>,
	/// Whether the points moved since the previous render.
	pub(super) bends: bool,
}

impl Clone for UiCurveDrawElement {
	fn clone(&self) -> Self {
		Self {
			place: self.place,
			paint: self.paint,
			stroke_width: self.stroke_width,
			segments: self.segments.clone(),
			bends: self.bends,
		}
	}
	/// Reuses the segment storage when a surface changes.
	fn clone_from(&mut self, source: &Self) {
		self.place = source.place;
		self.paint = source.paint;
		self.stroke_width = source.stroke_width;
		self.segments.clone_from(&source.segments);
		self.bends = source.bends;
	}
}

#[derive(Debug, Clone, Copy, PartialEq)]
pub(super) struct DrawClip {
	pub(super) position: [f32; 2],
	pub(super) size: [f32; 2],
}

#[derive(Debug, Clone, Copy, PartialEq)]
pub(super) struct DrawClipMask {
	pub(super) position: [f32; 2],
	pub(super) size: [f32; 2],
	pub(super) edges: [f32; 4],
	/// Each corner's radii (across, down), top left, top right, bottom right, bottom left.
	pub(super) corners: [[f32; 2]; 4],
	pub(super) corner_exponent: f32,
	/// The turn the element draws with, in layout units. A zero size keeps the turn without masking.
	pub(super) rotation: Rotation,
	/// One more than the index of the element's [`UiDrawMotion`] in the draw list, or 0 when it is still.
	pub(super) motion: u32,
}

/// Per-element motion in layout units (current unrotated frame) used to build GPU motion-blur records.
#[derive(Debug, Clone, Copy, PartialEq)]
pub(super) struct UiDrawMotion {
	/// Maps a current point to where it was drawn in the previous render, as `[m00, m01, m10, m11]`.
	pub(super) linear: [f32; 4],
	pub(super) offset: [f32; 2],
	/// The previous minus the current clip edges, as `[x0, y0, x1, y1]`.
	pub(super) clip_offset: [f32; 4],
	/// The current display box, which bounds how far the element's points travel.
	pub(super) position: [f32; 2],
	pub(super) size: [f32; 2],
	/// The current clip. The shader tests it for moving primitives, because their quads reach past it.
	pub(super) clip: Option<DrawClip>,
	/// The farthest any point of a curve moved beside that, or 0 when they stayed.
	pub(super) bend: f32,
}

impl UiDrawMotion {
	/// Describes the motion from `previous` to `placement`, both in layout units.
	pub(super) fn between(
		previous: &crate::ui::layout::RenderMotion,
		placement: &crate::ui::layout::RenderPlacement,
		clip_mask: Option<ClipMask>,
	) -> Self {
		let position = [placement.position.x(), placement.position.y()];
		let size = [placement.size.x(), placement.size.y()];
		let ratio = |axis: usize| {
			if size[axis] > 0.0 {
				previous.size[axis] / size[axis]
			} else {
				1.0
			}
		};
		let (ratio_x, ratio_y) = (ratio(0), ratio(1));
		let current = placement.rotation.unwrap_or(Rotation::IDENTITY);
		let before = previous.rotation.unwrap_or(Rotation::IDENTITY);
		// Map current unrotated point through previous rotation back into current unrotated frame.
		let map = |x: f32, y: f32| {
			let (x, y) = before.apply(
				previous.position[0] + (x - position[0]) * ratio_x,
				previous.position[1] + (y - position[1]) * ratio_y,
			);
			let (dx, dy) = (x - current.x, y - current.y);
			(current.cos * dx + current.sin * dy, current.cos * dy - current.sin * dx)
		};
		let origin = map(0.0, 0.0);
		let x_axis = map(1.0, 0.0);
		let y_axis = map(0.0, 1.0);
		// The clip edges move if the element has a clip both times, else the mask edges.
		let edge_offset = |before: Option<Geometry>, now: Option<Geometry>| {
			let (before, now) = (before?, now?);
			Some([
				before.x() - now.x(),
				before.y() - now.y(),
				before.right() - now.right(),
				before.bottom() - now.bottom(),
			])
		};
		let clip_offset = edge_offset(previous.clip, placement.clip)
			.or_else(|| edge_offset(previous.mask, clip_mask.map(|mask| mask.geometry)))
			.unwrap_or([0.0; 4]);
		Self {
			linear: [
				x_axis.0 - origin.0,
				y_axis.0 - origin.0,
				x_axis.1 - origin.1,
				y_axis.1 - origin.1,
			],
			offset: [origin.0, origin.1],
			clip_offset,
			position,
			size,
			clip: draw_clip_from_geometry(placement.clip),
			bend: previous.bend,
		}
	}
}

/// Shared path outline deduplicated once per key by the path geometry pass.
#[derive(Debug, Clone, PartialEq)]
pub(super) struct UiPathShape {
	pub(super) path_id: u64,
	pub(super) version: u64,
	pub(super) fill_rule: crate::ui::components::path::FillRule,
	/// Layout units per path unit on each axis, before the viewport scale.
	pub(super) scale: [f32; 2],
	// Shared, not owned: the same segments as the render's path element; see `RenderPathElement::segments`.
	pub(super) segments: Arc<[CurveSegment]>,
}

impl UiPathShape {
	/// Identifies the packed outline.
	pub(super) fn key(&self) -> (u64, u64, crate::ui::components::path::FillRule) {
		(self.path_id, self.version, self.fill_rule)
	}
}

/// One fill layer of a path.
#[derive(Debug, Clone, PartialEq)]
pub(super) struct UiPathDrawElement {
	pub(super) place: UiDrawPlace,
	/// The gradient axis is in path units from the path's origin.
	pub(super) paint: UiPaint,
	pub(super) shape: UiPathShape,
}

#[derive(Debug, Default)]
pub(super) struct UiDrawList {
	pub(super) layout_size: [f32; 2],
	pub(super) elements: Vec<UiDrawElement>,
	pub(super) blurs: Vec<UiBlurDrawElement>,
	pub(super) curves: Vec<UiCurveDrawElement>,
	pub(super) paths: Vec<UiPathDrawElement>,
	pub(super) images: Vec<UiImageDrawElement>,
	pub(super) texts: Vec<UiTextDrawElement>,
	/// The material fills 1-based [`UiPaint::material`] indexes.
	pub(super) materials: Vec<UiMaterialFill>,
	/// The clip masks 1-based [`UiDrawPlace::clip_mask`] indexes.
	pub(super) clip_masks: Vec<DrawClipMask>,
	/// The motions [`DrawClipMask::motion`] indexes, and the seconds they took.
	pub(super) motions: Vec<UiDrawMotion>,
	pub(super) motion_interval: f32,
}

impl UiDrawList {
	pub(super) fn is_empty(&self) -> bool {
		self.elements.is_empty()
			&& self.blurs.is_empty()
			&& self.curves.is_empty()
			&& self.paths.is_empty()
			&& self.images.is_empty()
			&& self.texts.is_empty()
	}
}

impl Clone for UiDrawList {
	/// Copies every draw list entry and its owned local data.
	fn clone(&self) -> Self {
		Self {
			layout_size: self.layout_size,
			elements: self.elements.clone(),
			blurs: self.blurs.clone(),
			curves: self.curves.clone(),
			paths: self.paths.clone(),
			images: self.images.clone(),
			texts: self.texts.clone(),
			materials: self.materials.clone(),
			clip_masks: self.clip_masks.clone(),
			motions: self.motions.clone(),
			motion_interval: self.motion_interval,
		}
	}
	/// Reuses each list and each entry's owned storage, so a sink copying a same-shaped list allocates nothing.
	fn clone_from(&mut self, source: &Self) {
		self.layout_size = source.layout_size;
		self.elements.clone_from(&source.elements);
		self.blurs.clone_from(&source.blurs);
		self.curves.clone_from(&source.curves);
		self.paths.clone_from(&source.paths);
		self.images.clone_from(&source.images);
		self.texts.clone_from(&source.texts);
		self.materials.clone_from(&source.materials);
		self.clip_masks.clone_from(&source.clip_masks);
		self.motions.clone_from(&source.motions);
		self.motion_interval = source.motion_interval;
	}
}

/// Resolved gradient endpoints and axis in element units (flat colors have equal ends and zero axis).
#[derive(Debug, Clone, Copy, PartialEq)]
pub(super) struct UiPaint {
	pub(super) color: [f32; 4],
	pub(super) color_end: [f32; 4],
	pub(super) gradient: [f32; 4],
	/// 1-based index into [`UiDrawList::materials`] when material-painted (`color` then carries element opacity).
	pub(super) material: Option<NonZeroU32>,
}

/// Material fill and inherited element scale for evaluating material coordinates in element units.
#[derive(Debug, Clone, PartialEq)]
pub(super) struct UiMaterialFill {
	pub(super) material: crate::ui::style::Material,
	pub(super) scale: [f32; 2],
}

impl UiPaint {
	/// Resolves layer color with `opacity` folded in, converting relative gradients to element `size`.
	pub(super) fn resolve(color: &Color, opacity: f32, size: [f32; 2]) -> Self {
		let faded = |mut rgba: RGBA| {
			rgba.a *= opacity;
			rgba.into()
		};
		match color {
			Color::Value(rgba) => Self::flat(faded(*rgba)),
			// The caller lists the material and names it in `material`; the color carries the opacity.
			Color::Material(_) => Self::flat(faded(RGBA::white())),
			Color::Gradient(gradient) => {
				let box_size = if gradient.relative { size } else { [1.0, 1.0] };
				Self {
					color: faded(gradient.start),
					color_end: faded(gradient.end),
					gradient: [
						gradient.from[0] * box_size[0],
						gradient.from[1] * box_size[1],
						gradient.to[0] * box_size[0],
						gradient.to[1] * box_size[1],
					],
					material: None,
				}
			}
		}
	}

	pub(super) fn flat(color: [f32; 4]) -> Self {
		Self {
			color,
			color_end: color,
			gradient: [0.0; 4],
			material: None,
		}
	}

	/// The paint's largest alpha; a paint fading to nothing is still drawn.
	pub(super) fn alpha(&self) -> f32 {
		self.color[3].max(self.color_end[3])
	}

	/// True when `color` alone suffices (zero-length axis or equal ends), needing no [`UiPaintTable`] entry.
	pub(super) fn is_flat(&self) -> bool {
		let [x0, y0, x1, y1] = self.gradient;
		(x0 == x1 && y0 == y1) || self.color == self.color_end
	}

	/// Maps gradient axis from element units to laid-out pixels (flat zero axis stays flat).
	pub(super) fn placed(self, origin: [f32; 2], scale: [f32; 2]) -> Self {
		let [x0, y0, x1, y1] = self.gradient;
		Self {
			gradient: [
				origin[0] + x0 * scale[0],
				origin[1] + y0 * scale[1],
				origin[0] + x1 * scale[0],
				origin[1] + y1 * scale[1],
			],
			..self
		}
	}
}

/// Max gradient/material paint entries per frame (including unused entry 0).
pub(super) const MAX_UI_PAINTS: usize = 1 << 12;

/// Gradient axis/end-color or material placement (`Paint` in `layouts/ui.besl`), kept out of [`UiPrimitive`] so flat fills stay 64 bytes.
#[repr(C)]
#[derive(Debug, Clone, Copy, Default, PartialEq, bytemuck::Pod, bytemuck::Zeroable)]
pub(super) struct UiPaintEntry {
	/// Gradient `[x0, y0, x1, y1]` in pixels, or material `[px_per_unit_x, px_per_unit_y, first_param, 0]`.
	pub(super) axis: [f32; 4],
	/// The color at the end of the gradient axis.
	pub(super) color_end: [f16; 4],
	/// Pads the entry to 32 bytes, so every backend agrees on its stride.
	pub(super) unused: [f16; 4],
}

/// Per-frame gradient/material paint table (entry 0 = flat); upload [`Self::entries`] alongside [`UiMaskTable`].
pub(super) struct UiPaintTable {
	entries: Vec<UiPaintEntry>,
	pub(super) truncated: bool,
}

impl Default for UiPaintTable {
	fn default() -> Self {
		Self {
			entries: vec![UiPaintEntry::default()],
			truncated: false,
		}
	}
}

impl UiPaintTable {
	/// Empties the table for a new frame, keeping entry zero.
	pub(super) fn clear(&mut self) {
		self.entries.truncate(1);
		self.truncated = false;
	}

	pub(super) fn entries(&self) -> &[UiPaintEntry] {
		&self.entries
	}

	/// Returns paint table index (0 for flat or when full, marking `truncated`).
	pub(super) fn index(&mut self, paint: &UiPaint) -> u32 {
		if paint.is_flat() {
			return 0;
		}
		self.push(UiPaintEntry {
			axis: paint.gradient,
			color_end: half(paint.color_end),
			unused: [0.0; 4],
		})
	}

	/// Appends `entry` (deduplicating against the previous entry for repeated curve pieces/layers).
	pub(super) fn push(&mut self, entry: UiPaintEntry) -> u32 {
		if self.entries.len() > 1 && self.entries.last() == Some(&entry) {
			return self.entries.len() as u32 - 1;
		}
		if self.entries.len() == MAX_UI_PAINTS {
			self.truncated = true;
			return 0;
		}
		self.entries.push(entry);
		self.entries.len() as u32 - 1
	}
}

/// Divides `size` by inherited `scale` to recover element-local units (zero scale leaves `size` unchanged).
pub(super) fn unscaled(size: crate::ui::Size, scale: [f32; 2]) -> [f32; 2] {
	let unscale = |extent: f32, scale: f32| if scale != 0.0 { extent / scale } else { extent };
	[unscale(size.x(), scale[0]), unscale(size.y(), scale[1])]
}

/// How the ubershader shades a primitive. The values match `ui-fragment.besl`.
pub(super) const UI_KIND_RECT: u32 = 0;
pub(super) const UI_KIND_BLUR: u32 = 1;
pub(super) const UI_KIND_CURVE: u32 = 2;
pub(super) const UI_KIND_IMAGE: u32 = 3;
pub(super) const UI_KIND_SLUG_GLYPH: u32 = 4;
pub(super) const UI_KIND_SECTOR: u32 = 6;
pub(super) const UI_KIND_SECTOR_BLUR: u32 = 7;
pub(super) const UI_KIND_PATH: u32 = 8;
/// A backdrop blur shaped by a path. Its color is [`super::blur::blur_color`]'s, since a backdrop blur paints no color.
pub(super) const UI_KIND_PATH_BLUR: u32 = 9;
/// Gaussian outer shadow: `a` = offset/grown rect, `radii` = grown corners, `sides.x` = pixel sigma.
pub(super) const UI_KIND_SHADOW: u32 = 10;
/// Inset shadow: `a` = rect, `radii` = corners, `sides` = sigma/spread/offset (shader shifts hole).
pub(super) const UI_KIND_INSET_SHADOW: u32 = 11;
/// A shadow read back from a blurred caster. `radii.x` holds the resolution mix.
pub(super) const UI_KIND_SAMPLED_SHADOW: u32 = 12;
/// A trapezoid layer. `a` is the box, `radii` the four fitted corner insets, and `sides` the stroke widths.
pub(super) const UI_KIND_TRAPEZOID: u32 = 13;
/// A backdrop blur shaped by a trapezoid. Its color is packed like every backdrop blur's.
pub(super) const UI_KIND_TRAPEZOID_BLUR: u32 = 14;
/// The widest shadow sigma, in pixels, that the backdrop blur's filter can reach.
pub(super) const UI_MAX_SAMPLED_SHADOW_SIGMA: f32 = UI_BLUR_SIGMA_SCALE * 8.0;
/// [`UiPrimitive`] header bit layout (`kind:4 | mask:12 | paint:16`), matching `layouts/ui.besl` ([`MAX_UI_MASKS`], [`MAX_UI_PAINTS`]).
const HEADER_MASK_SHIFT: u32 = 4;
const HEADER_PAINT_SHIFT: u32 = 16;
const HEADER_KIND_BITS: u32 = (1 << HEADER_MASK_SHIFT) - 1;
const HEADER_MASK_BITS: u32 = ((1 << HEADER_PAINT_SHIFT) - 1) & !HEADER_KIND_BITS;
const _: () = assert!(MAX_UI_MASKS <= 1 << (HEADER_PAINT_SHIFT - HEADER_MASK_SHIFT));
const _: () = assert!(MAX_UI_PAINTS <= 1 << (32 - HEADER_PAINT_SHIFT));

/// Bits of a rectangle's, its blur's, a sector's, or a sector blur's `data0` that hold its edge fade's mask index.
const SHAPE_FADE_BITS: u32 = (1 << 12) - 1;
/// A sector's or sector blur's `data0` flag for a sweep of a full turn, which no wedge cuts.
pub(super) const SECTOR_FULL_TURN: u32 = 1 << 12;
/// A trapezoid's or trapezoid blur's `data0` flag for vertical parallel edges instead of horizontal ones.
pub(super) const TRAPEZOID_VERTICAL: u32 = 1 << 12;
/// Corner-exponent bitfield in `data0` (18 bits at 1/32768 steps above 1.0, exact for integers up to 8).
const SHAPE_EXPONENT_SHIFT: u32 = 12;
const SHAPE_EXPONENT_SCALE: f32 = 32_768.0;
const SHAPE_EXPONENT_BITS: u32 = (1 << 18) - 1;
/// `data0` flags of a rectangle, its blur, a trapezoid, and a shadow: a corner is rounded, and the shape is stroked.
const SHAPE_ROUNDED: u32 = 1 << 30;
pub(super) const SHAPE_STROKED: u32 = 1 << 31;
const _: () = assert!(MAX_UI_MASKS - 1 <= SHAPE_FADE_BITS as usize);

/// Packs shape `data0` (corner exponent + rounded/stroked flags); [`UiPrimitive::set_fade`] adds fade later.
pub(super) fn shape_bits(corner_exponent: f32, rounded: bool, stroked: bool) -> u32 {
	let exponent = (((corner_exponent - 1.0) * SHAPE_EXPONENT_SCALE).round().max(0.0) as u32).min(SHAPE_EXPONENT_BITS);
	exponent << SHAPE_EXPONENT_SHIFT | if rounded { SHAPE_ROUNDED } else { 0 } | if stroked { SHAPE_STROKED } else { 0 }
}

/// Packs curve piece `data0`: `piece`, its place among its curve's pieces, and how many there are, up to
/// [`MAX_CURVE_PIECES`].
pub(super) fn curve_bits(piece: usize, count: usize) -> u32 {
	debug_assert!(piece < count && count <= MAX_CURVE_PIECES);
	piece as u32 | (count as u32) << 16
}

/// 64-byte (one cache line) GPU quad record matching `layouts/ui.besl`, pulled as 6 vertices without vertex/index buffers.
/// `header` packs `UI_KIND_*`, [`UiMaskTable`] index ([`Self::set_mask`]), and [`UiPaintTable`] index; positions stay f32 while colors/radii/sides use f16 (blurs store their strength in `color.x` and resolution mix in `color.w`; `data0` carries [`shape_bits`]/[`SECTOR_FULL_TURN`]/[`curve_bits`]/band offsets; shadows use [`UI_KIND_SHADOW`]/[`UI_KIND_INSET_SHADOW`]; a curve piece keeps how far its control points move back through the shutter in `sides`, for the first two, and `radii[1..3]`, for the last).
#[repr(C)]
#[derive(Debug, Clone, Copy, Default, PartialEq, bytemuck::Pod, bytemuck::Zeroable)]
pub(super) struct UiPrimitive {
	pub(super) bounds: [f32; 4],
	pub(super) a: [f32; 4],
	pub(super) color: [f16; 4],
	/// The kind, the mask index, and the paint index; see [`Self::kind`], [`Self::mask`], and [`Self::paint`].
	pub(super) header: u32,
	pub(super) data0: u32,
	pub(super) radii: [f16; 4],
	pub(super) sides: [f16; 4],
}

const _: () = assert!(size_of::<UiPrimitive>() == 64);

impl UiPrimitive {
	/// How the ubershader shades the record: one of the `UI_KIND_*` values.
	pub(super) fn kind(&self) -> u32 {
		self.header & HEADER_KIND_BITS
	}

	/// The record's index into the frame's [`UiMaskTable`]. Zero is no clip and no mask.
	pub(super) fn mask(&self) -> u32 {
		(self.header & HEADER_MASK_BITS) >> HEADER_MASK_SHIFT
	}

	pub(super) fn set_mask(&mut self, mask: u32) {
		debug_assert!((mask as usize) < MAX_UI_MASKS);
		self.header = (self.header & !HEADER_MASK_BITS) | mask << HEADER_MASK_SHIFT;
	}

	/// The record's index into the frame's [`UiPaintTable`]. Zero paints `color` alone.
	#[cfg(test)]
	pub(super) fn paint(&self) -> u32 {
		self.header >> HEADER_PAINT_SHIFT
	}

	pub(super) fn set_paint(&mut self, paint: u32) {
		debug_assert!((paint as usize) < MAX_UI_PAINTS);
		self.header = (self.header & (HEADER_KIND_BITS | HEADER_MASK_BITS)) | paint << HEADER_PAINT_SHIFT;
	}

	/// Names the mask entry of a rectangle's, sector's, or trapezoid's (or their blurs') own edge fade in `data0`.
	pub(super) fn set_fade(&mut self, fade: u32) {
		debug_assert!(matches!(
			self.kind(),
			UI_KIND_RECT | UI_KIND_BLUR | UI_KIND_SECTOR | UI_KIND_SECTOR_BLUR | UI_KIND_TRAPEZOID | UI_KIND_TRAPEZOID_BLUR
		));
		debug_assert!(fade <= SHAPE_FADE_BITS);
		self.data0 = (self.data0 & !SHAPE_FADE_BITS) | fade;
	}
}

/// Narrows 4 floats to f16 for [`UiPrimitive`] colors, radii, and sides.
#[inline]
pub(super) fn half(values: [f32; 4]) -> [f16; 4] {
	values.map(|value| value as f16)
}

/// The `UiClipMaskEntry` struct is one hard clip and feathered mask that primitives share by index.
#[repr(C)]
#[derive(Debug, Clone, Copy, PartialEq, bytemuck::Pod, bytemuck::Zeroable)]
pub(super) struct UiClipMaskEntry {
	/// Pre-rotation hard clip `[x0, y0, x1, y1]` (curves and moving quads; other quads are CPU-trimmed).
	pub(super) clip: [f32; 4],
	/// Mask rectangle as x, y, width, height. A zero size disables the mask.
	pub(super) rect: [f32; 4],
	pub(super) edges: [f32; 4],
	/// The largest corner radius, the corner exponent, and the index of the primitive's motion record, 0 when still.
	pub(super) corner: [f32; 4],
	/// Each corner's radius across, then down, top left, top right, bottom right, bottom left.
	pub(super) corners_across: [f32; 4],
	pub(super) corners_down: [f32; 4],
	/// The turn the vertex shader applies to the quad, as cos, sin, x, y in pixels.
	pub(super) rotation: [f32; 4],
}

impl UiClipMaskEntry {
	pub(super) const UNCLIPPED: [f32; 4] = [-1.0e30, -1.0e30, 1.0e30, 1.0e30];
	pub(super) const NONE: Self = Self {
		clip: Self::UNCLIPPED,
		rect: [0.0; 4],
		edges: [0.0; 4],
		corner: [0.0, 2.0, 0.0, 0.0],
		corners_across: [0.0; 4],
		corners_down: [0.0; 4],
		rotation: [1.0, 0.0, 0.0, 0.0],
	};
}

/// Deduplicates per-frame clip/mask/motion entries shared across container children.
pub(super) struct UiMaskTable {
	entries: Vec<UiClipMaskEntry>,
	// Every element of a list can carry its own mask, so the lookup has to stay cheap next to building a primitive.
	indices: utils::hash::HashMap<[u32; 28], u32>,
	pub(super) truncated: bool,
	/// The frame's motions, which [`DrawClipMask::motion`] indexes; see [`Self::set_motions`].
	motions: Vec<UiDrawMotion>,
	/// Each motion's record entry, 0 while unresolved, or `u32::MAX` when it travels too little to blur.
	motion_entries: Vec<u32>,
	motion_blur: UiMotionBlur,
}

/// The `UiMotionBlur` struct holds the motion blur settings the mask table shapes motion records with.
#[derive(Debug, Clone, Copy, PartialEq)]
pub(super) struct UiMotionBlur {
	/// The share of each motion the shutter covers, from 0 to 1.
	pub(super) shutter_fraction: f32,
	/// The farthest a point travels during the shutter, in pixels.
	pub(super) max_radius: f32,
	/// The most samples a primitive takes. 1 turns motion blur off.
	pub(super) taps: u32,
}

impl UiMotionBlur {
	/// Draws every element still.
	pub(super) const OFF: Self = Self {
		shutter_fraction: 0.0,
		max_radius: 0.0,
		taps: 1,
	};

	/// Resolves the pass settings for a draw list whose motions took `interval` seconds.
	pub(super) fn new(
		settings: crate::rendering::render_passes::camera_effects::motion_blur::MotionBlurPassSettings,
		interval: f32,
	) -> Self {
		let shutter = settings.shutter.as_seconds_f32();
		// Cap shutter fraction at 1.0 when interval <= shutter (e.g. unadvanced manual clock).
		let shutter_fraction = if shutter > 0.0 { (shutter / interval).min(1.0) } else { 0.0 };
		Self {
			shutter_fraction,
			max_radius: settings.max_blur_radius.max(0.0),
			taps: settings.taps.clamp(1, 32),
		}
	}

	fn is_off(&self) -> bool {
		self.taps <= 1 || self.shutter_fraction <= 0.0 || self.max_radius <= 0.0
	}
}

impl Default for UiMaskTable {
	fn default() -> Self {
		Self {
			entries: vec![UiClipMaskEntry::NONE],
			indices: utils::hash::HashMap::default(),
			truncated: false,
			motions: Vec::new(),
			motion_entries: Vec::new(),
			motion_blur: UiMotionBlur::OFF,
		}
	}
}

/// Points that travel less than this many pixels during the shutter draw still.
const UI_MIN_MOTION_PIXELS: f32 = 0.05;

/// Pixel-space motion-blur warp stored in a clip-mask slot (`motion_warp` in `ui-fragment.besl`):
/// `x(t) = center + R(t*angle)*(I + t*scale)*(x - center) + t*translation` for shutter `t in [0, 1]`.
#[derive(Debug, Clone, Copy, PartialEq)]
pub(super) struct UiMotionRecord {
	pub(super) center: [f32; 2],
	pub(super) translation: [f32; 2],
	/// `[m00, m01, m10, m11]` of the linear change beside the turn, already scaled to the shutter.
	pub(super) scale: [f32; 4],
	pub(super) angle: f32,
	/// The farthest any point of the element travels, in pixels.
	pub(super) sweep: f32,
	pub(super) taps: u32,
	/// The clip and mask edges' travel as `[x0, y0, x1, y1]`.
	pub(super) clip_offset: [f32; 4],
	/// The share of the motion the record covers, which a curve's own points follow; see [`UiPrimitive`].
	pub(super) fraction: f32,
}

impl UiMotionRecord {
	/// Where the point `x` was drawn at shutter time `t`.
	pub(super) fn at(&self, t: f32, [x, y]: [f32; 2]) -> [f32; 2] {
		let (dx, dy) = (x - self.center[0], y - self.center[1]);
		// The linear change is blended in, then the turn applied, as the shader inverts them.
		let sx = dx + t * (self.scale[0] * dx + self.scale[1] * dy);
		let sy = dy + t * (self.scale[2] * dx + self.scale[3] * dy);
		let (sin, cos) = (t * self.angle).sin_cos();
		[
			self.center[0] + cos * sx - sin * sy + t * self.translation[0],
			self.center[1] + sin * sx + cos * sy + t * self.translation[1],
		]
	}

	/// The pixel bounds `bounds` reaches over the shutter, as `[x0, y0, x1, y1]`.
	pub(super) fn swept(&self, bounds: [f32; 4]) -> [f32; 4] {
		let [x0, y0, x1, y1] = bounds;
		let corners = [[x0, y0], [x1, y0], [x1, y1], [x0, y1]];
		// A turn bows a point's path out from its chord by about an eighth of the chord per radian.
		let bulge = self.sweep * self.angle.abs() * 0.125 + 1.0;
		corners
			.iter()
			.fold([x0 - 1.0, y0 - 1.0, x1 + 1.0, y1 + 1.0], |swept, &corner| {
				let [x, y] = self.at(1.0, corner);
				[
					swept[0].min(x - bulge),
					swept[1].min(y - bulge),
					swept[2].max(x + bulge),
					swept[3].max(y + bulge),
				]
			})
	}

	/// Builds the record of `motion` at the viewport scale, or `None` when it travels too little to see.
	pub(super) fn new(motion: &UiDrawMotion, sx: f32, sy: f32, blur: UiMotionBlur) -> Option<Self> {
		// The layout map in pixels: scale the axes in, map, and scale them back out.
		let l = [
			motion.linear[0],
			motion.linear[1] * sx / sy,
			motion.linear[2] * sy / sx,
			motion.linear[3],
		];
		let offset = [motion.offset[0] * sx, motion.offset[1] * sy];
		let map = |[x, y]: [f32; 2]| [l[0] * x + l[1] * y + offset[0], l[2] * x + l[3] * y + offset[1]];
		let box_min = [motion.position[0] * sx, motion.position[1] * sy];
		let box_max = [box_min[0] + motion.size[0] * sx, box_min[1] + motion.size[1] * sy];
		let middle = [(box_min[0] + box_max[0]) * 0.5, (box_min[1] + box_max[1]) * 0.5];

		// Split the linear part into a turn and what is left beside it, the turn being its polar angle.
		let angle = (l[2] - l[1]).atan2(l[0] + l[3]);
		let (sin, cos) = angle.sin_cos();
		let beside = [
			cos * l[0] + sin * l[2],
			cos * l[1] + sin * l[3],
			cos * l[2] - sin * l[0],
			cos * l[3] - sin * l[1],
		];
		// Rotate about the rigid fixed point when turning, else translate from element center.
		let (a, b, c, d) = (1.0 - l[0], -l[1], -l[2], 1.0 - l[3]);
		let determinant = a * d - b * c;
		let center = if angle.abs() > 1.0e-4 && determinant.abs() > 1.0e-8 {
			[
				(d * offset[0] - b * offset[1]) / determinant,
				(a * offset[1] - c * offset[0]) / determinant,
			]
		} else {
			middle
		};
		let moved = map(center);
		let record = |fraction: f32| Self {
			center,
			translation: [(moved[0] - center[0]) * fraction, (moved[1] - center[1]) * fraction],
			scale: [
				(beside[0] - 1.0) * fraction,
				beside[1] * fraction,
				beside[2] * fraction,
				(beside[3] - 1.0) * fraction,
			],
			angle: angle * fraction,
			sweep: 0.0,
			taps: blur.taps,
			clip_offset: [
				motion.clip_offset[0] * sx * fraction,
				motion.clip_offset[1] * sy * fraction,
				motion.clip_offset[2] * sx * fraction,
				motion.clip_offset[3] * sy * fraction,
			],
			fraction,
		};
		let sweep = |record: &Self| {
			let corners = [box_min, [box_max[0], box_min[1]], box_max, [box_min[0], box_max[1]]];
			let clip = record
				.clip_offset
				.iter()
				.fold(0.0f32, |reach, offset| reach.max(offset.abs()));
			let travel = corners.iter().fold(clip, |reach, &corner| {
				let [x, y] = record.at(1.0, corner);
				reach.max((x - corner[0]).hypot(y - corner[1]))
			});
			(travel + motion.bend * sx.max(sy) * record.fraction) * (1.0 + record.angle.abs() * 0.125)
		};

		let mut fraction = blur.shutter_fraction;
		let mut shaped = record(fraction);
		let mut reach = sweep(&shaped);
		// A longer motion is shortened along the same path, so no point travels past the maximum radius.
		if reach > blur.max_radius {
			fraction *= blur.max_radius / reach;
			shaped = record(fraction);
			reach = sweep(&shaped);
		}
		(reach.is_finite() && reach >= UI_MIN_MOTION_PIXELS).then_some(Self { sweep: reach, ..shaped })
	}

	/// Packs the record into a clip mask entry, which the shader reads by the field names of `ClipMask`.
	fn entry(&self) -> UiClipMaskEntry {
		UiClipMaskEntry {
			clip: [self.center[0], self.center[1], self.translation[0], self.translation[1]],
			rect: self.scale,
			edges: [self.angle, self.sweep, self.taps as f32, self.fraction],
			corner: self.clip_offset,
			corners_across: [0.0; 4],
			corners_down: [0.0; 4],
			rotation: [0.0; 4],
		}
	}

	/// Unpacks a record that [`Self::entry`] packed.
	fn from_entry(entry: &UiClipMaskEntry) -> Self {
		Self {
			center: [entry.clip[0], entry.clip[1]],
			translation: [entry.clip[2], entry.clip[3]],
			scale: entry.rect,
			angle: entry.edges[0],
			sweep: entry.edges[1],
			taps: entry.edges[2] as u32,
			clip_offset: entry.corner,
			fraction: entry.edges[3],
		}
	}
}

impl UiMaskTable {
	/// Starts a frame while keeping the table's allocations.
	pub(super) fn clear(&mut self) {
		self.entries.truncate(1);
		self.indices.clear();
		self.truncated = false;
		self.motions.clear();
		self.motion_entries.clear();
		self.motion_blur = UiMotionBlur::OFF;
	}

	/// Takes the frame's motions, which the clip masks passed to [`Self::index`] name, and the settings that shape them.
	pub(super) fn set_motions(&mut self, motions: &[UiDrawMotion], blur: UiMotionBlur) {
		self.motions.clear();
		self.motions.extend_from_slice(motions);
		self.motion_entries.clear();
		self.motion_entries.resize(motions.len(), 0);
		self.motion_blur = blur;
	}

	/// Whether a primitive with clip mask `index` moves, and so draws with the moving pipeline.
	pub(super) fn moves(&self, index: u32) -> bool {
		self.entries.get(index as usize).is_some_and(|entry| entry.corner[2] != 0.0)
	}

	/// Whether any primitive of the frame moves.
	pub(super) fn has_motion(&self) -> bool {
		self.motion_entries.iter().any(|&entry| entry != 0 && entry != u32::MAX)
	}

	/// Returns the motion record a primitive with clip mask `index` blurs along, or `None` when it is still.
	pub(super) fn motion_of(&self, index: u32) -> Option<UiMotionRecord> {
		let record = self.entries.get(index as usize)?.corner[2] as usize;
		(record != 0).then(|| UiMotionRecord::from_entry(&self.entries[record]))
	}

	/// Resolves motion `motion` of [`Self::set_motions`] to its record entry, or 0 when it draws still.
	fn motion_entry(&mut self, motion: u32, sx: f32, sy: f32) -> u32 {
		let Some(slot) = (motion as usize).checked_sub(1).filter(|slot| *slot < self.motions.len()) else {
			return 0;
		};
		if self.motion_blur.is_off() {
			return 0;
		}
		match self.motion_entries[slot] {
			0 => {}
			u32::MAX => return 0,
			entry => return entry,
		}
		let entry = match UiMotionRecord::new(&self.motions[slot], sx, sy, self.motion_blur) {
			Some(_) if self.entries.len() == MAX_UI_MASKS => {
				self.truncated = true;
				u32::MAX
			}
			Some(record) => {
				self.entries.push(record.entry());
				self.entries.len() as u32 - 1
			}
			None => u32::MAX,
		};
		self.motion_entries[slot] = entry;
		if entry == u32::MAX { 0 } else { entry }
	}

	pub(super) fn entries(&self) -> &[UiClipMaskEntry] {
		&self.entries
	}

	/// Returns deduplicated pixel-space clip/mask index (pass `clip` only for un-trimmed primitives).
	pub(super) fn index(&mut self, clip: Option<DrawClip>, mask: Option<DrawClipMask>, sx: f32, sy: f32) -> u32 {
		if clip.is_none() && mask.is_none() {
			return 0;
		}
		let motion = mask.map_or(0, |mask| self.motion_entry(mask.motion, sx, sy));
		// A moving quad reaches past the clip the CPU trimmed it to, so the shader tests the clip for it.
		let clip = match motion {
			0 => clip,
			_ => mask.and_then(|mask| self.motions[mask.motion as usize - 1].clip).or(clip),
		};
		let mask = scaled_clip_mask(mask, sx, sy);
		let entry = UiClipMaskEntry {
			clip: clip.map_or(UiClipMaskEntry::UNCLIPPED, |clip| {
				snapped_rect(clip.position, clip.size, sx, sy)
			}),
			rect: [mask.position[0], mask.position[1], mask.size[0], mask.size[1]],
			edges: mask.edges,
			// The motion record's entry rides in the corner's third slot; 0 is still.
			corner: [
				largest(mask.corners.map(|[across, down]| across.max(down))),
				mask.corner_exponent,
				motion as f32,
				0.0,
			],
			corners_across: mask.corners.map(|[across, _]| across),
			corners_down: mask.corners.map(|[_, down]| down),
			rotation: [mask.rotation.cos, mask.rotation.sin, mask.rotation.x, mask.rotation.y],
		};
		// Siblings share their container's mask, so the last entry is the usual answer.
		if self.entries.len() > 1 && self.entries.last() == Some(&entry) {
			return self.entries.len() as u32 - 1;
		}
		let key: [u32; 28] = bytemuck::cast(entry);
		if let Some(&index) = self.indices.get(&key) {
			return index;
		}
		if self.entries.len() == MAX_UI_MASKS {
			self.truncated = true;
			return 0;
		}
		let index = self.entries.len() as u32;
		self.entries.push(entry);
		self.indices.insert(key, index);
		index
	}
}

/// The `UiDrawPush` struct tells the vertex shader where a draw lands and which record it starts at.
#[repr(C)]
#[derive(Debug, Clone, Copy, PartialEq, bytemuck::Pod, bytemuck::Zeroable)]
pub(super) struct UiDrawPush {
	/// The size of the target the draw renders into.
	pub(super) viewport: [f32; 2],
	pub(super) first: u32,
	pub(super) padding: u32,
	/// The screen pixel at the target's first texel: zero for the layer, a blur's window for a shadow caster.
	pub(super) target_origin: [f32; 2],
	/// The screen pixel at the blur images' first texel, for the blur the draw follows; see [`blur_window`].
	pub(super) blur_origin: [f32; 2],
}

/// The `UiPixelRegion` struct is an integer pixel rectangle: a compute dispatch region, a scissor, or damage.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(super) struct UiPixelRegion {
	pub(super) origin: [u32; 2],
	pub(super) extent: Extent,
}

/// The `UiRegionPush` struct carries one region-limited dispatch to a production shader.
#[repr(C)]
#[derive(Debug, Clone, Copy, PartialEq, Eq, bytemuck::Pod, bytemuck::Zeroable)]
pub(super) struct UiRegionPush {
	pub(super) origin: [u32; 2],
	pub(super) extent: [u32; 2],
}

/// The `UiCompositePush` struct carries one region of the composite: the frame output, or a blur's backdrop resolve.
#[repr(C)]
#[derive(Debug, Clone, Copy, PartialEq, Eq, bytemuck::Pod, bytemuck::Zeroable)]
pub(super) struct UiCompositePush {
	/// The screen region the composite reads and writes.
	pub(super) origin: [u32; 2],
	pub(super) extent: [u32; 2],
	/// The screen pixel at the result's first texel: zero for the frame output, the blur's window for a backdrop.
	pub(super) target: [u32; 2],
}

/// The `UiBlurFilterPush` struct keeps the complete Gaussian kernel and dispatch region in one aligned GPU record.
#[repr(C, align(16))]
#[derive(Debug, Clone, Copy, PartialEq, bytemuck::Pod, bytemuck::Zeroable)]
pub(super) struct UiBlurFilterPush {
	pub(super) filter_data: [f32; 4],
	pub(super) origin: [u32; 2],
	pub(super) extent: [u32; 2],
	pub(super) pair_weights_0_3: [f32; 4],
	pub(super) pair_weights_4_7: [f32; 4],
	pub(super) pair_weights_8_10_pad: [f32; 4],
	pub(super) pair_offsets_0_3: [f32; 4],
	pub(super) pair_offsets_4_7: [f32; 4],
	pub(super) pair_offsets_8_10_pad: [f32; 4],
}

/// The `UiBlurKernel` struct stores one normalized Gaussian without allocating transient coefficient buffers.
#[derive(Debug, Clone, Copy, PartialEq)]
pub(super) struct UiBlurKernel {
	/// Integer taps on each side of the center with any weight, at most [`UI_BLUR_GAUSSIAN_SUPPORT`].
	pub(super) support: u32,
	pub(super) center_weight: f32,
	pub(super) pair_weights: [f32; UI_BLUR_GAUSSIAN_PAIR_COUNT],
	pub(super) pair_offsets: [f32; UI_BLUR_GAUSSIAN_PAIR_COUNT],
}

impl UiBlurKernel {
	// Generates normalized integer taps and packs adjacent pairs for bilinear sampling.
	pub(super) fn gaussian(sigma: f32) -> Self {
		// Keep support even so every bilinear pair reads two weighted taps without UV-rounding past planned regions.
		let support = if sigma.is_finite() && sigma > 0.0 {
			((sigma * UI_BLUR_GAUSSIAN_SIGMAS / 2.0).ceil() as u32 * 2).min(UI_BLUR_GAUSSIAN_SUPPORT)
		} else {
			0
		};
		let mut taps = [0.0f64; UI_BLUR_GAUSSIAN_SUPPORT as usize + 1];
		taps[0] = 1.0;
		if support > 0 {
			let variance_scale = -0.5 / f64::from(sigma * sigma);
			for (index, tap) in taps.iter_mut().enumerate().take(support as usize + 1).skip(1) {
				*tap = (index as f64 * index as f64 * variance_scale).exp();
			}
		}
		let normalization = taps[0] + 2.0 * taps.iter().skip(1).sum::<f64>();
		for tap in &mut taps {
			*tap /= normalization;
		}

		let mut pair_weights = [0.0; UI_BLUR_GAUSSIAN_PAIR_COUNT];
		let mut pair_offsets = [0.0; UI_BLUR_GAUSSIAN_PAIR_COUNT];
		for pair_index in 0..UI_BLUR_GAUSSIAN_PAIR_COUNT {
			let first_index = pair_index * 2 + 1;
			let first_weight = taps[first_index];
			let second_weight = taps[first_index + 1];
			let pair_weight = first_weight + second_weight;
			pair_weights[pair_index] = pair_weight as f32;
			pair_offsets[pair_index] = if pair_weight > 0.0 {
				((first_index as f64 * first_weight + (first_index + 1) as f64 * second_weight) / pair_weight) as f32
			} else {
				first_index as f32 + 0.5
			};
		}

		Self {
			support,
			center_weight: taps[0] as f32,
			pair_weights,
			pair_offsets,
		}
	}

	/// Bilinear tap pairs the filter shader reads on each side of the center; pairs past them weigh nothing.
	pub(super) fn pair_count(self) -> u32 {
		self.support.div_ceil(2)
	}

	// Combines the reusable kernel with one axis and one regional dispatch.
	pub(super) fn push(self, direction: [f32; 2], region: UiPixelRegion) -> UiBlurFilterPush {
		// Four pairs per vector, with the last vector padded by zeros.
		let lanes = |pairs: &[f32; UI_BLUR_GAUSSIAN_PAIR_COUNT], first: usize| {
			std::array::from_fn(|lane| pairs.get(first + lane).copied().unwrap_or(0.0))
		};
		UiBlurFilterPush {
			// The pair count rides as a float in the last lane, so the record keeps its 128 bytes.
			filter_data: [direction[0], direction[1], self.center_weight, self.pair_count() as f32],
			origin: region.origin,
			extent: region.push_extent(),
			pair_weights_0_3: lanes(&self.pair_weights, 0),
			pair_weights_4_7: lanes(&self.pair_weights, 4),
			pair_weights_8_10_pad: lanes(&self.pair_weights, 8),
			pair_offsets_0_3: lanes(&self.pair_offsets, 0),
			pair_offsets_4_7: lanes(&self.pair_offsets, 4),
			pair_offsets_8_10_pad: lanes(&self.pair_offsets, 8),
		}
	}
}

/// The `UiBlurPathRegions` struct describes the two separable Gaussian stages for one resolution path.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(super) struct UiBlurPathRegions {
	pub(super) horizontal: UiPixelRegion,
	pub(super) vertical: UiPixelRegion,
}

impl UiBlurPathRegions {
	/// Returns both regions in the coordinates of an image whose first texel sits at `origin`.
	pub(super) fn relative_to(self, origin: [u32; 2]) -> Self {
		Self {
			horizontal: self.horizontal.relative_to(origin),
			vertical: self.vertical.relative_to(origin),
		}
	}
}

/// The `UiBlurHalfPathRegions` struct adds the binomial prefilter region needed by the half-resolution path.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(super) struct UiBlurHalfPathRegions {
	pub(super) downsample: UiPixelRegion,
	pub(super) filter: UiBlurPathRegions,
}

/// The `UiBlurDispatch` struct is the compute work that fills the blurred backdrop one blur primitive samples.
#[derive(Debug, Clone, Copy, PartialEq)]
pub(super) struct UiBlurDispatch {
	pub(super) resolution_mix: f32,
	pub(super) full_kernel: UiBlurKernel,
	pub(super) half_kernel: UiBlurKernel,
	pub(super) full_regions: UiBlurPathRegions,
	pub(super) half_regions: UiBlurHalfPathRegions,
	/// Scene and layer pixels both blur paths may read; resolved before filtering.
	pub(super) backdrop: UiPixelRegion,
	pub(super) source: UiBlurSource,
}

/// What a blur filters.
#[derive(Debug, Clone, Copy, PartialEq)]
pub(super) enum UiBlurSource {
	/// The scene under the UI drawn so far.
	Backdrop,
	/// A shadow caster: consecutive primitives outside every draw, drawn in white over a cleared `backdrop` region.
	Shape { first: u32, count: u32 },
}

/// Alternating painter-order draw and blur steps (begins and ends with `Draw`; first may be empty).
#[derive(Debug, Clone, Copy, PartialEq)]
pub(super) enum UiStep {
	/// One draw of consecutive primitives, recorded as its own pass.
	Draw { first: u32, count: u32 },
	/// Backdrop blur ending the preceding draw; its quad starts the following draw.
	Blur(UiBlurDispatch),
}

/// Frame primitives, draw/blur steps, and side-table references retained across builds so staging can run off-thread.
#[derive(Debug, Default)]
pub(super) struct UiBuilt {
	/// The first record is the quad that clears damaged regions; the steps start after it.
	pub(super) primitives: Vec<UiPrimitive>,
	pub(super) steps: Vec<UiStep>,
	/// Each image primitive and the draw-list image it shows. The pass writes the texture slot into it.
	pub(super) images: Vec<(u32, u32)>,
	/// `(primitive, material_fill)` pairs in record order for parameter/pipeline placement.
	pub(super) materials: Vec<(u32, u32)>,
	pub(super) truncated: bool,
	pub(super) dropped_glyphs: usize,
	/// Paths that did not fit the path curve buffers even after a reset; they are not drawn.
	pub(super) dropped_paths: usize,
}

pub(super) struct UiImageTexture {
	pub(super) version: u64,
	pub(super) extent: (u32, u32),
	/// The image bound to the slot.
	pub(super) binding: UiImageBinding,
	/// Element of the ubershader's texture array this image is bound to.
	pub(super) slot: u32,
}

/// Distinguishes pass-owned bitmap textures from external GPU images (never written or resized by the pass).
#[derive(Clone, Copy, PartialEq, Eq)]
pub(super) enum UiImageBinding {
	/// An `RGBA8UNORM` image the pass created and copies pixels into.
	Owned(ghi::BaseImageHandle),
	/// An image from an [`ImageSource::Gpu`], sampled where it is.
	External(ghi::BaseImageHandle),
}

impl UiImageBinding {
	/// The image the slot samples.
	pub(super) fn image(self) -> ghi::BaseImageHandle {
		match self {
			UiImageBinding::Owned(image) | UiImageBinding::External(image) => image,
		}
	}
}

/// Cached draw steps for `(revision, extent, glyph_generation, path_generation, damage)` so identical frames reuse GPU buffers.
#[derive(Debug, Clone, PartialEq)]
pub(super) struct UiPreparedFrame {
	pub(super) revision: Option<engine::RenderRevision>,
	pub(super) extent: Extent,
	pub(super) glyph_generation: u64,
	pub(super) path_generation: u64,
	/// Only elements touching these regions have primitives in this frame.
	pub(super) damage: Vec<UiPixelRegion>,
	pub(super) steps: Vec<UiStep>,
	/// Sorted, disjoint `[first, end)` ranges using non-still pipelines (`draw_runs`).
	pub(super) runs: Vec<(u32, u32, super::UiRun)>,
	/// The pipelines of the materials [`super::UiRun::Material`] indexes.
	pub(super) material_pipelines: Vec<crate::rendering::PipelineRef>,
}

/// Resolved material pipelines and `(record, pipeline_slot)` pairs in record order.
#[derive(Default)]
pub(super) struct UiMaterialPlacement {
	pub(super) pipelines: Vec<crate::rendering::PipelineRef>,
	/// Each drawable material record and the index of its pipeline in `pipelines`.
	pub(super) records: Vec<(u32, u32)>,
}

impl UiPreparedFrame {
	pub(super) fn matches(
		&self,
		revision: Option<engine::RenderRevision>,
		extent: Extent,
		glyph_generation: u64,
		path_generation: u64,
		damage: &[UiPixelRegion],
	) -> bool {
		self.revision == revision
			&& self.extent == extent
			&& self.glyph_generation == glyph_generation
			&& self.path_generation == path_generation
			&& self.damage == damage
	}
}

impl UiPixelRegion {
	pub(super) fn full(viewport: Extent) -> Self {
		Self {
			origin: [0, 0],
			extent: viewport,
		}
	}

	pub(super) fn is_empty(self) -> bool {
		self.extent.width() == 0 || self.extent.height() == 0
	}

	pub(super) fn end(self) -> [u32; 2] {
		[self.origin[0] + self.extent.width(), self.origin[1] + self.extent.height()]
	}

	pub(super) fn area(self) -> u64 {
		u64::from(self.extent.width()) * u64::from(self.extent.height())
	}

	/// Rounds fractional pixel bounds outward with a margin, clamped to the viewport.
	pub(super) fn from_bounds(bounds: [f32; 4], margin: f32, viewport: Extent) -> Option<Self> {
		let clamp = |value: f32, limit: u32| value.clamp(0.0, limit as f32) as u32;
		let x0 = clamp((bounds[0] - margin).floor(), viewport.width());
		let y0 = clamp((bounds[1] - margin).floor(), viewport.height());
		let x1 = clamp((bounds[2] + margin).ceil(), viewport.width());
		let y1 = clamp((bounds[3] + margin).ceil(), viewport.height());
		(x1 > x0 && y1 > y0).then(|| Self {
			origin: [x0, y0],
			extent: Extent::rectangle(x1 - x0, y1 - y0),
		})
	}

	pub(super) fn intersects(self, other: Self) -> bool {
		let (end, other_end) = (self.end(), other.end());
		self.origin[0] < other_end[0] && other.origin[0] < end[0] && self.origin[1] < other_end[1] && other.origin[1] < end[1]
	}

	/// Reports whether fractional pixel bounds touch this region.
	pub(super) fn intersects_bounds(self, bounds: [f32; 4]) -> bool {
		let end = self.end();
		bounds[0] < end[0] as f32
			&& bounds[2] > self.origin[0] as f32
			&& bounds[1] < end[1] as f32
			&& bounds[3] > self.origin[1] as f32
	}

	pub(super) fn union(self, other: Self) -> Self {
		let (end, other_end) = (self.end(), other.end());
		let origin = [self.origin[0].min(other.origin[0]), self.origin[1].min(other.origin[1])];
		Self {
			origin,
			extent: Extent::rectangle(end[0].max(other_end[0]) - origin[0], end[1].max(other_end[1]) - origin[1]),
		}
	}

	/// Returns this region in the coordinates of an image whose first texel sits at `origin`, which it must contain.
	pub(super) fn relative_to(self, origin: [u32; 2]) -> Self {
		debug_assert!(
			self.origin[0] >= origin[0] && self.origin[1] >= origin[1],
			"A UI pixel region starts before the image that holds it. The most likely cause is a blur window planned without this region. Plan the window from the blur's backdrop, which holds every region of its chain."
		);
		Self {
			origin: [self.origin[0] - origin[0], self.origin[1] - origin[1]],
			extent: self.extent,
		}
	}
}

impl From<UiPixelRegion> for UiRegionPush {
	fn from(region: UiPixelRegion) -> Self {
		Self {
			origin: region.origin,
			extent: region.push_extent(),
		}
	}
}

/// A viewport-covering rectangle that writes transparent black; the scissor limits it to one damaged region.
pub(super) fn clear_primitive(viewport: Extent) -> UiPrimitive {
	let size = viewport_size(viewport);
	UiPrimitive {
		bounds: [0.0, 0.0, size[0], size[1]],
		a: [0.0, 0.0, size[0], size[1]],
		header: UI_KIND_RECT,
		..UiPrimitive::default()
	}
}

pub(super) fn resolved_corner_exponent(exponent: f32) -> f32 {
	if !exponent.is_finite() || exponent < 1.0 {
		2.0
	} else {
		exponent.clamp(1.0, 8.0)
	}
}

/// A curve's stroke width: the largest of the layer's widths, or 0 for a layer that isn't a stroke.
pub(super) fn stroke_width(kind: LayerKind) -> f32 {
	kind.stroke_widths().map_or(0.0, largest)
}

/// The largest of four corner radii or side widths, which decides whether a record is rounded or stroked at all.
pub(super) fn largest(values: [f32; 4]) -> f32 {
	values.into_iter().fold(0.0, f32::max)
}

pub(super) fn draw_clip_from_geometry(clip: Option<Geometry>) -> Option<DrawClip> {
	clip.map(|clip| DrawClip {
		position: [clip.x(), clip.y()],
		size: [clip.width(), clip.height()],
	})
}

/// Builds an unrotated per-layer edge-fade mask (indexed via `data0` so equal fades deduplicate).
pub(super) fn layer_fade_mask(
	position: [f32; 2],
	size: [f32; 2],
	fade: EdgeFeather,
	corner_radii: [f32; 4],
	corner_exponent: f32,
) -> Option<DrawClipMask> {
	let radii = fitted_radii(corner_radii, size[0], size[1]);
	(!fade.is_none()).then_some(DrawClipMask {
		position,
		size,
		edges: [fade.top, fade.right, fade.bottom, fade.left],
		corners: radii.map(|radius| [radius, radius]),
		corner_exponent,
		rotation: Rotation::IDENTITY,
		motion: 0,
	})
}

pub(super) fn draw_clip_mask_from_layout(
	mask: Option<ClipMask>,
	rotation: Option<Rotation>,
	motion: u32,
) -> Option<DrawClipMask> {
	// A turned or moving element without a mask still needs a table entry to carry its turn or motion.
	(mask.is_some() || rotation.is_some() || motion != 0).then(|| DrawClipMask {
		position: mask.map_or([0.0; 2], |mask| [mask.geometry.x(), mask.geometry.y()]),
		size: mask.map_or([0.0; 2], |mask| [mask.geometry.width(), mask.geometry.height()]),
		edges: mask.map_or([0.0; 4], |mask| {
			[mask.feather.top, mask.feather.right, mask.feather.bottom, mask.feather.left]
		}),
		corners: mask.map_or([[0.0; 2]; 4], |mask| mask.corners),
		corner_exponent: mask.map_or(2.0, |mask| mask.corner_exponent),
		rotation: rotation.unwrap_or(Rotation::IDENTITY),
		motion,
	})
}

/// Resolves a render entry's shared clip mask into `clip_masks`, appending its motion to `motions` when moving.
#[inline]
pub(super) fn placement_clip_mask(
	render: &engine::Render,
	placement: &crate::ui::layout::RenderPlacement,
	motions: &mut Vec<UiDrawMotion>,
	clip_masks: &mut Vec<DrawClipMask>,
) -> Option<NonZeroU32> {
	let clip_mask = render.clip_mask(placement);
	let motion = match render.motion(placement) {
		None => 0,
		Some(previous) => push_draw_motion(previous, placement, clip_mask, motions),
	};
	let mask = draw_clip_mask_from_layout(clip_mask, placement.rotation, motion)?;
	clip_masks.push(mask);
	NonZeroU32::new(clip_masks.len() as u32)
}

/// Appends a moving entry to `motions` and returns its [`DrawClipMask::motion`] (out-of-line so still renders stay fast).
#[inline(never)]
fn push_draw_motion(
	previous: &crate::ui::layout::RenderMotion,
	placement: &crate::ui::layout::RenderPlacement,
	clip_mask: Option<ClipMask>,
	motions: &mut Vec<UiDrawMotion>,
) -> u32 {
	motions.push(UiDrawMotion::between(previous, placement, clip_mask));
	motions.len() as u32
}

/// Pixel bounds of an element for damage tests: its layout origin scaled, its pixel size, and a margin.
#[inline]
pub(super) fn element_bounds(position: [f32; 2], pixel_size: [f32; 2], sx: f32, sy: f32, margin: f32) -> [f32; 4] {
	let x0 = position[0] * sx;
	let y0 = position[1] * sy;
	[
		x0 - margin,
		y0 - margin,
		x0 + pixel_size[0] + margin,
		y0 + pixel_size[1] + margin,
	]
}

/// Moves unrotated pixel bounds to where an element's turn draws them, for damage tests.
#[inline]
pub(super) fn turned_bounds(bounds: [f32; 4], mask: Option<DrawClipMask>, sx: f32, sy: f32) -> [f32; 4] {
	match mask {
		Some(mask) if !mask.rotation.is_identity() => mask.rotation.scaled(sx, sy).bounds(bounds),
		_ => bounds,
	}
}

/// Snaps layout rect edges to whole pixels `[x0, y0, x1, y1]` so shared borders align and visible spans stay >= 1 px.
pub(super) fn snapped_rect(position: [f32; 2], size: [f32; 2], sx: f32, sy: f32) -> [f32; 4] {
	let span = |position: f32, size: f32, scale: f32| {
		let start = (position * scale).round();
		let end = ((position + size) * scale).round();
		(start, if size * scale > 0.0 { end.max(start + 1.0) } else { end })
	};
	let (x0, x1) = span(position[0], size[0], sx);
	let (y0, y1) = span(position[1], size[1], sy);
	[x0, y0, x1, y1]
}

pub(super) fn scaled_clip_mask(mask: Option<DrawClipMask>, sx: f32, sy: f32) -> DrawClipMask {
	mask.map(|mask| {
		let [x0, y0, x1, y1] = snapped_rect(mask.position, mask.size, sx, sy);
		(mask, [x0, y0], [x1 - x0, y1 - y0])
	})
	.map(|(mask, position, size)| DrawClipMask {
		position,
		size,
		edges: [mask.edges[0] * sy, mask.edges[1] * sx, mask.edges[2] * sy, mask.edges[3] * sx],
		corners: mask.corners.map(|[across, down]| [across * sx, down * sy]),
		corner_exponent: mask.corner_exponent,
		rotation: mask.rotation.scaled(sx, sy),
		motion: mask.motion,
	})
	.unwrap_or(DrawClipMask {
		position: [0.0, 0.0],
		size: [0.0, 0.0],
		edges: [0.0, 0.0, 0.0, 0.0],
		corners: [[0.0; 2]; 4],
		corner_exponent: 2.0,
		rotation: Rotation::IDENTITY,
		motion: 0,
	})
}

pub(super) fn should_draw_image(image: &UiImageDrawElement) -> bool {
	image.source_width > 0
		&& image.source_height > 0
		&& image
			.source
			.pixels()
			.is_none_or(|pixels| pixels.len() == image.source_width as usize * image.source_height as usize * 4)
		&& image.place.size[0] > 0.0
		&& image.place.size[1] > 0.0
		&& image.opacity > 0.0
}

impl UiPixelRegion {
	// Expands one region without crossing the selected blur target's edges.
	pub(super) fn expanded(self, horizontal: u32, vertical: u32, target: Extent) -> Self {
		let start_x = self.origin[0].saturating_sub(horizontal);
		let start_y = self.origin[1].saturating_sub(vertical);
		let end_x = self.origin[0]
			.saturating_add(self.extent.width())
			.saturating_add(horizontal)
			.min(target.width());
		let end_y = self.origin[1]
			.saturating_add(self.extent.height())
			.saturating_add(vertical)
			.min(target.height());
		Self {
			origin: [start_x, start_y],
			extent: Extent::rectangle(end_x - start_x, end_y - start_y),
		}
	}

	/// Returns whether every pixel of `other` lies in this region.
	pub(super) fn contains(self, other: Self) -> bool {
		self.origin[0] <= other.origin[0]
			&& self.origin[1] <= other.origin[1]
			&& other.origin[0] + other.extent.width() <= self.origin[0] + self.extent.width()
			&& other.origin[1] + other.extent.height() <= self.origin[1] + self.extent.height()
	}

	pub(super) fn push_extent(self) -> [u32; 2] {
		[self.extent.width(), self.extent.height()]
	}
}

pub(super) fn backdrop_blur_radius(radius: f32) -> f32 {
	if radius.is_finite() { radius.clamp(0.0, 64.0) } else { 0.0 }
}

/// The viewport's size in pixels, at least one on each axis.
pub(super) fn viewport_size(viewport: Extent) -> [f32; 2] {
	[viewport.width().max(1) as f32, viewport.height().max(1) as f32]
}

/// Reports whether an element with these pixel bounds must be drawn for the damage; no damage list means everything.
pub(super) fn damage_intersects(damage: Option<&[UiPixelRegion]>, bounds: [f32; 4]) -> bool {
	// `merge_damage` caps the list at MAX_UI_DAMAGE_REGIONS, so this scans at most four regions per draw element.
	damage.is_none_or(|damage| damage.iter().any(|region| region.intersects_bounds(bounds)))
}
