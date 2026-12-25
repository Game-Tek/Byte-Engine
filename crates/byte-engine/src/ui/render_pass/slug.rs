//! UI text drawn from glyph outlines on the GPU with the Slug algorithm.
//!
//! Each character's quadratic curves are packed once, at no particular size, into two storage
//! buffers: the curves, and bands that list the curves crossing each horizontal and vertical slice
//! of the glyph. The fragment shader finds a pixel's bands and computes its exact coverage from
//! those few curves. Text stays sharp at any size, a new size uploads nothing, and the CPU never
//! rasterizes a glyph.
//!
//! The data layout follows the reference shaders by Eric Lengyel (<https://github.com/EricLengyel/Slug>),
//! with buffers instead of textures. [`SlugCurves`] owns the packed data and
//! [`build_ui_slug_geometry`] emits the glyph primitives that the UI ubershader draws.

use super::*;
use crate::ui::font::{GlyphOutline, OutlinePlacement};

/// Elements in each GPU curve buffer, glyph or path. A glyph takes about one per curve, so one buffer holds a few thousand
/// glyphs or a few hundred icons.
pub(super) const UI_SLUG_CURVE_CAPACITY: usize = 1 << 16;
/// Values in each GPU band buffer. An outline takes a few per curve.
pub(super) const UI_SLUG_BAND_CAPACITY: usize = 1 << 18;

/// Most bands per axis. Bands thinner than an outline's curves list the same curves again and only cost memory.
const MAX_BANDS: usize = 16;
/// Overlap between neighboring bands, so a sample on a band's edge finds its curves in either band. Glyphs use it in em
/// units and paths as a fraction of their extent.
pub(crate) const BAND_OVERLAP: f32 = 1.0 / 1024.0;
/// The shader's coverage reaches half a pixel past the outline, so every quad grows by this much.
const DILATION_PIXELS: f32 = 0.5;

/// The `PackedOutline` struct tells a quad where one glyph's or path's band data is, which [`slug_quad`] places.
#[derive(Debug, Clone, Copy, PartialEq)]
pub(crate) struct PackedOutline {
	/// Index of the outline's band data in the band buffer. See [`SlugCurves::pack`] for its layout.
	pub(crate) location: u32,
	/// The outline's bounds as `[min_x, min_y, max_x, max_y]`, with y pointing up.
	pub(crate) bounds: [f32; 4],
}

/// Band values before an outline's first band header: where its band scale and offset are, and its last bands.
const BAND_PREAMBLE: usize = 2;

/// Placement and bounds of one curve while its outline is packed.
struct CurveSpan {
	location: u32,
	min: [f32; 2],
	max: [f32; 2],
}

/// The `SlugCurves` struct keeps the outlines that the Slug shader reads resident in one pair of GPU buffers.
///
/// Text uses [`UiGlyphCurves`] and filled paths use `UiPathCurves`. The two differ only in `K`,
/// which maps an outline's key to where it was packed. Data is only ever appended, so [`Self::upload`] mirrors just
/// the tail each frame's buffer copy lacks. When a buffer is full, [`Self::reset`] empties both and advances
/// [`Self::generation`], which invalidates geometry that referenced the old locations. Place packed outlines with
/// [`slug_quad`].
pub(crate) struct SlugCurves<K> {
	curves: Vec<[f32; 4]>,
	bands: Vec<u32>,
	/// Packed outlines by key.
	pub(super) packed: K,
	/// Curve elements and band values each frame sequence's buffer copies already hold.
	uploaded: [(usize, usize); ghi::MAX_FRAMES_IN_FLIGHT],
	/// Most curve elements and band values the GPU buffers hold.
	capacity: (usize, usize),
	generation: u64,
	spans: Vec<CurveSpan>,
}

/// Packed glyphs by [`crate::ui::font::OutlinePlacement::face`], then by
/// [`crate::ui::font::OutlinePlacement::index`]. Build their quads with [`build_ui_slug_geometry`].
pub(super) type UiGlyphCurves = SlugCurves<Vec<Vec<Option<PackedOutline>>>>;

impl<K: Default> SlugCurves<K> {
	/// Creates an empty packing limited to `curve_capacity` curve elements and `band_capacity` band values.
	pub(crate) fn new(curve_capacity: usize, band_capacity: usize) -> Self {
		Self {
			curves: Vec::new(),
			bands: Vec::new(),
			packed: K::default(),
			uploaded: [(0, 0); ghi::MAX_FRAMES_IN_FLIGHT],
			capacity: (curve_capacity, band_capacity),
			generation: 0,
			spans: Vec::new(),
		}
	}

	/// Identifies the current packing; geometry built against an older generation is stale.
	pub(super) fn generation(&self) -> u64 {
		self.generation
	}

	pub(crate) fn curves(&self) -> &[[f32; 4]] {
		&self.curves
	}

	pub(crate) fn bands(&self) -> &[u32] {
		&self.bands
	}

	/// Forgets every outline so that a full buffer can hold the outlines of the current frame.
	pub(super) fn reset(&mut self) {
		self.curves.clear();
		self.bands.clear();
		// Resets only happen when a buffer fills up, so dropping the key map's storage costs nothing per frame.
		self.packed = K::default();
		self.uploaded = [(0, 0); ghi::MAX_FRAMES_IN_FLIGHT];
		self.generation += 1;
	}

	/// Appends one outline's curves and bands. `bounds` holds every curve, and `overlap` widens each band in outline units.
	///
	/// Band data starts with the index of the curve element that holds the band scale and offset, then the last
	/// horizontal band and, above bit 16, the last vertical band. Every glyph drawn from the outline shares them, so its
	/// primitive needs only the location. A (curve count, list offset) pair for every horizontal band follows, then for
	/// every vertical band. The lists of curve locations come last, and offsets are relative to the band data's start.
	/// Returns `None` when the outline does not fit in the remaining buffer space.
	pub(crate) fn pack(&mut self, outline: &[[[f32; 2]; 3]], bounds: [f32; 4], overlap: f32) -> Option<PackedOutline> {
		let Self {
			curves,
			bands,
			spans,
			capacity,
			..
		} = self;
		let (curve_start, band_start) = (curves.len(), bands.len());

		// A curve stores its first two points and reads the third from the next element. Curves of
		// one contour share that point, so a contour costs one element per curve plus one to end it.
		spans.clear();
		let mut contour_end: Option<[f32; 2]> = None;
		for [p1, p2, p3] in outline {
			if let Some(end) = contour_end.filter(|end| end != p1) {
				curves.push([end[0], end[1], 0.0, 0.0]);
			}
			spans.push(CurveSpan {
				location: curves.len() as u32,
				min: [p1[0].min(p2[0]).min(p3[0]), p1[1].min(p2[1]).min(p3[1])],
				max: [p1[0].max(p2[0]).max(p3[0]), p1[1].max(p2[1]).max(p3[1])],
			});
			curves.push([p1[0], p1[1], p2[0], p2[1]]);
			contour_end = Some(*p3);
		}
		if let Some(end) = contour_end {
			curves.push([end[0], end[1], 0.0, 0.0]);
		}

		let min = [bounds[0], bounds[1]];
		let extent = [bounds[2] - min[0], bounds[3] - min[1]];
		// Every ray crosses a closed contour at least twice, so more bands than half the curves cannot thin a band further.
		let wanted = (outline.len() / 2).clamp(1, MAX_BANDS);
		// Horizontal bands slice the outline along y and hold the curves a horizontal ray can cross;
		// vertical bands slice along x. An axis without extent has nothing to slice.
		let sliced = [(1, 0), (0, 1)].map(|(across, along)| (across, along, if extent[across] > 0.0 { wanted } else { 1 }));
		bands.resize(band_start + BAND_PREAMBLE + (sliced[0].2 + sliced[1].2) * 2, 0);

		let mut header = band_start + BAND_PREAMBLE;
		for (across, along, count) in sliced {
			for band in 0..count {
				let low = min[across] + extent[across] * band as f32 / count as f32 - overlap;
				let high = min[across] + extent[across] * (band + 1) as f32 / count as f32 + overlap;
				let list = bands.len();
				// A line parallel to the ray never crosses it, so it is left out.
				bands.extend(spans.iter().enumerate().filter_map(|(index, span)| {
					(span.min[across] != span.max[across] && span.max[across] >= low && span.min[across] <= high)
						.then_some(index as u32)
				}));
				// The shader stops at the first curve that ends before the pixel, so the curves
				// reaching farthest along the ray come first.
				bands[list..].sort_unstable_by(|a, b| spans[*b as usize].max[along].total_cmp(&spans[*a as usize].max[along]));
				for entry in &mut bands[list..] {
					*entry = spans[*entry as usize].location;
				}
				bands[header] = (bands.len() - list) as u32;
				bands[header + 1] = (list - band_start) as u32;
				header += 2;
			}
		}

		// A position maps to its band by scale and offset. Vertical bands index x and horizontal bands index y.
		let [horizontal, vertical] = sliced.map(|(across, _, count)| {
			let scale = if extent[across] > 0.0 {
				count as f32 / extent[across]
			} else {
				0.0
			};
			(scale, -min[across] * scale, count as u32 - 1)
		});
		// The band scale and offset are single precision values, so they take a curve element rather than band values.
		bands[band_start] = curves.len() as u32;
		bands[band_start + 1] = horizontal.2 | vertical.2 << 16;
		curves.push([vertical.0, horizontal.0, vertical.1, horizontal.1]);

		if curves.len() > capacity.0 || bands.len() > capacity.1 {
			curves.truncate(curve_start);
			bands.truncate(band_start);
			return None;
		}

		Some(PackedOutline {
			location: band_start as u32,
			bounds,
		})
	}

	/// Mirrors the data this frame's buffer copies lack; a no-op when they already hold everything.
	///
	/// Each frame in flight reads its own copy, so a reset rewrites a copy only on the frame that owns it.
	pub(super) fn upload(
		&mut self,
		frame: &mut ghi::implementation::Frame,
		curve_buffer: ghi::BufferHandle<[[f32; 4]; UI_SLUG_CURVE_CAPACITY]>,
		band_buffer: ghi::BufferHandle<[u32; UI_SLUG_BAND_CAPACITY]>,
	) {
		let uploaded = &mut self.uploaded[frame.key().sequence_index() as usize];
		let (curves, bands) = *uploaded;
		if curves != self.curves.len() {
			frame.map(curve_buffer)[curves..self.curves.len()].copy_from_slice(&self.curves[curves..]);
		}
		if bands != self.bands.len() {
			frame.map(band_buffer)[bands..self.bands.len()].copy_from_slice(&self.bands[bands..]);
		}
		*uploaded = (self.curves.len(), self.bands.len());
	}
}

impl UiGlyphCurves {
	/// Returns where the shader finds `outline`, packing it on first use.
	///
	/// Returns `None` when the glyph does not fit in the remaining buffer space.
	pub(super) fn ensure(&mut self, face: usize, index: usize, outline: &GlyphOutline) -> Option<PackedOutline> {
		if let Some(Some(glyph)) = self.packed.get(face).and_then(|glyphs| glyphs.get(index)) {
			return Some(*glyph);
		}
		// Glyph outlines are about one em across, so the overlap is a fixed em distance.
		let glyph = self.pack(&outline.curves, outline.bounds, BAND_OVERLAP)?;
		if self.packed.len() <= face {
			self.packed.resize_with(face + 1, Vec::new);
		}
		let glyphs = &mut self.packed[face];
		if glyphs.len() <= index {
			glyphs.resize(index + 1, None);
		}
		glyphs[index] = Some(glyph);
		Some(glyph)
	}
}

/// The `UiTextGeometry` struct carries one frame's glyph primitives.
#[derive(Debug)]
pub(super) struct UiTextGeometry<'a> {
	pub(super) primitives: Vec<UiPrimitive, &'a bumpalo::Bump>,
	/// The range of `primitives` each draw-list text produced, by text index, so the frame can
	/// place every label in painter order among the other primitives.
	pub(super) labels: Vec<std::ops::Range<usize>, &'a bumpalo::Bump>,
	pub(super) truncated: bool,
	/// Glyphs that could not be packed into the curve buffers even after a reset; they are not drawn.
	pub(super) dropped_glyphs: usize,
}

#[derive(Debug, Clone, Copy)]
pub(super) struct PixelClip {
	pub(super) x0: f32,
	pub(super) y0: f32,
	pub(super) x1: f32,
	pub(super) y1: f32,
}

impl PixelClip {
	/// The whole viewport, which every clip is trimmed to.
	pub(super) fn viewport(viewport: Extent) -> Self {
		let [x1, y1] = viewport_size(viewport);
		Self {
			x0: 0.0,
			y0: 0.0,
			x1,
			y1,
		}
	}

	pub(super) fn intersect(self, other: Self) -> Self {
		Self {
			x0: self.x0.max(other.x0),
			y0: self.y0.max(other.y0),
			x1: self.x1.min(other.x1),
			y1: self.y1.min(other.y1),
		}
	}

	pub(super) fn is_empty(self) -> bool {
		self.x1 <= self.x0 || self.y1 <= self.y0
	}
}

// Converts a layout-space clip to viewport pixels on the same whole-pixel edges as the rectangle that owns it.
pub(super) fn pixel_clip(clip: Option<DrawClip>, sx: f32, sy: f32, viewport: PixelClip) -> PixelClip {
	let Some(clip) = clip else {
		return viewport;
	};
	let [x0, y0, x1, y1] = snapped_rect(clip.position, clip.size, sx, sy);
	PixelClip { x0, y0, x1, y1 }.intersect(viewport)
}

/// Returns the clipped quad of a packed outline drawn with its origin at `origin` and `scale` pixels per outline unit,
/// or `None` when `clip` hides it.
///
/// The record holds the quad, the origin and scale in `a`, and the band data. The caller sets the kind, the paint, and
/// the mask. The shader derives the outline space sample from the pixel, the origin, and the scale, which accounts for
/// the dilation and the clip at once.
pub(super) fn slug_quad(packed: &PackedOutline, origin: [f32; 2], scale: [f32; 2], clip: PixelClip) -> Option<UiPrimitive> {
	let [min_x, min_y, max_x, max_y] = packed.bounds;
	// The packed bounds point y up, so they flip back around the origin. The shader's coverage reaches half a pixel past
	// the outline. UI outlines are axis aligned, so growing the quad by that constant replaces the reference shader's
	// dynamic dilation.
	let quad = PixelClip {
		x0: origin[0] + min_x * scale[0] - DILATION_PIXELS,
		y0: origin[1] - max_y * scale[1] - DILATION_PIXELS,
		x1: origin[0] + max_x * scale[0] + DILATION_PIXELS,
		y1: origin[1] - min_y * scale[1] + DILATION_PIXELS,
	}
	.intersect(clip);
	(!quad.is_empty()).then(|| UiPrimitive {
		bounds: [quad.x0, quad.y0, quad.x1, quad.y1],
		a: [origin[0], origin[1], scale[0], scale[1]],
		data0: packed.location,
		..UiPrimitive::default()
	})
}

/// Builds one primitive per visible glyph of every label.
/// Builds glyph primitives for the labels touching `damage`; `None` builds everything.
///
/// Every primitive carries its glyph's band data location. When the buffers fill up partway through a
/// frame, they are reset and the frame is built again, so no primitive keeps a location from before the reset.
pub(super) fn build_ui_slug_geometry<'a>(
	draw_list: &UiDrawList,
	viewport: Extent,
	text_system: &mut TextSystem,
	glyphs: &mut UiGlyphCurves,
	masks: &mut UiMaskTable,
	frame_allocator: &'a bumpalo::Bump,
	damage: Option<&[UiPixelRegion]>,
) -> UiTextGeometry<'a> {
	let [sx, sy] = pixel_scale(viewport, draw_list.layout_size);
	let font_scale = sx.min(sy);
	let viewport_clip = PixelClip::viewport(viewport);

	// Decide once which labels this frame draws and where they clip, so a rebuild after a reset tests no label again.
	// One UTF-8 byte is a cheap upper bound for one output glyph, and only drawn labels count, so a small damaged
	// region reserves for the few labels it touches instead of for the whole UI.
	let mut clips = Vec::with_capacity_in(draw_list.texts.len(), frame_allocator);
	let mut glyph_capacity = 0usize;
	for text in &draw_list.texts {
		let clip = Some(pixel_clip(text.place.clip, sx, sy, viewport_clip)).filter(|clip| {
			should_rasterize_text(text)
				&& !clip.is_empty()
				&& text
					.place
					.damaged(&draw_list.clip_masks, damage, sx, sy, UI_DAMAGE_MARGIN_PIXELS)
		});
		if clip.is_some() {
			glyph_capacity = glyph_capacity.saturating_add(text.text.len());
		}
		clips.push(clip);
	}
	let glyph_capacity = glyph_capacity.clamp(UI_GLYPH_RESERVE_MIN, MAX_UI_PRIMITIVES);
	let mut geometry = UiTextGeometry {
		primitives: Vec::with_capacity_in(glyph_capacity, frame_allocator),
		labels: Vec::with_capacity_in(draw_list.texts.len(), frame_allocator),
		truncated: false,
		dropped_glyphs: 0,
	};

	let mut reset = false;
	loop {
		for (text, clip) in draw_list.texts.iter().zip(&clips) {
			let start = geometry.primitives.len();
			geometry.labels.push(start..start);
			let Some(clip) = clip.filter(|_| !geometry.truncated) else {
				continue;
			};

			let size = (text.font_size * font_scale).max(1.0);
			let origin = [text.place.position[0] * sx, text.place.position[1] * sy];
			let color = half(text.color.into());
			let clip_mask = resolve_clip_mask(&draw_list.clip_masks, text.place.clip_mask);
			let mask = masks.index(None, clip_mask, sx, sy);
			let place = |placement: OutlinePlacement<'_>| {
				let Some(glyph) = glyphs.ensure(placement.face, placement.index, placement.outline) else {
					geometry.dropped_glyphs += 1;
					return;
				};
				if geometry.primitives.len() == MAX_UI_PRIMITIVES {
					geometry.truncated = true;
					return;
				}
				// A baseline on a whole pixel keeps horizontal strokes crisp. Horizontal positions stay
				// fractional because the shader resolves them exactly.
				let pen = [origin[0] + placement.pen[0], (origin[1] + placement.pen[1]).round()];
				if let Some(quad) = slug_quad(&glyph, pen, [size, size], clip) {
					let mut glyph = UiPrimitive {
						color,
						header: UI_KIND_SLUG_GLYPH,
						..quad
					};
					glyph.set_mask(mask);
					geometry.primitives.push(glyph);
				}
			};
			if text.vertical {
				text_system.place_vertical_outlines(&text.text, text.font, size, place);
			} else {
				text_system.place_outlines(&text.text, text.font, size, text.wrap, place);
			}
			geometry.labels.last_mut().unwrap().end = geometry.primitives.len();
		}

		if geometry.dropped_glyphs == 0 || reset {
			break;
		}
		// The buffers filled up. Keep only what this frame draws, and build it against the new locations.
		glyphs.reset();
		reset = true;
		geometry.primitives.clear();
		geometry.labels.clear();
		geometry.truncated = false;
		geometry.dropped_glyphs = 0;
	}

	geometry
}

/// The fewest glyph primitives a frame reserves, so a small redraw still starts from a reasonable buffer.
const UI_GLYPH_RESERVE_MIN: usize = 256;

#[cfg(test)]
pub(super) mod tests {
	use utils::{Extent, RGBA};

	use super::{
		PixelClip, UI_SLUG_BAND_CAPACITY, UI_SLUG_CURVE_CAPACITY, UiDrawPlace, UiGlyphCurves, build_ui_slug_geometry,
		pixel_clip,
	};
	use crate::ui::{
		font::TextSystem,
		render_pass::data::{DrawClip, UI_KIND_SLUG_GLYPH, UiDrawList, UiMaskTable, UiPrimitive, UiTextDrawElement},
	};

	/// A label of `content` in a 90 by 20 box; the text renderers' tests share it.
	pub(in super::super) fn text(
		content: &str,
		depth: u32,
		order: u32,
		position: [f32; 2],
		clip: Option<DrawClip>,
	) -> UiTextDrawElement {
		UiTextDrawElement {
			place: UiDrawPlace {
				depth,
				order,
				position,
				size: [90.0, 20.0],
				clip,
				..Default::default()
			},
			color: RGBA::new(1.0, 0.5, 0.25, 1.0),
			font_size: 16.0,
			font: None,
			wrap: None,
			vertical: false,
			text: content.to_string(),
		}
	}

	pub(in super::super) fn draw_list(texts: Vec<UiTextDrawElement>) -> UiDrawList {
		UiDrawList {
			layout_size: [100.0, 100.0],
			texts,
			..UiDrawList::default()
		}
	}

	fn glyph_curves() -> UiGlyphCurves {
		UiGlyphCurves::new(UI_SLUG_CURVE_CAPACITY, UI_SLUG_BAND_CAPACITY)
	}

	/// The em space sample the shader derives for a pixel of a glyph primitive.
	fn em_position(glyph: &UiPrimitive, pixel: [f32; 2]) -> [f32; 2] {
		[(pixel[0] - glyph.a[0]) / glyph.a[2], (glyph.a[1] - pixel[1]) / glyph.a[2]]
	}

	#[test]
	fn pixel_clip_snaps_edges_to_whole_pixels_inside_the_viewport() {
		let viewport = PixelClip {
			x0: 0.0,
			y0: 0.0,
			x1: 100.0,
			y1: 50.0,
		};
		let clip = pixel_clip(
			Some(DrawClip {
				position: [10.4, -5.0],
				size: [20.2, 100.0],
			}),
			2.0,
			1.0,
			viewport,
		);
		assert_eq!((clip.x0, clip.y0, clip.x1, clip.y1), (21.0, 0.0, 61.0, 50.0));
		assert!(!clip.is_empty());
		assert_eq!(pixel_clip(None, 1.0, 1.0, viewport).x1, 100.0);
	}

	#[test]
	fn geometry_emits_one_primitive_per_visible_glyph_in_em_space() {
		let mut fonts = TextSystem::new();
		if !fonts.has_font() {
			return;
		}
		let arena = bumpalo::Bump::new();
		let mut glyphs = glyph_curves();
		let mut masks = UiMaskTable::default();
		let list = draw_list(vec![text("H i", 3, 7, [10.0, 20.0], None)]);

		let geometry = build_ui_slug_geometry(&list, Extent::square(200), &mut fonts, &mut glyphs, &mut masks, &arena, None);

		assert!(!geometry.truncated);
		assert_eq!(geometry.dropped_glyphs, 0);
		// The space advances the pen without a primitive.
		assert_eq!(geometry.primitives.len(), 2);
		assert_eq!(geometry.labels.as_slice(), std::slice::from_ref(&(0..2)));

		// The viewport doubles the layout, so the label draws at 32 pixels per em.
		let (_, outline) = fonts.outline(0, 'H').unwrap();
		let bounds = outline.bounds;
		let glyph = &geometry.primitives[0];
		assert_eq!(glyph.kind(), UI_KIND_SLUG_GLYPH);
		assert_eq!(glyph.mask(), 0);
		assert_eq!(glyph.color, [1.0, 0.5, 0.25, 1.0]);
		assert_eq!(glyph.a[2], 32.0);
		// Half a pixel on every side lets the shader's partial edge coverage reach the screen.
		let width = glyph.bounds[2] - glyph.bounds[0];
		assert!((width - ((bounds[2] - bounds[0]) * 32.0 + 1.0)).abs() < 0.001);
		// Em space maps to pixels by the font size alone, with y pointing up.
		let top_left = em_position(glyph, [glyph.bounds[0], glyph.bounds[1]]);
		assert!((top_left[0] - (bounds[0] - 0.5 / 32.0)).abs() < 0.0001);
		assert!((top_left[1] - (bounds[3] + 0.5 / 32.0)).abs() < 0.0001);
		// The label starts at its scaled origin.
		assert!(glyph.bounds[0] >= 20.0 - 2.0 && glyph.bounds[1] >= 40.0 - 1.0);
	}

	#[test]
	fn new_sizes_and_positions_reuse_packed_glyphs() {
		let mut fonts = TextSystem::new();
		if !fonts.has_font() {
			return;
		}
		let arena = bumpalo::Bump::new();
		let mut glyphs = glyph_curves();
		let mut masks = UiMaskTable::default();
		let mut list = draw_list(vec![text("Resize", 0, 0, [4.0, 4.0], None)]);
		let first = build_ui_slug_geometry(&list, Extent::square(100), &mut fonts, &mut glyphs, &mut masks, &arena, None);
		let packed = (glyphs.curves().len(), glyphs.bands().len(), glyphs.generation());
		assert!(packed.0 > 0 && packed.1 > 0);

		for font_size in [9.5, 17.25, 64.0] {
			list.texts[0].font_size = font_size;
			list.texts[0].place.position[0] += 0.375;
			let geometry =
				build_ui_slug_geometry(&list, Extent::square(100), &mut fonts, &mut glyphs, &mut masks, &arena, None);
			// Outlines have no size, so nothing new reaches the GPU and primitives keep their band data.
			assert_eq!((glyphs.curves().len(), glyphs.bands().len(), glyphs.generation()), packed);
			for (glyph, original) in geometry.primitives.iter().zip(&first.primitives) {
				assert_eq!(glyph.data0, original.data0);
				assert_eq!(glyph.a[2], font_size);
			}
		}
	}

	#[test]
	fn fractional_positions_move_quads_exactly_but_keep_the_baseline_on_a_pixel() {
		let mut fonts = TextSystem::new();
		if !fonts.has_font() {
			return;
		}
		let arena = bumpalo::Bump::new();
		let mut glyphs = glyph_curves();
		let mut masks = UiMaskTable::default();
		let mut list = draw_list(vec![text("A", 0, 0, [10.0, 20.0], None)]);
		let start =
			build_ui_slug_geometry(&list, Extent::square(100), &mut fonts, &mut glyphs, &mut masks, &arena, None).primitives[0];

		for offset in [0.125, 0.375, 0.75] {
			list.texts[0].place.position = [10.0 + offset, 20.0 + offset];
			let moved = build_ui_slug_geometry(&list, Extent::square(100), &mut fonts, &mut glyphs, &mut masks, &arena, None)
				.primitives[0];

			assert!((moved.bounds[0] - start.bounds[0] - offset).abs() < 0.0001);
			// The pen's y is the baseline.
			assert_eq!(moved.a[1], moved.a[1].round());
			let (moved_em, start_em) = (
				em_position(&moved, [moved.bounds[0], moved.bounds[1]]),
				em_position(&start, [start.bounds[0], start.bounds[1]]),
			);
			assert!((moved_em[0] - start_em[0]).abs() < 0.0001 && (moved_em[1] - start_em[1]).abs() < 0.0001);
		}
	}

	#[test]
	fn geometry_trims_quads_to_the_clip_without_moving_the_outline() {
		let mut fonts = TextSystem::new();
		if !fonts.has_font() {
			return;
		}
		let arena = bumpalo::Bump::new();
		let mut glyphs = glyph_curves();
		let mut masks = UiMaskTable::default();
		let unclipped = draw_list(vec![text("W", 0, 0, [0.0, 0.0], None)]);
		let full = build_ui_slug_geometry(
			&unclipped,
			Extent::square(100),
			&mut fonts,
			&mut glyphs,
			&mut masks,
			&arena,
			None,
		);
		let x0 = full.primitives[0].bounds[0];
		assert!(
			full.primitives[0].bounds[2] - x0 >= 6.0,
			"test glyph must be wide enough to trim"
		);

		let clip_right = x0.ceil() + 3.0;
		let clipped = draw_list(vec![text(
			"W",
			0,
			0,
			[0.0, 0.0],
			Some(DrawClip {
				position: [0.0, 0.0],
				size: [clip_right, 100.0],
			}),
		)]);
		let trimmed = build_ui_slug_geometry(
			&clipped,
			Extent::square(100),
			&mut fonts,
			&mut glyphs,
			&mut masks,
			&arena,
			None,
		);

		assert_eq!(trimmed.primitives.len(), 1);
		assert_eq!(trimmed.primitives[0].bounds[2], clip_right);
		// The trimmed quad samples the outline where the clip cut it, because the pen did not move.
		assert_eq!(trimmed.primitives[0].a, full.primitives[0].a);

		let hidden = draw_list(vec![text(
			"W",
			0,
			0,
			[0.0, 0.0],
			Some(DrawClip {
				position: [0.0, 0.0],
				size: [0.0, 0.0],
			}),
		)]);
		let empty = build_ui_slug_geometry(
			&hidden,
			Extent::square(100),
			&mut fonts,
			&mut glyphs,
			&mut masks,
			&arena,
			None,
		);
		assert!(empty.primitives.is_empty());
		assert_eq!(empty.labels.as_slice(), std::slice::from_ref(&(0..0)));
	}

	#[test]
	fn labels_locate_each_text_so_the_frame_can_merge_them_in_painter_order() {
		let mut fonts = TextSystem::new();
		if !fonts.has_font() {
			return;
		}
		let arena = bumpalo::Bump::new();
		let mut glyphs = glyph_curves();
		let mut masks = UiMaskTable::default();
		let list = draw_list(vec![
			text("ab", 1, 9, [0.0, 0.0], None),
			text("", 1, 4, [0.0, 30.0], None),
			text("c", 2, 6, [0.0, 60.0], None),
		]);

		let geometry = build_ui_slug_geometry(&list, Extent::square(100), &mut fonts, &mut glyphs, &mut masks, &arena, None);

		assert_eq!(geometry.labels.as_slice(), [0..2, 2..2, 2..3]);
	}

	#[test]
	fn full_buffers_reset_for_the_current_frame_and_report_what_still_does_not_fit() {
		let mut fonts = TextSystem::new();
		if !fonts.has_font() {
			return;
		}
		let arena = bumpalo::Bump::new();
		let mut masks = UiMaskTable::default();
		// Measure two labels' data, then allow only a little more than the larger one.
		let first = draw_list(vec![text("abcdefg", 0, 0, [0.0, 0.0], None)]);
		let second = draw_list(vec![text("STUVWXYZ", 0, 0, [0.0, 0.0], None)]);
		let mut measured = Vec::new();
		for list in [&first, &second] {
			let mut glyphs = glyph_curves();
			build_ui_slug_geometry(list, Extent::square(100), &mut fonts, &mut glyphs, &mut masks, &arena, None);
			measured.push((glyphs.curves().len(), glyphs.bands().len()));
		}
		let capacity = (measured[0].0.max(measured[1].0) + 8, measured[0].1.max(measured[1].1) + 8);
		let mut glyphs = UiGlyphCurves::new(capacity.0, capacity.1);

		let geometry = build_ui_slug_geometry(&first, Extent::square(100), &mut fonts, &mut glyphs, &mut masks, &arena, None);
		assert_eq!((geometry.primitives.len(), geometry.dropped_glyphs), (7, 0));
		let generation = glyphs.generation();

		// The second label does not fit next to the first, so the first label's glyphs make room.
		let geometry = build_ui_slug_geometry(
			&second,
			Extent::square(100),
			&mut fonts,
			&mut glyphs,
			&mut masks,
			&arena,
			None,
		);
		assert_eq!((geometry.primitives.len(), geometry.dropped_glyphs), (8, 0));
		assert!(glyphs.generation() > generation);
		assert_eq!((glyphs.curves().len(), glyphs.bands().len()), measured[1]);

		// One frame that needs more than the buffers hold draws what fits and reports the rest.
		let both = draw_list(vec![first.texts[0].clone(), second.texts[0].clone()]);
		let geometry = build_ui_slug_geometry(&both, Extent::square(100), &mut fonts, &mut glyphs, &mut masks, &arena, None);
		assert!(geometry.dropped_glyphs > 0);
		assert_eq!(geometry.primitives.len() + geometry.dropped_glyphs, 15);
		assert!(glyphs.curves().len() <= capacity.0 && glyphs.bands().len() <= capacity.1);
		assert_eq!(geometry.labels.len(), 2);
	}
}
