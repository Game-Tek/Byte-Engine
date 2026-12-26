//! UI primitive generation: rectangle layers, backdrop blurs, curve pieces, and images, merged with glyphs in painter order.

use super::*;
use crate::ui::components::container::fitted_radii;

/// Tie-break order when two draw-list kinds share a depth and order key (blurs sit under their element's layers).
#[derive(Clone, Copy, PartialEq, Eq, PartialOrd, Ord)]
enum DrawKind {
	Blur,
	Element,
	Curve,
	Image,
	Text,
	Path,
}

/// Shared per-frame emission state for [`build_ui_primitives`] so each draw-list kind shares capacity and truncation rules.
struct PrimitiveBuilder<'a, 'b> {
	viewport: Extent,
	viewport_bounds: [f32; 4],
	sx: f32,
	sy: f32,
	radius_scale: f32,
	damage: Option<&'a [UiPixelRegion]>,
	output: &'a mut UiBuilt,
	draw_first: usize,
	cached_kernels: Option<(f32, UiBlurKernel, UiBlurKernel)>,
	caches: Option<&'a mut UiGeometryCaches>,
	clip_masks: &'a [DrawClipMask],
	masks: &'a mut UiMaskTable,
	paints: &'a mut UiPaintTable,
	cubics: Vec<[[f32; 2]; 4], &'b bumpalo::Bump>,
}

impl PrimitiveBuilder<'_, '_> {
	/// Ensures at least `needed` primitive slots remain; otherwise marks the build truncated and returns `false`.
	#[inline]
	fn has_room(&mut self, needed: usize) -> bool {
		if self.output.primitives.len() + needed > MAX_UI_PRIMITIVES {
			self.output.truncated = true;
			return false;
		}
		true
	}

	/// Appends as many primitives from `slice` as capacity allows, marking truncation if any do not fit.
	#[inline]
	fn push_slice(&mut self, slice: &[UiPrimitive]) {
		let count = slice.len().min(MAX_UI_PRIMITIVES - self.output.primitives.len());
		self.output.primitives.extend_from_slice(&slice[..count]);
		self.output.truncated |= count < slice.len();
	}

	/// Emits one offscreen-blurred shape/path shadow or one backdrop blur.
	fn emit_blur(&mut self, blur: &UiBlurDrawElement, path_primitive: Option<UiPrimitive>) {
		if let Some(shadow) = blur.shadow {
			self.emit_shadow_blur(blur, shadow, path_primitive);
		} else {
			self.emit_backdrop_blur(blur, path_primitive);
		}
	}

	fn emit_shadow_blur(&mut self, blur: &UiBlurDrawElement, shadow: UiShapeShadow, path_primitive: Option<UiPrimitive>) {
		let caster = match &blur.path {
			Some(_) => path_primitive,
			None => shape_caster(blur, shadow, self.sx, self.sy),
		};
		let Some(mut caster) = caster else {
			return;
		};
		let sigma_pixels = (shadow.sigma * self.radius_scale).clamp(0.0, UI_MAX_SAMPLED_SHADOW_SIGMA);
		let reach = sigma_pixels * SHADOW_EXTENT_SIGMAS + 1.0;
		let [x0, y0, x1, y1] = caster.bounds;
		let spread = intersect_bounds([x0 - reach, y0 - reach, x1 + reach, y1 + reach], self.viewport_bounds);
		let bounds = clipped_bounds(spread, blur.place.clip, self.sx, self.sy);
		if is_empty_bounds(bounds) {
			return;
		}
		let margin = UI_DAMAGE_MARGIN_PIXELS;
		let damaged = [bounds[0] - margin, bounds[1] - margin, bounds[2] + margin, bounds[3] + margin];
		let clip_mask = resolve_clip_mask(self.clip_masks, blur.place.clip_mask);
		if !damage_intersects(self.damage, turned_bounds(damaged, clip_mask, self.sx, self.sy)) {
			return;
		}
		if !self.has_room(2) {
			return;
		}
		let mask = self.masks.index(None, clip_mask, self.sx, self.sy);
		caster.set_mask(mask);
		// The filter is planned from a backdrop blur radius, whose sigma is `scale * sqrt(radius)`.
		let effective_radius = (sigma_pixels / UI_BLUR_SIGMA_SCALE).powi(2).clamp(0.0, 64.0);
		let resolution_mix = blur_resolution_mix(sigma_pixels);
		let first = self.output.primitives.len();
		self.output.primitives.push(caster);
		blur_step(
			&mut self.output.steps,
			self.draw_first..first,
			bounds,
			self.viewport,
			&mut self.cached_kernels,
			effective_radius,
			resolution_mix,
			UiBlurSource::Shape {
				first: first as u32,
				count: 1,
			},
		);
		self.draw_first = self.output.primitives.len();
		let mut sampled = UiPrimitive {
			bounds,
			color: half(blur.color),
			radii: half([resolution_mix, 0.0, 0.0, 0.0]),
			header: UI_KIND_SAMPLED_SHADOW,
			..UiPrimitive::default()
		};
		sampled.set_mask(mask);
		self.output.primitives.push(sampled);
	}

	fn emit_backdrop_blur(&mut self, blur: &UiBlurDrawElement, path_primitive: Option<UiPrimitive>) {
		let effective_radius = (blur.radius * self.radius_scale).clamp(0.0, 64.0);
		let sigma_pixels = blur_sigma(effective_radius);
		let resolution_mix = blur_resolution_mix(sigma_pixels);
		let primitive = match &blur.path {
			Some(_) => path_primitive,
			None => blur_primitive(blur, self.viewport, self.sx, self.sy, resolution_mix),
		};
		let Some(mut primitive) = primitive else {
			return;
		};
		let clip_mask = resolve_clip_mask(self.clip_masks, blur.place.clip_mask);
		let margin = UI_DAMAGE_MARGIN_PIXELS;
		let has_motion = clip_mask.is_some_and(|mask| mask.motion != 0);
		// Skip still blurs whose quad lies completely outside damage; their blurred pixels already live in the layer.
		if !has_motion {
			let bounds = primitive.bounds;
			let damaged = [bounds[0] - margin, bounds[1] - margin, bounds[2] + margin, bounds[3] + margin];
			if !damage_intersects(self.damage, turned_bounds(damaged, clip_mask, self.sx, self.sy)) {
				return;
			}
		}
		if !self.has_room(1) {
			return;
		}
		let mask = self.masks.index(None, clip_mask, self.sx, self.sy);
		// A moving blur's quad sweeps past its bounds, and the blurred backdrop must cover all of it.
		let reach = match self.masks.motion_of(mask) {
			Some(motion) => {
				let swept = intersect_bounds(motion.swept(primitive.bounds), self.viewport_bounds);
				let damaged = [swept[0] - margin, swept[1] - margin, swept[2] + margin, swept[3] + margin];
				if !damage_intersects(self.damage, turned_bounds(damaged, clip_mask, self.sx, self.sy)) {
					return;
				}
				swept
			}
			None => primitive.bounds,
		};
		primitive.set_mask(mask);
		// The draw list gives a path blur no fade, so its band location in `data0` stays.
		if let Some(fade) = layer_fade_mask(
			blur.place.position,
			blur.place.size,
			blur.fade,
			blur.corner_radii,
			blur.corner_exponent,
		) {
			primitive.set_fade(self.masks.index(None, Some(fade), self.sx, self.sy));
		}
		// The blur reads the layer below it, so the primitives so far are drawn first.
		blur_step(
			&mut self.output.steps,
			self.draw_first..self.output.primitives.len(),
			reach,
			self.viewport,
			&mut self.cached_kernels,
			effective_radius,
			resolution_mix,
			UiBlurSource::Backdrop,
		);
		self.draw_first = self.output.primitives.len();
		self.output.primitives.push(primitive);
	}

	/// Emits one rectangle, sector, trapezoid, or shadow layer.
	fn emit_element(&mut self, element: &UiDrawElement) {
		if element.place.size[0] * self.sx <= 0.0 || element.place.size[1] * self.sy <= 0.0 || element.paint.alpha() <= 0.0 {
			// Omit element if 0 sized in any dimension or if fully transparent
			return;
		}
		if matches!(element.layer_kind, LayerKind::Stroke { .. }) && element.layer_kind.stroke_widths().is_none() {
			return;
		}
		if !element.place.damaged(
			self.clip_masks,
			self.damage,
			self.sx,
			self.sy,
			UI_DAMAGE_MARGIN_PIXELS + shadow_outset(element.layer_kind, self.sx, self.sy),
		) {
			return;
		}
		let (sx, sy) = (self.sx, self.sy);
		let primitive = match self.caches.as_deref_mut() {
			Some(caches) => {
				// Depth only orders the merge and clip_mask is applied below, so neither invalidates a settled rectangle.
				let key = UiDrawElement {
					place: UiDrawPlace {
						depth: 0,
						clip_mask: None,
						..element.place
					},
					..*element
				};
				caches
					.rectangles
					.get(element.place.order, &key, || rectangle_primitive(element, sx, sy))
			}
			None => rectangle_primitive(element, sx, sy),
		};
		let Some(mut primitive) = primitive else {
			return;
		};
		if !self.has_room(1) {
			return;
		}
		// Mask and paint indices belong to this frame's tables, so a retained primitive gets its own each frame.
		let clip_mask = resolve_clip_mask(self.clip_masks, element.place.clip_mask);
		primitive.set_mask(self.masks.index(None, clip_mask, self.sx, self.sy));
		// The draw list gives a shadow no fade, so its shape in `data0` stays.
		if let Some(fade) = layer_fade_mask(
			element.place.position,
			element.place.size,
			element.fade,
			element.corner_radii,
			element.corner_exponent,
		) {
			primitive.set_fade(self.masks.index(None, Some(fade), self.sx, self.sy));
		}
		// A gradient's axis is placed from the element's own rectangle, which a shadow's offset doesn't move.
		if !element.paint.is_flat() {
			let origin = snapped_rect(element.place.position, element.place.size, self.sx, self.sy);
			primitive.set_paint(
				self.paints
					.index(&element.paint.placed([origin[0], origin[1]], [self.sx, self.sy])),
			);
		}
		if let Some(material) = element.paint.material {
			self.output.materials.push((self.output.primitives.len() as u32, material.get() - 1));
		}
		self.output.primitives.push(primitive);
	}

	/// Emits quadratic pieces for one stroked curve.
	fn emit_curve(&mut self, curve: &UiCurveDrawElement) {
		let stroke_width = curve.stroke_width * self.radius_scale;
		if curve.paint.alpha() <= 0.0 || !stroke_width.is_finite() || stroke_width <= 0.0 {
			return;
		}
		let half_width = stroke_width * 0.5;
		if !curve.place.damaged(
			self.clip_masks,
			self.damage,
			self.sx,
			self.sy,
			half_width + CURVE_AA_WIDTH_PIXELS + UI_DAMAGE_MARGIN_PIXELS,
		) {
			return;
		}
		let clip_mask = resolve_clip_mask(self.clip_masks, curve.place.clip_mask);
		let mask = self.masks.index(curve.place.clip, clip_mask, self.sx, self.sy);
		// Every piece of the curve shares one paint entry.
		let paint = curve.paint.placed(
			[curve.place.position[0] * self.sx, curve.place.position[1] * self.sy],
			[self.sx, self.sy],
		);
		let paint_index = self.paints.index(&paint);
		let (segments, before) = curve.segments.split_at(if curve.bends {
			curve.segments.len() / 2
		} else {
			curve.segments.len()
		});
		let origin = curve.place.position;
		let (sx, sy) = (self.sx, self.sy);
		self.cubics.clear();
		self.cubics
			.extend(segments.iter().filter_map(|segment| segment_cubic(segment, origin, sx, sy)));
		let count: usize = self.cubics.iter().map(|cubic| curve_piece_count(cubic) as usize).sum();
		// Each piece reads the others' records, so a curve is written whole or not at all.
		if count > MAX_CURVE_PIECES {
			self.output.truncated = true;
			return;
		}
		if !self.has_room(count) {
			return;
		}
		let first = self.output.primitives.len();
		let mut piece = 0;
		for cubic in &self.cubics {
			let slices = curve_piece_count(cubic);
			for slice in 0..slices {
				let [from, control, to] = cubic_slice(cubic, slice as f32 / slices as f32, (slice + 1) as f32 / slices as f32);
				let mut primitive = UiPrimitive {
					bounds: [from[0], from[1], control[0], control[1]],
					a: [to[0], to[1], 0.0, 0.0],
					color: half(paint.color),
					radii: half([half_width, 0.0, 0.0, 0.0]),
					header: UI_KIND_CURVE,
					data0: curve_bits(piece, count),
					..UiPrimitive::default()
				};
				primitive.set_mask(mask);
				primitive.set_paint(paint_index);
				self.output.primitives.push(primitive);
				piece += 1;
			}
		}
		if let Some(record) = self.masks.motion_of(mask).filter(|_| curve.bends) {
			let pieces = &mut self.output.primitives[first..];
			bend_pieces(pieces, segments, before, record.fraction, |segment| {
				segment_points(segment, origin, sx, sy)
			});
		}
	}

	/// Emits one image quad and records its source index for texture slot binding.
	fn emit_image(&mut self, image: &UiImageDrawElement, source_index: u32) {
		if !should_draw_image(image) {
			return;
		}
		if !image
			.place
			.damaged(self.clip_masks, self.damage, self.sx, self.sy, UI_DAMAGE_MARGIN_PIXELS)
		{
			return;
		}
		let (sx, sy) = (self.sx, self.sy);
		let primitive = match self.caches.as_deref_mut() {
			Some(caches) => {
				let key = (image.place.position, image.place.size, image.place.clip, image.opacity);
				caches.images.get(image.place.order, &key, || image_primitive(image, sx, sy))
			}
			None => image_primitive(image, sx, sy),
		};
		let Some(mut primitive) = primitive else {
			return;
		};
		if !self.has_room(1) {
			return;
		}
		let clip_mask = resolve_clip_mask(self.clip_masks, image.place.clip_mask);
		primitive.set_mask(self.masks.index(None, clip_mask, self.sx, self.sy));
		self.output.images.push((self.output.primitives.len() as u32, source_index));
		self.output.primitives.push(primitive);
	}
}

/// Builds one frame's primitives for the elements touching `damage` directly into `output`; `None` builds everything.
///
/// The draw list keeps one array per element type, each already in painter order, so the arrays
/// are merged by depth and then by element. Every primitive lands in one buffer, and only a
/// backdrop blur, which reads what was drawn below it, splits the frame into more than one draw.
///
/// `text` holds the glyphs a text renderer prepared for the same draw list and damage. `output`'s vectors are cleared
/// and their capacity reused. Masks and paints land in this frame's `masks` and `paints`, which the records name by index.
#[allow(clippy::too_many_arguments)]
pub(super) fn build_ui_primitives(
	draw_list: &UiDrawList,
	viewport: Extent,
	frame_allocator: &bumpalo::Bump,
	output: &mut UiBuilt,
	mut caches: Option<&mut UiGeometryCaches>,
	masks: &mut UiMaskTable,
	paints: &mut UiPaintTable,
	text: Option<&UiTextGeometry<'_>>,
	paths: Option<&UiPathGeometry<'_>>,
	damage: Option<&[UiPixelRegion]>,
) {
	// A render cannot contain more images than the engine's 32-bit element IDs allow.
	debug_assert!(u32::try_from(draw_list.images.len()).is_ok());
	let [viewport_width, viewport_height] = viewport_size(viewport);
	let viewport_bounds = [0.0, 0.0, viewport_width, viewport_height];
	let [sx, sy] = pixel_scale(viewport, draw_list.layout_size);
	let radius_scale = sx.min(sy);
	if let Some(caches) = caches.as_deref_mut() {
		caches.rectangles.begin(viewport, draw_list.layout_size);
		caches.images.begin(viewport, draw_list.layout_size);
	}

	let glyph_count = text.map_or(0, |text| text.primitives.len());
	let path_count = paths.map_or(0, |paths| paths.primitives.len());
	let capacity = (1 + draw_list.elements.len() + draw_list.blurs.len() + draw_list.images.len() + glyph_count + path_count)
		.min(MAX_UI_PRIMITIVES);
	// Replace too small storage with a fresh vector instead of calling `reserve` on the one passed in. With `reserve`'s
	// out-of-line grow call on the passed-in vector, LLVM compiled the merge loop below to run about 12% slower on
	// blur-heavy frames: the same instruction count, but more stalls (the `blur_regions_and_kernels` benchmark). The old
	// contents are discarded either way, and the capacity still at least doubles like `reserve`, so a slowly growing
	// frame does not reallocate every time.
	output.primitives.clear();
	if output.primitives.capacity() < capacity {
		let grown = capacity.max(output.primitives.capacity() * 2);
		output.primitives = Vec::with_capacity(grown);
	}
	output.steps.clear();
	output.images.clear();
	output.materials.clear();
	output.truncated = false;
	output.dropped_glyphs = text.map_or(0, |text| text.dropped_glyphs);
	output.dropped_paths = paths.map_or(0, |paths| paths.dropped_paths);
	output.primitives.push(clear_primitive(viewport));
	let draw_first = output.primitives.len();

	let mut builder = PrimitiveBuilder {
		viewport,
		viewport_bounds,
		sx,
		sy,
		radius_scale,
		damage,
		output,
		draw_first,
		// Adjacent blurs often share a radius; their dispatch regions still remain independent.
		cached_kernels: None,
		caches,
		clip_masks: &draw_list.clip_masks,
		masks,
		paints,
		cubics: Vec::new_in(frame_allocator),
	};
	let (mut blurs, mut elements, mut curves, mut images, mut texts, mut fills) = (0, 0, 0, 0, 0, 0);
	loop {
		let heads = [
			draw_list
				.blurs
				.get(blurs)
				.map(|blur| (blur.place.order_key(), DrawKind::Blur)),
			draw_list
				.elements
				.get(elements)
				.map(|element| (element.place.order_key(), DrawKind::Element)),
			draw_list
				.curves
				.get(curves)
				.map(|curve| (curve.place.order_key(), DrawKind::Curve)),
			draw_list
				.images
				.get(images)
				.map(|image| (image.place.order_key(), DrawKind::Image)),
			draw_list
				.texts
				.get(texts)
				.map(|text| (text.place.order_key(), DrawKind::Text)),
			draw_list
				.paths
				.get(fills)
				.map(|path| (path.place.order_key(), DrawKind::Path)),
		];
		let Some((_, next)) = heads.into_iter().flatten().min() else {
			break;
		};

		match next {
			DrawKind::Blur => {
				let blur = &draw_list.blurs[blurs];
				let path_primitive = paths.and_then(|paths| paths.blurs.get(blurs).copied().flatten());
				blurs += 1;
				builder.emit_blur(blur, path_primitive);
			}
			DrawKind::Element => {
				let element = &draw_list.elements[elements];
				elements += 1;
				builder.emit_element(element);
			}
			DrawKind::Curve => {
				let curve = &draw_list.curves[curves];
				curves += 1;
				builder.emit_curve(curve);
			}
			DrawKind::Image => {
				let image = &draw_list.images[images];
				let source_index = images as u32;
				images += 1;
				builder.emit_image(image, source_index);
			}
			DrawKind::Text => {
				let label = text.and_then(|text| Some(&text.primitives[text.labels.get(texts)?.clone()]));
				texts += 1;
				if let Some(label) = label {
					builder.push_slice(label);
				}
			}
			DrawKind::Path => {
				let fill = paths.and_then(|paths| Some(&paths.primitives[paths.ranges.get(fills)?.clone()]));
				fills += 1;
				if let Some(fill) = fill {
					builder.push_slice(fill);
				}
			}
		}
		if builder.output.truncated {
			break;
		}
	}

	let draw_first = builder.draw_first;
	builder.output.steps.push(UiStep::Draw {
		first: draw_first as u32,
		count: (builder.output.primitives.len() - draw_first) as u32,
	});
	builder.output.truncated |= text.is_some_and(|text| text.truncated)
		|| paths.is_some_and(|paths| paths.truncated)
		|| builder.masks.truncated
		|| builder.paints.truncated;
}

/// Builds reference primitives without text and without retaining surface data.
#[cfg(test)]
pub(super) fn build_ui_primitives_uncached(
	draw_list: &UiDrawList,
	viewport: Extent,
	arena: &bumpalo::Bump,
	masks: &mut UiMaskTable,
	paints: &mut UiPaintTable,
) -> UiBuilt {
	let mut output = UiBuilt::default();
	build_ui_primitives(draw_list, viewport, arena, &mut output, None, masks, paints, None, None, None);
	output
}

/// Trims pixel `bounds` to a layout-unit `clip`, snapped to whole pixels like every rectangle.
fn clipped_bounds(bounds: [f32; 4], clip: Option<DrawClip>, sx: f32, sy: f32) -> [f32; 4] {
	clip.map_or(bounds, |clip| {
		intersect_bounds(bounds, snapped_rect(clip.position, clip.size, sx, sy))
	})
}

/// Snaps a rectangle to whole pixels and trims it to its clip. Returns the rectangle and the visible part of it.
#[inline]
fn clipped_rect(position: [f32; 2], size: [f32; 2], clip: Option<DrawClip>, sx: f32, sy: f32) -> Option<([f32; 4], [f32; 4])> {
	let original = snapped_rect(position, size, sx, sy);
	let visible = clipped_bounds(original, clip, sx, sy);
	(!is_empty_bounds(visible)).then_some((original, visible))
}

/// Corner `radii` in layout units turned into pixels by `scale` and fitted to a `width` by `height` pixel rectangle.
fn pixel_radii(radii: [f32; 4], scale: f32, width: f32, height: f32) -> [f32; 4] {
	fitted_radii(radii.map(|radius| radius * scale), width, height)
}

/// Resolves one rectangle layer's clipped quad. The shader measures the shape from the unclipped rectangle.
#[inline]
fn rectangle_primitive(element: &UiDrawElement, sx: f32, sy: f32) -> Option<UiPrimitive> {
	if let LayerKind::Shadow(shadow) = element.layer_kind {
		return shadow_primitive(element, shadow, sx, sy);
	}
	let (original, bounds) = clipped_rect(element.place.position, element.place.size, element.place.clip, sx, sy)?;
	let rect_width = (original[2] - original[0]).max(0.0);
	let rect_height = (original[3] - original[1]).max(0.0);
	let radius_scale = sx.min(sy);
	// A fill has no stroke widths, which is how the shader tells the two apart.
	let [top, right, bottom, left] = element.layer_kind.stroke_widths().unwrap_or_default();
	let sides = [top * sy, right * sx, bottom * sy, left * sx];
	let radii = pixel_radii(element.corner_radii, radius_scale, rect_width, rect_height);
	let (header, data0, radii, sides) = match element.shape {
		Some(ContainerShape::Sector(sector)) => {
			let (data0, radii, sides) = sector_shape(sector, largest(sides), radius_scale);
			(UI_KIND_SECTOR, data0, radii, sides)
		}
		Some(ContainerShape::Trapezoid(trapezoid)) => {
			let (data0, radii, sides) = trapezoid_shape(trapezoid, rect_width, rect_height, sides, sx, sy);
			(UI_KIND_TRAPEZOID, data0, radii, sides)
		}
		None => (
			UI_KIND_RECT,
			rounded_shape(radii, element.corner_exponent, largest(sides) > 0.0),
			half(radii),
			half(sides),
		),
	};
	// The cache keeps the record across frames, so its paint entry is named where the frame's table is at hand.
	Some(UiPrimitive {
		bounds,
		a: [original[0], original[1], rect_width, rect_height],
		color: half(element.paint.color),
		header,
		data0,
		radii,
		sides,
	})
}

/// Packs the `data0` of a rectangle, its blur, or a shadow with corners `radii` in pixels; see [`shape_bits`]. A
/// corner under a ten-thousandth of a pixel is square.
fn rounded_shape(radii: [f32; 4], corner_exponent: f32, stroked: bool) -> u32 {
	shape_bits(resolved_corner_exponent(corner_exponent), largest(radii) >= 0.0001, stroked)
}

/// Returns the full and half resolution kernels for a backdrop blur radius, reusing the last pair when the radius repeats.
///
/// It returns a borrow of the cache so the caller copies the kernels once, straight into their final place.
fn blur_kernels(
	cached: &mut Option<(f32, UiBlurKernel, UiBlurKernel)>,
	effective_radius: f32,
) -> &(f32, UiBlurKernel, UiBlurKernel) {
	match cached {
		Some(kernels) if kernels.0 == effective_radius => kernels,
		_ => {
			let sigma_pixels = blur_sigma(effective_radius);
			cached.insert((
				effective_radius,
				UiBlurKernel::gaussian(sigma_pixels),
				UiBlurKernel::gaussian(blur_half_sigma(sigma_pixels)),
			))
		}
	}
}

/// Ends the draw of the primitives in `draw` and plans the blur whose quad or shadow spans `bounds` in pixels.
///
/// A blur reads what was drawn below it, so every blur splits the frame's draws. The blur's own quad starts the next draw.
/// The kernels for `effective_radius` come from `cached_kernels`, see [`blur_kernels`].
// Inlined because it runs once per blur inside the merge loop: out of line, the 184 byte kernel pair went through a
// stack temporary and a call on every blur, which made blur-heavy frames measurably slower.
#[inline(always)]
fn blur_step(
	steps: &mut Vec<UiStep>,
	draw: std::ops::Range<usize>,
	bounds: [f32; 4],
	viewport: Extent,
	cached_kernels: &mut Option<(f32, UiBlurKernel, UiBlurKernel)>,
	effective_radius: f32,
	resolution_mix: f32,
	source: UiBlurSource,
) {
	let (_, full_kernel, half_kernel) = blur_kernels(cached_kernels, effective_radius);
	let full_regions = blur_full_dispatch_regions(bounds, viewport, full_kernel.support);
	let half_regions = blur_half_dispatch_regions(bounds, viewport, half_kernel.support);
	let backdrop = blur_backdrop_reads((full_regions, full_kernel.support), half_regions, resolution_mix, viewport);
	// Damage reaches the read margin around a blur so the layer it reads is drawn up to it; the reads must stay inside.
	debug_assert!(
		UiPixelRegion::from_bounds(bounds, blur_read_margin(blur_sigma(effective_radius)) as f32, viewport)
			.is_none_or(|margin| margin.contains(backdrop)),
		"A backdrop blur reads past its damage margin. The most likely cause is a dispatch region planner that grew \
		 without `blur_read_margin`. Make `blur_read_margin` cover what `blur_backdrop_reads` returns."
	);
	steps.push(UiStep::Draw {
		first: draw.start as u32,
		count: draw.len() as u32,
	});
	steps.push(UiStep::Blur(UiBlurDispatch {
		resolution_mix,
		full_kernel: *full_kernel,
		half_kernel: *half_kernel,
		full_regions,
		half_regions,
		backdrop,
		source,
	}));
}

/// Resolves a sector or trapezoid shadow's caster: the filled shape in white, moved by the offset and unclipped.
fn shape_caster(blur: &UiBlurDrawElement, shadow: UiShapeShadow, sx: f32, sy: f32) -> Option<UiPrimitive> {
	let rect = snapped_rect(blur.place.position, blur.place.size, sx, sy);
	let offset = [shadow.offset[0] * sx, shadow.offset[1] * sy];
	let rect = [
		rect[0] + offset[0],
		rect[1] + offset[1],
		rect[2] + offset[0],
		rect[3] + offset[1],
	];
	let (width, height) = (rect[2] - rect[0], rect[3] - rect[1]);
	if width <= 0.0 || height <= 0.0 {
		return None;
	}
	let (header, data0, radii, sides) = match blur.shape {
		Some(ContainerShape::Sector(sector)) => {
			let (data0, radii, sides) = sector_shape(sector, 0.0, sx.min(sy));
			(UI_KIND_SECTOR, data0, radii, sides)
		}
		Some(ContainerShape::Trapezoid(trapezoid)) => {
			let (data0, radii, sides) = trapezoid_shape(trapezoid, width, height, [0.0; 4], sx, sy);
			(UI_KIND_TRAPEZOID, data0, radii, sides)
		}
		None => return None,
	};
	Some(UiPrimitive {
		bounds: rect,
		color: [1.0; 4],
		a: [rect[0], rect[1], width, height],
		header,
		data0,
		radii,
		sides,
	})
}

/// Pixels an outer shadow reaches past its element's rectangle, including the shader's anti-aliasing.
#[inline]
fn shadow_outset(kind: LayerKind, sx: f32, sy: f32) -> f32 {
	match kind {
		LayerKind::Shadow(shadow) if !shadow.inset => shadow.outset() * sx.max(sy) + 1.0,
		_ => 0.0,
	}
}

/// Resolves one shadow layer's quad. An outer shadow's quad covers the moved and grown shape out
/// to where its Gaussian tail fades; an inset shadow's quad is the element's own rectangle.
fn shadow_primitive(element: &UiDrawElement, shadow: Shadow, sx: f32, sy: f32) -> Option<UiPrimitive> {
	let original = snapped_rect(element.place.position, element.place.size, sx, sy);
	let (rect_width, rect_height) = ((original[2] - original[0]).max(0.0), (original[3] - original[1]).max(0.0));
	let radius_scale = sx.min(sy);
	let offset = [shadow.offset[0] * sx, shadow.offset[1] * sy];
	let sigma = shadow.sigma * radius_scale;
	let spread = shadow.spread * radius_scale;
	let radii = pixel_radii(element.corner_radii, radius_scale, rect_width, rect_height);
	let quad = if shadow.inset {
		original
	} else {
		let reach = spread + sigma * SHADOW_EXTENT_SIGMAS + 1.0;
		let quad = [
			original[0] + offset[0] - reach,
			original[1] + offset[1] - reach,
			original[2] + offset[0] + reach,
			original[3] + offset[1] + reach,
		];
		// A spread that swallows the whole shape leaves nothing to cast.
		if quad[2] - quad[0] <= 2.0 * (sigma * SHADOW_EXTENT_SIGMAS + 1.0)
			|| quad[3] - quad[1] <= 2.0 * (sigma * SHADOW_EXTENT_SIGMAS + 1.0)
		{
			return None;
		}
		quad
	};
	let bounds = clipped_bounds(quad, element.place.clip, sx, sy);
	if is_empty_bounds(bounds) {
		return None;
	}
	// An inset shadow's shader cuts the moved and shrunk hole out of the element, so it needs both. An outer shadow
	// only draws the caster, so it is moved and grown here, in single precision.
	let (header, a, radii, parameters) = if shadow.inset {
		(
			UI_KIND_INSET_SHADOW,
			[original[0], original[1], rect_width, rect_height],
			radii,
			[sigma, spread, offset[0], offset[1]],
		)
	} else {
		(
			UI_KIND_SHADOW,
			[
				original[0] + offset[0] - spread,
				original[1] + offset[1] - spread,
				rect_width + spread * 2.0,
				rect_height + spread * 2.0,
			],
			radii.map(|radius| (radius + spread).max(0.0)),
			[sigma, 0.0, 0.0, 0.0],
		)
	};
	Some(UiPrimitive {
		bounds,
		a,
		color: half(element.paint.color),
		header,
		data0: rounded_shape(radii, element.corner_exponent, false),
		radii: half(radii),
		sides: half(parameters),
	})
}

/// Resolves one backdrop blur's clipped quad inside the viewport, which its dispatch regions are planned from.
fn blur_primitive(blur: &UiBlurDrawElement, viewport: Extent, sx: f32, sy: f32, resolution_mix: f32) -> Option<UiPrimitive> {
	if (blur.place.size[0] * sx).max(0.0) <= 0.0 || (blur.place.size[1] * sy).max(0.0) <= 0.0 || blur.radius <= 0.0 {
		return None;
	}
	let (original, visible) = clipped_rect(blur.place.position, blur.place.size, blur.place.clip, sx, sy)?;
	let [width, height] = viewport_size(viewport);
	let bounds = intersect_bounds(visible, [0.0, 0.0, width, height]);
	if is_empty_bounds(bounds) {
		return None;
	}
	let (rect_width, rect_height) = (original[2] - original[0], original[3] - original[1]);
	let radii = pixel_radii(blur.corner_radii, sx.min(sy), rect_width, rect_height);
	let (header, data0, radii, sides) = match blur.shape {
		Some(ContainerShape::Sector(sector)) => {
			let (data0, radii, sides) = sector_shape(sector, 0.0, sx.min(sy));
			(UI_KIND_SECTOR_BLUR, data0, radii, sides)
		}
		Some(ContainerShape::Trapezoid(trapezoid)) => {
			let (data0, radii, sides) = trapezoid_shape(trapezoid, rect_width, rect_height, [0.0; 4], sx, sy);
			(UI_KIND_TRAPEZOID_BLUR, data0, radii, sides)
		}
		None => (
			UI_KIND_BLUR,
			rounded_shape(radii, blur.corner_exponent, false),
			half(radii),
			[0.0; 4],
		),
	};
	Some(UiPrimitive {
		bounds,
		a: [original[0], original[1], rect_width, rect_height],
		color: half(blur_color(blur.color[3], resolution_mix)),
		header,
		data0,
		radii,
		sides,
	})
}

/// Packs a sector's shape for the shader as its `data0`, `radii`, and `sides`: whether it sweeps a full turn; the edge
/// inset in viewport pixels at `scale` pixels per layout unit; then the inner radius ratio, the start and sweep angles,
/// and the stroke width, zero for a fill, in the order `sector_coverage` takes them.
///
/// Ratios and angles are scale free, so the viewport scale does not touch them. The start is wrapped into one turn,
/// where a half holds the most of it, and the full turn rides in a flag because a half can't hold 2π exactly.
fn sector_shape(sector: Sector, stroke_width: f32, scale: f32) -> (u32, [f16; 4], [f16; 4]) {
	let finite = |value: f32, fallback: f32| if value.is_finite() { value } else { fallback };
	let sweep = finite(sector.sweep, 0.0).clamp(0.0, Sector::FULL_TURN);
	let start = finite(sector.start, 0.0).rem_euclid(Sector::FULL_TURN);
	let inset = finite(sector.inset, 0.0).max(0.0) * scale;
	(
		if sweep >= Sector::FULL_TURN { SECTOR_FULL_TURN } else { 0 },
		half([inset, 0.0, 0.0, 0.0]),
		half([finite(sector.inner, 0.0).clamp(0.0, 1.0), start, sweep, stroke_width]),
	)
}

/// Packs a trapezoid's shape for the shader as its `data0`, `radii`, and `sides`: the orientation and
/// stroke flags, the four corner insets fitted to the pixel box, and the per-side stroke widths in pixels.
fn trapezoid_shape(
	trapezoid: Trapezoid,
	width: f32,
	height: f32,
	sides: [f32; 4],
	sx: f32,
	sy: f32,
) -> (u32, [f16; 4], [f16; 4]) {
	let insets = trapezoid.scaled([sx, sy]).fitted(width, height);
	let data0 = if trapezoid.vertical { TRAPEZOID_VERTICAL } else { 0 } | if largest(sides) > 0.0 { SHAPE_STROKED } else { 0 };
	(data0, half(insets), half(sides))
}

/// Resolves one image's clipped quad and the part of the texture it shows. The pass fills in the texture slot.
#[inline]
fn image_primitive(image: &UiImageDrawElement, sx: f32, sy: f32) -> Option<UiPrimitive> {
	let (original, bounds) = clipped_rect(image.place.position, image.place.size, image.place.clip, sx, sy)?;
	let (rect_width, rect_height) = (original[2] - original[0], original[3] - original[1]);
	if rect_width <= 0.0 || rect_height <= 0.0 {
		return None;
	}
	Some(UiPrimitive {
		bounds,
		color: [1.0, 1.0, 1.0, image.opacity as f16],
		a: [
			((bounds[0] - original[0]) / rect_width).clamp(0.0, 1.0),
			((bounds[1] - original[1]) / rect_height).clamp(0.0, 1.0),
			((bounds[2] - original[0]) / rect_width).clamp(0.0, 1.0),
			((bounds[3] - original[1]) / rect_height).clamp(0.0, 1.0),
		],
		header: UI_KIND_IMAGE,
		..UiPrimitive::default()
	})
}

/// Writes into the records of a curve's `pieces` how far their control points move back toward the `before` segments
/// over the `shutter`'s share of the way. `points` places a segment in pixels.
// Kept out of line so the slicing stays inlined for the curves that don't bend, which are nearly all of them.
#[inline(never)]
fn bend_pieces(
	pieces: &mut [UiPrimitive],
	segments: &[CurveSegment],
	before: &[CurveSegment],
	shutter: f32,
	points: impl Fn(&CurveSegment) -> [[f32; 2]; 4],
) {
	let cubics = segments
		.iter()
		.zip(before)
		.map(|(segment, before)| (points(segment), points(before)))
		.filter(|(cubic, _)| is_drawable(cubic));
	let mut pieces = pieces.iter_mut();
	for (cubic, before) in cubics {
		let moved = [0, 1, 2, 3].map(|point| [0, 1].map(|axis| (before[point][axis] - cubic[point][axis]) * shutter));
		let slices = curve_piece_count(&cubic);
		for (slice, piece) in (0..slices).zip(&mut pieces) {
			// A slice's points are a linear blend of its cubic's, so slicing the way they moved slices the motion.
			let [from, control, to] = cubic_slice(&moved, slice as f32 / slices as f32, (slice + 1) as f32 / slices as f32);
			let [_, _, x, y] = half([0.0, 0.0, to[0], to[1]]);
			[piece.radii[1], piece.radii[2]] = [x, y];
			piece.sides = half([from[0], from[1], control[0], control[1]]);
		}
	}
}

/// Converts a segment to a cubic in viewport pixels like [`segment_points`], or `None` when it has no length.
fn segment_cubic(segment: &CurveSegment, origin: [f32; 2], sx: f32, sy: f32) -> Option<[[f32; 2]; 4]> {
	let cubic = segment_points(segment, origin, sx, sy);
	is_drawable(&cubic).then_some(cubic)
}

/// Whether a cubic is finite and long enough to draw.
#[inline]
fn is_drawable(cubic: &[[f32; 2]; 4]) -> bool {
	let finite = cubic.iter().flatten().all(|value| value.is_finite());
	let extent = cubic[1..].iter().map(|point| distance(cubic[0], *point)).fold(0.0, f32::max);
	finite && extent > 0.0001
}

/// Returns the points of a segment as a cubic in viewport pixels.
///
/// Lines and quadratics are stored as the cubic that traces the same path, so every segment is
/// cut the same way. [`cubic_slice`] recovers both exactly.
#[inline(always)]
fn segment_points(segment: &CurveSegment, origin: [f32; 2], sx: f32, sy: f32) -> [[f32; 2]; 4] {
	let pixel = |point: CurvePoint| {
		let point = scaled_curve_point(point, origin, sx, sy);
		[point.x, point.y]
	};
	let toward = |from: [f32; 2], to: [f32; 2], t: f32| [from[0] + (to[0] - from[0]) * t, from[1] + (to[1] - from[1]) * t];
	match *segment {
		CurveSegment::Line { from, to } => {
			let (from, to) = (pixel(from), pixel(to));
			[from, toward(from, to, 1.0 / 3.0), toward(from, to, 2.0 / 3.0), to]
		}
		CurveSegment::Quadratic { from, control, to } => {
			let (from, control, to) = (pixel(from), pixel(control), pixel(to));
			[from, toward(from, control, 2.0 / 3.0), toward(to, control, 2.0 / 3.0), to]
		}
		CurveSegment::Cubic {
			from,
			control0,
			control1,
			to,
		} => [pixel(from), pixel(control0), pixel(control1), pixel(to)],
	}
}

/// Picks how many pieces a cubic is drawn in.
///
/// Each piece is drawn as one quadratic inside one bounding box, so a piece must be close to a
/// quadratic and must not bulge far from its chord. Both limits follow from the control points:
/// the fit's error shrinks with the cube of the piece count, and the bulge with its square.
pub(super) fn curve_piece_count(cubic: &[[f32; 2]; 4]) -> u32 {
	let [c0, c1, c2, c3] = *cubic;
	let second = |a: [f32; 2], b: [f32; 2], c: [f32; 2]| (a[0] - 2.0 * b[0] + c[0]).hypot(a[1] - 2.0 * b[1] + c[1]);
	let third = (c3[0] - 3.0 * c2[0] + 3.0 * c1[0] - c0[0]).hypot(c3[1] - 3.0 * c2[1] + 3.0 * c1[1] - c0[1]);
	let fit = (third * (3.0f32.sqrt() / 54.0) / CURVE_QUADRATIC_TOLERANCE_PIXELS).cbrt();
	let bulge = (second(c0, c1, c2).max(second(c1, c2, c3)) * 0.75 / CURVE_PIECE_BULGE_PIXELS).sqrt();
	(fit.max(bulge).ceil() as u32).clamp(1, MAX_SEGMENT_PIECES)
}

fn distance(a: [f32; 2], b: [f32; 2]) -> f32 {
	(b[0] - a[0]).hypot(b[1] - a[1])
}

/// The quadratic closest to the part of `cubic` between the parameters `t0` and `t1`.
///
/// Its error falls with the cube of how many parts the cubic is cut in, which [`curve_piece_count`] picks, and it is
/// exact for a line or a quadratic stored as a cubic.
#[inline(always)]
fn cubic_slice(cubic: &[[f32; 2]; 4], t0: f32, t1: f32) -> [[f32; 2]; 3] {
	let mix = |a: [f32; 2], b: [f32; 2], t: f32| [a[0] + (b[0] - a[0]) * t, a[1] + (b[1] - a[1]) * t];
	// The cubic's blossom, which yields the control points of the part when its parameters are drawn from `t0` and `t1`.
	let blossom = |u: f32, v: f32, w: f32| {
		let [p01, p12, p23] = [0, 1, 2].map(|i| mix(cubic[i], cubic[i + 1], u));
		mix(mix(p01, p12, v), mix(p12, p23, v), w)
	};
	let [s0, s1, s2, s3] = [
		blossom(t0, t0, t0),
		blossom(t0, t0, t1),
		blossom(t0, t1, t1),
		blossom(t1, t1, t1),
	];
	let control = [0, 1].map(|axis| ((s1[axis] + s2[axis]) * 3.0 - s0[axis] - s3[axis]) * 0.25);
	[s0, control, s3]
}

pub(super) fn scaled_curve_point(point: CurvePoint, origin: [f32; 2], sx: f32, sy: f32) -> CurvePoint {
	CurvePoint::new((origin[0] + point.x) * sx, (origin[1] + point.y) * sy)
}
