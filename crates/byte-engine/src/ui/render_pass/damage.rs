//! Where a frame changed on screen: viewport scales, bounds tests, the pixel regions layout damaged, and the footprints
//! blurs and GPU images add to them.

use super::*;

/// Pixels per layout unit on each axis, for a draw list laid out at `layout_size` and drawn into `viewport`.
pub(super) fn pixel_scale(viewport: Extent, layout_size: [f32; 2]) -> [f32; 2] {
	let [width, height] = viewport_size(viewport);
	[width / layout_size[0].max(1.0), height / layout_size[1].max(1.0)]
}

/// The overlap of two pixel rectangles given as `[x0, y0, x1, y1]`; see [`is_empty_bounds`].
pub(super) fn intersect_bounds(a: [f32; 4], b: [f32; 4]) -> [f32; 4] {
	[a[0].max(b[0]), a[1].max(b[1]), a[2].min(b[2]), a[3].min(b[3])]
}

/// Reports whether a pixel rectangle given as `[x0, y0, x1, y1]` covers nothing.
pub(super) fn is_empty_bounds(bounds: [f32; 4]) -> bool {
	bounds[2] <= bounds[0] || bounds[3] <= bounds[1]
}

/// The fractional pixel bounds `[x0, y0, x1, y1]` of a layout-unit `rect` drawn at `sx` by `sy` pixels per unit.
pub(super) fn scaled_bounds(rect: Geometry, sx: f32, sy: f32) -> [f32; 4] {
	[rect.x() * sx, rect.y() * sy, rect.right() * sx, rect.bottom() * sy]
}

/// Converts layout-unit damage into margin-padded pixel regions.
pub(super) fn pixel_damage(rects: &[Geometry], layout_size: [f32; 2], viewport: Extent, out: &mut Vec<UiPixelRegion>) {
	let [sx, sy] = pixel_scale(viewport, layout_size);
	out.extend(
		rects
			.iter()
			.filter_map(|rect| UiPixelRegion::from_bounds(scaled_bounds(*rect, sx, sy), UI_DAMAGE_MARGIN_PIXELS, viewport)),
	);
}

/// Returns the pixels a backdrop blur reads and writes: its quad, clipped, and the margin its kernel reads past it.
pub(super) fn blur_footprint(blur: &UiBlurDrawElement, viewport: Extent, sx: f32, sy: f32) -> Option<UiPixelRegion> {
	if blur.radius <= 0.0 {
		return None;
	}
	let scaled = |position: [f32; 2], size: [f32; 2]| {
		[
			position[0] * sx,
			position[1] * sy,
			(position[0] + size[0]) * sx,
			(position[1] + size[1]) * sy,
		]
	};
	let mut bounds = scaled(blur.place.position, blur.place.size);
	if let Some(clip) = blur.place.clip {
		bounds = intersect_bounds(bounds, scaled(clip.position, clip.size));
	}
	let sigma_pixels = blur_sigma(blur.radius * sx.min(sy));
	UiPixelRegion::from_bounds(bounds, blur_read_margin(sigma_pixels) as f32, viewport)
}

/// Adds the footprint of every backdrop blur whose result may change this frame, so the blur runs again and the UI
/// over it is redrawn.
///
/// `scene_coverage` is what the UI covers of the scene drawn under it, or `None` without a scene. A blur over a scene
/// follows it, so it is damaged every frame, unless one opaque rectangle holds its whole footprint: whether that paint
/// is under the blur or over it, no scene shows in the result. A blur that doesn't follow the scene reads only the
/// layer, so its result changes only where damage reaches its footprint; one it reaches is damaged whole, and its
/// footprint may reach another blur, so this repeats until no footprint is added. Pass the damage the frame has so far.
pub(super) fn blur_footprints(
	draw_list: &UiDrawList,
	viewport: Extent,
	scene_coverage: Option<&crate::rendering::ScreenCoverage>,
	damage: &mut Vec<UiPixelRegion>,
) {
	let [sx, sy] = pixel_scale(viewport, draw_list.layout_size);
	let footprints = || {
		draw_list
			.blurs
			.iter()
			.filter_map(move |blur| blur_footprint(blur, viewport, sx, sy))
	};
	if let Some(coverage) = scene_coverage {
		let [width, height] = viewport_size(viewport);
		let hides_scene = |footprint: UiPixelRegion| {
			let (origin, end) = (footprint.origin, footprint.end());
			coverage.opaque().iter().any(|[x0, y0, x1, y1]| {
				x0 * width <= origin[0] as f32
					&& y0 * height <= origin[1] as f32
					&& end[0] as f32 <= x1 * width
					&& end[1] as f32 <= y1 * height
			})
		};
		damage.extend(footprints().filter(|&footprint| !hides_scene(footprint)));
	}
	// Each footprint is added at most once, so the loop ends after at most one pass per blur.
	loop {
		let before = damage.len();
		for footprint in footprints() {
			if !damage.contains(&footprint) && damage.iter().any(|region| region.intersects(footprint)) {
				damage.push(footprint);
			}
		}
		if damage.len() == before {
			break;
		}
	}
}

/// Adds the pixels every drawn GPU image covers, since the GPU may write a new picture into it every frame. The bounds
/// are the ones the image's draw tests against damage, so a frame redraws exactly the image.
pub(super) fn gpu_image_footprints(draw_list: &UiDrawList, viewport: Extent, out: &mut Vec<UiPixelRegion>) {
	let [sx, sy] = pixel_scale(viewport, draw_list.layout_size);
	let live = |image: &&UiImageDrawElement| matches!(image.source, ImageSource::Gpu(_)) && should_draw_image(image);
	out.extend(draw_list.images.iter().filter(live).filter_map(|image| {
		UiPixelRegion::from_bounds(
			image
				.place
				.damage_bounds(&draw_list.clip_masks, sx, sy, UI_DAMAGE_MARGIN_PIXELS),
			0.0,
			viewport,
		)
	}));
}

/// Merges overlapping regions, bounds the count, and promotes large damage to one full-viewport region.
pub(super) fn merge_damage(damage: &mut Vec<UiPixelRegion>, viewport: Extent) {
	damage.retain(|region| !region.is_empty());
	// Restarting the pairwise scan after each union makes the worst case cubic. Damage is one frame's changed geometry,
	// typically a handful of regions, and the result is capped at MAX_UI_DAMAGE_REGIONS below; a spatial index would
	// allocate every frame to save a few comparisons.
	let mut merged = true;
	while merged {
		merged = false;
		'outer: for index in 0..damage.len() {
			for other in index + 1..damage.len() {
				if damage[index].intersects(damage[other]) {
					damage[index] = damage[index].union(damage[other]);
					damage.swap_remove(other);
					merged = true;
					break 'outer;
				}
			}
		}
	}
	if damage.len() > MAX_UI_DAMAGE_REGIONS {
		let union = damage.iter().copied().reduce(UiPixelRegion::union).unwrap();
		damage.clear();
		damage.push(union);
	}
	let full = UiPixelRegion::full(viewport);
	let area: u64 = damage.iter().map(|region| region.area()).sum();
	if !damage.is_empty() && area as f32 >= full.area() as f32 * UI_FULL_REDRAW_AREA_SHARE {
		damage.clear();
		damage.push(full);
	}
}

// Whether text rasterization should be ommitted if text is empty, 0 sized in any dimension or if fully transparent
pub(super) fn should_rasterize_text(text: &UiTextDrawElement) -> bool {
	!text.text.is_empty() && text.color.a > 0.0 && text.place.size[0] > 0.0 && text.place.size[1] > 0.0
}
