//! Sizing backdrop blurs: their sigma and resolution mix, the margins they read, their images and windows, and the
//! regions their passes dispatch over.

use super::*;

// Preserves the legacy repeated-blur strength by mapping its variance-domain
// radius to the standard deviation of one Gaussian.
pub(super) fn blur_sigma(radius_pixels: f32) -> f32 {
	UI_BLUR_SIGMA_SCALE * radius_pixels.clamp(0.0, 64.0).sqrt()
}

// Removes the half-resolution prefilter and reconstruction variance before
// converting the remaining full-resolution variance to the half lattice.
pub(super) fn blur_half_sigma(sigma_pixels: f32) -> f32 {
	0.5 * (sigma_pixels * sigma_pixels - UI_BLUR_HALF_RESAMPLING_VARIANCE)
		.max(0.0)
		.sqrt()
}

// Blends continuously between the full and half paths while leaving their
// quality-stable ranges at exactly zero and one.
pub(super) fn blur_resolution_mix(sigma_pixels: f32) -> f32 {
	let t = ((sigma_pixels - UI_BLUR_FULL_ONLY_SIGMA) / (UI_BLUR_HALF_ONLY_SIGMA - UI_BLUR_FULL_ONLY_SIGMA)).clamp(0.0, 1.0);
	t * t * (3.0 - 2.0 * t)
}

/// Packs the color of a backdrop blur's record. The blur paints the blurred backdrop, not a color, so red carries the
/// strength it draws at, the element's opacity, and alpha the resolution mix.
pub(super) fn blur_color(strength: f32, resolution_mix: f32) -> [f32; 4] {
	[strength, 0.0, 0.0, resolution_mix]
}

/// Returns the full-resolution pixels a blur of `sigma_pixels` reads past its quad, through the paths it uses.
///
/// The backdrop it resolves and the damage around it both reach this far, so the layer under every pixel it reads is
/// drawn up to the blur in painter order. It bounds what [`blur_backdrop_reads`] returns for the regions the dispatch
/// planners build. From the quad's edge, the full path reaches its support, the composite lattice's rounding, and one
/// bilinear pad. The half path reaches its support, the reconstruction tent, and rounding on the half lattice, then
/// the downsample's source texels.
pub(super) fn blur_read_margin(sigma_pixels: f32) -> u32 {
	let resolution_mix = blur_resolution_mix(sigma_pixels);
	let full = if blur_uses_full_resolution(resolution_mix) {
		UiBlurKernel::gaussian(sigma_pixels).support + 8
	} else {
		0
	};
	let half = if blur_uses_half_resolution(resolution_mix) {
		UiBlurKernel::gaussian(blur_half_sigma(sigma_pixels)).support * UI_BLUR_HALF_DOWNSCALE + 10
	} else {
		0
	};
	full.max(half)
}

pub(super) fn blur_uses_full_resolution(resolution_mix: f32) -> bool {
	resolution_mix < 1.0
}

pub(super) fn blur_uses_half_resolution(resolution_mix: f32) -> bool {
	resolution_mix > 0.0
}

/// The step the blur images grow by, so a blur that moves or changes size doesn't reallocate them every frame.
pub(super) const UI_BLUR_IMAGE_GRANULARITY: u32 = 64;

/// Returns the full-resolution extent of the blur images for a frame whose largest blur backdrop spans `needed`
/// pixels along each axis, given the extent they had before.
///
/// Every blur in a frame takes its turn with the same images, so they hold one backdrop at a time, not the screen. They
/// only grow, in [`UI_BLUR_IMAGE_GRANULARITY`] steps, so their allocation settles instead of fragmenting. Each axis
/// keeps the viewport's parity and never passes it, which lets [`blur_window`] end the images on the viewport's far
/// edge.
pub(super) fn blur_image_extent(current: Extent, needed: [u32; 2], viewport: Extent) -> Extent {
	let axis = |current: u32, needed: u32, viewport: u32| {
		// One texel more lets the window start on the even pixel at or before an odd backdrop origin.
		let grown = (needed + 1).next_multiple_of(UI_BLUR_IMAGE_GRANULARITY).max(current);
		(grown + ((grown ^ viewport) & 1)).min(viewport)
	};
	Extent::rectangle(
		axis(current.width(), needed[0], viewport.width()),
		axis(current.height(), needed[1], viewport.height()),
	)
}

/// Returns the screen pixel at the blur images' first texel while they hold the blur whose stages read `backdrop`.
///
/// The window starts on an even pixel, so the half-resolution lattice keeps its phase. Where the backdrop reaches the
/// viewport's far edge, the images end on that edge instead, so sampling past it clamps to the edge texel exactly as
/// it would on viewport-sized images. `image` must come from [`blur_image_extent`] for this frame.
pub(super) fn blur_window(backdrop: UiPixelRegion, viewport: Extent, image: Extent) -> [u32; 2] {
	let end = backdrop.end();
	let size = [viewport.width(), viewport.height()];
	let held = [image.width(), image.height()];
	let window = [0, 1].map(|axis| {
		if end[axis] >= size[axis] {
			size[axis] - held[axis]
		} else {
			backdrop.origin[axis] & !1
		}
	});
	debug_assert!(
		(0..2).all(|axis| window[axis] % 2 == 0
			&& window[axis] <= backdrop.origin[axis]
			&& window[axis] + held[axis] >= end[axis]),
		"A blur's images don't hold its backdrop. The most likely cause is an image extent that didn't come from blur_image_extent for this frame. Size the images from every blur backdrop of the frame first."
	);
	window
}

// Keeps partial edge texels when an odd full-resolution dimension maps to the
// fixed two-pixel half-resolution lattice.
pub(super) fn blur_half_extent(extent: Extent) -> Extent {
	Extent::rectangle(
		extent.width().div_ceil(UI_BLUR_HALF_DOWNSCALE).max(1),
		extent.height().div_ceil(UI_BLUR_HALF_DOWNSCALE).max(1),
	)
}

// Converts screen bounds through a fixed full- or half-resolution lattice.
// It never derives UV scale from ceil-divided image dimensions, which keeps odd
// viewport widths phase-aligned with the composite shader.
pub(super) fn blur_composite_region(bounds: [f32; 4], target: Extent, downscale: u32) -> UiPixelRegion {
	let axis = |minimum: f32, maximum: f32, target_size: u32| {
		let lattice_scale = 1.0 / downscale as f32;
		let start = (minimum * lattice_scale - 0.5).floor().clamp(0.0, target_size as f32) as u32;
		let end = (maximum * lattice_scale + 0.5).ceil().clamp(0.0, target_size as f32) as u32;
		(start, end.max(start.saturating_add(1).min(target_size)))
	};
	let (start_x, end_x) = axis(bounds[0], bounds[2], target.width());
	let (start_y, end_y) = axis(bounds[1], bounds[3], target.height());
	UiPixelRegion {
		origin: [start_x, start_y],
		extent: Extent::rectangle(end_x - start_x, end_y - start_y),
	}
}

// Plans the full-resolution producer regions backward from the composite
// footprint using the kernel's Gaussian `support`. The orthogonal one-texel
// pad covers normalized-UV roundoff around a nominal bilinear texel center.
pub(super) fn blur_full_dispatch_regions(bounds: [f32; 4], viewport: Extent, support: u32) -> UiBlurPathRegions {
	let vertical = blur_composite_region(bounds, viewport, 1);
	let horizontal = vertical.expanded(1, support, viewport);
	UiBlurPathRegions { horizontal, vertical }
}

// Plans the half-resolution stages backward through the eight-read tent and
// both Gaussian axes of `support` half-resolution texels. Each producer also keeps one orthogonal texel because a
// normalized center coordinate can round onto both bilinear neighbors.
pub(super) fn blur_half_dispatch_regions(bounds: [f32; 4], viewport: Extent, support: u32) -> UiBlurHalfPathRegions {
	let target = blur_half_extent(viewport);
	let vertical = blur_composite_region(bounds, target, UI_BLUR_HALF_DOWNSCALE).expanded(1, 1, target);
	let horizontal = vertical.expanded(1, support, target);
	let downsample = horizontal.expanded(support, 1, target);
	UiBlurHalfPathRegions {
		downsample,
		filter: UiBlurPathRegions { horizontal, vertical },
	}
}

/// Returns the full-resolution backdrop pixels a blur's first stages read, for the paths `resolution_mix` selects.
///
/// The backdrop resolve, or a shadow's caster draw, fills exactly this region. The full path's horizontal filter reads
/// its support and one rounding texel to each side of its region. The half path's downsample reads source texels
/// `2x - 1` through `2x + 2`, and one more for rounding.
pub(super) fn blur_backdrop_reads(
	full: (UiBlurPathRegions, u32),
	half: UiBlurHalfPathRegions,
	resolution_mix: f32,
	viewport: Extent,
) -> UiPixelRegion {
	let (full_regions, full_support) = full;
	let full_reads = full_regions.horizontal.expanded(full_support + 1, 0, viewport);
	let downsample = half.downsample;
	let half_reads = UiPixelRegion {
		origin: downsample.origin.map(|start| start * UI_BLUR_HALF_DOWNSCALE),
		extent: Extent::rectangle(
			downsample.extent.width() * UI_BLUR_HALF_DOWNSCALE,
			downsample.extent.height() * UI_BLUR_HALF_DOWNSCALE,
		),
	}
	.expanded(2, 2, viewport);
	match (
		blur_uses_full_resolution(resolution_mix),
		blur_uses_half_resolution(resolution_mix),
	) {
		(true, true) => full_reads.union(half_reads),
		(true, false) => full_reads,
		_ => half_reads,
	}
}
