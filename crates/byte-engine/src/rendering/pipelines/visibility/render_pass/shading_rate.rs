//! Variable rate shading: shading coarse blocks of pixels once where the difference wouldn't show.
//!
//! After the visibility buffer is complete, the rate stage picks a rate for each 8 x 8 tile of the sink and writes it
//! to the `Shading Rate` target. Material evaluation reads it to skip the pixels whose block's anchor shows the same
//! triangle, and the fill stage copies the anchor's results to them afterwards. [`ShadingRatePass`] owns both stages
//! and the per-frame constants they read; `layouts/shading_rate.besl` declares their sets and the anchor rule every
//! reader shares. See the rendering reference's variable rate shading section for the rule each stage follows.

use ghi::context::{Context as _, ContextCreate as _};
use ghi::submission::frame::Frame as _;
use utils::Extent;

use super::{ComputeStage, Pipelines, SinkHistory};
use crate::configuration::{Accepts, Read, Setting};
use crate::rendering::pipelines::visibility::layout::set_layouts;
use crate::rendering::pipelines::visibility::materials::features::SHADING_RATE_PIPELINES;
use crate::rendering::{MAX_COVERAGE_REGIONS, PipelineManagerClient, ScreenCoverage, Sink, TargetId};

/// The name of the target the rate stage writes, one texel per tile.
pub(crate) const SHADING_RATE_TARGET: &str = "Shading Rate";

/// The width and height, in render pixels, of the tile one rate texel covers. `SHADING_RATE_TILE` in
/// `layouts/shading_rate.besl` declares the same.
const TILE: u32 = 8;

/// The name of the target raster passes read as their shading-rate attachment, one texel per device tile.
pub(crate) const HARDWARE_SHADING_RATE_TARGET: &str = "Hardware Shading Rate";

/// The `ShadingRateTargets` struct holds a sink's rate images: the tile rates compute evaluation reads, and the
/// device's rate image for raster passes when the device shades from one.
///
/// Create it with [`create_shading_rate_targets`], give it to [`ShadingRatePass::new`], bind `rates` to the evaluation
/// sets that read it, and attach `hardware` to the raster passes that shade coarsely.
#[derive(Clone, Copy)]
pub(crate) struct ShadingRateTargets {
	pub(crate) rates: ghi::BaseImageHandle,
	pub(crate) hardware: Option<HardwareRates>,
}

/// The `HardwareRates` struct pairs the device's rate image with the support that sizes and encodes it.
#[derive(Clone, Copy)]
pub(crate) struct HardwareRates {
	pub(crate) image: ghi::BaseImageHandle,
	pub(crate) support: ghi::ShadingRateSupport,
}

/// Creates the sink's rate images: one 32-bit texel per whole tile of the render extent, and, when the device reports
/// shading-rate support, one attachment texel per device tile, partial tiles included.
pub(crate) fn create_shading_rate_targets(
	render_pass_builder: &mut crate::rendering::render_pass::RenderPassBuilder<'_>,
) -> ShadingRateTargets {
	let rates = render_pass_builder
		.create_scaled_render_target(
			ghi::resources::image::Builder::new(ghi::Formats::U32, ghi::Uses::Storage | ghi::Uses::Image).name(SHADING_RATE_TARGET),
			TILE,
		)
		.into();
	let hardware = render_pass_builder.context().shading_rate_support().map(|support| HardwareRates {
		image: render_pass_builder
			.create_tiled_render_target(
				ghi::resources::image::Builder::new(ghi::Formats::U8, ghi::Uses::Storage | ghi::Uses::ShadingRate)
					.name(HARDWARE_SHADING_RATE_TARGET),
				support.tile_size,
			)
			.into(),
		support,
	});
	ShadingRateTargets { rates, hardware }
}

/// The `ShadingRateSettings` struct holds the runtime controls of variable rate shading, which the visibility
/// pipeline manager applies to every sink.
///
/// Next, pass them to [`ShadingRatePass::prepare`] each frame.
#[derive(Clone, Copy, Debug, PartialEq)]
pub(crate) struct ShadingRateSettings {
	/// Yang et al.'s sensitivity t: how large an error, relative to the tile's luma, may go unshaded. 0 shades every
	/// pixel.
	pub(crate) sensitivity: f32,
	/// Yang et al.'s environment luminance l, which keeps the threshold above 0 in dark tiles.
	pub(crate) environment_luminance: f32,
}

impl Default for ShadingRateSettings {
	/// The paper's environment luminance l = 0.05, and a sensitivity t of 0.05 in place of its 0.15. The paper measures
	/// the final image and lets motion hide detail; the engine measures scene light and lets only drawn blur hide it,
	/// and at 0.15 a moving target's stripes showed coarse edges in the gallery.
	fn default() -> Self {
		Self {
			sensitivity: 0.05,
			environment_luminance: 0.05,
		}
	}
}

impl ShadingRateSettings {
	/// The runtime settings, named inside the `render.shading-rate.` port.
	pub(crate) const SETTINGS: &'static [Setting<Self>] = &[
		Setting {
			name: "sensitivity",
			accepts: Accepts::Number { min: 0.0 },
			value: |settings| Read::Number(f64::from(settings.sensitivity)),
			apply: |settings, read| {
				Ok(Self {
					sensitivity: read.number() as f32,
					..settings
				})
			},
		},
		Setting {
			name: "environment-luminance",
			accepts: Accepts::Number { min: 0.0 },
			value: |settings| Read::Number(f64::from(settings.environment_luminance)),
			apply: |settings, read| {
				Ok(Self {
					environment_luminance: read.number() as f32,
					..settings
				})
			},
		},
	];
}

/// The rate and fill stages' constants for one frame. `ShadingRateParameters` in `layouts/shading_rate.besl` declares
/// them.
#[repr(C)]
#[derive(Clone, Copy, Debug, Default, bytemuck::Pod, bytemuck::Zeroable)]
pub(crate) struct ShadingRateParameters {
	world_from_clip: ghi::pod::Mat4f,
	previous_view_projection: ghi::pod::Mat4f,
	jitter: [f32; 2],
	previous_depth_unproject: [f32; 2],
	circle_of_confusion: [f32; 2],
	lens_blur_bounds: [f32; 2],
	motion_blur: [f32; 2],
	sensitivity: f32,
	environment_luminance: f32,
	exposure_ratio: f32,
	history_valid: u32,
	previous_transforms_valid: u32,
	lens_blur: u32,
	frame: u32,
	copies_motion: u32,
	opaque_count: u32,
	blurred_count: u32,
	hardware_tile: u32,
	hardware_coarsest: u32,
	/// Rounds the scalars up to the 16 bytes the arrays align to.
	_padding: [u32; 2],
	/// See [`CoverageTiles`].
	opaque_tiles: [[u32; 4]; MAX_COVERAGE_REGIONS],
	blurred_tiles: [[u32; 4]; MAX_COVERAGE_REGIONS],
}

/// The `CoverageTiles` struct holds a sink's overlay coverage in rate tiles, as the rate stage reads it: each rectangle
/// is its first and past-the-last tile column and row, `[x0, y0, x1, y1]`, and only the first `*_count` hold one.
#[derive(Debug, Default, PartialEq)]
struct CoverageTiles {
	opaque: [[u32; 4]; MAX_COVERAGE_REGIONS],
	opaque_count: u32,
	blurred: [[u32; 4]; MAX_COVERAGE_REGIONS],
	blurred_count: u32,
}

/// Places `coverage` on the rate tiles of a sink rendering at `extent`: an opaque rectangle keeps the tiles wholly
/// inside its whole pixels, and a blurred one every tile that overlaps a pixel it touches.
fn coverage_tiles(coverage: &ScreenCoverage, extent: Extent) -> CoverageTiles {
	let size = [extent.width() as f32, extent.height() as f32];
	// Whole tiles only: the image rounds its size down.
	let tiles = [extent.width() / TILE, extent.height() / TILE];
	let place = |rects: &[[f32; 4]], out: &mut [[u32; 4]; MAX_COVERAGE_REGIONS], inward: bool| {
		let mut count = 0;
		for bounds in rects {
			let pixel = |fraction: f32, axis: usize, up: bool| {
				let pixel = (fraction * size[axis]).clamp(0.0, size[axis]);
				(if up { pixel.ceil() } else { pixel.floor() }) as u32
			};
			let tile = |axis: usize, start: bool| {
				let fraction = bounds[axis + if start { 0 } else { 2 }];
				// Inward rounds the start up and the end down, first to whole pixels and then to whole tiles; outward the
				// other way.
				let up = start == inward;
				let pixel = pixel(fraction, axis, up);
				let tile = if up { pixel.div_ceil(TILE) } else { pixel / TILE };
				tile.min(tiles[axis])
			};
			let rect = [tile(0, true), tile(1, true), tile(0, false), tile(1, false)];
			if rect[0] < rect[2] && rect[1] < rect[3] {
				out[count] = rect;
				count += 1;
			}
		}
		count as u32
	};
	let mut placed = CoverageTiles::default();
	placed.opaque_count = place(coverage.opaque(), &mut placed.opaque, true);
	placed.blurred_count = place(coverage.blurred(), &mut placed.blurred, false);
	placed
}

/// The images material evaluation writes at each shaded pixel, which the fill copies from each block's anchor. The
/// SSGI and subsurface images are present only when their features are built in.
pub(super) struct FilledImages {
	pub(super) lit: ghi::ImageHandle,
	pub(super) velocity: ghi::BaseImageHandle,
	pub(super) reactive: ghi::BaseImageHandle,
	pub(super) diffuse_radiance: Option<ghi::ImageHandle>,
	pub(super) subsurface: Option<super::SubsurfaceTargets>,
}

/// The `ShadingRatePass` struct runs one sink's variable rate shading around material evaluation: the stage that
/// picks each tile's rate before it, and the fill that completes the skipped pixels after it. When the device shades
/// raster passes from a rate image, the rate stage also writes that image.
///
/// Create it with the sink's targets, call [`Self::prepare`] each frame, and record [`ShadingRateStages::rate`] after
/// the visibility buffer is complete and before the material prepasses, and [`ShadingRateStages::fill`] after opaque
/// material evaluation.
pub(super) struct ShadingRatePass {
	/// The scene set, then the rate set.
	rate_sets: [ghi::DescriptorSetHandle; 2],
	/// The rate set, then the fill set.
	fill_sets: [ghi::DescriptorSetHandle; 2],
	parameters: ghi::BufferHandle<ShadingRateParameters>,
	/// The velocity target's identity, whose readers decide whether the fill copies motion.
	velocity: TargetId,
	/// Whether material evaluation skips pixels, so the fill runs. `deferred` shades every pixel.
	fills: bool,
	/// The rate set, then the set of the device's rate image, and the image's size and encoding, when the device
	/// shades from one.
	hardware: Option<([ghi::DescriptorSetHandle; 2], ghi::ShadingRateSupport)>,
	pipelines: Pipelines<3>,
}

/// The `ShadingRateStages` struct holds one frame's two variable rate shading stages, recorded at either side of
/// material evaluation.
pub(super) struct ShadingRateStages {
	pub(super) rate: ComputeStage<2>,
	/// The conversion of the tile rates to the device's rate image, recorded right after `rate`; `None` when the
	/// device shades from none.
	pub(super) hardware: Option<ComputeStage<2>>,
	/// `None` under `deferred`, which shades every pixel.
	pub(super) fill: Option<ComputeStage<2>>,
}

impl ShadingRatePass {
	/// Creates the stages' sets: the rate set reads `visibility`, `depth`, the previous frame's `lit` and `depth`, and
	/// `previous_clip_transforms` from the transform store, and writes `targets`; the fill set copies within `filled`.
	/// With `fills` false, as under `deferred` material evaluation, whose `Lit` takes no storage writes, the fill set
	/// stays empty and no fill runs.
	pub(super) fn new(
		context: &mut ghi::implementation::Context,
		pipeline_manager: &PipelineManagerClient,
		scene_descriptor_set: ghi::DescriptorSetHandle,
		targets: ShadingRateTargets,
		visibility: ghi::BaseImageHandle,
		depth: ghi::ImageHandle,
		previous_clip_transforms: ghi::BufferHandle<[ghi::pod::Mat4f]>,
		filled: FilledImages,
		velocity: TargetId,
		fills: bool,
	) -> Self {
		let parameters = context.build_buffer(super::frame_buffer("Shading Rate Parameters"));
		let rate_set = set_layouts::create_set(context, set_layouts::SHADING_RATE, "Shading Rate Descriptor Set", |set| {
			[
				set.buffer("shading_rate_parameters", parameters),
				set.image("rates", targets.rates),
				set.image("visibility", visibility),
				set.texture("depth", depth),
				set.texture_with_frame("previous_lit", filled.lit, -1),
				set.texture_with_frame("previous_depth", depth, -1),
				set.buffer("previous_clip_transforms", previous_clip_transforms),
			]
		});
		let fill_layout = set_layouts::layout(set_layouts::SHADING_RATE_FILL);
		let fill_set = fill_layout.create_set(context, "Shading Rate Fill Descriptor Set");
		let fill = fill_layout.binder(fill_set);
		if fills {
			context.write(&[
				fill.image("lit_map", filled.lit),
				fill.image("velocity_map", filled.velocity),
			fill.image("reactive_map", filled.reactive),
			]);
			// A project without SSGI or subsurface scattering leaves their copies out of the fill shader, and their images.
			if let Some(diffuse_radiance) = filled.diffuse_radiance {
				context.write(&[fill.image("diffuse_radiance_map", diffuse_radiance)]);
			}
			if let Some(subsurface) = filled.subsurface {
				context.write(&[
					fill.image("subsurface_diffuse", subsurface.diffuse),
					fill.image("subsurface_shape", subsurface.shape),
					fill.image("subsurface_albedo", subsurface.albedo),
				]);
			}
		}
		let hardware = targets.hardware.map(|hardware| {
			let set = set_layouts::create_set(
				context,
				set_layouts::SHADING_RATE_HARDWARE,
				"Hardware Shading Rate Descriptor Set",
				|set| [set.image("hardware_rates", hardware.image)],
			);
			([rate_set, set], hardware.support)
		});
		Self {
			rate_sets: [scene_descriptor_set, rate_set],
			fill_sets: [rate_set, fill_set],
			parameters,
			velocity,
			fills,
			hardware,
			pipelines: Pipelines::request(pipeline_manager, SHADING_RATE_PIPELINES),
		}
	}

	/// Uploads this frame's constants and returns the rate and fill stages, or `None` while a pipeline is still
	/// compiling, which holds the frame back.
	///
	/// `history` holds the previous frame, or is `None` when there's none, which shades every tile at full rate. The
	/// transform store runs every frame under variable rate shading, so a frame with history has its transforms too.
	/// `exposure` is this frame's exposure scale.
	pub(super) fn prepare(
		&self,
		frame: &mut ghi::implementation::Frame,
		pipeline_manager: &PipelineManagerClient,
		sink: &Sink,
		history: Option<SinkHistory>,
		exposure: f32,
		settings: ShadingRateSettings,
	) -> Option<ShadingRateStages> {
		let [rate, fill, hardware] = self.pipelines.resolve(pipeline_manager)?;
		let frame_index = frame.key().frame_index() as u32;
		*frame.map(self.parameters) = shading_rate_parameters(
			sink,
			history,
			exposure,
			settings,
			frame_index,
			sink.reads(self.velocity),
			self.hardware.map(|(_, support)| support),
		);
		let extent = sink.render_extent();
		Some(ShadingRateStages {
			// One workgroup per tile, partial edge tiles included.
			rate: ComputeStage {
				label: "Shading Rate",
				pipeline: rate,
				descriptor_sets: self.rate_sets,
				extent,
				workgroup: Extent::new(TILE, TILE, 1),
			},
			// One thread per device tile, partial tiles included.
			hardware: self.hardware.map(|(descriptor_sets, support)| ComputeStage {
				label: "Hardware Shading Rate",
				pipeline: hardware,
				descriptor_sets,
				extent: Extent::rectangle(
					extent.width().div_ceil(support.tile_size),
					extent.height().div_ceil(support.tile_size),
				),
				workgroup: Extent::new(TILE, TILE, 1),
			}),
			fill: self.fills.then_some(ComputeStage {
				label: "Shading Rate Fill",
				pipeline: fill,
				descriptor_sets: self.fill_sets,
				extent,
				workgroup: Extent::new(TILE, TILE, 1),
			}),
		})
	}
}

/// Builds the rate and fill stages' constants for `sink` in frame `frame_index`. `copies_motion` says whether an
/// enabled pass reads `Velocity` this frame, and `hardware` how the device's rate image is sized and encoded, when
/// there's one.
fn shading_rate_parameters(
	sink: &Sink,
	history: Option<SinkHistory>,
	exposure: f32,
	settings: ShadingRateSettings,
	frame_index: u32,
	copies_motion: bool,
	hardware: Option<ghi::ShadingRateSupport>,
) -> ShadingRateParameters {
	let previous = history.map_or(sink.view(), |history| history.view);
	let (numerator, denominator_offset) = previous.depth_unprojection();
	// The lens blur bounds are in output pixels; the stage measures in render pixels.
	let render_scale = sink.render_extent().width() as f32 / sink.extent().width().max(1) as f32;
	let [bias, scale] = sink.circle_of_confusion();
	let lens_blur = sink.lens_blur();
	let [low, high] = lens_blur.unwrap_or_default();
	// The motion blur pass reaches its radius to either end of a blur, in output pixels.
	let [shutter_fraction, max_radius] = sink.motion_blur().unwrap_or_default();
	let coverage = coverage_tiles(sink.coverage(), sink.render_extent());
	ShadingRateParameters {
		world_from_clip: math::inverse(sink.jittered_view().view_projection()).into(),
		previous_view_projection: previous.view_projection().into(),
		jitter: sink.jitter(),
		previous_depth_unproject: [numerator, denominator_offset],
		circle_of_confusion: [bias * render_scale, scale * render_scale],
		lens_blur_bounds: [low * render_scale, high * render_scale],
		motion_blur: [shutter_fraction, 2.0 * max_radius * render_scale],
		sensitivity: settings.sensitivity,
		environment_luminance: settings.environment_luminance,
		exposure_ratio: history.map_or(1.0, |history| exposure / history.exposure),
		history_valid: history.is_some() as u32,
		previous_transforms_valid: history.is_some() as u32,
		lens_blur: lens_blur.is_some() as u32,
		frame: frame_index,
		copies_motion: copies_motion as u32,
		opaque_count: coverage.opaque_count,
		blurred_count: coverage.blurred_count,
		hardware_tile: hardware.map_or(TILE, |support| support.tile_size),
		hardware_coarsest: hardware.map_or(0, |support| u32::from(support.coarsest_rate)),
		_padding: [0; 2],
		opaque_tiles: coverage.opaque,
		blurred_tiles: coverage.blurred,
	}
}

#[cfg(test)]
mod tests {
	use super::*;

	/// The host record of the stages' constants matches the layer's.
	#[test]
	fn parameters_match_the_layer() {
		set_layouts::assert_strides(&[(
			set_layouts::SHADING_RATE,
			"shading_rate_parameters",
			size_of::<ShadingRateParameters>(),
		)]);
	}

	/// An overlay paints over the tiles wholly inside its whole pixels and blurs every tile its pixels touch, at whole
	/// tiles of the render extent.
	#[test]
	fn coverage_takes_whole_tiles_inward_when_opaque_and_outward_when_blurred() {
		// A 68 × 48 render holds 8 × 6 whole tiles; the last 4 columns have no texel.
		let coverage = ScreenCoverage::default()
			.with_opaque([0.1, 0.1, 0.9, 0.9])
			.with_blurred([0.1, 0.1, 0.9, 0.9])
			.with_opaque([0.0, 0.0, 0.05, 1.0]);
		let tiles = coverage_tiles(&coverage, Extent::rectangle(68, 48));
		// Pixels 7 to 61 across and 5 to 43 down hold tiles 1 to 7 and 1 to 5; the blur's pixels 6 to 62 and 4 to 44
		// touch tiles 0 to 8 and 0 to 6, the last column cut to the 8 whole ones. The thin strip holds no whole tile.
		assert_eq!(tiles.opaque_count, 1);
		assert_eq!(tiles.opaque[0], [1, 1, 7, 5]);
		assert_eq!(tiles.blurred_count, 1);
		assert_eq!(tiles.blurred[0], [0, 0, 8, 6]);
	}
}
