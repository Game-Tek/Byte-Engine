use ghi::{
	context::ContextCreate as _, submission::command_buffer::CommonCommandBufferMode as _, submission::frame::Frame as _,
};
use utils::Extent;

use crate::{
	configuration::{ConfigurationPort, Setting},
	core::Entity,
	rendering::{
		Configured, Sink, field_setting,
		render_pass::{RenderFeature, RenderPass, RenderPassBuilder, RenderPassReturn, simple_compute, simple_tile},
	},
};

const MAX_BLOOM_LEVELS: u32 = 6;

/// Energy-conserving HDR bloom and halation settings passed to [`Bloom::new`].
#[derive(Clone, Copy, Debug)]
pub struct BloomPassSettings {
	/// Fraction (`0.0..=1.0`) of each pixel's light moved into the glow tail (energy-conserving).
	pub scatter: f32,
	/// Distance falloff power `p` (`~1 / d^p`; `2.0` reaches farthest, `3.0` stays tight).
	pub tail_exponent: f32,
	/// Per-channel RGB halation fraction (`0.0..=1.0 - scatter`); e.g. `[0.02, 0.006, 0.0]` for red-orange film fringe.
	pub halation: [f32; 3],
	/// Per-channel halo radius as a fraction of sink height (mapped to matching pyramid levels).
	pub halation_radius: [f32; 3],
	/// Post-exposure linear brightness ceiling (`4096.0` = 12 stops above white) preventing extreme speculars from hazing the frame.
	pub max_brightness: f32,
	/// Width of each upsample blur in texels of the level being blurred. Larger values spread the glow further.
	pub radius: f32,
	/// Pyramid depth, from `1` to `6`. Each level halves the resolution and doubles the glow's reach.
	pub levels: u32,
	/// If `true`, Karis-weights each pixel of 2×2 blocks to suppress bright-cluster flicker; `false` uses 1 bilinear tap (`render.bloom.pixel-weights`).
	pub pixel_weights: bool,
}

impl Default for BloomPassSettings {
	fn default() -> Self {
		Self {
			scatter: 0.06,
			tail_exponent: 2.0,
			halation: [0.0; 3],
			halation_radius: [0.005; 3],
			max_brightness: 4096.0,
			radius: 1.0,
			levels: 6,
			pixel_weights: false,
		}
	}
}

impl BloomPassSettings {
	fn resolved_level_count(self) -> usize {
		self.levels.clamp(1, MAX_BLOOM_LEVELS) as usize
	}

	/// The runtime settings, named inside the feature's configuration port.
	pub(crate) const SETTINGS: &'static [Setting<Self>] = &[field_setting!("pixel-weights", bool, pixel_weights)];
}

/// Feature sharing [`BloomPassSettings`] across every sink's [`BloomPass`].
pub struct Bloom {
	configured: Configured<BloomPassSettings>,
	dirty: bool,
}

impl Bloom {
	/// Creates the feature at `settings` with runtime updates from `configuration` (`levels` is fixed at pass creation).
	pub fn new(settings: BloomPassSettings, configuration: ConfigurationPort) -> Self {
		Self {
			configured: Configured::new(configuration, BloomPassSettings::SETTINGS, settings),
			dirty: false,
		}
	}

	/// Returns the settings every pass draws with this frame.
	pub fn settings(&self) -> BloomPassSettings {
		self.configured.settings()
	}
}

impl RenderFeature for Bloom {
	type Pass = BloomPass;

	fn name(&self) -> &'static str {
		"bloom"
	}

	fn create_pass(&mut self, builder: &mut RenderPassBuilder) -> BloomPass {
		BloomPass::new(builder, self.configured.settings())
	}

	fn update(&mut self) {
		self.dirty |= self.configured.drain();
	}

	fn take_scene_dirty(&mut self) -> crate::rendering::render_pass::SceneDirty {
		if std::mem::take(&mut self.dirty) {
			crate::rendering::render_pass::SceneDirty::Full
		} else {
			crate::rendering::render_pass::SceneDirty::None
		}
	}
}

/// Uniform layout matching `BloomParameters` shared by bloom and [`crate::rendering::render_passes::camera_effects::lens_flare::LensFlarePass`].
#[repr(C)]
#[derive(Clone, Copy, bytemuck::Pod, bytemuck::Zeroable)]
pub(crate) struct BloomShaderData {
	/// `[threshold, soft_knee, composite_strength, max_brightness]` (bloom uses only ceiling; lens flare uses threshold/strength).
	pub(crate) prefilter: [f32; 4],
	/// Upsample radius in `x`; the other lanes are unused.
	pub(crate) filter: [f32; 4],
	/// A climb's per-channel weight for its same-resolution level, its share of the glow.
	pub(crate) same_weight: [f32; 4],
	/// Per-channel weight for blurred lower levels (`1.0`, or coarsest weight on the deepest climb).
	pub(crate) low_weight: [f32; 4],
	/// The share of each channel's light the composite moves into the glow, the sum of every level's weight.
	pub(crate) scatter: [f32; 4],
}

impl BloomShaderData {
	/// Builds shader data for climbing `level` of `level_count` (level 0 is shared by prefilter and composite).
	fn climb(settings: BloomPassSettings, weights: &LevelWeights, level: usize, level_count: usize) -> Self {
		let low = if level_count == 1 {
			// A one-level pyramid has nothing below its top, and the composite reads a stand-in there.
			[0.0; 3]
		} else if level == level_count - 2 {
			weights[level_count - 1]
		} else {
			[1.0; 3]
		};
		let scatter = weights[..level_count].iter().fold([0.0; 3], |sum, weight| {
			[sum[0] + weight[0], sum[1] + weight[1], sum[2] + weight[2]]
		});
		let rgb = |color: [f32; 3]| [color[0], color[1], color[2], 0.0];
		Self {
			prefilter: [0.0, 0.0, 0.0, settings.max_brightness.max(0.0)],
			filter: [settings.radius.max(0.0), 0.0, 0.0, 0.0],
			same_weight: rgb(weights[level]),
			low_weight: rgb(low),
			scatter: rgb(scatter),
		}
	}
}

/// Each pyramid level's per-channel share of the glow.
type LevelWeights = [[f32; 3]; MAX_BLOOM_LEVELS as usize];

impl BloomPassSettings {
	/// Per-level RGB weights combining geometric scatter tail (`2^(2-p)`) and per-channel halation bump centered on `halation_radius * sink_height`.
	fn level_weights(self, level_count: usize, sink_height: u32) -> LevelWeights {
		let scatter = self.scatter.clamp(0.0, 1.0);
		let ratio = 2f32.powf(2.0 - self.tail_exponent);
		let tail_sum: f32 = (0..level_count).map(|level| ratio.powi(level as i32)).sum();
		let last_level = (level_count - 1) as f32;
		let mut weights = [[0.0; 3]; MAX_BLOOM_LEVELS as usize];
		for channel in 0..3 {
			let halation = self.halation[channel].clamp(0.0, 1.0 - scatter);
			// Clamp center inside `[0, last_level]` so at least one level sits within 0.5 levels and `halo_sum > 0`.
			let radius = self.halation_radius[channel] * sink_height as f32;
			let center = (radius / 2.0).max(f32::MIN_POSITIVE).log2().clamp(0.0, last_level);
			let halo = |level: usize| (-2.0 * (level as f32 - center).powi(2)).exp();
			let halo_sum: f32 = (0..level_count).map(halo).sum();
			for (level, weight) in weights[..level_count].iter_mut().enumerate() {
				weight[channel] = scatter * ratio.powi(level as i32) / tail_sum + halation * halo(level) / halo_sum;
			}
		}
		weights
	}
}

/// The render-graph target holding the finished half-resolution bloom pyramid that [`BloomCompositePass`] blends onto `main`.
pub(crate) const BLOOM_PYRAMID_TARGET: &str = "Bloom Pyramid";

/// Builds the energy-conserving half-res HDR bloom/halation pyramid into `BLOOM_PYRAMID_TARGET` using Jimenez's 13-tap prefilter and tent upsamples.
/// Leaves `main` untouched so [`BloomCompositePass`] fuses into the post-processing tile pass.
pub struct BloomPass {
	/// One buffer per climb, indexed by the level it builds. The prefilter reads level `0`'s.
	parameters: Vec<ghi::BufferHandle<BloomShaderData>>,
	/// The prefilter that weighs each pixel of a block, and the one that reads each block with one bilinear tap.
	extract_passes: [simple_tile::Pass; 2],
	downsample_passes: Vec<simple_compute::Pass>,
	upsample_passes: Vec<simple_compute::Pass>,
	/// The number of pyramid levels, each a render target the renderer sizes with the sink.
	level_count: usize,
	/// The GPU counters of the extract, downsample, and upsample stages, reported as `stage.bloom-<stage>`.
	counters: [ghi::CounterHandle; 3],
	/// Cached height-dependent pyramid weights, recomputed only when the sink height changes.
	cached_weights: Option<(u32, LevelWeights)>,
}

impl Entity for BloomPass {}

impl BloomPass {
	/// Creates the bloom pyramid pass targeting `BLOOM_PYRAMID_TARGET` without replacing `main`.
	// Keep the paired downsample and upsample resource graph together so level indices remain symmetric.
	#[allow(clippy::too_many_lines)]
	pub fn new(render_pass_builder: &mut RenderPassBuilder, settings: BloomPassSettings) -> Self {
		let source = render_pass_builder.read_from("main");

		let level_count = settings.resolved_level_count();
		// The prefilter writes the first downsample level as a tile output and compute dispatches write the rest.
		let output_uses = simple_tile::output_uses(render_pass_builder.context());
		// Each pyramid level halves the previous one, starting at half the sink resolution.
		let mut pyramid_target = |name, level: usize, write_uses: ghi::Uses| -> ghi::BaseImageHandle {
			render_pass_builder
				.create_scaled_render_target(
					ghi::resources::image::Builder::new(crate::rendering::SCENE_COLOR_FORMAT, ghi::Uses::Image | write_uses)
						.name(name),
					level_divisor(level),
				)
				.into()
		};
		let downsample_images = [
			"Bloom Downsample 0",
			"Bloom Downsample 1",
			"Bloom Downsample 2",
			"Bloom Downsample 3",
			"Bloom Downsample 4",
			"Bloom Downsample 5",
		][..level_count]
			.iter()
			.enumerate()
			.map(|(level, name)| pyramid_target(name, level, if level == 0 { output_uses } else { ghi::Uses::Storage }))
			.collect::<Vec<_>>();
		// Every level below coarsest climbs into its own target; a 1-level pyramid still weights level 0 into `BLOOM_PYRAMID_TARGET`.
		let upsample_count = level_count.saturating_sub(1).max(1);
		let upsample_images = [
			BLOOM_PYRAMID_TARGET,
			"Bloom Upsample 1",
			"Bloom Upsample 2",
			"Bloom Upsample 3",
			"Bloom Upsample 4",
		][..upsample_count]
			.iter()
			.enumerate()
			.map(|(level, name)| pyramid_target(name, level, ghi::Uses::Storage))
			.collect::<Vec<_>>();
		// The image that holds a level's finished glow: the coarsest level as downsampled, the others as climbed.
		let finished = |level: usize| {
			if level == level_count - 1 {
				downsample_images[level]
			} else {
				upsample_images[level]
			}
		};

		// Every level but the coarsest is climbed, and a one-level pyramid still weights its top.
		let parameters = (0..upsample_count)
			.map(|_| render_pass_builder.create_parameters("Bloom Parameters"))
			.collect::<Vec<_>>();
		let sampler = render_pass_builder
			.context()
			.build_sampler(ghi::resources::sampler::Builder::new());

		let pyramid_formats = [crate::rendering::SCENE_COLOR_FORMAT];
		let extract_pipelines = [
			("Bloom Extract Pixels", "byte_engine/rendering/bloom/extract-pixels.pipeline"),
			("Bloom Extract", "byte_engine/rendering/bloom/extract.pipeline"),
		]
		.map(|(label, pipeline)| render_pass_builder.tile_pipeline(label, pipeline, &pyramid_formats));
		let downsample_pipeline =
			render_pass_builder.compute_pipeline("Bloom Downsample", "byte_engine/rendering/bloom/downsample.pipeline");
		let upsample_pipeline =
			render_pass_builder.compute_pipeline("Bloom Upsample", "byte_engine/rendering/bloom/upsample.pipeline");

		let extract_passes = extract_pipelines.map(|pipeline| {
			pipeline.bind(
				"Bloom Extract Descriptor Set",
				&[
					simple_tile::Resource::combined_image_sampler("source_texture", source, sampler, ghi::Layouts::Read),
					simple_tile::Resource::buffer("bloom_parameters", parameters[0]),
				],
				&[simple_tile::Output::new("result", downsample_images[0])],
			)
		});

		let downsample_passes = (1..level_count)
			.map(|index| {
				downsample_pipeline.bind(
					"Bloom Downsample Descriptor Set",
					&[
						simple_compute::Resource::combined_image_sampler(
							"source_texture",
							downsample_images[index - 1],
							sampler,
							ghi::Layouts::Read,
						),
						simple_compute::Resource::image("result_texture", downsample_images[index]),
					],
				)
			})
			.collect::<Vec<_>>();

		let upsample_passes = (0..upsample_count)
			.rev()
			.map(|level| {
				// A one-level pyramid has nothing below level 0; its climb weights `low_resolution_texture` by zero.
				let below = if level + 1 < level_count {
					finished(level + 1)
				} else {
					downsample_images[0]
				};
				upsample_pipeline.bind(
					"Bloom Upsample Descriptor Set",
					&[
						simple_compute::Resource::combined_image_sampler(
							"low_resolution_texture",
							below,
							sampler,
							ghi::Layouts::Read,
						),
						simple_compute::Resource::combined_image_sampler(
							"high_resolution_texture",
							downsample_images[level],
							sampler,
							ghi::Layouts::Read,
						),
						simple_compute::Resource::image("result_texture", upsample_images[level]),
						simple_compute::Resource::buffer("bloom_parameters", parameters[level]),
					],
				)
			})
			.collect::<Vec<_>>();

		let counters =
			["bloom-extract", "bloom-downsample", "bloom-upsample"].map(|name| render_pass_builder.create_gpu_counter(name));

		Self {
			parameters,
			extract_passes,
			downsample_passes,
			upsample_passes,
			level_count,
			counters,
			cached_weights: None,
		}
	}

	/// Uploads per-climb weights for `sink_height` (halation radius scales with sink height).
	fn write_parameters(&mut self, frame: &mut ghi::implementation::Frame, settings: BloomPassSettings, sink_height: u32) {
		let weights = match self.cached_weights {
			Some((height, weights)) if height == sink_height => weights,
			_ => {
				let weights = settings.level_weights(self.level_count, sink_height);
				self.cached_weights = Some((sink_height, weights));
				weights
			}
		};
		for (level, parameters) in self.parameters.iter().enumerate() {
			*frame.map(*parameters) = BloomShaderData::climb(settings, &weights, level, self.level_count);
		}
	}
}

impl RenderPass<Bloom> for BloomPass {
	fn prepare<'a>(
		&mut self,
		feature: &mut Bloom,
		frame: &mut ghi::implementation::Frame,
		sink: &Sink,
		frame_allocator: &'a bumpalo::Bump,
	) -> Option<RenderPassReturn<'a>> {
		let settings = feature.settings();
		if settings.scatter <= 0.0 {
			return None;
		}
		let extract_pass = self.extract_passes[usize::from(!settings.pixel_weights)].ready(frame)?;
		let downsample_passes = simple_compute::ready_all(&mut self.downsample_passes, frame, frame_allocator)?;
		let upsample_passes = simple_compute::ready_all(&mut self.upsample_passes, frame, frame_allocator)?;
		let extent = sink.extent();

		self.write_parameters(frame, settings, extent.height());

		let upsample_count = self.level_count.saturating_sub(1).max(1);
		let [extract_counter, downsample_counter, upsample_counter] = self.counters;

		Some(crate::rendering::render_pass::allocate_render_command(
			frame_allocator,
			move |command_buffer| {
				command_buffer.region(
					|label| label.write_str("Bloom"),
					|command_buffer| {
						// The tile pass runs over its output's extent, and the compute dispatches over one lane per texel.
						command_buffer.counter(extract_counter, |command_buffer| {
							extract_pass.record(command_buffer, bloom_extent(extent, 0))
						});

						// A one-level pyramid records no downsample, so its counter stays unwritten.
						if !downsample_passes.is_empty() {
							command_buffer.counter(downsample_counter, |command_buffer| {
								for (index, pass) in downsample_passes.iter().enumerate() {
									pass.record(command_buffer, bloom_extent(extent, index + 1));
								}
							});
						}

						command_buffer.counter(upsample_counter, |command_buffer| {
							for (level, pass) in (0..upsample_count).rev().zip(upsample_passes.iter()) {
								pass.record(command_buffer, bloom_extent(extent, level));
							}
						});
					},
				);
			},
		))
	}
}

/// Fusible pixel-step feature blending `BLOOM_PYRAMID_TARGET` onto `main` in the post-processing tile pass.
pub struct BloomComposite {
	pub settings: BloomPassSettings,
}

impl RenderFeature for BloomComposite {
	type Pass = BloomCompositePass;

	fn name(&self) -> &'static str {
		"bloom"
	}

	fn create_pass(&mut self, builder: &mut RenderPassBuilder) -> BloomCompositePass {
		BloomCompositePass::new(builder, self.settings)
	}
}

/// [`crate::rendering::render_pass::pixel_steps::PixelStep`] blending `BLOOM_PYRAMID_TARGET` onto `main`.
pub struct BloomCompositePass {
	settings: BloomPassSettings,
	level_count: usize,
	resources: [simple_tile::Resource; 2],
	parameters: ghi::BufferHandle<BloomShaderData>,
	/// Cached height-dependent shader data, recomputed only when the sink height changes.
	cached: Option<(u32, BloomShaderData)>,
}

impl Entity for BloomCompositePass {}

impl BloomCompositePass {
	/// The step's own pipeline, which fusions name it by.
	pub const PIPELINE: &'static str = "byte_engine/rendering/bloom/blend.pipeline";

	/// Creates the bloom composite step reading `BLOOM_PYRAMID_TARGET`.
	pub fn new(render_pass_builder: &mut RenderPassBuilder, settings: BloomPassSettings) -> Self {
		let pyramid = render_pass_builder.read_from(BLOOM_PYRAMID_TARGET);
		let parameters = render_pass_builder.create_parameters("Bloom Composite Parameters");
		let sampler = render_pass_builder
			.context()
			.build_sampler(ghi::resources::sampler::Builder::new());
		Self {
			settings,
			level_count: settings.resolved_level_count(),
			resources: [
				simple_tile::Resource::combined_image_sampler("bloom_texture", pyramid, sampler, ghi::Layouts::Read),
				simple_tile::Resource::buffer("bloom_parameters", parameters),
			],
			parameters,
			cached: None,
		}
	}
}

impl crate::rendering::render_pass::pixel_steps::PixelStep<BloomComposite> for BloomCompositePass {
	fn output(&self) -> &'static str {
		"Bloom Output"
	}

	fn resources(&self) -> &[simple_tile::Resource] {
		&self.resources
	}

	fn prepare(&mut self, _feature: &mut BloomComposite, frame: &mut ghi::implementation::Frame, sink: &Sink) -> bool {
		if self.settings.scatter <= 0.0 {
			return false;
		}
		let height = sink.extent().height();
		let data = match self.cached {
			Some((cached_height, data)) if cached_height == height => data,
			_ => {
				let weights = self.settings.level_weights(self.level_count, height);
				let data = BloomShaderData::climb(self.settings, &weights, 0, self.level_count);
				self.cached = Some((height, data));
				data
			}
		};
		*frame.map(self.parameters) = data;
		true
	}
}

/// Returns the resolution divisor of a pyramid level: level 0 is half the sink resolution.
fn level_divisor(level: usize) -> u32 {
	2 << level
}

/// Returns the extent of a pyramid level, matching the size the renderer gives its render target.
fn bloom_extent(extent: Extent, level: usize) -> Extent {
	extent.scaled_down(level_divisor(level))
}

#[cfg(test)]
mod tests {
	use besl::vm::{Buffer, DescriptorBindings, ExecutableProgram, Place, Texture, Value};

	use super::*;
	use crate::rendering::shaders::shader_vm_test::{
		PIXEL_TILE, assert_rgba_close, compile_source, empty_image, rgba, run_at, run_pixel, tile_config, tile_lanes,
		tiles,
	};

	const BLOOM_EXTRACT_PIXELS_BESL: &str = include_str!("../../../../assets/rendering/bloom/extract-pixels.besl");
	const BLOOM_EXTRACT_BESL: &str = include_str!("../../../../assets/rendering/bloom/extract.besl");
	const BLOOM_DOWNSAMPLE_BESL: &str = include_str!("../../../../assets/rendering/bloom/downsample.besl");
	const BLOOM_UPSAMPLE_BESL: &str = include_str!("../../../../assets/rendering/bloom/upsample.besl");
	const BLOOM_COMPOSITE_BESL: &str = include_str!("../../../../assets/rendering/bloom/composite.besl");
	const BLOOM_UPSAMPLE_COMPOSITE_BESL: &str =
		include_str!("../../../../assets/rendering/bloom/upsample-composite.besl");

	const NO_CEILING: f32 = 65504.0;
	const UNWEIGHTED: ([f32; 3], [f32; 3]) = ([1.0; 3], [1.0; 3]);
	const EXTRACT_TILE: (u32, u32) = (16, 8);
	const UPSAMPLE_COMPOSITE_TILE: (u32, u32) = (32, 16);

	fn rgb(value: [f32; 4]) -> [f32; 3] {
		[value[0], value[1], value[2]]
	}

	fn read_image(image: &Texture, size: u32) -> Vec<[f32; 4]> {
		(0..size * size)
			.map(|i| rgba(image, [i % size, i / size]))
			.collect()
	}

	fn write_params(program: &ExecutableProgram, fields: &[(&str, [f32; 4])]) -> Buffer {
		let mut parameters = program.buffer("bloom_parameters");
		for &(field, value) in fields {
			parameters
				.write(Place::from(field).at(0), Value::Vec4F(value))
				.expect("write bloom_parameters");
		}
		parameters
	}

	fn run_tile(
		program: &ExecutableProgram,
		descriptors: &mut DescriptorBindings<'_>,
		position: [u32; 2],
		(tile, width): (u32, u32),
		extent: [u32; 2],
	) {
		program
			.run_workgroup(descriptors, &tile_config(position, tile, extent), &tile_lanes(position, width))
			.expect("run bloom tile");
	}

	fn extract(source_texels: &[[f32; 4]; 4], threshold: f32, soft_knee: f32, max_brightness: f32) -> [f32; 4] {
		let program = compile_source(BLOOM_EXTRACT_PIXELS_BESL);
		let mut parameters = write_params(&program, &[("prefilter", [threshold, soft_knee, 0.0, max_brightness])]);
		let mut source = Texture::from_texels(2, 2, source_texels);
		let mut result = empty_image(1, 1);
		let mut descriptors = program.bindings();
		descriptors.bind_texture("source_texture", &mut source);
		descriptors.bind_output_image(0, &mut result);
		descriptors.bind_buffer("bloom_parameters", &mut parameters);
		run_tile(&program, &mut descriptors, [0, 0], EXTRACT_TILE, [1, 1]);
		rgba(&result, [0, 0])
	}

	fn extract_image(size: u32, source_texels: &[[f32; 4]], pixel_weights: bool) -> Texture {
		let program = compile_source(if pixel_weights {
			BLOOM_EXTRACT_PIXELS_BESL
		} else {
			BLOOM_EXTRACT_BESL
		});
		let mut parameters = write_params(&program, &[("prefilter", [0.0, 0.0, 0.0, NO_CEILING])]);
		let mut source = Texture::from_texels(size, size, source_texels);
		let extent = [size / 2, size / 2];
		let mut result = empty_image(extent[0], extent[1]);
		for position in tiles(EXTRACT_TILE.0, extent) {
			let mut descriptors = program.bindings();
			descriptors.bind_texture("source_texture", &mut source);
			descriptors.bind_output_image(0, &mut result);
			descriptors.bind_buffer("bloom_parameters", &mut parameters);
			run_tile(&program, &mut descriptors, position, EXTRACT_TILE, extent);
		}
		result
	}

	fn downsample_image(size: u32, texels: &[[f32; 4]]) -> Vec<[f32; 4]> {
		let program = compile_source(BLOOM_DOWNSAMPLE_BESL);
		let mut source = Texture::from_texels(size, size, texels);
		let half = size / 2;
		let mut result = empty_image(half, half);
		for index in 0..half * half {
			let mut descriptors = program.bindings();
			descriptors.bind_texture("source_texture", &mut source);
			descriptors.bind_image("result_texture", &mut result);
			run_at(&program, &mut descriptors, [index % half, index / half]);
		}
		read_image(&result, half)
	}

	fn upsample(
		low_size: u32,
		low_texels: &[[f32; 4]],
		high_size: u32,
		high_texels: &[[f32; 4]],
		radius: f32,
		(same_weight, low_weight): ([f32; 3], [f32; 3]),
	) -> Vec<[f32; 4]> {
		let program = compile_source(BLOOM_UPSAMPLE_BESL);
		let mut parameters = write_params(
			&program,
			&[
				("filter", [radius, 0.0, 0.0, 0.0]),
				("same_weight", [same_weight[0], same_weight[1], same_weight[2], 0.0]),
				("low_weight", [low_weight[0], low_weight[1], low_weight[2], 0.0]),
			],
		);
		let mut low = Texture::from_texels(low_size, low_size, low_texels);
		let mut high = Texture::from_texels(high_size, high_size, high_texels);
		let mut result = empty_image(high_size, high_size);
		for index in 0..high_size * high_size {
			let mut descriptors = program.bindings();
			descriptors.bind_texture("low_resolution_texture", &mut low);
			descriptors.bind_texture("high_resolution_texture", &mut high);
			descriptors.bind_image("result_texture", &mut result);
			descriptors.bind_buffer("bloom_parameters", &mut parameters);
			run_at(&program, &mut descriptors, [index % high_size, index / high_size]);
		}
		read_image(&result, high_size)
	}

	fn composite(scene_color: [f32; 4], bloom_color: [f32; 4], intensity: f32) -> [f32; 4] {
		let program = compile_source(BLOOM_COMPOSITE_BESL);
		let mut scene = Texture::from_texels(1, 1, &[scene_color]);
		let mut bloom = Texture::from_texels(1, 1, &[bloom_color]);
		let mut result = empty_image(1, 1);
		let mut parameters = write_params(&program, &[("prefilter", [0.0, 0.0, intensity, 0.0])]);
		let mut descriptors = program.bindings();
		descriptors.bind_texture("scene_texture", &mut scene);
		descriptors.bind_texture("bloom_texture", &mut bloom);
		descriptors.bind_output_image(0, &mut result);
		descriptors.bind_buffer("bloom_parameters", &mut parameters);
		run_pixel(&program, &mut descriptors, [0, 0], PIXEL_TILE, [1, 1]);
		rgba(&result, [0, 0])
	}

	fn upsample_composite(
		size: u32,
		scene_texels: &[[f32; 4]],
		low_texels: &[[f32; 4]],
		high_texels: &[[f32; 4]],
		data: BloomShaderData,
	) -> Texture {
		let program = compile_source(BLOOM_UPSAMPLE_COMPOSITE_BESL);
		let mut parameters = write_params(
			&program,
			&[
				("prefilter", data.prefilter),
				("filter", data.filter),
				("same_weight", data.same_weight),
				("low_weight", data.low_weight),
				("scatter", data.scatter),
			],
		);
		let mut scene = Texture::from_texels(size, size, scene_texels);
		let mut low = Texture::from_texels(size / 4, size / 4, low_texels);
		let mut high = Texture::from_texels(size / 2, size / 2, high_texels);
		let mut result = empty_image(size, size);
		for position in tiles(UPSAMPLE_COMPOSITE_TILE.0, [size, size]) {
			let mut descriptors = program.bindings();
			descriptors.bind_texture("low_resolution_texture", &mut low);
			descriptors.bind_texture("high_resolution_texture", &mut high);
			descriptors.bind_texture("scene_texture", &mut scene);
			descriptors.bind_output_image(0, &mut result);
			descriptors.bind_buffer("bloom_parameters", &mut parameters);
			run_tile(&program, &mut descriptors, position, UPSAMPLE_COMPOSITE_TILE, [size, size]);
		}
		result
	}

	fn settings(scatter: f32, tail_exponent: f32, halation: [f32; 3], halation_radius: [f32; 3]) -> BloomPassSettings {
		BloomPassSettings {
			scatter,
			tail_exponent,
			halation,
			halation_radius,
			max_brightness: NO_CEILING,
			..BloomPassSettings::default()
		}
	}

	fn climbs(settings: BloomPassSettings, levels: usize, height: u32) -> Vec<BloomShaderData> {
		let weights = settings.level_weights(levels, height);
		(0..levels.saturating_sub(1).max(1))
			.map(|level| BloomShaderData::climb(settings, &weights, level, levels))
			.collect()
	}

	fn composite_data(scatter: f32, levels: usize) -> BloomShaderData {
		climbs(settings(scatter, 2.5, [0.0; 3], [0.005; 3]), levels, 64)[0]
	}

	fn bloom(size: u32, scene: &[[f32; 4]], settings: BloomPassSettings, levels: usize) -> Texture {
		let data = climbs(settings, levels, size);
		let level_size = |level: usize| size / level_divisor(level);

		let mut downsampled = vec![read_image(
			&extract_image(size, scene, settings.pixel_weights),
			level_size(0),
		)];
		for level in 1..levels {
			downsampled.push(downsample_image(level_size(level - 1), &downsampled[level - 1]));
		}
		let mut finished = downsampled[levels - 1].clone();
		for level in (1..levels.saturating_sub(1)).rev() {
			let weights = (rgb(data[level].same_weight), rgb(data[level].low_weight));
			finished = upsample(
				level_size(level + 1),
				&finished,
				level_size(level),
				&downsampled[level],
				1.0,
				weights,
			);
		}
		let below_top = if levels == 1 { downsampled[0].clone() } else { finished };
		upsample_composite(size, scene, &below_top, &downsampled[0], data[0])
	}

	/// Clamp-addressed bilinear sample at continuous texel coordinates.
	fn bilinear(texels: &[[f32; 4]], size: u32, x: f32, y: f32) -> [f32; 3] {
		let texel = |col: f32, row: f32| {
			let clamp = |c: f32| c.clamp(0.0, (size - 1) as f32) as u32;
			texels[(clamp(row) * size + clamp(col)) as usize]
		};
		let (left, top) = (x.floor(), y.floor());
		let (fx, fy) = (x - left, y - top);
		std::array::from_fn(|ch| {
			let upper = texel(left, top)[ch] * (1.0 - fx) + texel(left + 1.0, top)[ch] * fx;
			let lower = texel(left, top + 1.0)[ch] * (1.0 - fx) + texel(left + 1.0, top + 1.0)[ch] * fx;
			upper * (1.0 - fy) + lower * fy
		})
	}

	fn varied_texels(count: u32, seed: f32) -> Vec<[f32; 4]> {
		(0..count)
			.map(|i| {
				let v = i as f32 * 0.37 + seed;
				[v.sin().abs() * 3.0, v.cos().abs() * 2.0, (v * 0.5).sin().abs(), 1.0]
			})
			.collect()
	}

	fn lone_texel_scene(size: u32, background: f32, texel: [u32; 2], color: [f32; 3]) -> Vec<[f32; 4]> {
		(0..size * size)
			.map(|i| {
				if [i % size, i / size] == texel {
					[color[0], color[1], color[2], 1.0]
				} else {
					[background, background, background, 1.0]
				}
			})
			.collect()
	}

	fn highlight_scene(size: u32, background: f32, highlight: f32) -> Vec<[f32; 4]> {
		let block = size / 2 - 4..size / 2 + 4;
		(0..size * size)
			.map(|i| {
				let v = if block.contains(&(i % size)) && block.contains(&(i / size)) {
					highlight
				} else {
					background
				};
				[v, v, v, 1.0]
			})
			.collect()
	}

	#[test]
	fn extract_is_symmetric_and_shift_invariant_across_tiles() {
		const SIZE: u32 = 48;
		for pixel_weights in [true, false] {
			let glow_around = |block: u32| -> Vec<[f32; 4]> {
				let texels: Vec<_> = (0..SIZE * SIZE)
					.map(|i| {
						if (i % SIZE / 2, i / SIZE / 2) == (block, block) {
							[8.0, 4.0, 2.0, 1.0]
						} else {
							[0.5, 0.25, 0.125, 1.0]
						}
					})
					.collect();
				let result = extract_image(SIZE, &texels, pixel_weights);
				(0..25)
					.map(|i| rgba(&result, [block + i % 5 - 2, block + i / 5 - 2]))
					.collect()
			};

			let reference = glow_around(5);
			for i in 0..25 {
				let (x, y) = (i % 5, i / 5);
				for mirrored in [(4 - x) + y * 5, x + (4 - y) * 5, y + x * 5] {
					assert_rgba_close(reference[mirrored], reference[i], 1e-6);
				}
			}
			// Blocks straddling 2x2 lane boundaries and the tile edge at texel 16.
			for block in [6, 7, 14, 15, 16, 17] {
				for (actual, expected) in glow_around(block).into_iter().zip(&reference) {
					assert_rgba_close(actual, *expected, 1e-6);
				}
			}
		}
	}

	#[test]
	fn extract_applies_threshold_soft_knee_and_ceiling() {
		for (source, threshold, knee, ceiling, expected) in [
			([0.25, 0.2, 0.1, 0.25], 1.0, 0.5, NO_CEILING, [0.0, 0.0, 0.0, 1.0]),
			([2.0, 1.0, 0.5, 0.25], 1.0, 0.5, NO_CEILING, [1.0, 0.5, 0.25, 1.0]),
			([100.0, 100.0, 100.0, 1.0], 0.0, 0.0, 64.0, [64.0, 64.0, 64.0, 1.0]),
		] {
			assert_rgba_close(extract(&[source; 4], threshold, knee, ceiling), expected, 1e-3);
		}
	}

	#[test]
	fn extract_suppresses_fireflies_preserves_uniform_and_sanitizes_non_finite() {
		let uniform = vec![[0.25, 0.5, 0.75, 1.0]; 32 * 32];
		for pixel_weights in [true, false] {
			for color in [[1024.0, 1024.0, 1024.0], [0.0, 0.0, 65504.0]] {
				let result = extract_image(32, &lone_texel_scene(32, 0.0, [17, 14], color), pixel_weights);
				for coord in [[8, 7], [9, 7], [8, 6], [7, 7]] {
					let glow = rgba(&result, coord);
					assert!(glow.iter().take(3).all(|c| *c < 0.5), "{pixel_weights} {coord:?}: {glow:?}");
				}
			}
			assert_rgba_close(
				rgba(&extract_image(32, &uniform, pixel_weights), [5, 9]),
				[0.25, 0.5, 0.75, 1.0],
				1e-3,
			);
			for bad in [f32::INFINITY, f32::NAN] {
				let result = extract_image(32, &lone_texel_scene(32, 1.0, [16, 16], [bad; 3]), pixel_weights);
				for coord in [[7, 7], [8, 8], [9, 9]] {
					let glow = rgba(&result, coord);
					assert!(glow.iter().all(|c| c.is_finite()), "{pixel_weights} {bad} {coord:?}: {glow:?}");
				}
			}
		}
	}

	#[test]
	fn downsample_preserves_block_energy() {
		let uniform = [[0.25, 0.5, 0.75, 1.0]; 4];
		let firefly = [
			[4.0, 4.0, 4.0, 1.0],
			[0.0, 0.0, 0.0, 1.0],
			[0.0, 0.0, 0.0, 1.0],
			[0.0, 0.0, 0.0, 1.0],
		];

		assert_rgba_close(downsample_image(2, &uniform)[0], [0.25, 0.5, 0.75, 1.0], 1e-5);
		assert_rgba_close(downsample_image(2, &firefly)[0], [1.0, 1.0, 1.0, 1.0], 1e-5);
	}

	#[test]
	fn upsample_matches_bilinear_tent_with_per_channel_weights() {
		const LOW_SIZE: u32 = 5;
		const HIGH_SIZE: u32 = 10;
		const TENT: [f32; 3] = [0.25, 0.5, 0.25];
		let low = varied_texels(LOW_SIZE * LOW_SIZE, 1.0);
		let high = varied_texels(HIGH_SIZE * HIGH_SIZE, 2.0);

		for (radius, (same_w, low_w)) in [0.0, 0.3, 0.5, 0.75, 1.0, 1.5, 2.0]
			.into_iter()
			.zip([UNWEIGHTED, ([1.0, 0.5, 0.0], [1.0, 0.5, 2.0])].into_iter().cycle())
		{
			let climbed = upsample(LOW_SIZE, &low, HIGH_SIZE, &high, radius, (same_w, low_w));
			let scale = LOW_SIZE as f32 / HIGH_SIZE as f32;
			for (i, actual) in climbed.into_iter().enumerate() {
				let (x, y) = ((i as u32 % HIGH_SIZE) as f32, (i as u32 / HIGH_SIZE) as f32);
				let (cx, cy) = ((x + 0.5) * scale - 0.5, (y + 0.5) * scale - 0.5);
				let mut expected = std::array::from_fn(|ch| if ch == 3 { 1.0 } else { high[i][ch] * same_w[ch] });
				for (row, rw) in TENT.iter().enumerate() {
					for (col, cw) in TENT.iter().enumerate() {
						let tap = bilinear(&low, LOW_SIZE, cx + (col as f32 - 1.0) * radius, cy + (row as f32 - 1.0) * radius);
						for ch in 0..3 {
							expected[ch] += tap[ch] * rw * cw * low_w[ch];
						}
					}
				}
				assert_rgba_close(actual, expected, 1e-5);
			}
		}
	}

	#[test]
	fn composite_adds_bloom_and_saturates_at_f16_max() {
		let scene = [0.2, 0.3, 0.4, 0.6];
		let bloom = [0.5, 0.25, 0.125, 0.0];

		for (s, b, intensity, expected) in [
			(scene, bloom, 0.0, scene),
			(scene, bloom, 2.0, [1.2, 0.8, 0.65, 1.0]),
			(
				[65504.0, 1.0, 1.0, 1.0],
				[100.0, 100.0, 100.0, 0.0],
				1.0,
				[65504.0, 101.0, 101.0, 1.0],
			),
		] {
			assert_rgba_close(composite(s, b, intensity), expected, 1e-2);
		}
	}

	#[test]
	fn fused_upsample_composite_matches_separate_passes() {
		for size in [64, 39] {
			let scene = varied_texels(size * size, 0.0);
			let low = varied_texels((size / 4) * (size / 4), 1.0);
			let high = varied_texels((size / 2) * (size / 2), 2.0);
			let data = climbs(settings(0.25, 2.5, [0.1, 0.05, 0.0], [0.02; 3]), 3, size)[0];

			let fused = upsample_composite(size, &scene, &low, &high, data);
			let top_size = size / 2;
			let top = upsample(size / 4, &low, top_size, &high, 1.0, (rgb(data.same_weight), rgb(data.low_weight)));
			let scale = top_size as f32 / size as f32;
			for i in 0..size * size {
				let coord = [i % size, i / size];
				let glow = bilinear(&top, top_size, (coord[0] as f32 + 0.5) * scale - 0.5, (coord[1] as f32 + 0.5) * scale - 0.5);
				let orig = scene[i as usize];
				let expected = std::array::from_fn(|ch| {
					if ch == 3 {
						1.0
					} else {
						orig[ch] * (1.0 - data.scatter[ch]) + glow[ch]
					}
				});
				// Fused pass stages top level in f16 workgroup memory.
				assert_rgba_close(rgba(&fused, coord), expected, 1e-3);
			}
		}
	}

	#[test]
	fn fused_upsample_composite_handles_one_level_passthrough_and_overflow() {
		let scene = [[0.2, 0.3, 0.4, 0.6]; 16 * 16];
		let low = [[9.0, 9.0, 9.0, 1.0]; 4 * 4];
		let high = [[0.5, 0.25, 0.125, 1.0]; 8 * 8];

		let one_level = upsample_composite(16, &scene, &low, &high, composite_data(0.5, 1));
		let passthrough = upsample_composite(16, &scene, &low, &high, composite_data(0.0, 3));
		let overflowed = upsample_composite(
			16,
			&[[f32::INFINITY, 1.0, 1.0, 1.0]; 16 * 16],
			&[[0.0, 0.0, 0.0, 1.0]; 4 * 4],
			&[[100.0, 100.0, 100.0, 1.0]; 8 * 8],
			composite_data(0.5, 1),
		);

		assert_rgba_close(rgba(&one_level, [7, 9]), [0.35, 0.275, 0.2625, 1.0], 1e-6);
		assert_rgba_close(rgba(&passthrough, [7, 9]), [0.2, 0.3, 0.4, 0.6], 1e-6);
		assert_rgba_close(rgba(&overflowed, [3, 12]), [65504.0, 50.5, 50.5, 1.0], 1e-2);
	}

	#[test]
	fn full_bloom_chain_preserves_uniform_field() {
		const SIZE: u32 = 64;
		let scene = vec![[0.5, 2.0, 30.0, 1.0]; (SIZE * SIZE) as usize];

		for cfg in [
			settings(0.04, 2.5, [0.0; 3], [0.005; 3]),
			settings(1.0, 2.0, [0.0; 3], [0.005; 3]),
			settings(0.5, 3.0, [0.3, 0.1, 0.0], [0.1, 0.05, 0.2]),
		] {
			let result = bloom(SIZE, &scene, cfg, 4);
			for coord in [[0, 0], [17, 40], [63, 63]] {
				assert_rgba_close(rgba(&result, coord), [0.5, 2.0, 30.0, 1.0], 1e-2);
			}
		}
	}

	#[test]
	fn full_bloom_spreads_highlight_into_monotonic_tail_shaped_by_exponent() {
		const SIZE: u32 = 64;
		let result = bloom(
			SIZE,
			&highlight_scene(SIZE, 0.01, 8.0),
			settings(0.1, 2.5, [0.0; 3], [0.005; 3]),
			4,
		);
		assert!(rgba(&result, [32, 32])[0] < 8.0);
		let tail = [38, 42, 48, 56].map(|x| rgba(&result, [x, 32])[0]);
		assert!(tail[0] > 0.01 && tail.windows(2).all(|p| p[0] > p[1] && p[1] > 0.01 * 0.9), "{tail:?}");

		let scene = highlight_scene(SIZE, 0.0, 8.0);
		let wide = bloom(SIZE, &scene, settings(0.1, 2.0, [0.0; 3], [0.005; 3]), 4);
		let tight = bloom(SIZE, &scene, settings(0.1, 3.0, [0.0; 3], [0.005; 3]), 4);
		assert!(rgba(&tight, [36, 32])[0] > rgba(&wide, [36, 32])[0]);
		assert!(rgba(&tight, [60, 32])[0] < rgba(&wide, [60, 32])[0]);
	}

	#[test]
	fn full_bloom_halation_isolates_channels_and_radii() {
		const SIZE: u32 = 64;
		let result = bloom(
			SIZE,
			&highlight_scene(SIZE, 0.01, 8.0),
			settings(0.0, 2.0, [0.2, 0.0, 0.0], [0.125; 3]),
			4,
		);
		let fringe = rgba(&result, [40, 32]);
		assert!(fringe[0] > 0.01 * 1.5, "{fringe:?}");
		assert_rgba_close([fringe[1], fringe[2], 0.0, 1.0], [0.01, 0.01, 0.0, 1.0], 1e-6);

		let scene = highlight_scene(SIZE, 0.0, 8.0);
		let result = bloom(SIZE, &scene, settings(0.0, 2.0, [0.2, 0.2, 0.0], [0.25, 0.03125, 0.0]), 4);
		let (near, far) = (rgba(&result, [37, 32]), rgba(&result, [52, 32]));
		assert!(near[1] > near[0], "{near:?}");
		assert!(far[0] > far[1], "{far:?}");
	}
}
