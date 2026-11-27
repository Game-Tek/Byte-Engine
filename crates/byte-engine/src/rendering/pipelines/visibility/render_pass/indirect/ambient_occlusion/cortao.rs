//! Circular occluder ray-traced ambient occlusion (CORTAO) and its bent normal, evaluated at half resolution from the
//! linear depth pyramid.
//!
//! It is one of the techniques [`super`] runs; the shared denoise and upscale read what it writes.
//! A prepass packs each pixel's depth and normal into one integer image with a mip chain, and the trace turns a few
//! samples of it into circular occluders, looks up which of 16 hemisphere rays each one blocks, and counts the rays
//! left open. Select it with `render.ambient-occlusion.technique`, and build it into a project's shaders with
//! `render.cortao.enabled`.
//!
//! The technique, its constants, and its lookup tables are ported from Daniel Isheden's CORTAO reference
//! implementation, version 1.0.3; see `THIRD_PARTY_NOTICES.md`. `docs/develop/rendering/visibility/ambient-occlusion.mdx`
//! lists where this port departs from it.

use ghi::context::ContextCreate as _;
use ghi::submission::frame::Frame as _;
use utils::Extent;

use super::super::super::min_depth_pyramid::{MinDepthPyramidPass, ScreenViewData, screen_view_data};
use super::super::super::{ComputeStage, Pipelines};
use super::{AMBIENT_OCCLUSION_RESOLUTION_DIVISOR, AmbientOcclusionTargets};
use crate::configuration::{Accepts, Read, Setting};
use crate::rendering::shaders::lookup_textures::create_lookup_texture;
use crate::rendering::pipelines::visibility::materials::features::CORTAO_PIPELINES;
use crate::rendering::pipelines::visibility::layout::set_layouts;
use crate::rendering::{PipelineManagerClient, Sink};

/// The hemisphere rays the trace counts, one bit each in a texel of the occluder table.
const RAY_COUNT: usize = 16;
/// The side of the occluder table's direction square, and its number of radius slices: the reference's table for up
/// to 32 samples.
const OCCLUDER_DIRECTIONS: usize = 24;
const OCCLUDER_RADII: usize = 16;
/// The side of the bent normal table, which holds one texel for each of the `2^16` sets of blocked rays.
const BENT_NORMAL_SIDE: usize = 256;

/// The fewest samples the technique holds up with: with fewer, occluders reach their largest size and lose occlusion.
const MIN_SAMPLES: u32 = 4;
/// The most samples the parameters hold a table entry for; more add little.
const MAX_SAMPLES: u32 = 32;

/// The levels of the packed image the prepass writes, one for each level descriptor of `layouts/cortao_prepass.besl`.
/// The trace reads level `log2` of its screen radius in texels, less 4: a radius of a fifth of a half-resolution 4K
/// screen reaches level 4.
const PACKED_MIP_COUNT: u32 = 5;
/// The smallest side the packed image takes, so its last level exists however small the sink is.
const MIN_PACKED_SIDE: u32 = 1 << (PACKED_MIP_COUNT - 1);

// The reference implementation's defaults, which it advises against tuning. `cortao.besl` holds those of its occluder
// heuristics.
/// The largest screen radius the trace samples, as a share of the screen height.
const MAX_SCREEN_RADIUS_HEIGHT_RATIO: f32 = 0.2;
/// The bias of the packed image's level the trace reads. A lower one is steadier and slower.
const MIP_BIAS: f32 = -4.0;
/// How strongly the sample spiral crowds toward the pixel.
const SAMPLE_SKEW: f64 = 3.5;

/// The seed of a sink that isn't jittered, whose noise holds still instead of crawling.
const STILL_SEED: u32 = 0x9E37_79B9;

/// The `CortaoSettings` struct defines the runtime quality and world-space search controls for CORTAO.
#[derive(Clone, Copy, Debug, PartialEq)]
pub(crate) struct CortaoSettings {
	/// Whether the project built CORTAO into its shaders, which is decided once, at startup.
	pub(crate) built_in: bool,
	/// The world-space radius occluders are searched within.
	pub(crate) radius: f32,
	/// The depth samples each pixel turns into occluders.
	pub(crate) samples: u32,
}

impl CortaoSettings {
	/// Creates the default controls of a renderer that built CORTAO in when `built_in`.
	pub(crate) fn new(built_in: bool) -> Self {
		Self {
			built_in,
			radius: 1.0,
			// At 16 samples the trace costs about what GTAO's default evaluation does, and leaves a third less grain
			// than at 8 on a sink no temporal pass averages.
			samples: 16,
		}
	}

	/// The runtime settings, named inside the `render.cortao.` port.
	///
	/// Whether CORTAO is built in is decided once, at startup. Its startup value, which every port receives, is
	/// accepted as it is; any other value is not set.
	pub(crate) const SETTINGS: &'static [Setting<Self>] = &[
		Setting {
			name: "enabled",
			accepts: Accepts::Bool,
			value: |settings| Read::Bool(settings.built_in),
			apply: |settings, read| {
				super::super::super::keep_built_in(
					read,
					settings.built_in,
					["CORTAO", "CORTAO"],
					"render.ambient-occlusion.technique",
					"render.cortao.enabled",
				)
				.map(|()| settings)
			},
		},
		Setting {
			name: "radius",
			accepts: Accepts::Number { min: 0.0 },
			value: |settings| Read::Number(f64::from(settings.radius)),
			apply: |settings, read| {
				let radius = read.number();
				Ok(Self {
					radius: radius as f32,
					..settings
				})
			},
		},
		Setting {
			name: "samples",
			accepts: Accepts::Whole {
				min: MIN_SAMPLES,
				max: MAX_SAMPLES,
				step: 1,
			},
			value: |settings| Read::Whole(settings.samples),
			apply: |settings, read| {
				let samples = read.whole();
				Ok(Self { samples, ..settings })
			},
		},
	];
}

/// Returns the direction of hemisphere ray `index` around the +z axis: a golden-angle spiral whose rays each cover the
/// same share of the hemisphere's projected area, so counting open rays weights light by the cosine.
fn ray_direction(index: usize) -> [f64; 3] {
	let angle = index as f64 * GOLDEN_ANGLE;
	let radius = ((index as f64 + 0.5) / RAY_COUNT as f64).sqrt();
	let (x, y) = (angle.cos() * radius, angle.sin() * radius);
	[x, y, (1.0 - x * x - y * y).sqrt()]
}

/// The angle between consecutive points of a spiral that never lines its points up: π (3 − √5).
const GOLDEN_ANGLE: f64 = 2.399_963_229_728_653_3;

/// Builds the occluder table: for each occluder direction and radius, the rays the occluder blocks, one bit per ray.
///
/// The table is `OCCLUDER_DIRECTIONS` square by `OCCLUDER_RADII` deep, slice after slice in rows. A texel's x and y
/// hold the occluder's direction in the rays' tangent space as a sphere map, and its slice the occluder's radius,
/// from 0 to √2, as a chord on the unit sphere. A ray is blocked when it lies within the occluder's angular size.
/// Every slice also sets each ray's bit in the texel nearest that ray, so a small occluder dead ahead of a ray never
/// falls between texels.
pub(crate) fn occluder_lookup_table() -> Vec<u16> {
	let rays: [[f64; 3]; RAY_COUNT] = std::array::from_fn(ray_direction);
	let dot = |a: [f64; 3], b: [f64; 3]| a[0] * b[0] + a[1] * b[1] + a[2] * b[2];
	let max_radius = std::f64::consts::SQRT_2;
	let mut table = vec![0u16; OCCLUDER_DIRECTIONS * OCCLUDER_DIRECTIONS * OCCLUDER_RADII];

	let (slices, _) = table.as_chunks_mut::<{ OCCLUDER_DIRECTIONS * OCCLUDER_DIRECTIONS }>();
	for (slice_index, slice) in slices.iter_mut().enumerate() {
		let radius = max_radius * (slice_index as f64 + 0.5) / OCCLUDER_RADII as f64;
		let occluder_cosine = 1.0 - radius * radius * 0.5;
		// The texel whose direction is nearest each ray, and that direction's cosine with the ray.
		let mut nearest = [(usize::MAX, -1.0f64); RAY_COUNT];
		for (texel_index, texel) in slice.iter_mut().enumerate() {
			let (x, y) = (texel_index % OCCLUDER_DIRECTIONS, texel_index / OCCLUDER_DIRECTIONS);
			let direction = decode_sphere_map(
				(x as f64 + 0.5) / OCCLUDER_DIRECTIONS as f64,
				(y as f64 + 0.5) / OCCLUDER_DIRECTIONS as f64,
			);
			// The sphere map has no direction for straight down, which the trace never looks up.
			if direction[2] == -1.0 {
				continue;
			}
			for (ray_index, ray) in rays.iter().enumerate() {
				let cosine = dot(direction, *ray);
				if cosine > nearest[ray_index].1 {
					nearest[ray_index] = (texel_index, cosine);
				}
				if cosine > occluder_cosine {
					*texel |= 1 << ray_index;
				}
			}
		}
		for (ray_index, (texel_index, _)) in nearest.into_iter().enumerate() {
			slice[texel_index] |= 1 << ray_index;
		}
	}
	table
}

/// Returns the direction a sphere-map texel at `(x, y)` in `[0, 1]²` holds: the map covers the whole sphere but the
/// one direction straight down.
fn decode_sphere_map(x: f64, y: f64) -> [f64; 3] {
	let (ex, ey) = (x * 2.0 - 1.0, y * 2.0 - 1.0);
	let z = (1.0 - ex * ex - ey * ey).max(0.0);
	let scale = 2.0 * z.sqrt();
	[ex * scale, ey * scale, z * 2.0 - 1.0]
}

/// Builds the bent normal table: for each set of blocked rays, the mean direction of the rays left open, in the rays'
/// tangent space.
///
/// The table is `BENT_NORMAL_SIDE` square, with the set's low byte along x and its high byte along y. A texel holds
/// the direction's x and y as signed normalized bytes; its z is never negative, so the shader rebuilds it. With every
/// ray blocked no direction is left, and the texel holds the surface normal.
pub(crate) fn bent_normal_lookup_table() -> Vec<u8> {
	let rays: [[f64; 3]; RAY_COUNT] = std::array::from_fn(ray_direction);
	let mut table = Vec::with_capacity(BENT_NORMAL_SIDE * BENT_NORMAL_SIDE * 2);
	for blocked in 0..(1u32 << RAY_COUNT) {
		let mut sum = [0.0f64; 3];
		for (ray_index, ray) in rays.iter().enumerate() {
			if blocked & (1 << ray_index) == 0 {
				for (total, component) in sum.iter_mut().zip(ray) {
					*total += component;
				}
			}
		}
		let length = (sum[0] * sum[0] + sum[1] * sum[1] + sum[2] * sum[2]).sqrt();
		let [x, y] = if length > 0.0 {
			[sum[0] / length, sum[1] / length]
		} else {
			[0.0, 0.0]
		};
		table.extend([x, y].map(|component| (component * 127.0).round() as i8 as u8));
	}
	table
}

/// One sample of the spiral the trace takes around a pixel, as the trace reads it: two `vec4f` members.
type SampleEntry = [[f32; 4]; 2];

/// Builds the per-sample constants of a spiral of `count` samples, which the trace would otherwise compute per pixel.
///
/// Sample `i` lies along golden angle `i`, at a radius the trace dithers between an inner and an outer one, as shares
/// of the search circle's radius; the radii crowd toward the pixel. An entry holds the inner point, the step from it
/// to the outer point, the square root of the share of the circle's area the sample stands for, which scales its
/// occluder, and the level offset `log2` of its outer radius. Entries past `count` are zero.
fn sample_table(count: u32) -> [SampleEntry; MAX_SAMPLES as usize] {
	let mut table = [[[0.0f32; 4]; 2]; MAX_SAMPLES as usize];
	for (index, entry) in table.iter_mut().take(count as usize).enumerate() {
		let angle = index as f64 * GOLDEN_ANGLE;
		let radius = |index: f64| (index / f64::from(count)).powf(SAMPLE_SKEW * 0.5);
		let (inner, outer) = (radius(index as f64), radius(index as f64 + 1.0));
		let (cosine, sine) = (angle.cos(), angle.sin());
		let weight = (outer * outer - inner * inner).sqrt();
		*entry = [
			[cosine * inner, sine * inner, cosine * (outer - inner), sine * (outer - inner)].map(|value| value as f32),
			[weight as f32, outer.log2() as f32, 0.0, 0.0],
		];
	}
	table
}

/// The constants both CORTAO stages read, as the shaders' `CortaoParameters` lays them out.
#[repr(C)]
#[derive(Clone, Copy, Debug, PartialEq, bytemuck::Pod, bytemuck::Zeroable)]
pub(crate) struct CortaoShaderParameters {
	/// Turns a texture coordinate into a view ray: `ray = uv * xy + zw`, for a position `(ray * depth, -depth)`.
	pub(crate) unproject: [f32; 4],
	/// Turns a view position back into a texture coordinate, as the truncated projection the trace multiplies sample
	/// offsets through.
	pub(crate) project: [f32; 4],
	/// The world-space search radius.
	pub(crate) radius: f32,
	/// The share of a pixel's depth its search radius can't exceed, which holds the screen radius under its limit.
	pub(crate) max_radius_per_depth: f32,
	/// `log2` of the texels a unit of apparent radius spans, plus the level bias.
	pub(crate) mip_bias: f32,
	/// The share of a pixel's depth its position moves along its normal, against occluding itself.
	pub(crate) normal_bias: f32,
	pub(crate) sample_count: u32,
	/// A new random word each frame the sink is jittered, and a constant otherwise.
	pub(crate) random_seed: u32,
	pub(crate) padding: [u32; 2],
	pub(crate) samples: [SampleEntry; MAX_SAMPLES as usize],
}

/// Derives the stages' constants for a sink whose half-resolution camera constants are `view`, over `extent`.
///
/// CORTAO works in a view space whose z axis points at the camera, so depth is `-z`; `view` looks down positive z,
/// and the shaders flip z where they cross between the two.
pub(crate) fn cortao_shader_parameters(
	view: ScreenViewData,
	extent: Extent,
	settings: CortaoSettings,
	seed: u32,
) -> CortaoShaderParameters {
	let (width, height) = (extent.width() as f32, extent.height() as f32);
	let [mul_x, mul_y] = view.pixel_to_ray_mul;
	let [add_x, add_y] = view.pixel_to_ray_add;
	// A texture coordinate is a texel center's index plus a half, over the extent.
	let unproject = [width * mul_x, height * mul_y, add_x - 0.5 * mul_x, add_y - 0.5 * mul_y];
	let project = [
		1.0 / unproject[0],
		1.0 / unproject[1],
		unproject[2] / unproject[0],
		unproject[3] / unproject[1],
	];
	// The apparent radius, at unit depth, of a circle that spans the largest screen radius.
	let max_apparent_radius = MAX_SCREEN_RADIUS_HEIGHT_RATIO * height / view.projection_pixels_y;
	let samples = settings.samples.clamp(MIN_SAMPLES, MAX_SAMPLES);
	CortaoShaderParameters {
		unproject,
		project,
		radius: settings.radius,
		max_radius_per_depth: max_apparent_radius / (max_apparent_radius * max_apparent_radius + 1.0).sqrt(),
		mip_bias: view.projection_pixels_y.log2() + MIP_BIAS,
		// Half a texel's width at unit depth, times √2 for its diagonal.
		normal_bias: mul_x * 0.5 * std::f32::consts::SQRT_2,
		sample_count: samples,
		random_seed: seed,
		padding: [0; 2],
		samples: sample_table(samples),
	}
}

/// Returns the random word the stages dither with in frame `frame_index` of `sink`.
///
/// While the sink is jittered, temporal antialiasing blends the frames, so the word changes every frame and the blend
/// averages the noise out. Otherwise it holds still, so the grain doesn't crawl. This is the rule
/// [`crate::rendering::shaders::lookup_textures::blue_noise_slice`] follows.
fn random_seed(sink: &Sink, frame_index: u64) -> u32 {
	if !sink.is_jittered() {
		return STILL_SEED;
	}
	// MurmurHash3's 32-bit finalizer, which spreads consecutive frame indices over every bit of the word.
	let mut word = frame_index as u32 ^ (frame_index >> 32) as u32;
	word ^= word >> 16;
	word = word.wrapping_mul(0x85EB_CA6B);
	word ^= word >> 13;
	word = word.wrapping_mul(0xC2B2_AE35);
	word ^ (word >> 16)
}

/// The `CortaoTables` struct holds the two lookup textures every sink's trace reads, so the visibility pipeline
/// manager builds them once.
#[derive(Clone, Copy)]
pub(crate) struct CortaoTables {
	/// The rays each occluder direction and radius blocks; see [`occluder_lookup_table`].
	occluders: ghi::ImageHandle,
	/// The mean open direction of each set of blocked rays; see [`bent_normal_lookup_table`].
	bent_normals: ghi::ImageHandle,
}

impl CortaoTables {
	/// Builds both tables and uploads them through `queue`. Next, pass them to [`CortaoPass::new`] for each sink.
	pub(crate) fn new(context: &mut ghi::implementation::Context, queue: ghi::QueueHandle) -> Self {
		let occluders = create_lookup_texture(
			context,
			queue,
			ghi::resources::image::Builder::new(ghi::Formats::U16, ghi::Uses::Image)
				.name("CORTAO Occluder Table")
				.extent(Extent::new(
					OCCLUDER_DIRECTIONS as u32,
					OCCLUDER_DIRECTIONS as u32,
					OCCLUDER_RADII as u32,
				)),
			bytemuck::cast_slice(&occluder_lookup_table()),
		);
		let bent_normals = create_lookup_texture(
			context,
			queue,
			ghi::resources::image::Builder::new(ghi::Formats::RG8SNORM, ghi::Uses::Image)
				.name("CORTAO Bent Normal Table")
				.extent(Extent::square(BENT_NORMAL_SIDE as u32)),
			&bent_normal_lookup_table(),
		);
		Self { occluders, bent_normals }
	}
}

/// The `CortaoPass` struct evaluates ambient occlusion and its bent normal by tracing hemisphere rays against circular
/// occluders, as one of the techniques the ambient occlusion denoise reads.
pub(in super::super::super) struct CortaoPass {
	/// The set that holds the screen view constants and the depth pyramid, which the prepass rebuilds normals from.
	screen_trace_descriptor_set: ghi::DescriptorSetHandle,
	prepass_descriptor_set: ghi::DescriptorSetHandle,
	trace_descriptor_set: ghi::DescriptorSetHandle,
	/// The prepass and trace pipelines.
	pipelines: Pipelines<2>,
	parameters: ghi::BufferHandle<CortaoShaderParameters>,
	/// Each pixel's depth with its normal in the low bits, and coarser levels that each keep one pixel in four.
	packed: ghi::ImageHandle,
	/// Each pixel's normal at full precision, which orients its hemisphere.
	normals: ghi::ImageHandle,
}

impl CortaoPass {
	/// Returns this pass's compiled pipelines, or `None` while one is still compiling, which holds the frame back.
	pub(in super::super::super) fn pipelines(
		&self,
		pipeline_manager: &crate::rendering::PipelineManagerClient,
	) -> Option<[ghi::PipelineHandle; 2]> {
		self.pipelines.resolve(pipeline_manager)
	}

	/// Creates the packed and normal images, and wires the two stages to write `targets`' raw occlusion and bent
	/// normal, which [`super::create_ambient_occlusion_targets`] creates.
	///
	/// `min_depth_pyramid` must run first. Next, call [`Self::prepare`] each frame CORTAO is the selected technique.
	pub(in super::super::super) fn new(
		context: &mut ghi::implementation::Context,
		pipeline_manager: &PipelineManagerClient,
		min_depth_pyramid: &MinDepthPyramidPass,
		targets: AmbientOcclusionTargets,
		tables: CortaoTables,
	) -> Self {
		let parameters = context.build_buffer(super::super::super::frame_buffer("CORTAO Parameters"));
		// The initial extent keeps every declared level valid before the first sink resize.
		let packed = context.build_image(
			ghi::resources::image::Builder::new(ghi::Formats::U32, ghi::Uses::Storage | ghi::Uses::Image)
				.name("CORTAO Packed Depth")
				.extent(Extent::square(MIN_PACKED_SIDE))
				.mip_levels(PACKED_MIP_COUNT),
		);
		let normals = context.build_image(
			ghi::resources::image::Builder::new(ghi::Formats::RG16SNORM, ghi::Uses::Storage | ghi::Uses::Image)
				.name("CORTAO Normals")
				.extent(Extent::square(MIN_PACKED_SIDE)),
		);
		// A sample past a screen edge reads zero, the packed image's sky, which the trace culls like any sample outside
		// its hemisphere. Integer texels are read unfiltered, from the level nearest the one a sample asks for.
		let packed_sampler = context.build_sampler(
			super::super::super::point_sampler()
				.addressing_mode(ghi::SamplerAddressingModes::Border { integer: true })
				.max_lod((PACKED_MIP_COUNT - 1) as f32),
		);
		let point_sampler = context.build_sampler(super::super::super::point_sampler());

		let prepass_descriptor_set =
			set_layouts::create_set(context, set_layouts::CORTAO_PREPASS, "CORTAO Prepass Descriptor Set", |set| {
				[
					set.buffer("parameters", parameters),
					set.image_mip("level_0", packed, 0),
					set.image_mip("level_1", packed, 1),
					set.image_mip("level_2", packed, 2),
					set.image_mip("level_3", packed, 3),
					set.image_mip("level_4", packed, 4),
					set.image("normal_output", normals),
				]
			});
		let trace_descriptor_set = set_layouts::create_set(context, set_layouts::CORTAO, "CORTAO Descriptor Set", |set| {
			[
				set.buffer("parameters", parameters),
				set.sampled("packed", packed, packed_sampler),
				set.sampled("normals", normals, point_sampler),
				set.texture("occluders", tables.occluders),
				set.sampled("bent_normals", tables.bent_normals, point_sampler),
				set.image("ao_output", targets.raw),
				set.image("bent_normal_output", targets.raw_bent_normal),
			]
		});

		Self {
			screen_trace_descriptor_set: min_depth_pyramid.screen_trace_descriptor_set,
			prepass_descriptor_set,
			trace_descriptor_set,
			pipelines: Pipelines::request(pipeline_manager, CORTAO_PIPELINES),
			parameters,
			packed,
			normals,
		}
	}

	/// Uploads this frame's constants for `settings`, resizes the images to `sink`, and returns the two-stage
	/// recording.
	pub(in super::super::super) fn prepare(
		&self,
		frame: &mut ghi::implementation::Frame,
		sink: &Sink,
		settings: CortaoSettings,
		[prepass, trace]: [ghi::PipelineHandle; 2],
	) -> CortaoStages {
		let extent = sink.extent().scaled_down(AMBIENT_OCCLUSION_RESOLUTION_DIVISOR);
		let seed = random_seed(sink, frame.key().frame_index());
		*frame.map(self.parameters) = cortao_shader_parameters(screen_view_data(sink, extent), extent, settings, seed);
		// A sink a few pixels wide still needs every level; the padding texels read as sky.
		let image_extent = Extent::rectangle(extent.width().max(MIN_PACKED_SIDE), extent.height().max(MIN_PACKED_SIDE));
		frame.resize_image(self.packed.into(), image_extent);
		frame.resize_image(self.normals.into(), image_extent);

		CortaoStages {
			prepass: ComputeStage {
				label: "CORTAO Prepass",
				pipeline: prepass,
				descriptor_sets: [self.screen_trace_descriptor_set, self.prepass_descriptor_set],
				extent,
				workgroup: Extent::new(8, 8, 1),
			},
			trace: ComputeStage {
				label: "CORTAO Trace",
				pipeline: trace,
				descriptor_sets: [self.trace_descriptor_set],
				extent,
				workgroup: Extent::new(16, 16, 1),
			},
		}
	}
}

/// The `CortaoStages` struct holds one frame's two CORTAO dispatches in order, so the visibility pass can record them
/// before the shared denoise.
#[derive(Clone, Copy)]
pub(in super::super::super) struct CortaoStages {
	/// Packs the depth pyramid's first level and the normals rebuilt from it; it reads only the pyramid.
	pub(in super::super::super) prepass: ComputeStage<2>,
	/// Evaluates occlusion and the bent normal from the packed image.
	pub(in super::super::super) trace: ComputeStage<1>,
}

#[cfg(test)]
mod tests {
	use super::*;

	/// Returns the occluder table's slices, from the smallest radius to the largest.
	fn slices(table: &[u16]) -> impl Iterator<Item = &[u16]> {
		table
			.as_chunks::<{ OCCLUDER_DIRECTIONS * OCCLUDER_DIRECTIONS }>()
			.0
			.iter()
			.map(<[u16; OCCLUDER_DIRECTIONS * OCCLUDER_DIRECTIONS]>::as_slice)
	}

	#[test]
	fn every_ray_is_blocked_by_some_occluder_of_every_radius() {
		let table = occluder_lookup_table();

		assert_eq!(table.len(), OCCLUDER_DIRECTIONS * OCCLUDER_DIRECTIONS * OCCLUDER_RADII);
		for (radius, slice) in slices(&table).enumerate() {
			let blocked = slice.iter().fold(0u16, |all, texel| all | texel);
			assert_eq!(
				blocked,
				u16::MAX,
				"an occluder of radius slice {radius} should reach every ray"
			);
		}
	}

	#[test]
	fn a_larger_occluder_blocks_every_ray_a_smaller_one_does() {
		let table = occluder_lookup_table();
		let slices: Vec<&[u16]> = slices(&table).collect();

		for (radius, pair) in slices.windows(2).enumerate() {
			for (texel, (smaller, larger)) in pair[0].iter().zip(pair[1]).enumerate() {
				assert_eq!(
					smaller & !larger,
					0,
					"direction texel {texel} loses rays from radius slice {radius} to the next"
				);
			}
		}
	}

	#[test]
	fn an_occluder_overhead_blocks_more_rays_as_it_grows_and_a_low_one_spares_the_zenith() {
		let table = occluder_lookup_table();
		// The sphere map's center is the direction straight along the normal.
		let overhead = OCCLUDER_DIRECTIONS / 2 * OCCLUDER_DIRECTIONS + OCCLUDER_DIRECTIONS / 2;
		let counts: Vec<u32> = slices(&table).map(|slice| slice[overhead].count_ones()).collect();

		assert_eq!(
			*counts.last().unwrap(),
			RAY_COUNT as u32,
			"the largest covers the hemisphere: {counts:?}"
		);
		// The smallest occluder is narrower than the gap between rays, so it blocks one or two wherever it is.
		let smallest = slices(&table).next().unwrap();
		assert!(smallest.iter().all(|texel| texel.count_ones() <= 2));
		// Ray 0 is the one nearest the normal, and a small occluder at the horizon along +x doesn't reach it.
		let low = OCCLUDER_DIRECTIONS / 2 * OCCLUDER_DIRECTIONS + OCCLUDER_DIRECTIONS * 5 / 6;
		assert_eq!(slices(&table).next().unwrap()[low] & 1, 0);
	}

	/// Returns the tangent-space direction the bent normal table holds for the set of `blocked` rays.
	fn bent_normal(table: &[u8], blocked: u16) -> [f64; 3] {
		let [x, y] = [0, 1].map(|channel| f64::from(table[usize::from(blocked) * 2 + channel] as i8) / 127.0);
		[x, y, (1.0 - x * x - y * y).max(0.0).sqrt()]
	}

	#[test]
	fn the_bent_normal_is_the_surface_normal_when_open_and_leans_away_from_blocked_rays() {
		let table = bent_normal_lookup_table();
		assert_eq!(table.len(), BENT_NORMAL_SIDE * BENT_NORMAL_SIDE * 2);

		// With every ray blocked no direction is left, and the table holds the normal. With none blocked the mean of the
		// spiral's sixteen rays is the normal to within a few hundredths, since the spiral isn't quite symmetric.
		assert_eq!(bent_normal(&table, u16::MAX), [0.0, 0.0, 1.0]);
		let [x, y, z] = bent_normal(&table, 0);
		assert!(x.abs() < 0.06 && y.abs() < 0.06 && z > 0.99, "{x} {y} {z}");

		// Block every ray on the +x side: what is left leans toward -x.
		let rays: [[f64; 3]; RAY_COUNT] = std::array::from_fn(ray_direction);
		let positive_x = (0..RAY_COUNT)
			.filter(|ray| rays[*ray][0] > 0.0)
			.fold(0u16, |set, ray| set | 1 << ray);
		assert!(bent_normal(&table, positive_x)[0] < -0.3);
	}

	#[test]
	fn the_sample_spiral_covers_the_search_circle_once() {
		for count in [4, 8, 16, 32] {
			let table = sample_table(count);
			let samples = &table[..count as usize];

			// A weight is the square root of its sample's share of the circle's area, and the shares fill the circle.
			let area: f32 = samples.iter().map(|[_, [weight, ..]]| weight * weight).sum();
			assert!((area - 1.0).abs() < 1e-5, "{count} samples cover {area} of the circle");
			// The last sample's outer point lies on the circle, at level offset zero.
			let [[inner_x, inner_y, step_x, step_y], [_, mip, ..]] = samples[count as usize - 1];
			let outer = ((inner_x + step_x).powi(2) + (inner_y + step_y).powi(2)).sqrt();
			assert!(
				(outer - 1.0).abs() < 1e-5 && mip.abs() < 1e-5,
				"{count} samples end at {outer}, level {mip}"
			);
			// Every sample nearer the pixel reads a finer level.
			assert!(samples.windows(2).all(|pair| pair[0][1][1] < pair[1][1][1]));
			assert!(table[count as usize..].iter().all(|entry| *entry == [[0.0; 4]; 2]));
		}
	}

	/// The half-resolution camera constants of a 1920x1080 sink with a 90 degree vertical field of view.
	fn view() -> (ScreenViewData, Extent) {
		let extent = Extent::rectangle(960, 540);
		let (width, height) = (960.0f32, 540.0f32);
		let (projection_x, projection_y) = (height / width, 1.0);
		let view = ScreenViewData {
			pixel_to_ray_mul: [2.0 / (width * projection_x), -2.0 / (height * projection_y)],
			pixel_to_ray_add: [(1.0 / width - 1.0) / projection_x, (1.0 - 1.0 / height) / projection_y],
			projection_pixels_y: height * projection_y * 0.5,
			view_z_sign: 1.0,
			depth_unproject_numerator: 0.1,
			depth_unproject_denominator_offset: 0.0,
		};
		(view, extent)
	}

	#[test]
	fn the_startup_flag_keeps_its_value_and_the_tuning_changes() {
		use crate::configuration::{ConfigurationValue, apply_setting};

		let settings = CortaoSettings::new(false);
		let set = |name: &str, value: &str| {
			apply_setting(
				settings,
				CortaoSettings::SETTINGS,
				"",
				name,
				&ConfigurationValue::Text(value.to_string()),
			)
			.map(|(settings, _)| settings)
		};

		// Every port receives the startup value, which changes nothing; another value names what to do instead.
		assert_eq!(set("enabled", "false"), Ok(settings));
		let reason = set("enabled", "true").unwrap_err();
		assert!(
			reason.contains("render.ambient-occlusion.technique") && reason.contains("config.json"),
			"{reason}"
		);
		assert_eq!(set("samples", "24"), Ok(CortaoSettings { samples: 24, ..settings }));
		assert!(set("samples", "3").is_err() && set("samples", "33").is_err());
	}

	#[test]
	fn the_projection_constants_undo_the_unprojection_constants() {
		let (view, extent) = view();
		let parameters = cortao_shader_parameters(view, extent, CortaoSettings::new(true), STILL_SEED);
		let [unproject, project] = [parameters.unproject, parameters.project];

		for uv in [[0.5f32, 0.5], [0.1, 0.9], [1.0, 0.0]] {
			let depth = 7.0f32;
			// The view-space position of the texture coordinate, with depth along -z.
			let ray = [uv[0] * unproject[0] + unproject[2], uv[1] * unproject[1] + unproject[3]];
			let position = [ray[0] * depth, ray[1] * depth, -depth];
			// The truncated projection the trace multiplies through, then its perspective division.
			let projected = [
				project[0] * position[0] + project[2] * position[2],
				project[1] * position[1] + project[3] * position[2],
				-position[2],
			];
			let back = [projected[0] / projected[2], projected[1] / projected[2]];
			assert!(
				(back[0] - uv[0]).abs() < 1e-5 && (back[1] - uv[1]).abs() < 1e-5,
				"{uv:?} came back as {back:?}"
			);
		}
		// The screen's center looks straight down the view axis, and its top edge up.
		assert!((0.5 * unproject[0] + unproject[2]).abs() < 1e-6);
		assert!(unproject[3] > 0.0 && unproject[1] < 0.0);
	}

	#[test]
	fn the_search_radius_is_held_to_a_share_of_the_screen_and_the_level_follows_it() {
		let (view, extent) = view();
		let parameters = cortao_shader_parameters(view, extent, CortaoSettings::new(true), STILL_SEED);

		// With a 90 degree field of view the screen is two units tall at unit depth, so a fifth of its height is an
		// apparent radius of 0.4, which a sphere of radius 0.4 / sqrt(1 + 0.4²) per unit of depth spans.
		assert!((parameters.max_radius_per_depth - 0.4 / (1.0f32 + 0.16).sqrt()).abs() < 1e-5);
		// A unit of apparent radius spans 270 texels, and the level bias takes four levels off.
		assert!((parameters.mip_bias - (270.0f32.log2() - 4.0)).abs() < 1e-5);
		assert_eq!(parameters.sample_count, 16);
	}
}
