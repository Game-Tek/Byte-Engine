//! Positive linear view depth, reduced into a nearest-surface pyramid that screen-space passes share.
//!
//! [`MinDepthPyramidPass`] runs after the opaque visibility layer. Next, [`super::gtao::GtaoPass`], [`super::cortao::CortaoPass`], and [`super::indirect::ssgi::SsgiPass`] read
//! [`MinDepthPyramidPass::min_depth_pyramid`] and [`MinDepthPyramidPass::view_data`].

use ghi::context::{Context as _, ContextCreate as _};
use ghi::submission::frame::Frame as _;
use utils::Extent;

use super::super::materials::features::VisibilityFeatures;
use super::Pipelines;
use crate::rendering::pipelines::visibility::layout::set_layouts;
use crate::rendering::render_pass::RenderPassFunction;
use crate::rendering::shaders::set_layout::SetLayouts;
use crate::rendering::{PipelineManagerClient, Sink};

/// The mips the first pass writes from one read of the depth buffer: half down to one thirty-second of the sink
/// resolution. Nothing reads full-resolution linear depth, so the pyramid starts at half resolution. Ambient occlusion
/// and screen-space global illumination read only these.
pub(super) const MIN_DEPTH_PYRAMID_MIP_COUNT: u32 = 5;

/// The most mips the pyramid holds: the whole chain down to one texel of a sink up to 16,382 pixels wide. A smaller
/// sink's chain is shorter, as [`ghi::resources::image::mip_count`] counts it. Reflection rays skip open space through
/// every mip, so a ray crosses the screen in a few reads.
pub(super) const MAX_MIN_DEPTH_PYRAMID_MIP_COUNT: u32 = 13;

/// The first pass's mips, as `layouts/depth_pyramid.besl` names the image each one is written through.
const REDUCED_DEPTH_NAMES: [&str; MIN_DEPTH_PYRAMID_MIP_COUNT as usize] = [
	"reduced_depth_1",
	"reduced_depth_2",
	"reduced_depth_3",
	"reduced_depth_4",
	"reduced_depth_5",
];

/// The smallest side the pyramid's mip zero may have: each of the first pass's mips halves it, and its last one must keep
/// a texel.
const MIN_PYRAMID_SIDE: u32 = 1 << (MIN_DEPTH_PYRAMID_MIP_COUNT - 1);

/// The extent of the pyramid's mip zero for a sink whose half resolution is `half_extent`.
///
/// Graphics APIs reject an image with more mips than its largest side can halve into, so a sink a few pixels wide, such
/// as an editor preview shrunk to a pixel while it waits for its next subject, would otherwise fail to allocate it. The
/// padding only grows sinks too small to show anything, so what its texels hold doesn't matter.
fn pyramid_extent(half_extent: Extent) -> Extent {
	Extent::rectangle(
		half_extent.width().max(MIN_PYRAMID_SIDE),
		half_extent.height().max(MIN_PYRAMID_SIDE),
	)
}

/// Returns one over the width and height of each mip of the pyramid a sink of `sink_extent` gets, mip zero first, in
/// `x` and `y` of each entry, and half of each in `z` and `w`.
///
/// A ray reads cell `c` at `c * xy + zw`, the cell's center, in one fused multiply-add per axis.
///
/// Reflection rays read the pyramid's cells at these scales, since each mip rounds its halved extent down and its
/// scale is not a power of two of mip zero's.
///
/// Entries past the sink's last mip hold that of a one-texel mip, which no ray reads.
pub(super) fn mip_inverse_extents(sink_extent: Extent) -> [[f32; 4]; MAX_MIN_DEPTH_PYRAMID_MIP_COUNT as usize] {
	let extent = pyramid_extent(sink_extent.scaled_down(2));
	std::array::from_fn(|level| {
		let mip = extent.mip(level as u32);
		let [x, y] = [1.0 / mip.width() as f32, 1.0 / mip.height() as f32];
		[x, y, 0.5 * x, 0.5 * y]
	})
}

/// Returns how many mips the pyramid of a sink of `sink_extent` holds.
pub(super) fn mip_count(sink_extent: Extent) -> u32 {
	ghi::resources::image::mip_count(pyramid_extent(sink_extent.scaled_down(2)), MAX_MIN_DEPTH_PYRAMID_MIP_COUNT)
}

/// The `LevelReduction` enum says how much of one pyramid mip the level pass rebuilds from the mip above it.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum LevelReduction {
	/// The first pass wrote the mip completely.
	Written,
	/// The first pass wrote the mip, but dropped the leftovers of an odd side of some mip above it, which only the
	/// mip's last column and row cover.
	Edges,
	/// The first pass doesn't write the mip.
	Whole,
}

/// Maximum width or height of the source mip entering the single-pass tail (`depth-pyramid-tail.besl`), whose first
/// reduced mip fits in its 64x64 `shared_a` workgroup buffer. Every sink up to 4K (4096x4096) enters at mip four.
const TAIL_MAX_SOURCE_SIDE: u32 = 128;

/// Maximum number of consecutive mips the single-pass tail writes in one dispatch (`level_0`..`level_7`).
const TAIL_MAX_LEVELS: usize = 8;

/// Number of starting mip indices for which [`MinDepthPyramidPass`] pre-builds tail descriptor sets (mips 4..=7,
/// covering every sink up to 16K).
const TAIL_START_MIP_COUNT: usize = 4;

/// Names of the tail's output mip bindings in `layouts/depth_pyramid.besl`.
const TAIL_LEVEL_NAMES: [&str; TAIL_MAX_LEVELS] = [
	"level_0", "level_1", "level_2", "level_3", "level_4", "level_5", "level_6", "level_7",
];

/// Returns how the level pass rebuilds mip `level` of a pyramid whose mip zero is `extent` and that holds `mip_count`
/// mips, mip zero first.
///
/// The first pass reduces inside 16x16 tiles and folds any odd leftover column or row that stays inside the same tile.
/// Only an odd side whose leftover falls in the next workgroup (`side % tile_dim == 1`) needs an edge fixup, and for
/// mip four that fixup is folded into the single-pass tail when the tail starts at mip four.
fn level_reductions(extent: Extent, mip_count: u32) -> impl Iterator<Item = LevelReduction> {
	(0..mip_count).map(move |level| {
		if level >= MIN_DEPTH_PYRAMID_MIP_COUNT {
			return LevelReduction::Whole;
		}
		let crosses_workgroup = (0..level).any(|above| {
			let mip = extent.mip(above);
			let tile = 16u32 >> above;
			mip.width() % tile == 1 || mip.height() % tile == 1
		});
		if crosses_workgroup {
			LevelReduction::Edges
		} else {
			LevelReduction::Written
		}
	})
}

/// Returns the mip index at which the single-pass tail starts (4 for every sink up to 4K, higher only above 4K).
fn tail_source_level(extent: Extent, mip_count: u32) -> u32 {
	let first = MIN_DEPTH_PYRAMID_MIP_COUNT - 1;
	let max_start = (first + TAIL_START_MIP_COUNT as u32 - 1).min(mip_count.saturating_sub(1));
	for level in first..=max_start {
		let mip = extent.mip(level);
		if mip.width() <= TAIL_MAX_SOURCE_SIDE && mip.height() <= TAIL_MAX_SOURCE_SIDE {
			return level;
		}
	}
	max_start
}

/// The `ScreenViewData` struct gives half-resolution screen-space passes compact camera reconstruction constants.
///
/// Shaders rebuild a view-space position from a pixel and its linear depth, and project a view-space position
/// back to a pixel, without a full matrix.
#[repr(C)]
#[derive(Clone, Copy, Debug, Default, PartialEq, bytemuck::Pod, bytemuck::Zeroable)]
pub(crate) struct ScreenViewData {
	pub(crate) pixel_to_ray_mul: [f32; 2],
	pub(crate) pixel_to_ray_add: [f32; 2],
	pub(crate) projection_pixels_y: f32,
	pub(crate) view_z_sign: f32,
	pub(crate) depth_unproject_numerator: f32,
	pub(crate) depth_unproject_denominator_offset: f32,
}

/// Builds pixel-ray and reversed-depth reconstruction constants for one perspective sink.
///
/// The constants follow the view the scene rasterized through, jitter included, because every pass that uses them
/// rebuilds positions from that frame's depth. Built from the view without jitter, each frame's positions would be off
/// by that frame's jitter, and shadows looked up from them would shake.
pub(crate) fn screen_view_data(sink: &Sink, extent: Extent) -> ScreenViewData {
	let view = sink.jittered_view();
	let projection = view.projection();
	let width = extent.width() as f32;
	let height = extent.height() as f32;
	let projection_x = projection[0];
	let projection_y = projection[5];
	// A jittered or sheared projection moves points across the screen by its off-center terms, the third column of
	// its first two rows; a centered one has none.
	let [center_x, center_y] = [projection[2], projection[6]];
	debug_assert!(
		width > 0.0 && height > 0.0 && projection_x > 0.0 && projection_y > 0.0,
		"Screen-space camera constants are invalid. The most likely cause is an empty target or a non-perspective sink."
	);
	let (depth_unproject_numerator, depth_unproject_denominator_offset) = view.depth_unprojection();
	ScreenViewData {
		pixel_to_ray_mul: [2.0 / (width * projection_x), -2.0 / (height * projection_y)],
		pixel_to_ray_add: [
			(1.0 / width - 1.0 - center_x) / projection_x,
			(1.0 - 1.0 / height - center_y) / projection_y,
		],
		projection_pixels_y: height * projection_y * 0.5,
		// Byte Engine perspective views look down positive view-space Z.
		view_z_sign: 1.0,
		depth_unproject_numerator,
		depth_unproject_denominator_offset,
	}
}

/// The `MinDepthPyramidPass` struct owns the min depth pyramid that every half-resolution screen-space pass samples.
///
/// The pyramid is a per-frame image, so temporal passes can also read the previous frame's depth to detect
/// disocclusion.
pub(super) struct MinDepthPyramidPass {
	descriptor_set: ghi::DescriptorSetHandle,
	/// The set that holds [`Self::view_data`], which the ambient occlusion passes bind too.
	pub(super) view_descriptor_set: ghi::DescriptorSetHandle,
	/// The set that holds [`Self::view_data`] and the pyramid as the passes that march screen-space rays read them:
	/// SSGI and the surfel and probe resolves.
	/// Absent when the project builds in no pass that marches screen-space rays.
	screen_trace_descriptor_set: Option<ghi::DescriptorSetHandle>,
	/// The sampler SSGI and the surfel and probe resolves march [`Self::min_depth_pyramid`] through, texel by texel
	/// down to the first pass's last mip, which their passes also read their other images through.
	pub(super) trace_sampler: ghi::SamplerHandle,
	/// For each mip past zero, the set the level pass reduces it from the mip above through. Sets past a sink's last
	/// mip view its last mip and are never dispatched.
	level_descriptor_sets: [ghi::DescriptorSetHandle; MAX_MIN_DEPTH_PYRAMID_MIP_COUNT as usize - 1],
	/// Single-pass tail descriptor sets starting at mips 4..=7, reducing up to eight remaining mips in one dispatch.
	tail_descriptor_sets: [ghi::DescriptorSetHandle; TAIL_START_MIP_COUNT],
	pipelines: Pipelines<3>,
	/// The half-resolution camera constants that match the pyramid's mip zero.
	pub(super) view_data: ghi::BufferHandle<ScreenViewData>,
	/// The pyramid whose mips hold nearest positive linear depth from half resolution down to one texel.
	pub(super) min_depth_pyramid: ghi::ImageHandle,
}

impl MinDepthPyramidPass {
	/// Returns this pass's compiled pipelines, or `None` while one is still compiling, which holds the frame back.
	pub(super) fn pipelines(
		&self,
		pipelines: &crate::rendering::pipelines::pipeline_compilation::ComputePipelines<'_>,
	) -> Option<[ghi::PipelineHandle; 3]> {
		self.pipelines.resolve(pipelines)
	}

	/// Creates the pyramid and the half-resolution camera constants, and requests the reduction pipeline.
	pub(super) fn new(
		context: &mut ghi::implementation::Context,
		layouts: &SetLayouts,
		pipeline_manager: &PipelineManagerClient,
		depth: ghi::BaseImageHandle,
		receiver_bounds: ghi::BaseBufferHandle,
		receiver_fit: ghi::BaseBufferHandle,
		features: VisibilityFeatures,
	) -> Self {
		let view_data = context.build_buffer(super::frame_buffer("Half Resolution View Data"));
		// The initial allocation keeps all declared mips valid before the first sink resize.
		let min_depth_pyramid = context.build_image(
			ghi::resources::image::Builder::new(ghi::Formats::R32F, ghi::Uses::Storage | ghi::Uses::Image)
				.name("Min Depth Pyramid")
				.extent(Extent::square(MIN_PYRAMID_SIDE))
				.mip_levels(MAX_MIN_DEPTH_PYRAMID_MIP_COUNT)
				.copies(ghi::Copies::PerFrame),
		);
		// The pass gathers texel quads, which no sampler filter or reduction touches.
		let point_sampler = context.build_sampler(super::point_sampler());
		let descriptor_set = layouts.create_set(
			context,
			set_layouts::DEPTH_PYRAMID,
			"Min Depth Pyramid Descriptor Set",
			|set| {
				let [first, second, third, fourth, fifth] =
					[0, 1, 2, 3, 4].map(|mip| set.image_mip(REDUCED_DEPTH_NAMES[mip], min_depth_pyramid, mip as u32));
				[
					set.sampled("source_depth", depth, point_sampler),
					// The directional shadow receiver bounds the pass finds, and the CPU's cascade fit they are measured
					// against.
					set.buffer("receiver_bounds", receiver_bounds),
					set.buffer("receiver_fit", receiver_fit),
					first,
					second,
					third,
					fourth,
					fifth,
				]
			},
		);
		let level_descriptor_sets = std::array::from_fn(|index| {
			let level = index as u32 + 1;
			layouts.create_set(
				context,
				set_layouts::DEPTH_PYRAMID_LEVEL,
				"Min Depth Pyramid Level Descriptor Set",
				|set| {
					[
						set.image_mip("source_level", min_depth_pyramid, level - 1),
						set.image_mip("level", min_depth_pyramid, level),
					]
				},
			)
		});
		let tail_descriptor_sets = std::array::from_fn(|offset| {
			let source_mip = MIN_DEPTH_PYRAMID_MIP_COUNT - 1 + offset as u32;
			layouts.create_set(
				context,
				set_layouts::DEPTH_PYRAMID_TAIL,
				"Min Depth Pyramid Tail Descriptor Set",
				|set| {
					let last_mip = MAX_MIN_DEPTH_PYRAMID_MIP_COUNT - 1;
					let levels = std::array::from_fn::<_, TAIL_MAX_LEVELS, _>(|i| {
						set.image_mip(
							TAIL_LEVEL_NAMES[i],
							min_depth_pyramid,
							(source_mip + 1 + i as u32).min(last_mip),
						)
					});
					[
						set.image_mip("edge_source", min_depth_pyramid, source_mip - 1),
						set.image_mip("source_level", min_depth_pyramid, source_mip),
					]
					.into_iter()
					.chain(levels)
					.collect::<Vec<_>>()
				},
			)
		});
		let view_descriptor_set = layouts.create_set(
			context,
			set_layouts::HALF_RESOLUTION_VIEW,
			"Half Resolution View Descriptor Set",
			|set| [set.buffer("half_resolution_view", view_data)],
		);
		// SSGI and the surfel and probe resolves march the pyramid texel by texel, down to the first pass's last mip.
		let trace_sampler = context.build_sampler(super::point_sampler().max_lod((MIN_DEPTH_PYRAMID_MIP_COUNT - 1) as f32));
		let screen_trace = set_layouts::screen_trace(features, context.supports_ray_tracing());
		let screen_trace_descriptor_set = screen_trace.map(|layer| {
			layouts.create_set(context, layer, "Screen Trace Descriptor Set", |set| {
				[
					set.buffer("screen_view", view_data),
					set.sampled("depth_pyramid", min_depth_pyramid, trace_sampler),
				]
			})
		});

		Self {
			descriptor_set,
			view_descriptor_set,
			screen_trace_descriptor_set,
			trace_sampler,
			level_descriptor_sets,
			tail_descriptor_sets,
			pipelines: Pipelines::request(
				pipeline_manager,
				["depth-pyramid", "depth-pyramid-level", "depth-pyramid-tail"],
			),
			view_data,
			min_depth_pyramid,
		}
	}

	/// Returns the set screen-space rays march the pyramid through, for a pass that marches them.
	pub(super) fn screen_trace_set(&self) -> ghi::DescriptorSetHandle {
		self.screen_trace_descriptor_set.expect(
			"The screen trace set is missing. The most likely cause is a pass that marches screen-space rays without a feature `set_layouts::screen_trace` checks. Add the feature there.",
		)
	}

	/// Uploads this frame's camera constants, resizes the pyramid, and returns the reduction recording. The pass also
	/// finds the directional shadow receiver bounds of the first `fitted_suns` sun slots, which the cascade fit reads
	/// after it.
	pub(super) fn prepare(
		&self,
		frame: &mut ghi::implementation::Frame,
		sink: &Sink,
		[pipeline, level_pipeline, tail_pipeline]: [ghi::PipelineHandle; 3],
		fitted_suns: u32,
	) -> impl RenderPassFunction + use<> {
		let half_extent = sink.extent().scaled_down(2);
		*frame.map(self.view_data) = screen_view_data(sink, half_extent);
		let extent = pyramid_extent(half_extent);
		frame.resize_image(self.min_depth_pyramid.into(), extent);
		let descriptor_sets = [self.view_descriptor_set, self.descriptor_set];
		let level_descriptor_sets = self.level_descriptor_sets;
		let tail_descriptor_sets = self.tail_descriptor_sets;
		let mip_count = mip_count(sink.extent());
		let tail_start = tail_source_level(extent, mip_count);
		let tail_levels = mip_count.saturating_sub(tail_start + 1);

		move |c: &mut ghi::implementation::CommandBufferRecording| {
			use ghi::submission::command_buffer::{
				BoundComputePipelineMode as _, BoundPipelineLayoutMode as _, CommonCommandBufferMode as _,
			};

			c.start_region(|label| label.write_str("Min Depth Pyramid"));
			let c = c.bind_compute_pipeline(pipeline);
			c.bind_descriptor_sets(&descriptor_sets);
			c.write_push_constant(0, [fitted_suns]);
			c.dispatch(ghi::DispatchExtent::new(half_extent, Extent::square(16)));

			// Only rare cross-workgroup edges (or mips above 128x128 on >4K sinks) run the single-level pass.
			// When the single-pass tail starts at mip four, mip four's own edge fixup is folded into the tail.
			let mut fix_tail_source_edges = false;
			let mut bound_level = false;
			for (level, reduction) in level_reductions(extent, mip_count).enumerate().skip(1) {
				let level_u32 = level as u32;
				if level_u32 > tail_start {
					break;
				}
				if level_u32 == tail_start && tail_levels > 0 && reduction == LevelReduction::Edges {
					fix_tail_source_edges = true;
					continue;
				}
				let mip = extent.mip(level_u32);
				let (threads, edges_only) = match reduction {
					LevelReduction::Written => continue,
					LevelReduction::Edges => (Extent::rectangle(mip.width() + mip.height() - 1, 1), 1u32),
					LevelReduction::Whole => (mip, 0),
				};
				if !bound_level {
					c.bind_compute_pipeline(level_pipeline);
					bound_level = true;
				}
				c.bind_descriptor_sets(&[level_descriptor_sets[level - 1]]);
				c.write_push_constant(0, [edges_only]);
				c.dispatch(ghi::DispatchExtent::new(threads, Extent::square(8)));
			}

			// Single-pass tail: reduces all remaining mips down to 1x1 in one 16x16 workgroup.
			if tail_levels > 0 {
				let c = c.bind_compute_pipeline(tail_pipeline);
				let tail_index = (tail_start - (MIN_DEPTH_PYRAMID_MIP_COUNT - 1)) as usize;
				c.bind_descriptor_sets(&[tail_descriptor_sets[tail_index]]);
				c.write_push_constant(0, [tail_levels, fix_tail_source_edges as u32]);
				c.dispatch(ghi::DispatchExtent::new(Extent::square(16), Extent::square(16)));
			}
			c.end_region();
		}
	}
}

#[cfg(test)]
mod tests {
	use math::{Point, UnitVector};
	use maths_rs::Vec4f;

	use super::*;
	use crate::rendering::View;

	/// Verifies each mip's texel scale follows the extent the mip has, which rounds its halved size down, and not a
	/// power of two of mip zero's.
	#[test]
	fn mip_inverse_extents_follow_each_rounded_down_mip() {
		let scales = mip_inverse_extents(Extent::rectangle(3840, 2036));
		// Half of 2036 is 1018, which halves to 509, 254, 127, and 63.
		for (scale, [width, height]) in scales
			.iter()
			.zip([[1920, 1018], [960, 509], [480, 254], [240, 127], [120, 63]])
		{
			assert_eq!([scale[0], scale[1]], [1.0 / width as f32, 1.0 / height as f32]);
			assert_eq!([scale[2], scale[3]], [0.5 / width as f32, 0.5 / height as f32]);
		}
	}

	/// Verifies 4K (3840x2036) and 1080p (1920x1080) fold all in-workgroup odd edges inside the base pass so only mip 4's
	/// cross-workgroup edge remains (which the single-pass tail handles inline), giving 2 total dispatches.
	#[test]
	fn level_reductions_cover_the_whole_chain_and_the_first_pass_leftovers() {
		use LevelReduction::{Edges, Whole, Written};
		// Half of 2036 is 1018 -> 509 (509 % 8 = 5, in-WG) -> 254 -> 127 (127 % 2 = 1, cross-WG at mip 4 only).
		let sink = Extent::rectangle(3840, 2036);
		let extent = pyramid_extent(sink.scaled_down(2));
		assert_eq!(mip_count(sink), 11);
		assert_eq!(tail_source_level(extent, mip_count(sink)), 4);
		let reductions: Vec<_> = level_reductions(extent, mip_count(sink)).collect();
		assert_eq!(
			reductions,
			[
				Written, Written, Written, Written, Edges, Whole, Whole, Whole, Whole, Whole, Whole
			]
		);
		// Half of 1080 is 540 -> 270 -> 135 (135 % 4 = 3, in-WG) -> 67 (67 % 2 = 1, cross-WG at mip 4 only).
		let sink = Extent::rectangle(1920, 1080);
		let extent = pyramid_extent(sink.scaled_down(2));
		assert_eq!(mip_count(sink), 10);
		assert_eq!(tail_source_level(extent, mip_count(sink)), 4);
		let reductions: Vec<_> = level_reductions(extent, mip_count(sink)).collect();
		assert_eq!(
			reductions,
			[Written, Written, Written, Written, Edges, Whole, Whole, Whole, Whole, Whole]
		);
	}

	#[test]
	fn screen_view_reconstructs_pixel_rays_and_reversed_depth() {
		let extent = Extent::rectangle(1920, 1080);
		let view = View::new_perspective(
			math::Degrees::new(60.0),
			extent.width() as f32 / extent.height() as f32,
			0.1,
			100.0,
			Point::origin(),
			UnitVector::z_axis(),
		);
		let sink = Sink::new(view, extent, 0);
		let half_extent = extent.scaled_down(2);
		let constants = screen_view_data(&sink, half_extent);
		let projection = view.projection();

		assert_eq!(std::mem::size_of_val(&constants), 32);

		for z in [0.1f32, 0.5, 1.0, 10.0, 100.0] {
			let clip = projection * Vec4f::new(0.0, 0.0, z, 1.0);
			let depth = clip.z / clip.w;
			let reconstructed = constants.depth_unproject_numerator / (depth + constants.depth_unproject_denominator_offset);
			assert!(
				(reconstructed - z).abs() <= z.max(1.0) * 0.00001,
				"Unexpected depth reconstruction for z={z}: {reconstructed}"
			);
		}

		for pixel in [[0.0f32, 0.0], [479.0, 269.0], [959.0, 539.0]] {
			let ray = [
				pixel[0] * constants.pixel_to_ray_mul[0] + constants.pixel_to_ray_add[0],
				pixel[1] * constants.pixel_to_ray_mul[1] + constants.pixel_to_ray_add[1],
			];
			let ndc = [
				2.0 * (pixel[0] + 0.5) / half_extent.width() as f32 - 1.0,
				1.0 - 2.0 * (pixel[1] + 0.5) / half_extent.height() as f32,
			];
			assert!((ray[0] - ndc[0] / projection[0]).abs() < 0.000001);
			assert!((ray[1] - ndc[1] / projection[5]).abs() < 0.000001);
		}

		assert_eq!(constants.view_z_sign, 1.0);
		assert_eq!(half_extent, Extent::rectangle(960, 540));
	}

	/// A point rebuilt from a pixel of a jittered sink projects, through the view the scene rasterized with, back to
	/// that pixel's center, so positions rebuilt from depth stay on their surfaces whatever the jitter.
	#[test]
	fn screen_view_follows_the_jittered_view() {
		let extent = Extent::rectangle(640, 360);
		let view = View::new_perspective(
			math::Degrees::new(60.0),
			extent.width() as f32 / extent.height() as f32,
			0.1,
			100.0,
			Point::origin(),
			UnitVector::z_axis(),
		);
		let sink = Sink::new(view, extent, 0).with_jitter([0.375, -0.25]);
		let half_extent = extent.scaled_down(2);
		let constants = screen_view_data(&sink, half_extent);
		let projection = sink.jittered_view().projection();

		for pixel in [[0.0f32, 0.0], [100.0, 50.0], [319.0, 179.0]] {
			let z = 7.0;
			let ray = [
				pixel[0] * constants.pixel_to_ray_mul[0] + constants.pixel_to_ray_add[0],
				pixel[1] * constants.pixel_to_ray_mul[1] + constants.pixel_to_ray_add[1],
			];
			let clip = projection * Vec4f::new(ray[0] * z, ray[1] * z, z, 1.0);
			let shown = [
				(clip.x / clip.w + 1.0) * 0.5 * half_extent.width() as f32 - 0.5,
				(1.0 - clip.y / clip.w) * 0.5 * half_extent.height() as f32 - 0.5,
			];
			assert!(
				(shown[0] - pixel[0]).abs() < 0.001 && (shown[1] - pixel[1]).abs() < 0.001,
				"{pixel:?} -> {shown:?}"
			);
		}
	}
}
