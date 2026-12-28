//! Two-phase hierarchical-depth (HiZ) occlusion culling for the camera's visibility passes.
//!
//! The camera draws its opaque layer in two passes, each selected by an [`OcclusionPhase`]:
//!
//! 1. The early pass draws the meshlets the previous frame's late pass found unoccluded. [`OcclusionCulling`] then
//!    reduces that depth into a max depth pyramid, which keeps the farthest depth of each texel's footprint.
//! 2. The late pass projects every instance's and meshlet's bounding sphere into the pyramid, draws the unoccluded
//!    meshlets the early pass skipped, and records every unoccluded meshlet for the next frame's early pass.
//!
//! The pyramid only ever holds surfaces drawn this frame, so geometry an occluder uncovers, such as behind an opening
//! door or after a fast camera turn, shows on the frame it becomes visible. Stale records only cost time: they move
//! meshlets between the passes, and both passes read the same records.

use ghi::context::ContextCreate as _;
use utils::Extent;

use super::{ComputeStage, Pipelines, record_compute_stages};
use crate::rendering::PipelineManagerClient;
use crate::rendering::pipelines::visibility::layout::VIEW_COUNT;
use crate::rendering::pipelines::visibility::layout::set_layouts;
use crate::rendering::render_pass::RenderPassFunction;
use crate::rendering::shaders::set_layout::SetLayouts;

/// The pyramid has a fixed extent, so its mip count does not depend on the sink's. Culling maps it over the whole
/// screen, whatever the sink's aspect ratio.
pub(crate) const MAX_DEPTH_PYRAMID_WIDTH: u32 = 512;
pub(crate) const MAX_DEPTH_PYRAMID_HEIGHT: u32 = 256;
/// Mip zero through the 2x1 level. `meshlet-task.besl` spells the last level as `OCCLUSION_PYRAMID_LAST_LEVEL`.
pub(crate) const MAX_DEPTH_PYRAMID_MIP_COUNT: u32 = 9;
const _: () = assert!(MAX_DEPTH_PYRAMID_WIDTH >> (MAX_DEPTH_PYRAMID_MIP_COUNT - 1) == 2);
/// The build's first stage seeds mip zero in 8x8 blocks (2,048 workgroups) and reduces each block through subgroup
/// shuffles to one texel of mip three (64x32); the second stage takes mip three to the 2x1 top in one 16x8 workgroup.
/// `hiz-base.besl` and `hiz-tail.besl` spell these shapes.
const BASE_LEVELS: usize = 4;
const BASE_BLOCK: u32 = 8;
const _: () =
	assert!(MAX_DEPTH_PYRAMID_WIDTH.is_multiple_of(BASE_BLOCK) && MAX_DEPTH_PYRAMID_HEIGHT.is_multiple_of(BASE_BLOCK));
const _: () =
	assert!(MAX_DEPTH_PYRAMID_WIDTH >> (BASE_LEVELS - 1) == 64 && MAX_DEPTH_PYRAMID_HEIGHT >> (BASE_LEVELS - 1) == 32);

/// The pyramid's levels, as `layouts/hiz_base.besl` and `layouts/hiz_tail.besl` name the image each one is written
/// through. The base stage writes the first [`BASE_LEVELS`] and the tail stage the rest.
const LEVEL_NAMES: [&str; MAX_DEPTH_PYRAMID_MIP_COUNT as usize] = [
	"level_0", "level_1", "level_2", "level_3", "level_4", "level_5", "level_6", "level_7", "level_8",
];

/// The `OcclusionPhase` enum selects how one meshlet pass culls by occlusion. `meshlet-task.besl` spells each phase as an
/// `OCCLUSION_*` constant.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
#[repr(u32)]
pub(crate) enum OcclusionPhase {
	/// Culls by frustum and normal cone only, as the shadow views do.
	Disabled = 0,
	/// Draws the meshlets the previous late pass found unoccluded. Build the pyramid from its depth.
	Early = 1,
	/// Draws the unoccluded meshlets the early pass skipped, and records every unoccluded meshlet for the next frame.
	Late = 2,
	/// Draws the unoccluded meshlets without recording them, as transparent geometry does.
	Test = 3,
	/// Draws static casters into newly allocated/invalidated virtual shadow map pages (hierarchy bit 0).
	Pages = 4,
	/// Draws dynamic/deformed casters into dynamic-dirty virtual shadow map pages (hierarchy bit 1).
	PagesDynamic = 5,
}

/// Returns the power-of-two entry count of the stable occlusion visibility table for `meshlet_groups`.
pub(crate) const fn occlusion_table_len(meshlet_groups: u32) -> usize {
	let len = meshlet_groups as usize;
	if len < 64 { 64 } else { len.next_power_of_two() }
}

/// The `OcclusionCulling` struct owns one sink's max depth pyramid, its double-buffered record of unoccluded meshlets,
/// and the descriptor sets the camera's visibility passes bind to cull against them.
///
/// Call [`Self::prepare`] each frame, and record the build between the early and the late opaque pass. Every meshlet
/// pass binds [`Self::static_descriptor_set`] (or [`Self::descriptor_set`] for the camera's early/late passes) next to
/// the base set, because the task shaders declare its resources.
pub(super) struct OcclusionCulling {
	/// Double-buffered descriptor sets swapping `occlusion_visibility` (immutable previous frame) and
	/// `occlusion_visibility_next` (current frame) each frame so hash collisions never race between early and late.
	descriptor_sets: [ghi::DescriptorSetHandle; 2],
	/// The base stage's set, with the sink's depth and mips zero through four, and the tail stage's, with mip four
	/// and the levels above it.
	build_descriptor_sets: [ghi::DescriptorSetHandle; 2],
	/// The base and tail pipelines.
	pipelines: Pipelines<2>,
	/// How many meshlets the task stage kept for each view, which it adds to in a frame that counts them.
	kept_meshlets: ghi::BufferHandle<[u32; VIEW_COUNT]>,
	/// Each frame's copy of the counts, which the CPU reads once the frame completes.
	kept_meshlets_readback: ghi::BufferHandle<[u32; VIEW_COUNT]>,
}

/// Allocates the fixed-size `R16F` hierarchical-depth (HiZ) pyramid shared between occlusion culling and the sky pass.
pub(crate) fn create_max_depth_pyramid(context: &mut ghi::implementation::Context) -> ghi::BaseImageHandle {
	// Each frame builds and reads the pyramid within its own commands, and the queue orders frames, so one copy serves
	// every frame in flight. The seed rounds each depth toward the far plane before storing it in 16 bits, so culling
	// and coarse sky skipping stay conservative.
	context
		.build_image(
			ghi::resources::image::Builder::new(ghi::Formats::R16F, ghi::Uses::Storage | ghi::Uses::Image)
				.name("Max Depth Pyramid")
				.extent(Extent::rectangle(MAX_DEPTH_PYRAMID_WIDTH, MAX_DEPTH_PYRAMID_HEIGHT))
				.mip_levels(MAX_DEPTH_PYRAMID_MIP_COUNT),
		)
		.into()
}

impl OcclusionCulling {
	/// Creates the occlusion descriptor sets and unoccluded-meshlet records around `max_depth_pyramid`, and requests
	/// the build pipelines.
	///
	/// `depth` is the sink's visibility depth, `max_depth_pyramid` the pyramid from [`create_max_depth_pyramid`], and
	/// `meshlet_groups` the mesh dispatch work items a frame can hold,
	/// [`crate::rendering::pipelines::visibility::InstanceCapacity::meshlet_groups`]. `page_hierarchy` is the virtual
	/// shadow map's, which [`OcclusionPhase::Pages`] culls against. Next, call [`Self::prepare`] each frame.
	pub(super) fn new(
		context: &mut ghi::implementation::Context,
		layouts: &SetLayouts,
		pipeline_manager: &PipelineManagerClient,
		depth: ghi::BaseImageHandle,
		max_depth_pyramid: ghi::BaseImageHandle,
		meshlet_groups: u32,
		page_hierarchy: ghi::BaseBufferHandle,
	) -> Self {
		// The seed fetches exact texels, so the sampler only completes the descriptor.
		let point_sampler = context.build_sampler(super::point_sampler());
		let table_len = occlusion_table_len(meshlet_groups);
		let visibility_a = context.build_buffer::<[u32]>(
			ghi::resources::buffer::Builder::new(ghi::Uses::Storage)
				.name("Occlusion Visibility A")
				.length(table_len),
		);
		let visibility_b = context.build_buffer::<[u32]>(
			ghi::resources::buffer::Builder::new(ghi::Uses::Storage)
				.name("Occlusion Visibility B")
				.length(table_len),
		);
		let kept_meshlets = context.build_buffer(
			ghi::resources::buffer::Builder::new(ghi::Uses::Storage | ghi::Uses::TransferSource).name("Kept Meshlets"),
		);
		let kept_meshlets_readback = context.build_buffer(super::readback_buffer("Kept Meshlets Readback"));
		let descriptor_sets = [
			(visibility_a, visibility_b, "Occlusion Culling Descriptor Set A"),
			(visibility_b, visibility_a, "Occlusion Culling Descriptor Set B"),
		]
		.map(|(read_buf, write_buf, name)| {
			layouts.create_set(context, set_layouts::OCCLUSION, name, |set| {
				[
					// The layer fixes the max_depth_pyramid's minimum sampler.
					set.texture("occlusion_pyramid", max_depth_pyramid),
					set.buffer("occlusion_visibility", read_buf),
					set.buffer("page_hierarchy", page_hierarchy),
					set.buffer("kept_meshlets", kept_meshlets),
					set.buffer("occlusion_visibility_next", write_buf),
				]
			})
		});
		// The base stage writes the first levels from the depth, and the tail stage reduces the last of them into the rest.
		let build_descriptor_sets = [
			layouts.create_set(
				context,
				set_layouts::HIZ_BASE,
				"Occlusion Pyramid Base Descriptor Set",
				|set| {
					(0..BASE_LEVELS)
						.map(|mip| set.image_mip(LEVEL_NAMES[mip], max_depth_pyramid, mip as u32))
						.chain([set.sampled("source_depth", depth, point_sampler)])
						.collect::<Vec<_>>()
				},
			),
			layouts.create_set(
				context,
				set_layouts::HIZ_TAIL,
				"Occlusion Pyramid Tail Descriptor Set",
				|set| {
					(BASE_LEVELS..LEVEL_NAMES.len())
						.map(|mip| set.image_mip(LEVEL_NAMES[mip], max_depth_pyramid, mip as u32))
						.chain([set.image_mip("source_level", max_depth_pyramid, BASE_LEVELS as u32 - 1)])
						.collect::<Vec<_>>()
				},
			),
		];

		Self {
			descriptor_sets,
			build_descriptor_sets,
			pipelines: Pipelines::request(pipeline_manager, ["hiz-base", "hiz-tail"]),
			kept_meshlets,
			kept_meshlets_readback,
		}
	}

	/// Returns the ping-ponged occlusion descriptor set for `frame_index`, used by the camera's early and late passes.
	pub(super) fn descriptor_set(&self, frame_index: u64) -> ghi::DescriptorSetHandle {
		self.descriptor_sets[(frame_index & 1) as usize]
	}

	/// Returns a stable occlusion descriptor set for passes that only read the pyramid or page hierarchy.
	pub(super) fn static_descriptor_set(&self) -> ghi::DescriptorSetHandle {
		self.descriptor_sets[0]
	}

	/// Returns the buffer of kept-meshlet counts, to clear before a frame's first meshlet pass, and the copy that
	/// hands the frame's counts to [`Self::kept_meshlets`], to record after its last. Record both only in a frame whose
	/// [`ShaderFrame::counts_meshlets`](crate::rendering::pipelines::visibility::layout::shader_data::ShaderFrame) is set.
	pub(super) fn kept_meshlet_count(&self) -> (ghi::BaseBufferHandle, ghi::BufferCopyDescriptor) {
		let copy = ghi::BufferCopyDescriptor::new(
			self.kept_meshlets.into(),
			0,
			self.kept_meshlets_readback.into(),
			0,
			size_of::<[u32; VIEW_COUNT]>(),
		);
		(self.kept_meshlets.into(), copy)
	}

	/// Returns how many meshlets each view of the scene's `views` kept in the frame that completed when `frame`
	/// started, or `None` before any frame of this sequence completed. The counts mean something only when that frame
	/// counted them.
	pub(super) fn kept_meshlets<'a>(&self, frame: &'a ghi::implementation::Frame) -> Option<&'a [u32; VIEW_COUNT]> {
		use ghi::submission::frame::Frame as _;

		frame.read(self.kept_meshlets_readback)
	}

	/// Returns the recording that builds the pyramid, or `None` while a pipeline is still compiling. Record it after the
	/// [`OcclusionPhase::Early`] pass and before the [`OcclusionPhase::Late`] pass.
	pub(super) fn prepare(
		&self,
		pipelines: &crate::rendering::pipelines::pipeline_compilation::ComputePipelines<'_>,
	) -> Option<impl RenderPassFunction + use<>> {
		let [base, tail] = self.pipelines.resolve(pipelines)?;
		let [base_set, tail_set] = self.build_descriptor_sets;
		let stages = [
			ComputeStage {
				label: "Max Depth Pyramid Base",
				pipeline: base,
				descriptor_sets: [base_set],
				extent: Extent::rectangle(MAX_DEPTH_PYRAMID_WIDTH, MAX_DEPTH_PYRAMID_HEIGHT),
				workgroup: Extent::new(BASE_BLOCK, BASE_BLOCK, 1),
			},
			ComputeStage {
				label: "Max Depth Pyramid Tail",
				pipeline: tail,
				descriptor_sets: [tail_set],
				extent: Extent::rectangle(MAX_DEPTH_PYRAMID_WIDTH, MAX_DEPTH_PYRAMID_HEIGHT).mip(BASE_LEVELS as u32 + 1),
				workgroup: Extent::rectangle(MAX_DEPTH_PYRAMID_WIDTH, MAX_DEPTH_PYRAMID_HEIGHT).mip(BASE_LEVELS as u32 + 1),
			},
		];
		Some(move |c: &mut ghi::implementation::CommandBufferRecording| {
			record_compute_stages(c, Some("Max Depth Pyramid"), &stages)
		})
	}
}
