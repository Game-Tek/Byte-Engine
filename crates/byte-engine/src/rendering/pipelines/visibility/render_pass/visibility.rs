//! Rasterizes the opaque layer's meshlets into the visibility buffer: a per-pixel visibility ID, which names the drawn
//! triangle through the frame's mesh dispatch work items, plus depth. The blended surfaces draw forward instead; see
//! [`super::transparent`].

use utils::Extent;

use super::super::geometry::mesh_dispatch::PhaseDispatches;
use super::{OcclusionPhase, Pipelines, VISIBILITY_CLEAR, record_meshlet_dispatches};

/// The `VisibilityPass` struct owns the raster state that draws the opaque layer into the visibility buffer and its
/// depth.
pub(super) struct VisibilityPass {
	/// The base set and the sink's occlusion culling set, which the shadow maps and the transparent phase bind too.
	pub(super) descriptor_sets: [ghi::DescriptorSetHandle; 2],
	/// The solid pipelines, one-sided then double-sided, which runs without back-face culling. The masked ones, which run
	/// the alpha test, come from the coverage shaders.
	pipelines: Pipelines<2>,
	visibility: ghi::BaseImageHandle,
	depth: ghi::BaseImageHandle,
}

impl VisibilityPass {
	/// Binds the sink's `visibility` buffer and its `depth`, and requests the pipelines. `descriptor_sets` are the base
	/// set and the sink's occlusion culling set. Next, call [`Self::pipelines`] each frame, then [`Self::record`].
	pub(super) fn new(
		pipeline_manager: &crate::rendering::PipelineManagerClient,
		descriptor_sets: [ghi::DescriptorSetHandle; 2],
		visibility: ghi::BaseImageHandle,
		depth: ghi::BaseImageHandle,
	) -> Self {
		Self {
			descriptor_sets,
			pipelines: Pipelines::sides(pipeline_manager, "visibility"),
			visibility,
			depth,
		}
	}

	/// Returns this pass's compiled opaque pipelines, or `None` while one is still compiling, which holds the frame back.
	pub(super) fn pipelines(
		&self,
		pipelines: &crate::rendering::pipelines::pipeline_compilation::ComputePipelines<'_>,
	) -> Option<[ghi::PipelineHandle; 2]> {
		self.pipelines.resolve(pipelines)
	}

	/// Records the opaque layer's solid, masked, and both double-sided work ranges into the visibility buffers.
	///
	/// `occlusion` selects how the pass culls by occlusion; see [`record_meshlet_dispatches`]. The
	/// [`OcclusionPhase::Late`] pass loads the early pass's identifiers and depth and draws over them.
	/// `camera_view` is the sink's camera in the scene's views; see [`crate::rendering::pipelines::visibility::layout::CAMERA_VIEW_OFFSET`].
	pub(super) fn record(
		&self,
		c: &mut ghi::implementation::CommandBufferRecording,
		occlusion_descriptor_set: ghi::DescriptorSetHandle,
		camera_view: usize,
		extent: Extent,
		occlusion: OcclusionPhase,
		dispatches: PhaseDispatches,
		pipelines: [Option<ghi::PipelineHandle>; 5],
	) {
		use ghi::submission::command_buffer::{
			CommandBufferRecording as _, CommonCommandBufferMode as _, RasterizationRenderPassMode as _,
		};

		let continues_early_pass = occlusion == OcclusionPhase::Late;
		let (load_visibility, load_depth) = if continues_early_pass {
			(ghi::LoadOp::Load, ghi::LoadOp::Load)
		} else {
			(VISIBILITY_CLEAR, ghi::LoadOp::Clear(ghi::ClearValue::Depth(0.0)))
		};
		let attachments = [
			ghi::AttachmentInformation::color(
				self.visibility,
				ghi::Layouts::RenderTarget,
				load_visibility,
				ghi::StoreOp::Store,
			),
			ghi::AttachmentInformation::depth(self.depth, ghi::Layouts::RenderTarget, load_depth, ghi::StoreOp::Store),
		];

		c.start_region(|label| {
			label.write_str(match occlusion {
				OcclusionPhase::Early => "Opaque Visibility Buffer (Early)",
				OcclusionPhase::Late => "Opaque Visibility Buffer (Late)",
				OcclusionPhase::Disabled | OcclusionPhase::Test | OcclusionPhase::Pages | OcclusionPhase::PagesDynamic => {
					"Opaque Visibility Buffer"
				}
			})
		});
		let mut pass = c.render_pass(extent, &attachments);
		// Draw all solid geometry (one-sided then double-sided) before masked geometry so hardware Early-Z rejects
		// alpha-tested fragments hidden behind double-sided solid occluders. Impostors write their fragments' depth,
		// which turns early tests off, so they draw last, behind everything that keeps them.
		let ranges = [
			(dispatches.opaque_layer[0].use_in(&mut pass), pipelines[0]),
			(dispatches.opaque_layer[2].use_in(&mut pass), pipelines[2]),
			(dispatches.opaque_layer[1].use_in(&mut pass), pipelines[1]),
			(dispatches.opaque_layer[3].use_in(&mut pass), pipelines[3]),
			(dispatches.impostor.use_in(&mut pass), pipelines[4]),
		];
		// The sink's camera is the one view this pass culls against and draws.
		let sets = pass.use_sets([self.descriptor_sets[0], occlusion_descriptor_set]);
		let c = pass.begin();
		record_meshlet_dispatches(c, &sets, occlusion, ranges, camera_view, 1, 0.0, 0.0, extent, None);
		c.end_render_pass();
		c.end_region();
	}
}
