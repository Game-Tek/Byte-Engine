//! Rasterizes meshlets into the visibility buffer: per-pixel triangle and instance identifiers plus depth.

use utils::Extent;

use super::super::geometry::mesh_dispatch::PhaseDispatches;
use super::{OcclusionPhase, Pipelines, record_meshlet_dispatches};

/// The `VisibilityPhase` enum selects between the opaque layer and the single depth-resolved transparent layer.
///
/// Pixel mapping pushes the discriminant as its phase. Material evaluation compiles each phase into its own pipelines
/// through [`super::super::layout::TRANSPARENT_SPECIALIZATION_ID`].
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
#[repr(u32)]
pub(super) enum VisibilityPhase {
	Opaque = 0,
	Transparent = 1,
}

impl VisibilityPhase {
	pub(super) fn label(self) -> &'static str {
		match self {
			Self::Opaque => "Opaque",
			Self::Transparent => "Transparent",
		}
	}
}

/// The `VisibilityPass` struct owns the depth-writing raster state used to populate the visibility buffers.
pub(super) struct VisibilityPass {
	/// The base set and the sink's occlusion culling set, which the shadow maps bind too.
	pub(super) descriptor_sets: [ghi::DescriptorSetHandle; 2],
	/// The solid pipelines, one-sided then double-sided, which runs without back-face culling. The masked ones, which run
	/// the alpha test, come from the coverage shaders.
	pub(super) pipelines: Pipelines<2>,
	pub(super) primitive_index: ghi::BaseImageHandle,
	pub(super) instance_index: ghi::BaseImageHandle,
	pub(super) depth: ghi::BaseImageHandle,
}

impl VisibilityPass {
	/// Returns this pass's compiled pipelines, or `None` while one is still compiling, which holds the frame back.
	pub(super) fn pipelines(
		&self,
		pipeline_manager: &crate::rendering::PipelineManagerClient,
	) -> Option<[ghi::PipelineHandle; 2]> {
		self.pipelines.resolve(pipeline_manager)
	}

	/// Records the work ranges of one phase into the visibility buffers: the solid, masked, and both double-sided
	/// ranges for the opaque phase, or the transparent range.
	///
	/// The transparent phase loads opaque depth, then writes the nearest transparent surface into it. This
	/// preserves opaque occlusion while resolving overlapping triangles within the single transparent layer.
	///
	/// `occlusion` selects how the pass culls by occlusion; see [`record_meshlet_dispatches`]. The
	/// [`OcclusionPhase::Late`] opaque pass loads the early pass's identifiers and depth and draws over them.
	/// `camera_view` is the sink's camera in the scene's views; see [`crate::rendering::pipelines::visibility::layout::CAMERA_VIEW_OFFSET`].
	pub(super) fn record(
		&self,
		c: &mut ghi::implementation::CommandBufferRecording,
		camera_view: usize,
		extent: Extent,
		phase: VisibilityPhase,
		dispatches: PhaseDispatches,
		pipelines: [Option<ghi::PipelineHandle>; 4],
		occlusion: OcclusionPhase,
	) {
		use ghi::submission::command_buffer::{
			CommandBufferRecording as _, CommonCommandBufferMode as _, RasterizationRenderPassMode as _,
		};

		let continues_early_pass = occlusion == OcclusionPhase::Late;
		let identifier = |image| {
			ghi::AttachmentInformation::new(
				image,
				ghi::Layouts::RenderTarget,
				if continues_early_pass {
					ghi::LoadOp::Load
				} else {
					ghi::LoadOp::Clear(ghi::ClearValue::Integer(u32::MAX, 0, 0, 0))
				},
				ghi::StoreOp::Store,
			)
		};
		let attachments = [
			identifier(self.primitive_index),
			identifier(self.instance_index),
			ghi::AttachmentInformation::new(
				self.depth,
				ghi::Layouts::RenderTarget,
				if phase == VisibilityPhase::Transparent || continues_early_pass {
					ghi::LoadOp::Load
				} else {
					ghi::LoadOp::Clear(ghi::ClearValue::Depth(0.0))
				},
				ghi::StoreOp::Store,
			),
		];

		c.start_region(|label| {
			label.write_str(phase.label())?;
			label.write_str(" Visibility Buffer")?;
			label.write_str(match occlusion {
				OcclusionPhase::Early => " (Early)",
				OcclusionPhase::Late => " (Late)",
				OcclusionPhase::Disabled | OcclusionPhase::Test | OcclusionPhase::Pages => "",
			})
		});
		let c = c.start_render_pass(extent, &attachments);
		// Draw all solid geometry (one-sided then double-sided) before masked geometry so hardware Early-Z rejects
		// alpha-tested fragments hidden behind double-sided solid occluders.
		let ordered = [
			(dispatches.opaque_layer[0], pipelines[0]),
			(dispatches.opaque_layer[2], pipelines[2]),
			(dispatches.opaque_layer[1], pipelines[1]),
			(dispatches.opaque_layer[3], pipelines[3]),
		];
		let transparent_only = [(dispatches.transparent, pipelines[0])];
		let ranges = match phase {
			VisibilityPhase::Opaque => ordered.iter().copied(),
			VisibilityPhase::Transparent => transparent_only.iter().copied(),
		};
		// The sink's camera is the one view this pass culls against and draws.
		record_meshlet_dispatches(c, &self.descriptor_sets, occlusion, ranges, camera_view, 1, 0.0, 0.0, extent);
		c.end_render_pass();
		c.end_region();
	}
}
