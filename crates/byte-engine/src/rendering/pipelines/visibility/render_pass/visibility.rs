//! Rasterizes meshlets into the visibility buffer: a per-pixel visibility ID, which names the drawn triangle through the
//! frame's mesh dispatch work items, plus depth.

use utils::Extent;

use super::super::geometry::mesh_dispatch::PhaseDispatches;
use super::super::layout::set_layouts;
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

/// The `VisibilityLayer` enum names the layer [`VisibilityPass::record`] draws, with what only that layer needs: the
/// opaque layer's occlusion culling pass, or the transparent layer's compiled depth copy.
#[derive(Clone, Copy)]
pub(super) enum VisibilityLayer {
	Opaque(OcclusionPhase),
	Transparent { depth_copy: ghi::PipelineHandle },
}

/// The `VisibilityPass` struct owns the raster state that draws the opaque and transparent layers into the visibility
/// buffer, and the depth each layer resolves its nearest surface in.
pub(super) struct VisibilityPass {
	/// The base set and the sink's occlusion culling set, which the shadow maps bind too.
	pub(super) descriptor_sets: [ghi::DescriptorSetHandle; 2],
	/// The set the depth copy reads the opaque `depth` through; see `layouts/depth_copy.besl`.
	depth_copy_descriptor_set: ghi::DescriptorSetHandle,
	/// The solid pipelines, one-sided then double-sided, which runs without back-face culling. The masked ones, which run
	/// the alpha test, come from the coverage shaders.
	pipelines: Pipelines<2>,
	/// The full-screen draw that fills `transparent_depth` with the opaque `depth` before the transparent draw.
	depth_copy_pipeline: Pipelines<1>,
	visibility: ghi::BaseImageHandle,
	/// The opaque layer's depth, which the transparent phase copies but never writes.
	depth: ghi::BaseImageHandle,
	/// The transient depth the transparent draw tests and writes in: a copy of the opaque depth, made in the render
	/// pass. It never leaves the render pass, so it takes no memory where the device keeps attachments in tile memory.
	transparent_depth: ghi::BaseImageHandle,
}

impl VisibilityPass {
	/// Binds the sink's `visibility` buffer, its opaque `depth`, and the `transparent_depth` the transparent draw
	/// resolves in, and requests the pipelines. `descriptor_sets` are the base set and the sink's occlusion culling set.
	/// Next, call [`Self::pipelines`] and [`Self::depth_copy_pipeline`] each frame, then [`Self::record`].
	pub(super) fn new(
		context: &mut ghi::implementation::Context,
		pipeline_manager: &crate::rendering::PipelineManagerClient,
		descriptor_sets: [ghi::DescriptorSetHandle; 2],
		visibility: ghi::BaseImageHandle,
		depth: ghi::BaseImageHandle,
		transparent_depth: ghi::BaseImageHandle,
	) -> Self {
		let depth_copy_descriptor_set = set_layouts::create_set(context, set_layouts::DEPTH_COPY, "Depth Copy Descriptor Set", |set| {
			[set.texture("source_depth", depth)]
		});
		Self {
			descriptor_sets,
			depth_copy_descriptor_set,
			pipelines: Pipelines::sides(pipeline_manager, "visibility"),
			depth_copy_pipeline: Pipelines::request(pipeline_manager, ["depth-copy"]),
			visibility,
			depth,
			transparent_depth,
		}
	}

	/// Returns this pass's compiled opaque pipelines, or `None` while one is still compiling, which holds the frame back.
	pub(super) fn pipelines(
		&self,
		pipeline_manager: &crate::rendering::PipelineManagerClient,
	) -> Option<[ghi::PipelineHandle; 2]> {
		self.pipelines.resolve(pipeline_manager)
	}

	/// Returns the compiled depth copy the transparent phase starts with, or `None` while it is still compiling.
	pub(super) fn depth_copy_pipeline(
		&self,
		pipeline_manager: &crate::rendering::PipelineManagerClient,
	) -> Option<ghi::PipelineHandle> {
		self.depth_copy_pipeline.resolve(pipeline_manager).map(|[pipeline]| pipeline)
	}

	/// Records one layer's work ranges into the visibility buffers: the solid, masked, and both double-sided ranges for
	/// the opaque layer, or the transparent range, which draws with `pipelines[0]` alone.
	///
	/// The transparent layer never writes the opaque depth. Its first draw, the depth copy, fills the transient
	/// `transparent_depth` with the opaque depth in tile memory. The blended surfaces then test and write there with the
	/// hardware depth test, which rejects what the opaque layer hides and keeps the nearest blended surface, so the
	/// opaque depth holds the opaque layer for the rest of the frame.
	///
	/// The opaque layer's [`OcclusionPhase`] selects how it culls by occlusion; see [`record_meshlet_dispatches`]. The
	/// [`OcclusionPhase::Late`] pass loads the early pass's identifiers and depth and draws over them. The transparent
	/// layer tests against the opaque layer's pyramid.
	/// `camera_view` is the sink's camera in the scene's views; see [`crate::rendering::pipelines::visibility::layout::CAMERA_VIEW_OFFSET`].
	pub(super) fn record(
		&self,
		c: &mut ghi::implementation::CommandBufferRecording,
		camera_view: usize,
		extent: Extent,
		layer: VisibilityLayer,
		dispatches: PhaseDispatches,
		pipelines: [Option<ghi::PipelineHandle>; 4],
	) {
		use ghi::submission::command_buffer::{
			BoundPipelineLayoutMode as _, BoundRasterizationPipelineMode as _, CommandBufferRecording as _,
			CommonCommandBufferMode as _, RasterizationRenderPassMode as _,
		};

		let (phase, occlusion, depth_copy) = match layer {
			VisibilityLayer::Opaque(occlusion) => (VisibilityPhase::Opaque, occlusion, None),
			VisibilityLayer::Transparent { depth_copy } => (VisibilityPhase::Transparent, OcclusionPhase::Test, Some(depth_copy)),
		};
		let continues_early_pass = occlusion == OcclusionPhase::Late;
		let attachments = [
			ghi::AttachmentInformation::new(
				self.visibility,
				ghi::Layouts::RenderTarget,
				if continues_early_pass {
					ghi::LoadOp::Load
				} else {
					// `VISIBILITY_EMPTY`, which no drawn triangle's ID equals.
					ghi::LoadOp::Clear(ghi::ClearValue::Integer(u32::MAX, 0, 0, 0))
				},
				ghi::StoreOp::Store,
			),
			if depth_copy.is_some() {
				// The depth copy writes every pixel, so nothing needs loading or clearing first.
				ghi::AttachmentInformation::new(
					self.transparent_depth,
					ghi::Layouts::RenderTarget,
					ghi::LoadOp::Discard,
					ghi::StoreOp::Discard,
				)
			} else {
				ghi::AttachmentInformation::new(
					self.depth,
					ghi::Layouts::RenderTarget,
					if continues_early_pass {
						ghi::LoadOp::Load
					} else {
						ghi::LoadOp::Clear(ghi::ClearValue::Depth(0.0))
					},
					ghi::StoreOp::Store,
				)
			},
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
		if let Some(depth_copy) = depth_copy {
			let bound = c.bind_raster_pipeline(depth_copy);
			bound.bind_descriptor_sets(&[self.depth_copy_descriptor_set]);
			bound.draw(3, 1, 0, 0);
		}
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
