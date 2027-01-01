//! The mask of the marked entities: a draw of them alone, without jitter, at the output extent, then the antialiased
//! coverage a compute stage makes from it. See [`crate::rendering::MARKED_TARGET`].

use utils::Extent;

use super::super::geometry::mesh_dispatch::MeshDispatch;
use super::super::layout::set_layouts;
use super::{ComputeStage, OcclusionPhase, Pipelines, VISIBILITY_CLEAR, record_compute_stages, record_meshlet_dispatches};
use crate::rendering::PipelineManagerClient;
use crate::rendering::render_pass::RenderPassBuilder;
use crate::rendering::shaders::set_layout::SetLayouts;

/// The `MarkedTargets` struct names the images the mask is made in, which take memory only while entities are marked.
#[derive(Clone, Copy)]
pub(crate) struct MarkedTargets {
	/// The marked instances' visibility IDs and depth, which nothing else in the scene is drawn into.
	ids: ghi::BaseImageHandle,
	depth: ghi::BaseImageHandle,
	/// The mask, which post-scene passes read.
	mask: ghi::BaseImageHandle,
}

/// Creates one sink's mask images. Next, give them to [`MarkedPass::new`] in the sink's [`super::SinkTargets`].
pub(crate) fn create_marked_targets(render_pass_builder: &mut RenderPassBuilder<'_>) -> MarkedTargets {
	let mut target = |name, format, uses| -> ghi::BaseImageHandle {
		render_pass_builder
			.create_marked_target(ghi::resources::image::Builder::new(format, uses | ghi::Uses::Image).name(name))
			.into()
	};
	MarkedTargets {
		ids: target("Marked IDs", ghi::Formats::U32, ghi::Uses::RenderTarget | ghi::Uses::Storage),
		depth: target("Marked Depth", ghi::Formats::Depth32, ghi::Uses::DepthStencil),
		mask: target(crate::rendering::MARKED_TARGET, ghi::Formats::RGBA8UNORM, ghi::Uses::Storage),
	}
}

/// The `MarkedPass` struct draws one sink's mask of the marked entities, so passes after the scene can outline them
/// without knowing how the scene draws.
///
/// Each frame that marks entities, call [`Self::prepare`] and record what it returns after the opaque depth is done.
pub(crate) struct MarkedPass {
	targets: MarkedTargets,
	/// The base set and the sink's occlusion culling set, as every meshlet pass binds them.
	descriptor_sets: [ghi::DescriptorSetHandle; 2],
	mask_descriptor_set: ghi::DescriptorSetHandle,
	pipelines: Pipelines<1>,
}

/// The `MarkedDraw` struct holds what [`MarkedPass::prepare`] resolved for one frame's recording.
pub(super) struct MarkedDraw {
	targets: MarkedTargets,
	descriptor_sets: [ghi::DescriptorSetHandle; 2],
	ranges: [(MeshDispatch, Option<ghi::PipelineHandle>); 3],
	view: usize,
	extent: Extent,
	mask: ComputeStage,
}

impl MarkedPass {
	/// Binds the sink's mask `targets` and its opaque `scene_depth`, which tells hidden parts apart. `descriptor_sets`
	/// are the base set and the sink's occlusion culling set.
	pub(super) fn new(
		context: &mut ghi::implementation::Context,
		layouts: &SetLayouts,
		pipeline_manager: &PipelineManagerClient,
		descriptor_sets: [ghi::DescriptorSetHandle; 2],
		targets: MarkedTargets,
		scene_depth: ghi::BaseImageHandle,
	) -> Self {
		let mask_descriptor_set = layouts.create_set(context, set_layouts::MARKED, "Marked Descriptor Set", |set| {
			[
				set.image("ids", targets.ids),
				set.texture("depth", targets.depth),
				set.texture("scene_depth", scene_depth),
				set.image("mask", targets.mask),
			]
		});
		Self {
			targets,
			descriptor_sets,
			mask_descriptor_set,
			pipelines: Pipelines::request(pipeline_manager, ["marked"]),
		}
	}

	/// Prepares the mask of the instances `dispatches` lists, seen through `view` of the scene's views, at the output
	/// `extent`. `visibility` holds the opaque layer's pipelines: solid, masked, both again double-sided, and impostor.
	///
	/// Returns `None` while the mask's pipeline is still compiling, which holds the frame back.
	pub(super) fn prepare(
		&self,
		pipelines: &crate::rendering::pipelines::pipeline_compilation::ComputePipelines<'_>,
		visibility: [Option<ghi::PipelineHandle>; 5],
		dispatches: [MeshDispatch; 3],
		view: usize,
		extent: Extent,
	) -> Option<MarkedDraw> {
		let [pipeline] = self.pipelines.resolve(pipelines)?;
		let [_, _, solid, masked, impostor] = visibility;
		let [solid_work, masked_work, impostor_work] = dispatches;
		Some(MarkedDraw {
			targets: self.targets,
			descriptor_sets: self.descriptor_sets,
			ranges: [(solid_work, solid), (masked_work, masked), (impostor_work, impostor)],
			view,
			extent,
			mask: ComputeStage {
				label: "Marked Mask",
				pipeline,
				descriptor_sets: [self.mask_descriptor_set],
				extent,
				workgroup: Extent::square(8),
			},
		})
	}
}

impl MarkedDraw {
	/// Records the draw of the marked instances, which nothing occludes, then the mask made from it.
	pub(super) fn record(&self, c: &mut ghi::implementation::CommandBufferRecording) {
		use ghi::submission::command_buffer::{
			CommandBufferRecording as _, CommonCommandBufferMode as _, RasterizationRenderPassMode as _,
		};

		let attachments = [
			ghi::AttachmentInformation::color(
				self.targets.ids,
				ghi::Layouts::RenderTarget,
				VISIBILITY_CLEAR,
				ghi::StoreOp::Store,
			),
			ghi::AttachmentInformation::depth(
				self.targets.depth,
				ghi::Layouts::RenderTarget,
				ghi::LoadOp::Clear(ghi::ClearValue::Depth(0.0)),
				ghi::StoreOp::Store,
			),
		];
		c.start_region(|label| label.write_str("Marked Draw"));
		let mut pass = c.render_pass(self.extent, &attachments);
		let ranges = self.ranges.map(|(dispatch, pipeline)| (dispatch.use_in(&mut pass), pipeline));
		let sets = pass.use_sets(self.descriptor_sets);
		let bound = pass.begin();
		record_meshlet_dispatches(
			bound,
			&sets,
			OcclusionPhase::Disabled,
			ranges,
			self.view,
			1,
			0.0,
			0.0,
			self.extent,
			None,
		);
		bound.end_render_pass();
		c.end_region();
		record_compute_stages(c, None, std::slice::from_ref(&self.mask));
	}
}
