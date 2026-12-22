//! GPU light bucketing: splits each sink's view frustum into clusters and records which lights reach each one.
//!
//! Material evaluation shades a pixel with the lights of its cluster instead of the whole light table, so its cost
//! follows the lights near a pixel rather than the lights in the scene. Each light reaches as far as its exposed
//! illuminance stays above [`super::super::super::scene::LIGHT_REACH_THRESHOLD_LUX`].

use ghi::context::{Context as _, ContextCreate as _};
use ghi::submission::frame::Frame as _;
use utils::Extent;

use super::super::super::layout::shader_data::{LightClusterParameters, LightingData};
use super::super::super::layout::{LIGHT_CLUSTER_COUNT, LIGHT_CLUSTER_MASK_WORD_COUNT, LIGHT_CLUSTER_MASK_WORDS};
use super::super::Pipelines;
use crate::rendering::pipelines::visibility::layout::set_layouts;
use crate::rendering::render_pass::RenderPassFunction;
use crate::rendering::shaders::set_layout::SetLayouts;
use crate::rendering::{PipelineManagerClient, SetBinder, Sink};

/// The `LightClusterPass` struct buckets the light table into one sink's clusters before material evaluation reads them.
///
/// It runs once per sink and frame, before opaque and transparent material evaluation. Create it with
/// [`LightClusterPass::new`], which also binds its output into the material-evaluation descriptor set.
pub(in super::super) struct LightClusterPass {
	descriptor_set: ghi::DescriptorSetHandle,
	pipelines: Pipelines<1>,
	parameters: ghi::BufferHandle<LightClusterParameters>,
}

impl LightClusterPass {
	/// Returns this pass's compiled pipelines, or `None` while one is still compiling, which holds the frame back.
	pub(in super::super) fn pipelines(
		&self,
		pipelines: &crate::rendering::pipelines::pipeline_compilation::ComputePipelines<'_>,
	) -> Option<[ghi::PipelineHandle; 1]> {
		self.pipelines.resolve(pipelines)
	}

	/// Creates the cluster masks, binds them for material evaluation, and requests the bucketing pipeline.
	pub(in super::super) fn new(
		context: &mut ghi::implementation::Context,
		layouts: &SetLayouts,
		pipeline_manager: &PipelineManagerClient,
		lighting_data: ghi::BufferHandle<LightingData>,
		evaluation: SetBinder<'_>,
	) -> Self {
		let parameters = context.build_buffer(super::super::frame_buffer("Light Cluster Parameters"));
		let masks: ghi::BufferHandle<[u32; LIGHT_CLUSTER_MASK_WORD_COUNT]> =
			context.build_buffer(ghi::resources::buffer::Builder::new(ghi::Uses::Storage).name("Light Cluster Masks"));
		context.write(&[
			evaluation.buffer("light_cluster_masks", masks),
			evaluation.buffer("light_cluster_parameters", parameters),
		]);
		let descriptor_set = layouts.create_set(context, set_layouts::LIGHT_CLUSTERS, "Light Cluster Descriptor Set", |set| {
			[
				set.buffer("lighting_data", lighting_data),
				set.buffer("light_cluster_parameters", parameters),
				set.buffer("light_cluster_masks", masks),
			]
		});

		Self {
			descriptor_set,
			pipelines: Pipelines::request(pipeline_manager, ["light-clusters"]),
			parameters,
		}
	}

	/// Returns the buffer this pass uploads the sink's cluster grid into, which the decal-cluster pass buckets decals
	/// into too.
	pub(in super::super) fn parameters(&self) -> ghi::BufferHandle<LightClusterParameters> {
		self.parameters
	}

	/// Uploads this frame's cluster layout for `sink` and returns the bucketing recording.
	pub(in super::super) fn prepare(
		&self,
		frame: &mut ghi::implementation::Frame,
		sink: &Sink,
		pipeline: ghi::PipelineHandle,
	) -> impl RenderPassFunction + use<> {
		*frame.map(self.parameters) = LightClusterParameters::from(sink.view());
		// One workgroup per cluster, and one thread per mask word of 32 lights.
		let workgroup_size = LIGHT_CLUSTER_MASK_WORDS as u32;
		let stage = super::super::ComputeStage {
			label: "Light Clusters",
			pipeline,
			descriptor_sets: [self.descriptor_set],
			extent: Extent::line(LIGHT_CLUSTER_COUNT as u32 * workgroup_size),
			workgroup: Extent::line(workgroup_size),
		};

		move |c| super::super::record_compute_stages(c, None, &[stage])
	}
}
