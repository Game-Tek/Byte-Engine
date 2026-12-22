//! GPU decal bucketing: records which decals' boxes overlap each of one sink's light clusters.
//!
//! The opaque evaluation shaders blend a pixel's decals from its cluster instead of the whole decal table, so their cost
//! follows the decals near a pixel rather than the decals in the scene. See the rendering reference's decals.

use ghi::context::{Context as _, ContextCreate as _};
use utils::Extent;

use super::super::super::layout::shader_data::{DecalTable, LightClusterParameters};
use super::super::super::layout::{DECAL_CLUSTER_MASK_WORD_COUNT, DECAL_CLUSTER_MASK_WORDS, LIGHT_CLUSTER_COUNT};
use super::super::Pipelines;
use crate::rendering::pipelines::visibility::layout::set_layouts;
use crate::rendering::render_pass::RenderPassFunction;
use crate::rendering::shaders::set_layout::SetLayouts;
use crate::rendering::{PipelineManagerClient, SetBinder};

/// The `DecalClusterPass` struct buckets the decal table into one sink's light clusters before the opaque evaluation
/// shaders read them.
///
/// Every material evaluation mode creates it, unless the project leaves decals out. It runs once per sink and frame, after the light-cluster pass,
/// whose cluster parameters it reads, and only in frames with decals. Create it with [`DecalClusterPass::new`], which
/// also binds the table and its masks into the material-evaluation descriptor set.
pub(in super::super) struct DecalClusterPass {
	descriptor_set: ghi::DescriptorSetHandle,
	pipelines: Pipelines<1>,
}

impl DecalClusterPass {
	/// Creates the decal masks, binds them and `decal_table` for material evaluation, and requests the bucketing
	/// pipeline. `cluster_parameters` is the light-cluster pass's upload of the sink's cluster grid.
	pub(in super::super) fn new(
		context: &mut ghi::implementation::Context,
		layouts: &SetLayouts,
		pipeline_manager: &PipelineManagerClient,
		decal_table: ghi::BufferHandle<DecalTable>,
		cluster_parameters: ghi::BufferHandle<LightClusterParameters>,
		evaluation: SetBinder<'_>,
	) -> Self {
		let masks: ghi::BufferHandle<[u32; DECAL_CLUSTER_MASK_WORD_COUNT]> =
			context.build_buffer(ghi::resources::buffer::Builder::new(ghi::Uses::Storage).name("Decal Cluster Masks"));
		context.write(&[
			evaluation.buffer("decal_table", decal_table),
			evaluation.buffer("decal_cluster_masks", masks),
		]);
		let descriptor_set = layouts.create_set(context, set_layouts::DECAL_CLUSTERS, "Decal Cluster Descriptor Set", |set| {
			[
				set.buffer("decal_table", decal_table),
				set.buffer("light_cluster_parameters", cluster_parameters),
				set.buffer("decal_cluster_masks", masks),
			]
		});

		Self {
			descriptor_set,
			pipelines: Pipelines::request(pipeline_manager, ["decal-clusters"]),
		}
	}

	/// Returns this pass's compiled pipelines, or `None` while one is still compiling, which holds the frame back.
	pub(in super::super) fn pipelines(
		&self,
		pipelines: &crate::rendering::pipelines::pipeline_compilation::ComputePipelines<'_>,
	) -> Option<[ghi::PipelineHandle; 1]> {
		self.pipelines.resolve(pipelines)
	}

	/// Returns the bucketing recording for a frame whose decal table holds `decal_count` decals, or `None` when it holds
	/// none, since the surface shaders then read no mask.
	pub(in super::super) fn prepare(
		&self,
		pipeline: ghi::PipelineHandle,
		decal_count: u32,
	) -> Option<impl RenderPassFunction + use<>> {
		if decal_count == 0 {
			return None;
		}
		// One workgroup per cluster, and one thread per mask word of 32 decals.
		let workgroup_size = DECAL_CLUSTER_MASK_WORDS as u32;
		let stage = super::super::ComputeStage {
			label: "Decal Clusters",
			pipeline,
			descriptor_sets: [self.descriptor_set],
			extent: Extent::line(LIGHT_CLUSTER_COUNT as u32 * workgroup_size),
			workgroup: Extent::line(workgroup_size),
		};

		Some(move |c: &mut ghi::implementation::CommandBufferRecording| super::super::record_compute_stages(c, None, &[stage]))
	}
}
