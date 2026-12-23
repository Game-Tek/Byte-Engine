//! Material dispatch bookkeeping and evaluation: count list entries per evaluation slot, prefix-sum offsets, list each
//! slot's pixels, or its 8 x 8 tiles and the pixels of its other tiles, shade.
//!
//! Materials that compile to the same evaluation pipeline share one slot, so they share one list and one dispatch.
//! See [`MaterialEvaluation`]. The pipelines and pipeline-tiles modes run the same passes and shaders, which compile
//! for one kind of list through the project's tile threshold; see
//! [`VisibilityFeatures::tile_threshold`](super::super::VisibilityFeatures::tile_threshold). In the uber
//! material evaluation mode, each phase's uber shader shades the whole screen in tiles instead, and none of the
//! prepasses run.

use utils::Extent;

use super::super::layout::set_layouts;
use super::super::layout::shader_data::MaterialEvaluationPushConstant;
use super::super::layout::{ActiveEvaluationMask, MAX_MATERIALS, MAX_PIXEL_MAPPING_ENTRIES};
use super::super::materials::features::UberVariant;
use super::super::materials::shader_generator::UBER_WORKGROUP;
use super::super::scene::MaterialEvaluation;
use super::deferred::DeferredEvaluation;
use super::{IndirectDiffuseSource, Pipelines};
use crate::rendering::pipelines::visibility::materials::features::MATERIAL_PREPASS_PIPELINES;
use crate::rendering::render_pass::RenderPassFunction;
use crate::rendering::shaders::set_layout::SetLayouts;
use crate::rendering::{PipelineManagerClient, SetBinder, SetLayout};

/// Threads of the one workgroup that scans every evaluation slot's count into offsets. `material-offset.besl` and its
/// `.bead` file assume this size and four slots per thread. There are never more slots than materials.
const MATERIAL_OFFSET_WORKGROUP_SIZE: u32 = 256;
const _: () = assert!(
	MAX_MATERIALS == MATERIAL_OFFSET_WORKGROUP_SIZE as usize * 4,
	"Update the material offset scan in `material-offset.besl` when the material limit changes."
);

/// Returns whether this frame contains geometry of the requested visibility phase whose material uses one evaluation slot.
pub(super) fn evaluation_is_active(active_evaluations: &ActiveEvaluationMask, evaluation_index: u32) -> bool {
	let evaluation_index = evaluation_index as usize;
	active_evaluations
		.get(evaluation_index / u64::BITS as usize)
		.is_some_and(|word| word & (1u64 << (evaluation_index % u64::BITS as usize)) != 0)
}

/// The workgroup of the count and mapping passes: a 16 x 16 quad of four 8 x 8 tiles, one pixel a thread.
const MATERIAL_DISPATCH_WORKGROUP: Extent = Extent::square(16);

/// Returns the threads of a count or mapping dispatch over a sink of `extent`: one [`MATERIAL_DISPATCH_WORKGROUP`] per
/// quad, with the 16 quads of each 64 x 64-pixel block in one row of workgroups. `material_dispatch_tile` in
/// `layouts/pixel_materials.besl` reads the tiles back from this shape, in Morton order inside each block.
fn material_dispatch_threads(extent: Extent) -> Extent {
	Extent::rectangle(extent.width().div_ceil(64) * 16 * 16, extent.height().div_ceil(64) * 16)
}

/// The `MaterialPrepasses` struct runs the three compute passes that turn the visibility buffer into one list per
/// evaluation slot, of its pixels, or of its 8 x 8 tiles and the pixels of its other tiles.
pub(super) struct MaterialPrepasses {
	/// The base set, the sink's visibility set, and its material-evaluation set, whose lit target and histories pixel
	/// mapping zeroes where no surface was drawn.
	pub(super) descriptor_sets: [ghi::DescriptorSetHandle; 3],
	/// Each slot's tiles, pixels, and idle threads, as `MaterialCount` in `layouts/material_dispatch.besl` lays them
	/// out.
	pub(super) count_buffer: ghi::BufferHandle<[[u32; MAX_MATERIALS]; 3]>,
	/// How many of each slot's pixels the idle threads of its tiles claimed while evaluation ran, which every phase
	/// starts from zero.
	claims_buffer: ghi::BufferHandle<[u32; MAX_MATERIALS]>,
	/// The indirect dispatch of every evaluation slot, which the offset pass writes and material evaluation runs.
	pub(super) evaluation_dispatches: ghi::BufferHandle<[[u32; 3]; MAX_MATERIALS]>,
	/// The count, offset, and pixel-mapping pipelines.
	pipelines: Pipelines<3>,
}

impl MaterialPrepasses {
	/// Returns this pass's compiled pipelines, or `None` while one is still compiling, which holds the frame back.
	pub(super) fn pipelines(
		&self,
		pipelines: &crate::rendering::pipelines::pipeline_compilation::ComputePipelines<'_>,
	) -> Option<[ghi::PipelineHandle; 3]> {
		self.pipelines.resolve(pipelines)
	}

	/// Creates the buffers the prepasses write and material evaluation reads, binds them in the sink's visibility buffer
	/// set, and requests the prepass pipelines.
	///
	/// `visibility_ids` is the sink's visibility ID target, which the prepasses find the pixels' materials through, and
	/// `shading_rate` the tile rates that leave pixels out of the lists, present when the project builds variable rate
	/// shading in. Next, call
	/// [`Self::record`] each frame, and pass [`Self::evaluation_dispatches`] to [`MaterialEvaluationPass::prepare`].
	pub(super) fn new(
		context: &mut ghi::implementation::Context,
		layouts: &SetLayouts,
		pipeline_manager: &PipelineManagerClient,
		base_descriptor_set: ghi::DescriptorSetHandle,
		visibility: SetBinder<'_>,
		material_evaluation_descriptor_set: ghi::DescriptorSetHandle,
		visibility_ids: ghi::BaseImageHandle,
		shading_rate: Option<ghi::BaseImageHandle>,
	) -> Self {
		use ghi::context::{Context as _, ContextCreate as _};

		// The dispatch passes write the pixel lists through one set, and material evaluation reads them through
		// another, so evaluation is not an access that the next dispatch has to wait for.
		let material_buffer = |name, extra_uses| {
			ghi::resources::buffer::Builder::new(ghi::Uses::Storage | ghi::Uses::TransferDestination | extra_uses).name(name)
		};
		let material_count = context.build_buffer(material_buffer("Material Count", ghi::Uses::empty()));
		let material_offset: ghi::BufferHandle<[u32; MAX_MATERIALS]> =
			context.build_buffer(material_buffer("Material Offset", ghi::Uses::empty()));
		// One cursor for pixels or tiles, and one for the pixels of a tile list.
		let material_offset_scratch: ghi::BufferHandle<[[u32; MAX_MATERIALS]; 2]> =
			context.build_buffer(material_buffer("Material Offset Scratch", ghi::Uses::empty()));
		let material_claims = context.build_buffer(material_buffer("Material Claims", ghi::Uses::empty()));
		let evaluation_dispatches =
			context.build_buffer(material_buffer("Material Evaluation Dispatches", ghi::Uses::Indirect));
		let pixel_mapping: ghi::BufferHandle<[[u16; 2]; MAX_PIXEL_MAPPING_ENTRIES]> =
			context.build_buffer(material_buffer("Material XY", ghi::Uses::empty()));
		let material_dispatch_descriptor_set = layouts.create_set(
			context,
			set_layouts::MATERIAL_DISPATCH,
			"Material Dispatch Descriptor Set",
			|set| {
				// Without variable rate shading the prepasses leave out the rate test, so nothing is bound there.
				[
					set.buffer("material_count_buffer", material_count),
					set.buffer("material_offset_buffer", material_offset),
					set.buffer("material_offset_scratch_buffer", material_offset_scratch),
					set.buffer("material_evaluation_dispatches", evaluation_dispatches),
					set.buffer("pixel_mapping_buffer", pixel_mapping),
					set.image("visibility", visibility_ids),
				]
				.into_iter()
				.chain(shading_rate.map(|rates| set.image("shading_rate", rates)))
				.collect::<Vec<_>>()
			},
		);
		context.write(&[
			visibility.buffer("material_count", material_count),
			visibility.buffer("material_offset", material_offset),
			visibility.buffer("pixel_mapping", pixel_mapping),
			visibility.buffer("material_claims", material_claims),
		]);

		Self {
			descriptor_sets: [
				base_descriptor_set,
				material_dispatch_descriptor_set,
				material_evaluation_descriptor_set,
			],
			count_buffer: material_count,
			claims_buffer: material_claims,
			evaluation_dispatches,
			pipelines: Pipelines::request(pipeline_manager, MATERIAL_PREPASS_PIPELINES),
		}
	}

	/// Records count, offset, and pixel-mapping for the visibility buffer currently in `extent`.
	///
	/// Pixel mapping also zeroes the lit target and the histories at every pixel no surface covered, so the background
	/// and the next frame's rays never read light of an older frame there.
	pub(super) fn record(
		&self,
		c: &mut ghi::implementation::CommandBufferRecording,
		extent: Extent,
		[count, offset, pixel_mapping]: [ghi::PipelineHandle; 3],
	) {
		use ghi::submission::command_buffer::{
			BoundComputePipelineMode as _, BoundPipelineLayoutMode as _, CommandBufferRecording as _,
			CommonCommandBufferMode as _,
		};

		let stage = |label, pipeline, extent, workgroup| super::ComputeStage {
			label,
			pipeline,
			descriptor_sets: self.descriptor_sets,
			extent,
			workgroup,
		};
		let quad_threads = material_dispatch_threads(extent);
		let offset_threads = Extent::line(MATERIAL_OFFSET_WORKGROUP_SIZE);
		// The offset pass reads these counts without resetting them, and evaluation claims pixels from zero, so clear
		// both before every dispatch.
		c.clear_buffers(&[self.count_buffer.into(), self.claims_buffer.into()]);
		super::record_compute_stages(
			c,
			None,
			&[
				stage("Material Count", count, quad_threads, MATERIAL_DISPATCH_WORKGROUP),
				stage("Material Offset", offset, offset_threads, offset_threads),
			],
		);
		c.start_region(|label| label.write_str("Pixel Mapping"));
		let c = c.bind_compute_pipeline(pixel_mapping);
		c.bind_descriptor_sets(&self.descriptor_sets);
		c.dispatch(ghi::DispatchExtent::new(quad_threads, MATERIAL_DISPATCH_WORKGROUP));
		c.end_region();
	}
}

/// The `ScreenSpaceLighting` struct names the screen-space lighting passes that ran this frame, so opaque material
/// evaluation reads only the images they wrote.
#[derive(Clone, Copy)]
pub(super) struct ScreenSpaceLighting {
	/// An ambient occlusion technique wrote the ambient occlusion map and the bent normal.
	pub(super) ambient_occlusion: bool,
	/// SSGI lit the frame, so material evaluation must write the diffuse radiance its next frame's rays read.
	pub(super) ssgi: bool,
	/// The source that wrote the indirect diffuse images, if one did.
	pub(super) indirect_diffuse: Option<IndirectDiffuseSource>,
	/// Whether any active opaque material scatters below its surface, gating `subsurface_albedo` writes.
	pub(super) subsurface_active: bool,
}

impl ScreenSpaceLighting {
	/// Returns the push constant of a material evaluation shader that shades evaluation slot `evaluation_index` from
	/// the camera at `camera_view` with these passes' results, and shows the debug views `shown` names.
	pub(super) fn push_constant(
		self,
		evaluation_index: u32,
		camera_view: usize,
		shown: crate::rendering::ShownDebugViews,
	) -> MaterialEvaluationPushConstant {
		MaterialEvaluationPushConstant::new(
			evaluation_index,
			[
				u32::from(self.ambient_occlusion),
				u32::from(self.ssgi),
				self.indirect_diffuse.map_or(0, IndirectDiffuseSource::push_constant),
			],
			camera_view as u32,
			shown.first_slot,
			shown.views,
			self.subsurface_active,
		)
	}
}

/// The `MaterialEvaluationPass` struct shades every evaluation slot's pixel list into the lit target.
///
/// The opaque phase also writes diffuse-only radiance into this frame's copy of the diffuse radiance history while SSGI
/// lights the frame. The next frame's SSGI rays read it, and its reflection rays read this frame's copy of the lit
/// target.
pub(super) struct MaterialEvaluationPass {
	/// The layout of [`Self::descriptor_set`], which names its bindings for the passes and the manager that write it.
	pub(super) layout: SetLayout,
	pub(super) base_descriptor_set: ghi::DescriptorSetHandle,
	pub(super) visibility_descriptor_set: ghi::DescriptorSetHandle,
	/// The material-evaluation-only set, which also carries the environment.
	pub(super) descriptor_set: ghi::DescriptorSetHandle,
	/// The sun's cascades, which blended surfaces filter; see [`super::lighting::sun_visibility::SunVisibilityPass`].
	pub(super) directional_shadows_descriptor_set: ghi::DescriptorSetHandle,
	/// The G-buffer and lighting pipeline of a deferred bake, whose opaque phase draws them in one render pass.
	pub(super) deferred: Option<DeferredEvaluation>,
}

impl MaterialEvaluationPass {
	/// Prepares the opaque phase's material evaluation, which writes the lit target the transparent phase composites
	/// over.
	///
	/// Records one dispatch for each of `evaluations` that `active_evaluations` marks. `shown` is what
	/// [`crate::rendering::DebugViews::shown`] reports for the material views this frame.
	///
	/// With `lists`, the indirect dispatches the material prepasses wrote, each evaluation shades its slot's list.
	/// Without them, the uber shader shades the sink's `extent` in [`UBER_WORKGROUP`] tiles, and dispatches even when no
	/// opaque instance is active, because it also writes the background's zeros, which pixel mapping writes in the list
	/// modes. Every pixel is rebuilt and shaded from the sink's camera at `camera_view` in the scene's views.
	///
	/// In a deferred bake, `lighting_pipeline` holds the compiled lighting pipelines and, in a frame that writes motion,
	/// the background's, and the evaluations are surface shaders: the phase records the deferred render pass instead,
	/// see [`DeferredEvaluation::record`].
	pub(super) fn prepare<'a>(
		&self,
		camera_view: usize,
		evaluations: &'a [MaterialEvaluation],
		active_evaluations: &'a ActiveEvaluationMask,
		lists: Option<ghi::BufferHandle<[[u32; 3]; MAX_MATERIALS]>>,
		extent: Extent,
		screen_space_lighting: ScreenSpaceLighting,
		shown: crate::rendering::ShownDebugViews,
		lighting_pipeline: Option<(
			bool,
			ghi::PipelineHandle,
			Option<(ghi::PipelineHandle, ([u32; 2], Extent))>,
			Option<ghi::PipelineHandle>,
		)>,
	) -> impl RenderPassFunction + use<'a> {
		let deferred = self
			.deferred
			.as_ref()
			.and_then(DeferredEvaluation::handles)
			.zip(lighting_pipeline);
		let descriptor_sets = [
			self.base_descriptor_set,
			self.visibility_descriptor_set,
			self.descriptor_set,
			self.directional_shadows_descriptor_set,
		];
		let clears_background = lists.is_none();

		move |c| {
			use ghi::submission::command_buffer::{
				BoundComputePipelineMode as _, BoundPipelineLayoutMode as _, CommandBufferRecording as _,
				CommonCommandBufferMode as _,
			};

			let active = evaluations
				.iter()
				// The uber shader that writes the background runs every frame; any other evaluation runs for its instances.
				.filter(|evaluation| {
					(clears_background && evaluation.index == UberVariant::BACKGROUND.evaluation_index())
						|| evaluation_is_active(active_evaluations, evaluation.index)
				});
			c.start_region(|label| label.write_str("Opaque Material Evaluation"));
			if let Some((deferred, (use_indirect, lighting_pipeline, local_lighting, background))) = deferred {
				deferred.record(
					c,
					extent,
					use_indirect,
					active.map(|evaluation| {
						if use_indirect {
							evaluation.pipeline
						} else {
							evaluation.compact_pipeline.unwrap_or(evaluation.pipeline)
						}
					}),
					lighting_pipeline,
					local_lighting,
					background,
					descriptor_sets,
					// The uber shaders read no evaluation index.
					screen_space_lighting.push_constant(0, camera_view, shown),
				);
				c.end_region();
				return;
			}
			// Pixel mapping gave every pixel to exactly one evaluation slot, so no two dispatches touch the same pixel
			// of the lit target or the histories, and they can overlap instead of each waiting for the last one's
			// writes. A tile in several slots' lists runs in each of their dispatches, but each returns at the other
			// slots' pixels.
			c.unordered(|c| {
				// Every evaluation has its own pipeline.
				for evaluation in active {
					c.start_region(|label| label.write_str(&evaluation.name));
					let c = c.bind_compute_pipeline(evaluation.pipeline);
					c.bind_descriptor_sets(&descriptor_sets);
					c.write_push_constant(0, screen_space_lighting.push_constant(evaluation.index, camera_view, shown));
					match lists {
						Some(dispatches) => c.indirect_dispatch(dispatches, evaluation.index as usize),
						None => c.dispatch(ghi::DispatchExtent::new(extent, UBER_WORKGROUP)),
					}
					c.end_region();
				}
			});
			c.end_region();
		}
	}
}
