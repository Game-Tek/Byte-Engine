//! Per-sink GPU work: shadows, light clusters, visibility rasterization, material prepasses, the cascade fit, the
//! max and min depth pyramids, sun visibility, ambient occlusion, SSGI or the surfel or probe resolve, material
//! evaluation, which also traces screen-space reflections, and the light of the height fog. Ambient occlusion runs only while its settings enable it, and SSGI, surfel
//! GI, and probe GI only in frames they light; see [`IndirectDiffuseSource`].
//!
//! One [`VisibilityRenderPass`] exists per sink. It owns the sink's images, buffers, and descriptor sets, and
//! [`VisibilityRenderPass::prepare`] turns the frame's [`RenderInfo`] into one ordered recording, timing each stage
//! with the sink's [`StageCounters`] so the inspector reports where the pass's GPU time goes.

mod backdrop;
mod deferred;
mod indirect;
mod lighting;
mod materials;
mod min_depth_pyramid;
mod occlusion;
mod screen_query;
mod shading_rate;
mod transparent;
mod velocity;
mod visibility;

use ghi::context::{Context as _, ContextCreate as _};
use utils::Extent;

// The passes build their buffers and samplers with the shared builders.
use super::layout::builders::{border_sampler, device_buffer, frame_buffer, point_sampler, readback_buffer};

/// The `ComputeStage` struct is one dispatch of a visibility compute subpass, so every subpass records the same way
/// through [`record_compute_stages`].
///
/// `N` is how many descriptor sets the stage binds, in binding order.
#[derive(Clone, Copy)]
pub(super) struct ComputeStage<const N: usize = 1> {
	pub(super) label: &'static str,
	pub(super) pipeline: ghi::PipelineHandle,
	pub(super) descriptor_sets: [ghi::DescriptorSetHandle; N],
	pub(super) extent: Extent,
	pub(super) workgroup: Extent,
}

/// Records each stage in its own debug region, nested inside `region` when one is given.
///
/// Nothing is recorded for an empty stage list, not even `region`.
pub(super) fn record_compute_stages<const N: usize>(
	c: &mut ghi::implementation::CommandBufferRecording,
	region: Option<&'static str>,
	stages: &[ComputeStage<N>],
) {
	use ghi::submission::command_buffer::{
		BoundComputePipelineMode as _, BoundPipelineLayoutMode as _, CommonCommandBufferMode as _,
	};

	if stages.is_empty() {
		return;
	}
	if let Some(region) = region {
		c.start_region(|label| label.write_str(region));
	}
	for stage in stages {
		c.start_region(|label| label.write_str(stage.label));
		let c = c.bind_compute_pipeline(stage.pipeline);
		c.bind_descriptor_sets(&stage.descriptor_sets);
		c.dispatch(ghi::DispatchExtent::new(stage.extent, stage.workgroup));
		c.end_region();
	}
	if region.is_some() {
		c.end_region();
	}
}

/// The `Pipelines` struct holds the fixed pipelines one visibility pass draws or dispatches with, so every pass
/// requests them at creation and resolves them each frame the same way.
pub(super) struct Pipelines<const N: usize>([crate::rendering::PipelineRef; N]);

impl<const N: usize> Pipelines<N> {
	/// Requests the pipeline asset `byte_engine/rendering/visibility/{name}.pipeline` for each name. Next, call
	/// [`Self::resolve`] each frame.
	pub(super) fn request(pipeline_manager: &PipelineManagerClient, names: [&str; N]) -> Self {
		Self(names.map(|name| pipeline_manager.request_pipeline(&format!("byte_engine/rendering/visibility/{name}.pipeline"))))
	}

	/// Returns the compiled pipelines in request order, or `None` while any is still compiling.
	pub(super) fn resolve(&self, pipeline_manager: &PipelineManagerClient) -> Option<[ghi::PipelineHandle; N]> {
		let pipelines = self.0.map(|pipeline| pipeline_manager.pipeline(pipeline));
		pipelines.iter().all(Option::is_some).then(|| pipelines.map(Option::unwrap))
	}
}

impl Pipelines<2> {
	/// Requests the solid raster pipelines of `stem`: the one-sided one, then the double-sided one,
	/// `double-sided-{stem}`. Pair them with the masked ones of the coverage shaders through [`opaque_layer_pipelines`].
	pub(super) fn sides(pipeline_manager: &PipelineManagerClient, stem: &str) -> Self {
		Self(["", "double-sided-"].map(|variant| {
			pipeline_manager.request_pipeline(&format!("byte_engine/rendering/visibility/{variant}{stem}.pipeline"))
		}))
	}
}

/// Resolves the pipelines of a pass that may not run this frame: `Some(None)` when `pass` is `None`, and `None` while
/// one of its pipelines is still compiling, which holds the frame back.
pub(super) fn optional_pipelines<P, const N: usize>(
	pass: Option<P>,
	resolve: impl FnOnce(P) -> Option<[ghi::PipelineHandle; N]>,
) -> Option<Option<[ghi::PipelineHandle; N]>> {
	match pass {
		Some(pass) => resolve(pass).map(Some),
		None => Some(None),
	}
}

/// Returns the pipeline of each opaque-layer work range, in the order of [`PhaseDispatches::opaque_layer`]: solid,
/// masked, double-sided, and double-sided masked. `solid` and `masked` each hold a pass's one-sided pipeline, then its
/// double-sided one. The masked ones are `None` until the coverage shaders compile, and no masked instance is admitted
/// before.
pub(super) fn opaque_layer_pipelines(
	[solid, double_sided]: [ghi::PipelineHandle; 2],
	masked: Option<[ghi::PipelineHandle; 2]>,
) -> [Option<ghi::PipelineHandle>; 4] {
	[
		Some(solid),
		masked.map(|[masked, _]| masked),
		Some(double_sided),
		masked.map(|[_, masked]| masked),
	]
}

/// Clears a visibility ID attachment to `VISIBILITY_EMPTY` (see `layouts/scene_records.besl`), which no drawn
/// triangle's ID equals, so a pixel no draw covers reads as empty.
pub(super) const VISIBILITY_CLEAR: ghi::LoadOp = ghi::LoadOp::Clear(ghi::ClearValue::Integer(u32::MAX, 0, 0, 0));

/// Records one mesh dispatch per non-empty work range and batch of up to [`MAX_TASK_VIEWS`] views. The batches draw
/// `view_count` packed views from `view_base` into consecutive layers from zero.
///
/// `descriptor_sets` start with the base set and a sink's [`OcclusionCulling::descriptor_set`]; a pass whose fragment
/// stage reads more sets appends them. The shared task shader declares the occlusion resources, so every pass binds
/// them, but only `occlusion` other than [`OcclusionPhase::Disabled`] uses them. `minimum_caster_extent` is the
/// narrowest instance, in normalized device units across x, that orthographic views draw; pass zero for perspective
/// views and to draw every size. `view_texels` is how many texels span each view's square target, for shadow views,
/// which draw each instance at the coarsest detail level their texels show; pass zero for the camera's views, which
/// draw the level each instance record names. `viewport` is the render target's pixel extent, which mesh shaders use
/// for per-triangle subpixel culling. Call it inside a render pass whose attachments hold `view_count` layers, one unlayered
/// target for one view, or no attachments when the fragment stage writes through atomics, as the virtual shadow page
/// draw does.
pub(super) fn record_meshlet_dispatches(
	c: &mut impl ghi::submission::command_buffer::RasterizationRenderPassMode,
	descriptor_sets: &[ghi::DescriptorSetHandle],
	occlusion: OcclusionPhase,
	ranges: impl IntoIterator<Item = (MeshDispatch, Option<ghi::PipelineHandle>)>,
	view_base: usize,
	view_count: usize,
	minimum_caster_extent: f32,
	view_texels: f32,
	viewport: Extent,
	evaluation: Option<MaterialEvaluationPushConstant>,
) {
	use ghi::submission::command_buffer::{BoundPipelineLayoutMode as _, BoundRasterizationPipelineMode as _};

	for (dispatch, pipeline) in ranges {
		if dispatch.is_empty() {
			continue;
		}
		let Some(pipeline) = pipeline else {
			unreachable!("A work range that holds instances has a pipeline: masked instances wait for the coverage shaders.");
		};
		let c = c.bind_raster_pipeline(pipeline);
		c.bind_descriptor_sets(descriptor_sets);
		// A forward fragment shader reads material evaluation's push constant after the draw's; see
		// `MESHLET_DRAW_PUSH_CONSTANT_SIZE`.
		if let Some(evaluation) = evaluation {
			c.write_push_constant(MESHLET_DRAW_PUSH_CONSTANT_SIZE, evaluation);
		}
		// The large instances' workgroups, then the ones small instances' meshlets share. The GPU counted both, so a
		// range without work dispatches no workgroups.
		for shared_lanes in [0, 1] {
			let range = dispatch.phase * 2 + shared_lanes;
			for first_layer in (0..view_count).step_by(MAX_TASK_VIEWS) {
				let batch_views = (view_count - first_layer).min(MAX_TASK_VIEWS);
				c.write_push_constant(
					0,
					[
						range,
						(view_base + first_layer) as u32,
						first_layer as u32,
						batch_views as u32,
						occlusion as u32,
						minimum_caster_extent.to_bits(),
						shared_lanes,
						view_texels.to_bits(),
						(viewport.width() as f32).to_bits(),
						(viewport.height() as f32).to_bits(),
					],
				);
				c.dispatch_meshes_indirect(dispatch.records, range as usize);
			}
		}
	}
}

pub(crate) use indirect::ambient_occlusion::gtao::GtaoSettings;
use indirect::ambient_occlusion::{AmbientOcclusionEvaluation, AmbientOcclusionPasses};
use indirect::probe_gi::ProbeResolvePass;
pub(crate) use indirect::reflections::ReflectionSettings;
use indirect::reflections::ScreenSpaceReflections;
use indirect::ssgi::SsgiPass;
use indirect::subsurface::SubsurfacePass;
use indirect::surfel_gi::SurfelResolvePass;
use lighting::decal_clusters::DecalClusterPass;
use lighting::fog_light::FogLightPass;
pub(crate) use lighting::fog_light::create_fog_light_target;
use lighting::light_clusters::LightClusterPass;
use lighting::shadows::CascadeFitPass;
use lighting::sun_visibility::SunVisibilityPass;

use self::backdrop::BackdropPass;
pub(crate) use self::backdrop::create_backdrop_target;
pub(crate) use self::deferred::{
	DeferredTargets, GBUFFER_ATTACHMENTS, LIGHTING_LOCAL_PIPELINE as DEFERRED_LIGHTING_LOCAL_PIPELINE,
	LIGHTING_PIPELINE as DEFERRED_LIGHTING_PIPELINE, SURFACE_PIPELINE as DEFERRED_SURFACE_PIPELINE, create_gbuffer_targets,
	local_lights_scissor,
};
pub(crate) use self::indirect::ambient_occlusion::cortao::{CortaoSettings, CortaoTables};
// Only the shader fixtures and the layout tests build the stages' constants and tables outside the pass.
#[cfg(test)]
pub(crate) use self::indirect::ambient_occlusion::cortao::{
	CortaoShaderParameters, bent_normal_lookup_table, cortao_shader_parameters, occluder_lookup_table,
};
pub(crate) use self::indirect::ambient_occlusion::{
	AmbientOcclusion, AmbientOcclusionSettings, AmbientOcclusionTargets, AmbientOcclusionTechnique,
	create_ambient_occlusion_targets,
};
pub(crate) use self::indirect::probe_gi::{
	DEFAULT_PROBE_RAY_BUDGET, DEFAULT_PROBE_SPACING, PROBE_RAY_BUDGET_RANGE, PROBE_RAYS, PROBE_SPACING_RANGE, ProbeFrame,
	ProbeGiSettings, ProbeSchedule, ProbeVolume,
};
pub(crate) use self::indirect::ray_hits::{RayHits, RayTracing};
pub(crate) use self::indirect::ssgi::{
	IndirectDiffuseTargets, create_diffuse_radiance_target, create_indirect_diffuse_targets,
};
pub(crate) use self::indirect::subsurface::{SubsurfaceTargets, create_subsurface_targets};
pub(crate) use self::indirect::surfel_gi::{
	DEFAULT_SURFEL_CAPACITY, DEFAULT_SURFEL_RAY_BUDGET, MAX_SURFEL_RAY_BUDGET, SURFEL_CAPACITY_RANGE, SURFEL_RAY_BUDGET_STEP,
	SurfelFrame, SurfelGiSettings, SurfelLight, SurfelPool, SurfelPoolCounts, SurfelTargets, create_surfel_targets,
};
#[cfg(test)]
pub(crate) use self::lighting::fog_light::{FogLightShaderParameters, fog_light_shader_parameters};
#[cfg(test)]
pub(crate) use self::lighting::shadows::{DIRECTIONAL_SHADOW_PYRAMID_FIRST_LEVEL, DIRECTIONAL_SHADOW_PYRAMID_LAST_LEVEL};
pub(crate) use self::lighting::shadows::{DIRECTIONAL_SHADOW_RESOLUTION_MULTIPLE, ShadowMaps, ShadowWork, SunCascades};
pub(crate) use self::lighting::sun_visibility::{ContactShadowSettings, SunVisibilityTargets, create_sun_visibility_targets};
pub(crate) use self::lighting::virtual_shadows::{VirtualShadowMaps, VirtualShadowMark};
use self::materials::{MaterialEvaluationPass, MaterialPrepasses, ScreenSpaceLighting, evaluation_is_active};
use self::min_depth_pyramid::MinDepthPyramidPass;
// Only the layout tests compare the record with the stride its layer reflects.
#[cfg(test)]
pub(crate) use self::min_depth_pyramid::ScreenViewData;
use self::occlusion::OcclusionCulling;
pub(crate) use self::occlusion::OcclusionPhase;
use self::screen_query::ScreenQueryPass;
pub(crate) use self::screen_query::{NO_INSTANCE, SCREEN_QUERY_CAPACITY, ScreenQueryStages};
use self::shading_rate::{FilledImages, ShadingRatePass};
pub(crate) use self::shading_rate::{ShadingRateSettings, ShadingRateTargets, create_shading_rate_targets};
pub(crate) use self::transparent::{
	TRANSPARENT_FORWARD_PIPELINE, TRANSPARENT_LIT_ATTACHMENT, create_transparent_reflection_targets,
};
use self::transparent::{TransparentPass, TransparentReflectionTargets, TransparentTargets};
use self::velocity::MotionState;
#[cfg(test)]
pub(crate) use self::velocity::{MotionParameters, motion_parameters};
pub(crate) use self::velocity::{VELOCITY_TARGET, VelocityTargets, create_velocity_targets};
use self::visibility::VisibilityPass;
#[cfg(test)]
pub(crate) use self::{
	lighting::shadows::{ReceiverFitShaderData, receiver_fit_shader_data},
	min_depth_pyramid::screen_view_data,
	occlusion::{MAX_DEPTH_PYRAMID_HEIGHT, MAX_DEPTH_PYRAMID_MIP_COUNT, MAX_DEPTH_PYRAMID_WIDTH},
};
use super::geometry::acceleration_structures::AccelerationStructureWork;
use super::geometry::displacement::DisplacementPass;
use super::geometry::mesh_dispatch::{MeshDispatch, MeshWork, PhaseDispatches};
use super::geometry::skinning::SkinningPass;
use super::layout::set_layouts;
use super::layout::shader_data::{DecalTable, LightingData, MaterialEvaluationPushConstant};
use super::layout::{MAX_TASK_VIEWS, VIEW_COUNT};
use super::materials::features::{MaterialEvaluationMode, VisibilityFeatures};
use super::materials::shader_generator::MESHLET_DRAW_PUSH_CONSTANT_SIZE;
use super::scene::RenderInfo;
use super::shadows::virtual_shadows::ShaderVirtualShadowFrame;
use crate::configuration::{Accepts, Read, Setting};
use crate::rendering::render_pass::{RenderPassBuilder, RenderPassFunction};
use crate::rendering::{PipelineManagerClient, SetBinder, ShownDebugViews, Sink, View};

/// The `FrameWork` struct is the work one sink records for the whole frame, before any sink samples its results.
///
/// The visibility pipeline manager hands it to the first sink it records; see [`VisibilityRenderPass::prepare`].
#[derive(Clone, Copy)]
pub(crate) struct FrameWork<'a> {
	/// Deforms the frame's skinned meshes.
	pub(crate) skinning: &'a SkinningPass,
	/// Moves the frame's displaced meshes' vertices, with the compiled displacement pipeline, once the loader
	/// published one.
	pub(crate) displacement: Option<(&'a DisplacementPass, ghi::PipelineHandle)>,
	/// Builds the mesh work every pass that draws meshlets dispatches.
	pub(crate) mesh_work: &'a MeshWork,
	/// Draws the shadow maps every sink samples.
	pub(crate) shadows: &'a ShadowMaps,
	/// The first sun's virtual shadow map with the frame's placement and changed records, under the virtual technique.
	pub(crate) virtual_shadows: Option<(&'a VirtualShadowMaps, ShaderVirtualShadowFrame)>,
	/// Builds the acceleration structures surfel GI or probe GI traces, in frames they light.
	pub(crate) acceleration_structures: Option<AccelerationStructureWork<'a>>,
}

/// Declares [`StageCounters`] with one counter field per stage, and its constructor, which names each counter as the
/// inspector reports it.
macro_rules! stage_counters {
	($($(#[$documentation:meta])* $field:ident: $name:literal,)+) => {
		/// The `StageCounters` struct holds the GPU timing counters one sink's visibility pass records around each of
		/// its stages, so the inspector reports `stage.<name>` next to the pass's `scene.VisibilityPipelineManager` time.
		///
		/// Create it with [`StageCounters::new`] while building the sink and hand it to [`VisibilityRenderPass::new`]. A
		/// stage records its counter only on frames it records commands, so a stage that runs nothing reports no time.
		#[derive(Clone, Copy)]
		pub(crate) struct StageCounters {
			$($(#[$documentation])* $field: ghi::CounterHandle,)+
		}

		impl StageCounters {
			/// Creates one counter per stage, named as the inspector reports it.
			pub(crate) fn new(builder: &mut RenderPassBuilder<'_>) -> Self {
				Self { $($field: builder.create_gpu_counter($name),)+ }
			}
		}
	};
}

stage_counters! {
	skinning: "skinning",
	/// The displaced instances' vertices, moved after skinning.
	displacement: "displacement",
	/// The directional cascades and every cone layer and point cube face drawn this frame.
	shadow_maps: "shadow-maps",
	/// The max-depth pyramid built from the directional cascades.
	shadow_depth_pyramid: "shadow-depth-pyramid",
	/// The virtual shadow map's page passes and page draw.
	virtual_shadow_maps: "virtual-shadow-maps",
	light_clusters: "light-clusters",
	/// The decals bucketed into the light clusters, in frames with decals under `deferred` material evaluation.
	decal_clusters: "decal-clusters",
	visibility_early: "visibility-early",
	/// The farthest-depth pyramid that occlusion culling tests meshlets against.
	max_depth_pyramid: "max-depth-pyramid",
	visibility_late: "visibility-late",
	/// The tile rates of variable rate shading, under `render.shading-rate.enabled`.
	shading_rate: "shading-rate",
	/// The opaque layer's material count, offset, and pixel mapping.
	material_prepasses: "material-prepasses",
	cascade_fit: "cascade-fit",
	/// The nearest linear depth pyramid the screen-space passes sample, and the shadow receiver bounds.
	min_depth_pyramid: "min-depth-pyramid",
	/// The previous frame's light, blurred into the pyramid wide reflections read.
	reflection_light_pyramid: "reflection-light-pyramid",
	/// The bottom-level builds and the top-level build of the scene's acceleration structures.
	acceleration_structures: "acceleration-structures",
	/// The surfel economy, count, scan, and scatter that list the frame's surfels in the grid.
	surfel_grid: "surfel-grid",
	/// The support rays that check a share of the surfels still lie on a surface.
	surfel_validate: "surfel-validate",
	/// The surfel rays' trace, the hit sort, and the shade pass.
	surfel_trace: "surfel-trace",
	/// The update of every live surfel's estimate and record, and the allocation of the rays' hits' spawns.
	surfel_integrate: "surfel-integrate",
	/// The probe schedule's ranking, cut, and list.
	probe_schedule: "probe-schedule",
	/// The probe rays' trace, the hit sort, and the shade pass.
	probe_trace: "probe-trace",
	/// The blend of the listed probes' rays into their maps, and their relocation and classification.
	probe_update: "probe-update",
	/// The sun visibility, ambient occlusion, and SSGI, surfel, or probe resolve dispatches, recorded interleaved so the GPU can
	/// overlap them. This total is the screen passes' real cost; the per-dispatch counters after it overlap one another:
	/// an end timestamp waits for every dispatch recorded before it, so a dispatch's time can include time other
	/// dispatches ran alongside it.
	screen_space: "screen-space",
	sun_visibility_trace: "sun-visibility-trace",
	gtao_evaluate: "gtao-evaluate",
	/// CORTAO's pack of the depth pyramid and its normals, then its trace, which take GTAO's place.
	cortao_prepass: "cortao-prepass",
	cortao_trace: "cortao-trace",
	ssgi_trace: "ssgi-trace",
	surfel_resolve: "surfel-resolve",
	probe_resolve: "probe-resolve",
	sun_visibility_resolve: "sun-visibility-resolve",
	ambient_occlusion_blur: "ambient-occlusion-blur",
	ssgi_temporal: "ssgi-temporal",
	surfel_allocate: "surfel-allocate",
	surfel_spatial: "surfel-spatial",
	ambient_occlusion_upscale: "ambient-occlusion-upscale",
	/// The fog light tile pass and march.
	fog_light: "fog-light",
	/// Opaque material evaluation.
	material_evaluation: "material-evaluation",
	/// The copy of each coarse block's shading to the pixels material evaluation skipped.
	shading_rate_fill: "shading-rate-fill",
	/// The spread of subsurface pixels' diffuse light.
	subsurface: "subsurface",
	/// Each pixel's motion since the previous frame, and the store of the model-to-clip transforms it moved from.
	velocity: "velocity",
	background: "background",
	/// The copy of the opaque scene that blended materials read behind their surfaces.
	backdrop: "backdrop",
	/// The transparent phase: its render pass and its reflections.
	transparent: "transparent",
	/// The transparent phase's render pass: the depth copy, the depth prepass, and the forward shading.
	transparent_draw: "transparent-draw",
	/// The blended surfaces' half-resolution screen-space reflection trace.
	transparent_ssr_trace: "transparent-ssr-trace",
	/// The blend of the blended surfaces' reflections with the previous frame's.
	transparent_ssr_temporal: "transparent-ssr-temporal",
	/// The blended surfaces' additive reflection upsample onto `Lit`.
	transparent_ssr_composite: "transparent-ssr-composite",
}

/// The `SinkTargets` struct names the render-graph images a sink gives the visibility pass.
#[derive(Clone, Copy)]
pub(crate) struct SinkTargets {
	/// The scene's light, one copy per frame in flight. Reflection rays read the previous frame's copy.
	pub(crate) lit: ghi::ImageHandle,
	/// The scene's reverse-Z depth, one copy per frame in flight. Reflection rays read the previous frame's copy to find
	/// the pixel that saw their hit.
	pub(crate) depth: ghi::ImageHandle,
	/// The visibility IDs, one per pixel, which name each pixel's triangle through the frame's mesh dispatch work items.
	pub(crate) visibility: ghi::BaseImageHandle,
	/// The transient depth the transparent draw resolves its nearest blended surface in, so `depth` stays opaque.
	pub(crate) transparent_depth: ghi::BaseImageHandle,
	/// The transient visibility IDs of the transparent draw, which a frame without screen queries draws instead of
	/// `visibility`, so it stores none.
	pub(crate) transparent_visibility: ghi::BaseImageHandle,
	/// The half-resolution images of the transparent reflections.
	pub(crate) transparent_reflections: TransparentReflectionTargets,
	/// The half-resolution indirect diffuse light and its normals, which SSGI, surfel GI, or probe GI writes.
	pub(crate) indirect_diffuse: IndirectDiffuseTargets,
	/// The diffuse light that opaque material evaluation writes for next frame's SSGI rays, present when the project
	/// builds SSGI in.
	pub(crate) diffuse_radiance: Option<ghi::ImageHandle>,
	/// Surfel GI's own images, present when the frame has a [`SurfelPool`] that surfel GI can light this sink from.
	pub(crate) surfels: Option<SurfelTargets>,
	/// The sun visibility images. Opaque material evaluation multiplies each shadowed sun by its channel of
	/// [`SunVisibilityTargets::visibility`].
	pub(crate) sun_visibility: SunVisibilityTargets,
	/// The ambient occlusion the selected technique writes and opaque material evaluation reads.
	pub(crate) ambient_occlusion: AmbientOcclusionTargets,
	/// The half-resolution light of the height fog, which the height fog pass reads.
	pub(crate) fog_light: ghi::BaseImageHandle,
	/// The copy of the opaque scene's light that blended materials read behind their surfaces.
	pub(crate) backdrop: ghi::BaseImageHandle,
	/// What opaque material evaluation leaves at subsurface pixels, present when the project builds subsurface
	/// scattering in.
	pub(crate) subsurface: Option<SubsurfaceTargets>,
	/// Each pixel's motion since the previous frame and the reactive mask, which the velocity stage writes while the
	/// sink is jittered.
	pub(crate) velocity: VelocityTargets,
	/// The transient G-buffer and local-diffuse target the opaque phase's deferred render pass draws into, present in a
	/// deferred bake.
	pub(crate) gbuffer: Option<DeferredTargets>,
	/// The rate images of variable rate shading, present when the project builds it in.
	pub(crate) shading_rate: Option<ShadingRateTargets>,
}

/// The `IndirectDiffuseSource` enum names the pass that lights a frame's indirect diffuse light, so the frame runs only
/// that pass and the next frame knows which history it left.
///
/// Each writes the images opaque material evaluation reads indirect diffuse light from. The visibility pipeline manager
/// picks one each frame, or none, and the environment alone lights indirect diffuse light.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum IndirectDiffuseSource {
	/// SSGI traces the depth pyramid at half resolution. Material evaluation also writes the diffuse light its next
	/// frame's rays read.
	ScreenSpace,
	/// Surfel GI gathers ray-traced bounce light into surfels on the surfaces the camera sees.
	Surfels,
	/// Probe GI gathers ray-traced bounce light into cascades of irradiance probes around the camera.
	Probes,
	/// Lightmaps BELD baked from a level light the instances they cover; material evaluation reads them itself, so no
	/// pass runs for them.
	Baked,
}

impl IndirectDiffuseSource {
	/// Returns the value opaque material evaluation's `indirect_diffuse` push constant takes when this source lit the
	/// frame, which is never zero.
	///
	/// Material evaluation adds the environment's diffuse light itself under SSGI, whose light holds only what its rays
	/// hit, and not under surfel GI or probe GI, whose light holds the environment's light their rays reached. Under
	/// lightmaps, a pixel reads its instance's lightmap instead of the SSGI images.
	pub(crate) fn push_constant(self) -> u32 {
		match self {
			Self::ScreenSpace => 1,
			Self::Surfels | Self::Probes => 2,
			Self::Baked => 3,
		}
	}

	/// Every source, in the order of the `render.gi.technique` words in [`GiSettings::SETTINGS`].
	const ALL: [Self; 4] = [Self::ScreenSpace, Self::Surfels, Self::Probes, Self::Baked];

	/// Returns the `gi.technique` value that selects this source, and the startup parameter that builds it in.
	fn names(self) -> (&'static str, &'static str) {
		match self {
			Self::ScreenSpace => ("ssgi", super::materials::features::SSGI_ENABLED_PARAMETER),
			Self::Surfels => ("surfels", super::materials::features::SURFEL_GI_ENABLED_PARAMETER),
			Self::Probes => ("probes", super::materials::features::PROBE_GI_ENABLED_PARAMETER),
			Self::Baked => ("baked", super::materials::features::BAKED_GI_ENABLED_PARAMETER),
		}
	}

	/// Returns whether the source traces rays, so it lights frames only on a device that does.
	pub(crate) fn traces_rays(self) -> bool {
		matches!(self, Self::Surfels | Self::Probes)
	}

	/// Returns whether the project built this source into its shaders, so it can be selected.
	pub(crate) fn built_in(self, features: VisibilityFeatures) -> bool {
		match self {
			Self::ScreenSpace => features.ssgi,
			Self::Surfels => features.surfel_gi,
			Self::Probes => features.probe_gi,
			Self::Baked => features.baked_gi,
		}
	}
}

/// The `GiSettings` struct holds the runtime global illumination controls the visibility pipeline manager applies to
/// every frame: whether indirect diffuse light comes from a technique at all, and which one.
///
/// `ssgi.enabled`, `surfel-gi.enabled`, `probe-gi.enabled`, and `baked-gi.enabled` only decide, at startup, which techniques the shaders
/// carry; these settings pick among those. Next, pass them to the manager's indirect diffuse source choice each frame.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) struct GiSettings {
	/// Whether a technique lights indirect diffuse light. Off, the environment lights it alone.
	pub(crate) enabled: bool,
	/// The technique that lights indirect diffuse light while `enabled`.
	pub(crate) technique: IndirectDiffuseSource,
	/// The techniques the project built into its shaders, the only ones `technique` can select.
	pub(crate) features: VisibilityFeatures,
}

impl GiSettings {
	/// Creates the controls of a project built with `features`: on, with SSGI when it is built in, then probe GI, then
	/// surfel GI, then lightmaps.
	pub(crate) fn new(features: VisibilityFeatures) -> Self {
		let technique = if features.ssgi {
			IndirectDiffuseSource::ScreenSpace
		} else if features.probe_gi {
			IndirectDiffuseSource::Probes
		} else if features.surfel_gi {
			IndirectDiffuseSource::Surfels
		} else if features.baked_gi {
			IndirectDiffuseSource::Baked
		} else {
			IndirectDiffuseSource::ScreenSpace
		};
		Self {
			enabled: true,
			technique,
			features,
		}
	}

	/// The runtime settings, named inside the `render.gi.` port. A technique the project left out of its shaders is
	/// not selected, and the log says so.
	pub(crate) const SETTINGS: &'static [Setting<Self>] = &[
		Setting {
			name: "enabled",
			accepts: Accepts::Bool,
			value: |settings| Read::Bool(settings.enabled),
			apply: |settings, read| {
				let enabled = read.bool();
				Ok(Self { enabled, ..settings })
			},
		},
		Setting {
			name: "technique",
			// Listed in `IndirectDiffuseSource::ALL` order, which `apply` indexes.
			accepts: Accepts::Choice(&["ssgi", "surfels", "probes", "baked"]),
			value: |settings| {
				Read::Choice(
					IndirectDiffuseSource::ALL
						.iter()
						.position(|technique| *technique == settings.technique)
						.unwrap_or(0),
				)
			},
			apply: |settings, read| {
				let technique = IndirectDiffuseSource::ALL[read.choice()];
				let (name, feature) = technique.names();
				if !technique.built_in(settings.features) {
					return Err(left_out_technique("GI", name, feature));
				}
				Ok(Self { technique, ..settings })
			},
		},
	];
}

/// Logs and returns why the `kind` technique that the setting word `name` selects wasn't selected: the project left it
/// out of its shaders with the startup parameter `feature`.
fn left_out_technique(kind: &str, name: &str, feature: &str) -> String {
	let reason = format!(
		"{kind} technique `{name}` was not selected. The most likely cause is that `render.{feature}` was `false` at startup, so the technique was left out of the project's shaders. Set it to `true` in `config.json`, then rebake with `beld bake --force`. See {}.",
		crate::online_docs_url("use/resources/bake#leave-render-features-out-of-the-bake")
	);
	log::warn!("{reason}");
	reason
}

/// Accepts `read` for a technique's startup-only `enabled` setting when it leaves the setting at `built_in`, and
/// otherwise says what to change instead.
///
/// Whether a technique is built into the shaders is decided once, at startup, but every settings port receives its
/// startup values, so the port takes that one as it is. `label` and `name` are the technique as a sentence starts and
/// continues with it, `technique_setting` is the runtime setting that selects it, and `parameter` its startup
/// parameter.
fn keep_built_in(
	read: Read,
	built_in: bool,
	[label, name]: [&str; 2],
	technique_setting: &str,
	parameter: &str,
) -> Result<(), String> {
	if read == Read::Bool(built_in) {
		return Ok(());
	}
	Err(format!(
		"{label} enabled was not changed from `{built_in}`. The most likely cause is that it decides once, at startup, whether {name} is built into the shaders. Select a technique at runtime with `{technique_setting}` instead, or set `{parameter}` in `config.json` and restart the application."
	))
}

/// The `SinkHistory` struct describes what the previous frame's history images hold for one sink.
///
/// Temporal passes use it to reproject into those images. The visibility pipeline manager builds it from the sink
/// it recorded last frame.
#[derive(Clone, Copy)]
pub(crate) struct SinkHistory {
	/// The view the sink was recorded with.
	pub(crate) view: View,
	/// The exposure the recorded light was multiplied by.
	pub(crate) exposure: f32,
	/// The source that lit the recorded frame's indirect diffuse light, so only SSGI's own frames give SSGI history.
	pub(crate) indirect_diffuse: Option<IndirectDiffuseSource>,
	/// The targets the recorded frame's enabled passes read, so a stage knows whether it wrote its target then.
	pub(crate) read_targets: crate::rendering::TargetSet,
}

impl SinkHistory {
	/// Returns what a temporal pass reprojects into this history with: the transform from `current`'s view space to the
	/// history camera's clip space, the one that rotates `current`'s view-space normals into the history camera's axes,
	/// and the ratio that brings the history's pre-exposed light to `exposure`.
	pub(crate) fn reprojection(&self, current: View, exposure: f32) -> (math::Matrix, math::Matrix, f32) {
		let previous_view = self.view.view() * math::inverse(current.view());
		(
			self.view.projection() * previous_view,
			previous_view,
			exposure / self.exposure,
		)
	}
}

/// The `VisibilityRenderPass` struct sequences visibility-buffer work for one sink and scene frame.
pub(crate) struct VisibilityRenderPass {
	pipeline_manager: PipelineManagerClient,
	cascade_fit: CascadeFitPass,
	light_clusters: LightClusterPass,
	/// Present only under `deferred` material evaluation, whose surface shaders blend decals.
	decal_clusters: Option<DecalClusterPass>,
	visibility: VisibilityPass,
	transparent: TransparentPass,
	occlusion: OcclusionCulling,
	/// Absent in the uber material evaluation mode, whose uber shaders find each pixel's material themselves.
	material_prepasses: Option<MaterialPrepasses>,
	min_depth_pyramid: MinDepthPyramidPass,
	sun_visibility: SunVisibilityPass,
	/// Absent when the project left GTAO out of its shaders.
	ambient_occlusion: AmbientOcclusionPasses,
	/// Absent when the project left SSGI out of its shaders.
	ssgi: Option<SsgiPass>,
	/// Absent when the frame has no surfel pool to light this sink from.
	surfel_resolve: Option<SurfelResolvePass>,
	/// Absent when the frame has no probe volume to light this sink from.
	probe_resolve: Option<ProbeResolvePass>,
	/// Absent when the project left subsurface scattering out of its shaders.
	subsurface: Option<SubsurfacePass>,
	velocity: MotionState,
	/// Present when the project builds variable rate shading in.
	shading_rate: Option<ShadingRatePass>,
	reflections: ScreenSpaceReflections,
	backdrop: BackdropPass,
	/// Reads the visibility buffer at the pixels of the sink's screen scene queries.
	screen_query: ScreenQueryPass,
	material_evaluation: MaterialEvaluationPass,
	fog_light: FogLightPass,
	stage_counters: StageCounters,
	/// This sink's marking of the virtual shadow map's pages, under the virtual technique.
	virtual_shadow_mark: Option<VirtualShadowMark>,
	/// Which material debug views to write this frame; see `MATERIAL_DEBUG_VIEWS`.
	debug_views: crate::rendering::DebugViews,
}

impl VisibilityRenderPass {
	/// Creates every per-sink GPU resource and requests the fixed visibility pipelines.
	///
	/// `shadow_maps` are the maps every sink shares; this sink's material evaluation samples them. `stage_counters`
	/// are this sink's, from [`StageCounters::new`]. The material-evaluation descriptor set still needs the
	/// environment written by the pipeline manager; see [`Self::material_evaluation`]. `features` are
	/// the ones the project's material shaders were baked with; a left-out feature creates no pass and requests no
	/// pipelines. Surfel GI lights the sink when `targets` holds surfel images, and `probe_gi` tells whether the frame
	/// has a [`ProbeVolume`] that probe GI can light this sink from. `blue_noise` is the texture the screen-space
	/// passes draw their per-pixel random numbers from, and `cortao_tables` the lookup tables CORTAO reads, present
	/// when the project built CORTAO in. Material evaluation reads deformed vertices'
	/// `previous_vertex_deltas` for motion, and keeps `instance_capacity` previous model-to-clip transforms.
	pub(crate) fn new(
		context: &mut ghi::implementation::Context,
		pipeline_manager: PipelineManagerClient,
		base_descriptor_set: ghi::DescriptorSetHandle,
		views_buffer: ghi::BaseBufferHandle,
		lighting_data: ghi::BufferHandle<LightingData>,
		decal_table: ghi::BufferHandle<DecalTable>,
		targets: SinkTargets,
		shadow_maps: &ShadowMaps,
		virtual_shadow_maps: &VirtualShadowMaps,
		stage_counters: StageCounters,
		features: VisibilityFeatures,
		meshlet_groups: u32,
		probe_gi: bool,
		debug_views: crate::rendering::DebugViews,
		blue_noise: ghi::ImageHandle,
		cortao_tables: Option<CortaoTables>,
		previous_vertex_deltas: ghi::BufferHandle<[ghi::pod::Vec3f16]>,
		instance_capacity: u32,
	) -> Self {
		// Material evaluation binds the motion state's buffers, so it exists before the evaluation set is written.
		let velocity = MotionState::new(
			context,
			&pipeline_manager,
			base_descriptor_set,
			targets.velocity.id,
			instance_capacity,
			features.shading_rate,
		);
		let visibility_buffer_layout = set_layouts::layout(set_layouts::VISIBILITY_BUFFER);
		let visibility_buffer_descriptor_set = visibility_buffer_layout.create_set(context, "Visibility Buffer Descriptor Set");
		let material_evaluation_layout = set_layouts::layout(set_layouts::MATERIAL_EVALUATION);
		let material_evaluation_descriptor_set =
			material_evaluation_layout.create_set(context, "Material Evaluation Descriptor Set");
		let visibility = visibility_buffer_layout.binder(visibility_buffer_descriptor_set);
		let evaluation = material_evaluation_layout.binder(material_evaluation_descriptor_set);
		let material_prepasses = (!features.material_evaluation.assembles_materials()).then(|| {
			MaterialPrepasses::new(
				context,
				&pipeline_manager,
				base_descriptor_set,
				visibility,
				material_evaluation_descriptor_set,
				targets.visibility,
				targets.shading_rate.map(|rates| rates.rates),
			)
		});
		let linear_sampler = context.build_sampler(ghi::resources::sampler::Builder::new());
		let depth_sampler = context.build_sampler(border_sampler());
		// The passes of this frame bind its own copy of the depth; only reflections read the previous one.
		let depth: ghi::BaseImageHandle = targets.depth.into();
		let cascade_fit = CascadeFitPass::new(context, &pipeline_manager, views_buffer);
		let min_depth_pyramid = MinDepthPyramidPass::new(
			context,
			&pipeline_manager,
			depth,
			cascade_fit.receiver_bounds(),
			cascade_fit.receiver_fit_parameters(),
		);
		let occlusion = OcclusionCulling::new(
			context,
			&pipeline_manager,
			depth,
			meshlet_groups,
			virtual_shadow_maps.page_hierarchy,
		);
		let virtual_shadow_mark = virtual_shadow_maps
			.enabled()
			.then(|| virtual_shadow_maps.create_mark(context, depth));
		// The diffuse radiance history exists exactly when the project builds SSGI in.
		let ssgi = targets.diffuse_radiance.map(|diffuse_radiance| {
			SsgiPass::new(
				context,
				&pipeline_manager,
				&min_depth_pyramid,
				targets.indirect_diffuse,
				diffuse_radiance,
				blue_noise,
			)
		});
		let surfel_resolve = targets.surfels.map(|surfels| {
			SurfelResolvePass::new(context, &min_depth_pyramid, targets.indirect_diffuse, surfels, &debug_views)
		});
		let probe_resolve =
			probe_gi.then(|| ProbeResolvePass::new(context, &min_depth_pyramid, targets.indirect_diffuse, &debug_views));
		let light_clusters = LightClusterPass::new(context, &pipeline_manager, lighting_data, evaluation);
		let decal_clusters = (features.material_evaluation == MaterialEvaluationMode::Deferred).then(|| {
			DecalClusterPass::new(
				context,
				&pipeline_manager,
				decal_table,
				light_clusters.parameters(),
				evaluation,
			)
		});
		let reflections = ScreenSpaceReflections::new(
			context,
			&pipeline_manager,
			evaluation,
			min_depth_pyramid.min_depth_pyramid,
			targets.lit,
			targets.depth,
		);
		let backdrop = BackdropPass::new(context, &pipeline_manager, evaluation, targets.lit, targets.backdrop);
		let screen_query = ScreenQueryPass::new(context, &pipeline_manager, base_descriptor_set, targets.visibility);
		let shading_rate = targets.shading_rate.map(|rates| {
			ShadingRatePass::new(
				context,
				&pipeline_manager,
				base_descriptor_set,
				rates,
				targets.visibility,
				targets.depth,
				velocity.previous_clip_transforms(),
				FilledImages {
					lit: targets.lit,
					velocity: targets.velocity.velocity,
					reactive: targets.velocity.reactive,
					diffuse_radiance: targets.diffuse_radiance,
					subsurface: targets.subsurface,
				},
				targets.velocity.id,
				// `deferred` shades every pixel, and its `Lit` takes no storage writes.
				targets.gbuffer.is_none(),
			)
		});
		// The debug target pool, which the shown views write; see `MATERIAL_DEBUG_VIEWS`.
		let mut writes = evaluation
			.image_elements(
				crate::rendering::debug::debug_views::DEBUG_VIEW_TARGETS_BINDING,
				debug_views.targets(),
			)
			.chain(shadow_maps.local_map_writes(evaluation, depth_sampler))
			.collect::<Vec<_>>();
		writes.extend([
			evaluation.buffer("lighting_data", lighting_data),
			evaluation.sampled("ao", targets.ambient_occlusion.ambient_occlusion, linear_sampler),
			evaluation.sampled(
				"ambient_occlusion_bent_normal",
				targets.ambient_occlusion.bent_normal,
				linear_sampler,
			),
			// Material evaluation upsamples the half-resolution SSGI result itself. It fetches texels at edges, and filters the
			// history in one read where all four texels lie on the pixel's plane.
			evaluation.sampled("indirect_diffuse_history", targets.indirect_diffuse.history, linear_sampler),
			evaluation.sampled("indirect_diffuse_normals", targets.indirect_diffuse.normals, depth_sampler),
			evaluation.buffer("half_resolution_view", min_depth_pyramid.view_data),
			evaluation.sampled("sun_visibility", targets.sun_visibility.visibility, depth_sampler),
			visibility.image("visibility", targets.visibility),
			evaluation.image("reactive_map", targets.velocity.reactive),
			evaluation.image("velocity_map", targets.velocity.velocity),
			evaluation.buffer("motion_parameters", velocity.parameters()),
			evaluation.buffer("previous_clip_transforms", velocity.previous_clip_transforms()),
			evaluation.buffer("previous_vertex_deltas", previous_vertex_deltas),
			// Blended materials read the opaque depth behind them in place; the layer fixes its point sampler.
			evaluation.texture("backdrop_depth", depth),
		]);
		// In deferred mode, lighting, subsurface, and transparents all write `Lit` as a render-target attachment, so
		// `Lit` is created without `Uses::Storage` (keeping Apple Silicon hardware lossless compression) and `lit_map`
		// is left unbound.
		if targets.gbuffer.is_none() {
			writes.push(evaluation.image("lit_map", targets.lit));
		}
		// Without variable rate shading the shaders leave out the rate test, so nothing is bound there.
		writes.extend(
			targets
				.shading_rate
				.map(|rates| visibility.image("shading_rate", rates.rates)),
		);
		// Without SSGI the shaders leave out `diffuse_radiance_map`, so nothing is bound there.
		writes.extend(
			targets
				.diffuse_radiance
				.map(|image| evaluation.image("diffuse_radiance_map", image)),
		);
		// Without subsurface scattering the shaders leave out its images, so nothing is bound there.
		if let Some(subsurface) = targets.subsurface {
			writes.extend([
				evaluation.image("subsurface_diffuse", subsurface.diffuse),
				evaluation.image("subsurface_shape", subsurface.shape),
				evaluation.image("subsurface_albedo", subsurface.albedo),
			]);
		}
		context.write(&writes);

		// Built before the rest, so material evaluation can take the set of the cascades it shares.
		let sun_visibility = SunVisibilityPass::new(
			context,
			&pipeline_manager,
			base_descriptor_set,
			depth,
			shadow_maps,
			virtual_shadow_maps,
			targets.sun_visibility,
			features.contact_shadows,
		);
		Self {
			cascade_fit,
			light_clusters,
			decal_clusters,
			visibility: VisibilityPass::new(
				&pipeline_manager,
				[base_descriptor_set, occlusion.descriptor_set],
				targets.visibility,
				depth,
			),
			transparent: TransparentPass::new(
				context,
				&pipeline_manager,
				TransparentTargets {
					lit: targets.lit,
					depth: targets.depth,
					visibility: targets.visibility,
					transient_visibility: targets.transparent_visibility,
					depth_copy: targets.transparent_depth,
					reflections: targets.transparent_reflections,
				},
				[
					base_descriptor_set,
					occlusion.descriptor_set,
					material_evaluation_descriptor_set,
					sun_visibility.directional_shadows_descriptor_set,
				],
				[
					stage_counters.transparent_draw,
					stage_counters.transparent_ssr_trace,
					stage_counters.transparent_ssr_temporal,
					stage_counters.transparent_ssr_composite,
				],
			),
			occlusion,
			material_evaluation: MaterialEvaluationPass {
				layout: material_evaluation_layout,
				base_descriptor_set,
				visibility_descriptor_set: visibility_buffer_descriptor_set,
				descriptor_set: material_evaluation_descriptor_set,
				directional_shadows_descriptor_set: sun_visibility.directional_shadows_descriptor_set,
				deferred: targets.gbuffer.map(|gbuffer| {
					deferred::DeferredEvaluation::new(context, &pipeline_manager, gbuffer, targets.lit, targets.depth)
				}),
			},
			material_prepasses,
			ambient_occlusion: AmbientOcclusionPasses::new(
				context,
				&pipeline_manager,
				depth,
				&min_depth_pyramid,
				targets.ambient_occlusion,
				blue_noise,
				features.gtao,
				cortao_tables,
			),
			sun_visibility,
			fog_light: FogLightPass::new(
				context,
				&pipeline_manager,
				base_descriptor_set,
				lighting_data,
				depth,
				shadow_maps,
				targets.fog_light,
				blue_noise,
			),
			min_depth_pyramid,
			ssgi,
			surfel_resolve,
			probe_resolve,
			subsurface: targets
				.subsurface
				.map(|subsurface| SubsurfacePass::new(context, &pipeline_manager, depth, targets.lit, subsurface, blue_noise)),
			velocity,
			shading_rate,
			reflections,
			backdrop,
			screen_query,
			stage_counters,
			virtual_shadow_mark,
			pipeline_manager,
			debug_views,
		}
	}

	/// Writes this frame's screen scene query `points` and returns the reads to give [`Self::prepare`], or `None` without
	/// points or while a read pipeline is still compiling. See [`ScreenQueryPass::prepare`].
	pub(crate) fn prepare_screen_queries(
		&self,
		frame: &mut ghi::implementation::Frame,
		points: &[[u32; 2]],
	) -> Option<ScreenQueryStages> {
		self.screen_query.prepare(frame, &self.pipeline_manager, points)
	}

	/// Returns the instances the frame that completed when `frame` started read for this sink's screen scene queries.
	/// See [`ScreenQueryPass::read`].
	pub(crate) fn read_screen_queries<'a>(
		&self,
		frame: &'a ghi::implementation::Frame,
	) -> Option<&'a [u32; SCREEN_QUERY_CAPACITY]> {
		self.screen_query.read(frame)
	}

	/// Returns how many meshlets each view of the scene's `views` kept on this sink in the frame that completed when
	/// `frame` started: the camera's in entry zero, and the shadow views' when this sink recorded the frame-wide work.
	/// The counts mean something only when [`Self::prepare`] counted them in that frame.
	pub(crate) fn kept_meshlets<'a>(&self, frame: &'a ghi::implementation::Frame) -> Option<&'a [u32; VIEW_COUNT]> {
		self.occlusion.kept_meshlets(frame)
	}

	/// Returns the binder of the set that carries material-evaluation-only resources, including the environment.
	pub(crate) fn material_evaluation(&self) -> SetBinder<'_> {
		self.material_evaluation
			.layout
			.binder(self.material_evaluation.descriptor_set)
	}

	/// Prepares one opaque visibility layer, the scene `background`, and one nearest-surface transparent layer.
	///
	/// Returns `None` while any fixed pipeline is still compiling. `frame_work` is the work one sink records for the
	/// whole frame. The visibility pipeline manager passes it only to the first sink, whose camera the shadow views were
	/// made for, so that sink also fits the cascades to its surfaces. `history` describes how this pass recorded the sink in the previous frame at the same
	/// extent, or is `None` when the previous frame's images do not hold this sink's data. `exposure` is the shared
	/// lighting exposure uploaded for every sink in this frame. `indirect_diffuse` is the source the visibility pipeline
	/// manager picked to light this frame's indirect diffuse light, and `surfels` or `probes` the frame's surfel or probe
	/// work when it picked surfel GI or probe GI; the sink that records the frame-wide work also records the surfel grid
	/// or the probe updates. `ambient_occlusion` is the technique that evaluates this frame's ambient occlusion, with its
	/// tuning, or `None` when none runs, and `contact_shadow_settings` the runtime controls the manager holds. `fog` is the newest height fog, which the
	/// sink's fog light march lights. `screen_queries` are the reads [`Self::prepare_screen_queries`] returned for this
	/// frame, which record around the transparent layer. `camera_view` is the sink's own camera in the scene's views,
	/// which its raster, culling, and shading read; see [`super::layout::CAMERA_VIEW_OFFSET`].
	pub(crate) fn prepare<'a>(
		&'a self,
		frame: &mut ghi::implementation::Frame,
		sink: &Sink,
		camera_view: usize,
		frame_work: Option<FrameWork<'a>>,
		dispatches: PhaseDispatches,
		render_info: &'a RenderInfo,
		shadow_work: &ShadowWork,
		history: Option<SinkHistory>,
		exposure: f32,
		local_lights_scissor: Option<([u32; 2], Extent)>,
		indirect_diffuse: Option<IndirectDiffuseSource>,
		surfels: Option<SurfelFrame>,
		probes: Option<ProbeFrame>,
		ambient_occlusion: Option<AmbientOcclusion>,
		contact_shadow_settings: ContactShadowSettings,
		reflection_settings: ReflectionSettings,
		shading_rate_settings: ShadingRateSettings,
		fog: Option<&crate::rendering::ExponentialHeightFog>,
		background: &mut crate::rendering::SceneBackgroundFrame<'_>,
		screen_queries: Option<ScreenQueryStages>,
		count_meshlets: bool,
		frame_allocator: &'a bumpalo::Bump,
	) -> Option<impl RenderPassFunction + use<'a>> {
		let pipeline_manager = &self.pipeline_manager;
		let kept_meshlet_count = count_meshlets.then(|| self.occlusion.kept_meshlet_count());
		// The cascades were made for the camera of the sink that records the frame-wide work, so only its surfaces
		// can fit them.
		let receiver_fit = match frame_work {
			Some(_) => shadow_work.receiver_fit.as_slice(),
			None => &[],
		};
		let virtual_shadows = match (frame_work, &self.virtual_shadow_mark) {
			(
				Some(FrameWork {
					virtual_shadows: Some((virtual_maps, data)),
					..
				}),
				Some(mark),
			) => Some(virtual_maps.prepare(
				frame,
				pipeline_manager,
				data,
				mark,
				sink,
				dispatches,
				self.visibility.descriptor_sets,
				self.stage_counters.virtual_shadow_maps,
			)?),
			_ => None,
		};
		let (skinning, displacement, mesh_work, shadows) = match frame_work {
			Some(FrameWork {
				skinning,
				displacement,
				mesh_work,
				shadows: shadow_maps,
				..
			}) => (
				Some((skinning, pipeline_manager.pipeline(skinning.pipeline)?)),
				displacement,
				Some((mesh_work, mesh_work.pipelines(pipeline_manager)?)),
				Some(shadow_maps.prepare(
					frame,
					pipeline_manager,
					dispatches,
					shadow_work,
					self.visibility.descriptor_sets,
					self.stage_counters,
					render_info.coverage_pipelines,
				)?),
			),
			None => (None, None, None, None),
		};
		let [solid, double_sided, masked, double_sided_masked] = opaque_layer_pipelines(
			self.visibility.pipelines(pipeline_manager)?,
			render_info.coverage_pipelines.map(|coverage| coverage.visibility),
		);
		// The impostor layer draws last, with the impostor raster shader as its fragment.
		let visibility_pipelines = [
			solid,
			double_sided,
			masked,
			double_sided_masked,
			render_info.coverage_pipelines.map(|coverage| coverage.impostor[0]),
		];
		// A deferred bake's opaque phase can't light its G-buffer without the lighting pipelines, nor write the
		// background's motion without its pipeline in a frame that reads it.
		let lighting_pipeline = match &self.material_evaluation.deferred {
			Some(deferred) => {
				let primary = render_info.lighting_pipeline?;
				let local = match local_lights_scissor {
					Some(scissor) => Some((render_info.local_lighting_pipeline?, scissor)),
					None => None,
				};
				let background = if self.velocity.is_read(sink) {
					Some(deferred.background_pipeline(pipeline_manager)?)
				} else {
					None
				};
				Some((primary, local, background))
			}
			None => None,
		};
		let material_prepasses = match &self.material_prepasses {
			Some(prepasses) => Some((prepasses, prepasses.pipelines(pipeline_manager)?)),
			// Without prepasses, the opaque uber shader writes the background's zeros, so the frame waits for it as it
			// waits for pixel mapping.
			None if render_info.opaque_evaluations.is_empty() => return None,
			None => None,
		};
		let cascade_masks = [shadow_work.updated_cascades(), shadow_work.drawn_cascades];
		let cascade_fit = self.cascade_fit.prepare(
			frame,
			pipeline_manager,
			receiver_fit,
			shadow_work.cascade_resolution,
			cascade_masks,
			sink,
		)?;
		let fitted_suns = receiver_fit.len() as u32;
		let fits_receivers = fitted_suns > 0;
		let [light_cluster_pipeline] = self.light_clusters.pipelines(pipeline_manager)?;
		let decal_cluster_pipelines = optional_pipelines(self.decal_clusters.as_ref(), |decal_clusters| {
			decal_clusters.pipelines(pipeline_manager)
		})?;
		let min_depth_pyramid_pipelines = self.min_depth_pyramid.pipelines(pipeline_manager)?;
		let reflection_light_pyramid_pipelines = self.reflections.pipelines(pipeline_manager)?;
		let max_depth_pyramid = self.occlusion.prepare(pipeline_manager)?;
		let sun_visibility_pipeline = self.sun_visibility.resolve_pipeline(pipeline_manager)?;
		// A disabled pass neither records nor holds the frame back while its pipelines compile.
		let contact_shadow_pipeline = self
			.sun_visibility
			.contact_shadow_pipeline(pipeline_manager, contact_shadow_settings.enabled)?;
		// Only the selected technique's passes run, and the denoise only with one of them.
		let ambient_occlusion_pipelines = self.ambient_occlusion.pipelines(pipeline_manager, ambient_occlusion)?;
		let subsurface_pipelines =
			optional_pipelines(self.subsurface.as_ref(), |subsurface| subsurface.pipelines(pipeline_manager))?;
		// The transform store runs while an enabled pass reads motion, or every frame under variable rate shading, and only
		// then holds the frame back.
		let velocity_pipelines =
			optional_pipelines(Some(&self.velocity).filter(|velocity| velocity.stores(sink)), |velocity| {
				velocity.pipelines(pipeline_manager)
			})?;
		let lit_by_ssgi = indirect_diffuse == Some(IndirectDiffuseSource::ScreenSpace);
		let ssgi = self.ssgi.as_ref().filter(|_| lit_by_ssgi);
		let ssgi_pipelines = optional_pipelines(ssgi, |ssgi| ssgi.pipelines(pipeline_manager))?;
		let light_clusters = self.light_clusters.prepare(frame, sink, light_cluster_pipeline);
		let decal_clusters = match (&self.decal_clusters, decal_cluster_pipelines) {
			(Some(decal_clusters), Some([pipeline])) => decal_clusters.prepare(pipeline, render_info.decal_count),
			_ => None,
		};
		let min_depth_pyramid = self
			.min_depth_pyramid
			.prepare(frame, sink, min_depth_pyramid_pipelines, fitted_suns);
		let sun_visibility = self.sun_visibility.prepare(
			frame,
			sink,
			camera_view,
			&shadow_work.suns,
			contact_shadow_settings,
			contact_shadow_pipeline,
			sun_visibility_pipeline,
		);
		let ambient_occlusion =
			ambient_occlusion_pipelines.map(|pipelines| self.ambient_occlusion.prepare(frame, sink, pipelines));
		let subsurface_active = self.subsurface.is_some()
			&& render_info.opaque_evaluations.iter().any(|evaluation| {
				evaluation.scatters && evaluation_is_active(&render_info.opaque_evaluation_mask, evaluation.index)
			});
		let subsurface = self
			.subsurface
			.as_ref()
			.filter(|_| subsurface_active)
			.zip(subsurface_pipelines)
			.map(|(subsurface, pipelines)| subsurface.prepare(frame, sink, pipelines));
		// The constants are written every frame, since they tell the writers of motion whether to write.
		let velocity = self
			.velocity
			.prepare(frame, sink, history, render_info.instance_slots, velocity_pipelines);
		// Every frame of a project with variable rate shading rates its tiles, so its pipelines hold the frame back.
		let shading_rate = match &self.shading_rate {
			Some(pass) => Some(pass.prepare(frame, pipeline_manager, sink, history, exposure, shading_rate_settings)?),
			None => None,
		};
		// SSGI history exists only if SSGI also lit last frame: another source leaves no diffuse radiance for its rays.
		let ssgi_history = history.filter(|history| history.indirect_diffuse == Some(IndirectDiffuseSource::ScreenSpace));
		let ssgi = ssgi
			.zip(ssgi_pipelines)
			.map(|(ssgi, pipelines)| ssgi.prepare(frame, sink, ssgi_history, exposure, pipelines));
		// Material evaluation writes the first views, and the resolve that lights the frame the two after them.
		let material_views = 0..super::materials::shader_generator::MATERIAL_DEBUG_VIEW_NAMES.len();
		let material_debug_views = self.debug_views.shown(sink, material_views.clone());
		let resolve_debug_views = self.debug_views.shown(sink, material_views.end..material_views.end + 2);
		let lit_by_surfels = indirect_diffuse == Some(IndirectDiffuseSource::Surfels);
		// Surfel history likewise exists only if surfel GI lit last frame.
		let surfel_history = history.filter(|history| history.indirect_diffuse == Some(IndirectDiffuseSource::Surfels));
		let surfel_resolve = match (&self.surfel_resolve, &surfels) {
			(Some(resolve), Some(surfels)) if lit_by_surfels => {
				Some(resolve.prepare(frame, sink, surfels, surfel_history, exposure, resolve_debug_views))
			}
			_ => None,
		};
		// The grid serves every sink, so the sink that records the frame-wide work builds it before any resolve.
		let surfel_grid = surfels.filter(|_| frame_work.is_some() && surfel_resolve.is_some());
		let lit_by_probes = indirect_diffuse == Some(IndirectDiffuseSource::Probes);
		let probe_resolve = match (&self.probe_resolve, &probes) {
			(Some(resolve), Some(probes)) if lit_by_probes => {
				// The two views after material evaluation's are surfel GI's when it is built in.
				let probe_views = if self.surfel_resolve.is_some() {
					ShownDebugViews::default()
				} else {
					resolve_debug_views
				};
				Some(resolve.prepare(frame, sink, probes, exposure, probe_views))
			}
			_ => None,
		};
		// Like the grid, the probe updates serve every sink, so the sink that records the frame-wide work runs them.
		let probe_updates = probes.filter(|_| frame_work.is_some() && probe_resolve.is_some());
		// The acceleration structures build with the grid or the probe updates, so the frame that builds them traces
		// them too.
		let acceleration_structures = frame_work
			.and_then(|work| work.acceleration_structures)
			.filter(|_| surfel_grid.is_some() || probe_updates.is_some());
		let reflection_light_pyramid = self.reflections.prepare(
			frame,
			sink.extent(),
			history,
			reflection_settings,
			reflection_light_pyramid_pipelines,
		);
		// The height fog pass lights the fog unshadowed while the march's pipelines compile, so they don't hold the
		// frame back.
		let fog_light = fog.and_then(|fog| self.fog_light.prepare(frame, pipeline_manager, sink, fog));
		let screen_space_lighting = ScreenSpaceLighting {
			ambient_occlusion: ambient_occlusion.is_some(),
			ssgi: ssgi.is_some(),
			// SSGI and the surfel and probe resolves write the same indirect diffuse images.
			indirect_diffuse: match (&ssgi, &surfel_resolve, &probe_resolve) {
				(Some(_), ..) => Some(IndirectDiffuseSource::ScreenSpace),
				(None, Some(_), _) => Some(IndirectDiffuseSource::Surfels),
				(None, None, Some(_)) => Some(IndirectDiffuseSource::Probes),
				// Lightmaps need no pass: material evaluation reads them itself.
				(None, None, None) => indirect_diffuse.filter(|source| *source == IndirectDiffuseSource::Baked),
			},
			subsurface_active,
		};
		let pixel_lists = self
			.material_prepasses
			.as_ref()
			.map(|prepasses| prepasses.evaluation_dispatches);
		let opaque_materials = self.material_evaluation.prepare(
			camera_view,
			&render_info.opaque_evaluations,
			&render_info.opaque_evaluation_mask,
			pixel_lists,
			sink.extent(),
			screen_space_lighting,
			material_debug_views,
			lighting_pipeline,
		);
		// Prepare the background last: it may record one-time work, such as building lookup tables, that would be
		// lost if this pass gave up on the frame after it. A background still compiling leaves the sky black for this
		// frame instead of holding the scene back.
		let background_command = background.prepare_background(frame, sink, frame_allocator);
		// The generated environment is prepared last for the same reason, by the sink that records the frame-wide work,
		// and recorded first: surfel and probe rays and material evaluation all read it.
		let environment = frame_work.and_then(|_| background.prepare_environment(frame, sink, frame_allocator));
		let extent = sink.extent();
		// The transparent phase draws with the transparent uber shaders its instances use. Blended materials read the
		// scene behind them only from the backdrop copy, so it runs only in frames that draw one that does, and the
		// transparent phase waits for it while its pipeline compiles.
		let mut transparent_shaders = smallvec::SmallVec::<[ghi::PipelineHandle; 2]>::new();
		let mut reads_backdrop = false;
		if !dispatches.transparent.is_empty() {
			for evaluation in &render_info.transparent_evaluations {
				if evaluation_is_active(&render_info.transparent_evaluation_mask, evaluation.index) {
					transparent_shaders.push(evaluation.pipeline);
					reads_backdrop |= evaluation.reads_backdrop;
				}
			}
		}
		let backdrop = reads_backdrop
			.then(|| self.backdrop.prepare(pipeline_manager, extent))
			.flatten();
		let transparent = if !transparent_shaders.is_empty() && (backdrop.is_some() || !reads_backdrop) {
			self.transparent.prepare(
				pipeline_manager,
				transparent_shaders,
				// The transparent uber shaders read no evaluation index.
				screen_space_lighting.push_constant(0, camera_view, material_debug_views),
				dispatches.transparent,
				camera_view,
				extent,
				screen_queries.is_some(),
			)
		} else {
			None
		};
		// Each stage records its counter only when it records commands, so an idle stage reports no time.
		let counters = self.stage_counters;
		let skinning = skinning.filter(|_| !render_info.skinning_dispatches.is_empty());
		let displacement = displacement.filter(|_| render_info.displacement_chunks != 0);
		let scene_set = self.visibility.descriptor_sets[0];

		Some(move |c: &mut ghi::implementation::CommandBufferRecording| {
			use ghi::submission::command_buffer::CommonCommandBufferMode as _;

			c.start_region(|label| label.write_str("Visibility Render Model"));
			if let Some(environment) = environment {
				environment(c);
			}
			// New ranges get their UVs beside the positions and normals skinning and displacement write, before any stage
			// reads them.
			if frame_work.is_some() && !render_info.posed_uv_copies.is_empty() {
				ghi::submission::command_buffer::CommandBufferRecording::copy_buffers(c, &render_info.posed_uv_copies);
			}
			if let Some((pass, pipeline)) = skinning {
				c.counter(counters.skinning, |c| {
					pass.record(c, &render_info.skinning_dispatches, pipeline)
				});
			}
			// Displacement moves what skinning posed, so it records after it.
			if let Some((pass, pipeline)) = displacement {
				c.counter(counters.displacement, |c| {
					pass.record(c, scene_set, render_info.displacement_chunks, pipeline)
				});
			}
			// Every pass below that draws meshlets dispatches the work this builds.
			if let Some((work, pipelines)) = mesh_work {
				work.record(c, pipelines);
			}
			// The meshlet passes below add to the counts, so they start from zero.
			if let Some((counts, _)) = kept_meshlet_count {
				ghi::submission::command_buffer::CommandBufferRecording::clear_buffers(c, &[counts]);
			}
			// Cascades fitted to the camera's surfaces are drawn once the opaque layer's depth exists. The shadow
			// recording times its maps and pyramid with this sink's counters itself.
			if !fits_receivers && let Some(shadows) = &shadows {
				shadows(c);
			}
			// Both material evaluation layers read the clusters, and nothing before them does.
			c.counter(counters.light_clusters, &light_clusters);
			// The deferred surface shaders read the decal masks, which bucket into the clusters the line above laid out.
			if let Some(decal_clusters) = &decal_clusters {
				c.counter(counters.decal_clusters, decal_clusters);
			}
			// The frame-wide surfel work reads nothing the raster below writes, so recording it first lets the GPU
			// overlap the two.
			if let Some(work) = &acceleration_structures {
				c.counter(counters.acceleration_structures, |c| {
					use ghi::submission::command_buffer::CommandBufferRecording as _;

					// The top level may place the bottom levels this recording builds, so they record first.
					c.build_bottom_level_acceleration_structures(work.builds);
					c.build_top_level_acceleration_structure(work.top_level, work.instances);
				});
			}
			// The surfel grid serves every sink's resolve and the rays' hits, which read the cells around them. The support
			// rays read the radius the grid wrote; they record after the trace, so their counter doesn't take in the wait
			// for the acceleration structures. The estimate update folds the rays into the records the resolves read, and
			// the hits' spawns join the pool after it, so the next frame's grid lists them.
			if let Some(surfels) = &surfel_grid {
				c.counter(counters.surfel_grid, |c| {
					record_compute_stages(c, Some("Surfel Grid"), &surfels.grid)
				});
				c.counter(counters.surfel_trace, |c| surfels.rays.record(c));
				c.counter(counters.surfel_validate, |c| {
					record_compute_stages(c, None, &[surfels.validate])
				});
				c.counter(counters.surfel_integrate, |c| record_compute_stages(c, None, &surfels.update));
				// The CPU logs the counts from this frame's copy once the frame completes.
				let (counts, readback) = surfels.counts;
				let copy = ghi::BufferCopyDescriptor::new(counts, 0, readback, 0, size_of::<SurfelPoolCounts>());
				ghi::submission::command_buffer::CommandBufferRecording::copy_buffers(c, &[copy]);
			}
			// The probe updates bring every probe the sinks' resolves read up to date. The trace reads the volume before
			// the update rewrites it, so the hits bounce the light the probes held last frame.
			if let Some(probes) = &probe_updates {
				c.counter(counters.probe_schedule, |c| {
					record_compute_stages(c, Some("Probe Schedule"), &probes.schedule)
				});
				c.counter(counters.probe_trace, |c| probes.rays.record(c));
				c.counter(counters.probe_update, |c| record_compute_stages(c, None, &[probes.update]));
				// The CPU logs the schedule from this frame's copy once the frame completes.
				let (schedule, readback) = probes.schedule_counts;
				let copy = ghi::BufferCopyDescriptor::new(schedule, 0, readback, 0, size_of::<ProbeSchedule>());
				ghi::submission::command_buffer::CommandBufferRecording::copy_buffers(c, &[copy]);
			}

			// The opaque layer establishes the depth and color retained by every later transparent primitive. Its early
			// pass draws what was unoccluded last frame, and the late pass draws what that depth does not hide.
			let draw = |c: &mut ghi::implementation::CommandBufferRecording, occlusion| {
				self.visibility
					.record(c, camera_view, extent, occlusion, dispatches, visibility_pipelines);
			};
			c.counter(counters.visibility_early, |c| draw(c, OcclusionPhase::Early));
			c.counter(counters.max_depth_pyramid, &max_depth_pyramid);
			c.counter(counters.visibility_late, |c| draw(c, OcclusionPhase::Late));
			// The rates read the complete visibility buffer, and the prepasses and evaluation read the rates.
			if let Some(stages) = &shading_rate {
				c.counter(counters.shading_rate, |c| {
					record_compute_stages(c, None, &[stages.rate]);
					// The device's rate image follows the tile rates it's built from.
					record_compute_stages(c, None, stages.hardware.as_slice());
				});
			}
			// The transparent phase writes the blended layer's identifiers in frames with queries, so the queries read
			// the opaque layer's now.
			if let Some(queries) = &screen_queries {
				record_compute_stages(c, None, &[queries.opaque]);
			}
			if let Some((prepasses, pipelines)) = material_prepasses {
				c.counter(counters.material_prepasses, |c| prepasses.record(c, extent, pipelines));
			}
			// The min depth pyramid also finds the directional shadow receiver bounds the cascade fit shrinks to.
			c.counter(counters.min_depth_pyramid, &min_depth_pyramid);
			// The virtual shadow map's pages follow this sink's receivers, so they are marked and drawn once its depth
			// exists, before the sun visibility resolve samples them. The recording times itself.
			if let Some(virtual_shadows) = &virtual_shadows {
				virtual_shadows(c);
			}
			if fits_receivers {
				c.counter(counters.cascade_fit, &cascade_fit);
				if let Some(shadows) = &shadows {
					shadows(c);
				}
			}
			// The screen-space passes read the depth pyramid and write their own images, so their first stages are
			// independent of each other and so are their second stages, which read only the first. Recording the
			// stages by rank lets the GPU overlap them: the resource tracker barriers the first second stage against
			// every first stage, and the others need nothing more. The sun visibility resolve also reads the shadow
			// maps and their pyramid, which both orders above record before it.
			// Each dispatch also times itself, without a barrier, so the overlap stays.
			c.counter(counters.screen_space, |c| {
				if let Some(sun_visibility) = &sun_visibility {
					c.counter(counters.sun_visibility_resolve, |c| {
						record_compute_stages(c, None, &[sun_visibility.resolve])
					});
				}
				match ambient_occlusion.map(|stages| stages.evaluation) {
					Some(AmbientOcclusionEvaluation::Gtao(evaluate)) => {
						c.counter(counters.gtao_evaluate, |c| record_compute_stages(c, None, &[evaluate]));
					}
					// CORTAO's trace reads what its prepass packs, so the two record in order in the first rank.
					Some(AmbientOcclusionEvaluation::Cortao(cortao)) => {
						c.counter(counters.cortao_prepass, |c| record_compute_stages(c, None, &[cortao.prepass]));
						c.counter(counters.cortao_trace, |c| record_compute_stages(c, None, &[cortao.trace]));
					}
					None => {}
				}
				if let Some(ssgi) = &ssgi {
					c.counter(counters.ssgi_trace, |c| record_compute_stages(c, None, &[ssgi.trace]));
				}
				if let Some(surfels) = &surfel_resolve {
					c.counter(counters.surfel_resolve, |c| {
						record_compute_stages(c, None, &[surfels.resolve])
					});
				}
				if let Some(resolve) = &probe_resolve {
					c.counter(counters.probe_resolve, |c| record_compute_stages(c, None, &[*resolve]));
				}
				// Contact shadows run after the shadow-map resolve so umbra pixels skip the ray march completely.
				if let Some(trace) = sun_visibility.and_then(|sun_visibility| sun_visibility.trace) {
					c.counter(counters.sun_visibility_trace, |c| record_compute_stages(c, None, &[trace]));
				}
				if let Some(denoise) = ambient_occlusion.map(|stages| stages.denoise) {
					c.counter(counters.ambient_occlusion_blur, |c| {
						record_compute_stages(c, None, &[denoise.blur])
					});
				}
				if let Some(ssgi) = &ssgi {
					c.counter(counters.ssgi_temporal, |c| record_compute_stages(c, None, &[ssgi.temporal]));
				}
				// The surfel spatial pass reads the history the resolve accumulated, so it records with the second stages.
				if let Some(surfels) = &surfel_resolve {
					c.counter(counters.surfel_allocate, |c| {
						record_compute_stages(c, None, &[surfels.allocate])
					});
					c.counter(counters.surfel_spatial, |c| {
						record_compute_stages(c, None, &[surfels.spatial])
					});
				}
				if let Some(denoise) = ambient_occlusion.map(|stages| stages.denoise) {
					c.counter(counters.ambient_occlusion_upscale, |c| {
						record_compute_stages(c, None, &[denoise.upscale])
					});
				}
			});
			// Material evaluation's reflections read the previous frame's light blurred into the pyramid.
			if let Some(record) = &reflection_light_pyramid {
				c.counter(counters.reflection_light_pyramid, record);
			}
			// The march reads the shadow maps and the opaque depth, which every order above records before it.
			if let Some(stages) = &fog_light {
				c.counter(counters.fog_light, |c| record_compute_stages(c, None, stages));
			}
			c.counter(counters.material_evaluation, &opaque_materials);
			// The skipped pixels take their anchors' results before anything reads them: subsurface spreading, the
			// backdrop copy, and the transparent phase.
			if let Some(fill) = shading_rate.as_ref().and_then(|stages| stages.fill.as_ref()) {
				c.counter(counters.shading_rate_fill, |c| {
					record_compute_stages(c, None, std::slice::from_ref(fill))
				});
			}
			// Opaque evaluation read the previous frame's transforms for this frame's motion, so the store replaces them now.
			if let Some(stage) = &velocity {
				c.counter(counters.velocity, |c| {
					record_compute_stages(c, None, std::slice::from_ref(stage))
				});
			}
			// Subsurface pixels add their spread diffuse light before the background and the backdrop copy, so blended
			// surfaces see it behind them.
			if let Some(stage) = &subsurface {
				c.counter(counters.subsurface, |c| stage.record(c));
			}
			// The background fills pixels no opaque surface covered, so transparent surfaces composite over it.
			if let Some(background) = background_command {
				c.counter(counters.background, background);
			}

			// The copy reads the opaque light and the background, before the transparent phase composites over them.
			if let Some(stage) = &backdrop {
				c.counter(counters.backdrop, |c| {
					record_compute_stages(c, None, std::slice::from_ref(stage))
				});
			}
			// The blended surfaces draw forward in one render pass, which resolves the nearest one at each pixel in a
			// transient copy of the opaque depth and shades only its fragments; see `render_pass/transparent.rs`.
			if let Some(transparent) = &transparent {
				c.counter(counters.transparent, |c| transparent.record(c));
				// A blended surface the transparent phase drew at a queried pixel is in front of the opaque one.
				if let Some(queries) = &screen_queries {
					record_compute_stages(c, None, &[queries.blended]);
				}
			}
			if let Some(queries) = &screen_queries {
				ghi::submission::command_buffer::CommandBufferRecording::copy_buffers(c, &[queries.copy]);
			}
			// The CPU logs the counts from this frame's copy once the frame completes.
			if let Some((_, copy)) = kept_meshlet_count {
				ghi::submission::command_buffer::CommandBufferRecording::copy_buffers(c, &[copy]);
			}
			c.end_region();
		})
	}
}

#[cfg(test)]
mod tests {
	use super::*;
	use crate::configuration::{ConfigurationValue, apply_setting};

	fn text(value: &str) -> ConfigurationValue {
		ConfigurationValue::Text(value.to_string())
	}

	#[test]
	fn gi_defaults_to_the_technique_the_project_built_in() {
		let features = |ssgi, surfel_gi, probe_gi| VisibilityFeatures {
			ssgi,
			surfel_gi,
			probe_gi,
			..VisibilityFeatures::default()
		};

		assert_eq!(
			GiSettings::new(features(true, true, true)).technique,
			IndirectDiffuseSource::ScreenSpace
		);
		assert_eq!(
			GiSettings::new(features(false, true, true)).technique,
			IndirectDiffuseSource::Probes
		);
		assert_eq!(
			GiSettings::new(features(false, true, false)).technique,
			IndirectDiffuseSource::Surfels
		);
		assert!(GiSettings::new(features(true, false, false)).enabled);
	}

	/// Applies one `render.gi.` update to the settings of a project built with `features`.
	fn set(
		features: VisibilityFeatures,
		name: &str,
		value: ConfigurationValue,
	) -> Result<(GiSettings, ConfigurationValue), String> {
		apply_setting(GiSettings::new(features), GiSettings::SETTINGS, "", name, &value)
	}

	#[test]
	fn gi_technique_selects_only_a_built_in_technique() {
		let both = VisibilityFeatures {
			surfel_gi: true,
			..VisibilityFeatures::default()
		};

		let (surfels, effective) = set(both, "technique", text("surfels")).unwrap();
		assert_eq!(surfels.technique, IndirectDiffuseSource::Surfels);
		assert_eq!(effective, text("surfels"));
		let (ssgi, effective) = apply_setting(surfels, GiSettings::SETTINGS, "", "technique", &text("SSGI")).unwrap();
		assert_eq!(ssgi.technique, IndirectDiffuseSource::ScreenSpace);
		assert_eq!(effective, text("ssgi"));
		assert!(set(both, "technique", text("voxels")).is_err());

		// A technique left out of the shaders can't be selected, and the reason names the parameter that builds it in.
		let reason = set(VisibilityFeatures::default(), "technique", text("surfels")).unwrap_err();
		assert!(reason.contains("`render.surfel-gi.enabled`"), "{reason}");
		let reason = set(both, "technique", text("probes")).unwrap_err();
		assert!(reason.contains("`render.probe-gi.enabled`"), "{reason}");

		let probes_built_in = VisibilityFeatures { probe_gi: true, ..both };
		let (probes, effective) = set(probes_built_in, "technique", text("Probes")).unwrap();
		assert_eq!(probes.technique, IndirectDiffuseSource::Probes);
		assert_eq!(effective, text("probes"));
	}

	#[test]
	fn gi_technique_selects_lightmaps_only_when_they_are_built_in() {
		let baked = VisibilityFeatures {
			ssgi: false,
			baked_gi: true,
			..VisibilityFeatures::default()
		};
		assert_eq!(GiSettings::new(baked).technique, IndirectDiffuseSource::Baked);

		let (lightmaps, effective) = set(baked, "technique", text("Baked")).unwrap();
		assert_eq!(lightmaps.technique, IndirectDiffuseSource::Baked);
		assert_eq!(effective, text("baked"));
		let reason = set(VisibilityFeatures::default(), "technique", text("baked")).unwrap_err();
		assert!(reason.contains("`render.baked-gi.enabled`"), "{reason}");
	}
}
