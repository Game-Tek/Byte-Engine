//! The descriptor set layouts of the visibility pipeline.
//!
//! Each layout is declared by one layer in a module under `assets/rendering/visibility/layouts`, which the pipeline's
//! shaders take as `main` parameters. Each constant here names one layer. The pass that creates a set reflects the
//! layer with [`layout`] and keeps the result, so the set matches every shader baked against that layer, and resources
//! are bound by the names the layer gives them.

use ghi::context::Context as _;

use crate::rendering::shaders::set_layout::ENGINE_MODULES;
use crate::rendering::{SetBinder, SetLayout};

/// Names each layer at its `path`, relative to `::byte_engine::rendering::visibility`, and lists every name in `ALL`.
macro_rules! layouts {
	($($(#[$documentation:meta])* $name:ident, $path:literal;)+) => {
		$(
			$(#[$documentation])*
			pub(crate) const $name: &str = concat!("::byte_engine::rendering::visibility::", $path);
		)+
		/// Every layer, so a test can check each one reflects.
		#[cfg(test)]
		const ALL: &[&str] = &[$($name),+];
	};
}

/// Reflects `layer`, one of the constants in this module, from the engine's embedded modules.
///
/// Call it once where the set is created and keep the result: reflection links the layer's module.
pub(crate) fn layout(layer: &str) -> SetLayout {
	SetLayout::from_layer(layer, ENGINE_MODULES)
}

/// Creates one set of `layer` named `name`, and writes the resources `writes` binds to it by BESL name.
///
/// Use it for a set whose resources are all known when it is created; keep the [`layout`] instead when a later frame
/// writes more of them. Next, bind the returned set when recording the pass.
pub(crate) fn create_set<W: AsRef<[ghi::DescriptorWrite]>>(
	context: &mut ghi::implementation::Context,
	layer: &str,
	name: &str,
	writes: impl FnOnce(SetBinder<'_>) -> W,
) -> ghi::DescriptorSetHandle {
	let layout = layout(layer);
	let set = layout.create_set(context, name);
	context.write(writes(layout.binder(set)).as_ref());
	set
}

/// Asserts that each `(layer, buffer, size)` host record is as large as the stride the layer reflects for that buffer,
/// so a record that changes on one side fails a test.
#[cfg(test)]
pub(crate) fn assert_strides(records: &[(&str, &str, usize)]) {
	for &(layer, name, size) in records {
		let stride = layout(layer)
			.interface()
			.binding(name)
			.and_then(|binding| binding.buffer_stride)
			.unwrap_or_else(|| panic!("Expected the layout `{layer}` to declare the buffer `{name}`"));
		assert_eq!(
			stride as usize, size,
			"The host record of `{name}` in `{layer}` has another size than its stride."
		);
	}
}

layouts! {
	/// The scene set every stage that draws or shades the scene binds. The pipeline manager creates it.
	SCENE, "layouts::scene::Scene";
	/// The camera occlusion culling set the task stage reads. See [`super::super::render_pass::occlusion`].
	OCCLUSION, "layouts::occlusion::Occlusion";
	/// The per-sink set the depth copy reads the opaque depth through, to fill the transparent phase's depth.
	DEPTH_COPY, "layouts::depth_copy::DepthCopy";
	/// The per-sink set the material dispatch passes count, sort, and list pixels through.
	MATERIAL_DISPATCH, "layouts::material_dispatch::MaterialDispatch";
	/// The per-sink set material evaluation reads the visibility buffer and its pixel lists through.
	VISIBILITY_BUFFER, "layouts::visibility_buffer::VisibilityBuffer";
	/// The per-sink set of material evaluation: the images it shades into and everything lighting reads.
	MATERIAL_EVALUATION, "layouts::material_evaluation::MaterialEvaluation";
	/// The per-sink set the deferred lighting shader reads the G-buffer's attachments through.
	GBUFFER, "layouts::gbuffer::GBuffer";
	/// The per-sink set of half-resolution deferred transparent reflections.
	TRANSPARENT_REFLECTIONS, "layouts::transparent_reflections::TransparentReflections";
	/// The screen view constants at half the sink resolution, which the min depth pyramid, ambient occlusion, and backdrop
	/// passes share.
	HALF_RESOLUTION_VIEW, "layouts::half_resolution_view::HalfResolutionView";
	GTAO, "layouts::gtao::Gtao";
	/// The per-sink set of the CORTAO prepass: the packed image's levels and the normals it writes.
	CORTAO_PREPASS, "layouts::cortao_prepass::CortaoPrepass";
	/// The per-sink set of the CORTAO trace: the packed image, the normals, the lookup tables, and its outputs.
	CORTAO, "layouts::cortao::Cortao";
	/// The per-sink sets of the denoise every ambient occlusion technique shares.
	AMBIENT_OCCLUSION_BLUR, "layouts::ambient_occlusion_blur::AmbientOcclusionBlur";
	AMBIENT_OCCLUSION_UPSCALE, "layouts::ambient_occlusion_upscale::AmbientOcclusionUpscale";
	/// The per-sink set of the subsurface pass, which spreads subsurface pixels' diffuse light.
	SUBSURFACE, "layouts::subsurface::Subsurface";
	DEPTH_PYRAMID, "layouts::depth_pyramid::DepthPyramid";
	/// The set each min depth pyramid mip past the first pass's, and the edges of the first pass's, are reduced from the
	/// mip above through.
	DEPTH_PYRAMID_LEVEL, "layouts::depth_pyramid::DepthPyramidLevel";
	/// The set the single-pass min depth pyramid tail reduces up to eight mips down to 1x1 through.
	DEPTH_PYRAMID_TAIL, "layouts::depth_pyramid::DepthPyramidTail";
	/// The per-sink set the reflection light pyramid's first mip is built from the previous frame's lit image through.
	REFLECTION_LIGHT_PYRAMID, "layouts::reflection_light_pyramid::ReflectionLightPyramid";
	/// The set each later mip of the reflection light pyramid is built from the one above it through.
	REFLECTION_LIGHT_PYRAMID_LEVEL, "layouts::reflection_light_pyramid::ReflectionLightPyramidLevel";
	/// The per-sink set of the velocity stage, which writes each pixel's motion since the previous frame.
	VELOCITY, "layouts::velocity::Velocity";
	BACKDROP, "layouts::backdrop::Backdrop";
	/// The per-sink set variable rate shading's rate and fill stages read the visibility buffer and write the rates through.
	SHADING_RATE, "layouts::shading_rate::ShadingRate";
	/// The per-sink set of the images the shading rate fill copies from each block's anchor.
	SHADING_RATE_FILL, "layouts::shading_rate::ShadingRateFill";
	/// The per-sink set the hardware rate stage writes the device's rate image through.
	SHADING_RATE_HARDWARE, "layouts::shading_rate::ShadingRateHardware";
	/// The per-sink set the screen scene query reads find the instance under each queried pixel through.
	SCREEN_QUERY, "layouts::screen_query::ScreenQuery";
	HIZ_BASE, "layouts::hiz_base::HizBase";
	HIZ_TAIL, "layouts::hiz_tail::HizTail";
	SHADOW_DEPTH_PYRAMID, "layouts::shadow_depth_pyramid::ShadowDepthPyramid";
	/// The set the directional shadow cascade fit rewrites the scene's cascade views through.
	CASCADE_FIT, "layouts::cascade_fit::CascadeFit";
	LIGHT_CLUSTERS, "layouts::light_clusters::LightClusters";
	/// The per-sink set the decal-cluster pass buckets the decal table into the light clusters' grid through.
	DECAL_CLUSTERS, "layouts::decal_clusters::DecalClusters";
	/// The per-sink set the fog light tile pass and march read the light table, the shadow maps, and the fog through.
	FOG_LIGHT, "layouts::fog_light::FogLight";
	SKINNING, "layouts::skinning::Skinning";
	/// The set the displacement pass moves each displaced instance's vertices through. See [`super::super::geometry::displacement`].
	DISPLACEMENT, "layouts::displacement::DisplacementVertices";
	/// The set the passes that build the frame's mesh work read the instance list and write the work items through.
	/// See [`super::super::geometry::mesh_dispatch::MeshWork`].
	WORK_BUILD, "layouts::work_build::WorkBuild";
	/// The screen view constants and linear depth pyramid a pass that marches screen-space rays reads.
	SCREEN_TRACE, "layouts::screen_trace::ScreenTrace";
	/// The settings the SSGI trace and its temporal filter share.
	SSGI, "layouts::ssgi::Ssgi";
	SSGI_TRACE, "layouts::ssgi_trace::SsgiTrace";
	SSGI_TEMPORAL, "layouts::ssgi_temporal::SsgiTemporal";
	CONTACT_SHADOWS, "layouts::contact_shadows::ContactShadows";
	SUN_VISIBILITY, "layouts::sun_visibility::SunVisibility";
	/// The per-sink set every receiver of a sun's cascades filters them through: the sun visibility resolve for opaque
	/// pixels, and material evaluation for blended surfaces.
	DIRECTIONAL_SHADOWS, "layouts::directional_shadows::DirectionalShadows";
	/// The set the virtual shadow map's page passes and page draw keep the page table and pool through.
	VIRTUAL_SHADOW_PAGES, "layouts::virtual_shadows::VirtualShadowPages";
	/// The set the sun visibility resolve samples the virtual shadow map through.
	VIRTUAL_SHADOW_SAMPLING, "layouts::virtual_shadows::VirtualShadowSampling";
	/// The per-sink set the virtual shadow map's marking reads the sink's receivers through.
	VIRTUAL_SHADOW_MARK, "layouts::virtual_shadows::VirtualShadowMark";
	/// The frame-wide surfel GI set: the surfel pool, its grid, the scene's light table, and the settings every surfel
	/// stage shares.
	SURFEL_GI, "layouts::surfel_gi::SurfelGi";
	/// The per-sink set of the surfel resolve, allocation, and reconstruction: their settings, spawn requests, and the
	/// resolve's images.
	SURFEL_RESOLVE, "layouts::surfel_resolve::SurfelResolve";
	/// The per-sink history the surfel resolve reprojects and the history it accumulates.
	SURFEL_TEMPORAL, "layouts::surfel_temporal::SurfelTemporal";
	/// The per-sink images the surfel spatial pass reads and writes.
	SURFEL_SPATIAL, "layouts::surfel_spatial::SurfelSpatial";
	/// The set the frame's rays trace the scene through: the top-level acceleration structure, the flat triangles, and
	/// the geometry table. See [`super::super::geometry::acceleration_structures`].
	RAY_TRACED_SCENE, "layouts::ray_traced_scene::RayTracedScene";
	/// The hits of the rays of whichever ray-traced technique lights the frame, and the sort that orders them by
	/// material. See [`super::super::render_pass::RayHits`].
	RAY_HITS, "layouts::ray_hits::RayHits";
	/// The probe volume as its readers see it: the cascades, the probe records and their seen marks, and the atlases
	/// they sample.
	PROBE_VOLUME, "layouts::probe_volume::ProbeVolume";
	/// The frame-wide probe GI set the schedule, trace, shade, and update passes write.
	PROBE_GI, "layouts::probe_gi::ProbeGi";
	/// The per-sink set of the probe resolve: its settings and output images.
	PROBE_RESOLVE, "layouts::probe_resolve::ProbeResolve";

}

#[cfg(test)]
mod tests {
	use std::mem::size_of;

	use super::super::super::layout::{ShaderMeshletData, ShaderPrimitiveLod};
	use super::super::super::render_pass::{CortaoShaderParameters, FogLightShaderParameters, ScreenViewData};
	use super::super::shader_data::{
		DecalTable, LightClusterParameters, LightingData, MaterialData, ReflectionShaderParameters, ShaderFrame,
		ShaderMeshInstance, ShaderViewData,
	};
	use super::*;

	#[test]
	fn host_records_match_the_strides_their_layers_reflect() {
		// A table reflects the stride of one record, and a single record reflects its own size.
		assert_strides(&[
			(SCENE, "views", size_of::<ShaderViewData>()),
			(SCENE, "frame", size_of::<ShaderFrame>()),
			(SCENE, "mesh_instances", size_of::<ShaderMeshInstance>()),
			(SCENE, "meshlets", size_of::<ShaderMeshletData>()),
			(SCENE, "materials", size_of::<MaterialData>()),
			(SCENE, "primitive_lods", size_of::<ShaderPrimitiveLod>()),
			(MATERIAL_EVALUATION, "lighting_data", size_of::<LightingData>()),
			(LIGHT_CLUSTERS, "lighting_data", size_of::<LightingData>()),
			(DECAL_CLUSTERS, "decal_table", size_of::<DecalTable>()),
			(MATERIAL_EVALUATION, "decal_table", size_of::<DecalTable>()),
			(FOG_LIGHT, "lighting_data", size_of::<LightingData>()),
			(FOG_LIGHT, "parameters", size_of::<FogLightShaderParameters>()),
			(CORTAO_PREPASS, "parameters", size_of::<CortaoShaderParameters>()),
			(CORTAO, "parameters", size_of::<CortaoShaderParameters>()),
			(
				MATERIAL_EVALUATION,
				"light_cluster_parameters",
				size_of::<LightClusterParameters>(),
			),
			(
				MATERIAL_EVALUATION,
				"reflection_parameters",
				size_of::<ReflectionShaderParameters>(),
			),
			(MATERIAL_EVALUATION, "half_resolution_view", size_of::<ScreenViewData>()),
			(RAY_TRACED_SCENE, "ray_tracing_geometries", size_of::<[u32; 2]>()),
		]);
	}

	#[test]
	fn every_layer_declares_a_descriptor_set() {
		// Reflection panics when the layer does not link or declares no descriptor.
		for layer in ALL {
			assert!(!layout(layer).interface().bindings.is_empty());
		}
	}
}
