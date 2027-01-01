//! The descriptor set layouts of the visibility pipeline.
//!
//! Each layout is declared by one layer in a module under `assets/rendering/visibility/layouts`, which the pipeline's
//! shaders take as `main` parameters. Each [`Layer`] here names one layer and a shader baked against it. The renderer
//! reads the layouts [`layers`] returns before the pipeline is built, so each set matches every shader baked against its
//! layer, and resources are bound by the names the layer gives them.

use super::super::materials::features::VisibilityFeatures;
use crate::rendering::shaders::set_layout::Layer;

/// Returns `(layer_path, pipeline_id)` pairs whose compiled pipelines publish every layout the visibility pipeline
/// creates sets from under `features` and `ray_tracing`.
pub(crate) fn layout_pipelines(features: VisibilityFeatures, ray_tracing: bool) -> Vec<(&'static str, &'static str)> {
	layers(features, ray_tracing)
		.into_iter()
		.map(|layer| (layer.path(), pipeline_for(layer, features)))
		.collect()
}

/// Returns the `.pipeline` resource ID that compiles `layer`'s shader under `features`.
fn pipeline_for(layer: Layer, features: VisibilityFeatures) -> &'static str {
	match layer.shader() {
		"byte_engine/rendering/visibility/meshlet-task.besl" => "byte_engine/rendering/visibility/directional-shadow.pipeline",
		"byte_engine/rendering/visibility/default-hit.besl" => {
			if features.surfel_gi {
				"byte_engine/rendering/visibility/surfel-trace.pipeline"
			} else {
				"byte_engine/rendering/visibility/probe-trace.pipeline"
			}
		}
		shader => pipeline_of_shader(shader),
	}
}

/// Names each layer at its `path`, relative to `::byte_engine::rendering::visibility`, with the shader beside the
/// layouts' directory that its layout is read from, and lists every one in `ALL`.
macro_rules! layouts {
	($($(#[$documentation:meta])* $name:ident, $path:literal, $shader:literal;)+) => {
		$(
			$(#[$documentation])*
			pub(crate) const $name: Layer = Layer::new(
				concat!("::byte_engine::rendering::visibility::", $path),
				concat!("byte_engine/rendering/visibility/", $shader, ".besl"),
			);
		)+
		/// Maps each layout's shader ID (whose stem matches a `.pipeline` of the same name) to its `.pipeline` ID.
		fn pipeline_of_shader(shader: &'static str) -> &'static str {
			match shader {
				$(
					concat!("byte_engine/rendering/visibility/", $shader, ".besl") => {
						concat!("byte_engine/rendering/visibility/", $shader, ".pipeline")
					}
				)+
				other => unreachable!("Unexpected visibility layout shader `{other}`."),
			}
		}
		/// Every layer, so a test can check each one reflects.
		#[cfg(test)]
		const ALL: &[Layer] = &[$($name),+];
	};
}

/// The set the deferred lighting shader reads the G-buffer's attachments through. Only the lighting shader, which the
/// bake assembles, takes the layer, so the set is created from its published pipeline.
pub(crate) const GBUFFER: &str = "::byte_engine::rendering::visibility::layouts::gbuffer::GBuffer";
/// The set the displacement pass moves each displaced instance's vertices through. Only the displacement shader, which
/// the bake assembles, takes the layer, so the set is created from its published pipeline. See
/// [`super::super::geometry::displacement`].
pub(crate) const DISPLACEMENT: &str = "::byte_engine::rendering::visibility::layouts::displacement::DisplacementVertices";

/// Returns the layers whose sets a visibility pipeline built with `features` creates, on a device that traces rays when
/// `ray_tracing` is set.
///
/// A bake leaves out the shaders of left-out features, so a layer only those take must not be listed without them; see
/// [`VisibilityFeatures::excludes`].
pub(crate) fn layers(features: VisibilityFeatures, ray_tracing: bool) -> Vec<Layer> {
	let surfel_gi = features.surfel_gi && ray_tracing;
	let probe_gi = features.probe_gi && ray_tracing;
	let mut layers = vec![
		SCENE,
		OCCLUSION,
		DEPTH_COPY,
		VISIBILITY_BUFFER,
		MATERIAL_EVALUATION,
		TRANSPARENT_REFLECTIONS,
		HALF_RESOLUTION_VIEW,
		DEPTH_PYRAMID,
		DEPTH_PYRAMID_LEVEL,
		DEPTH_PYRAMID_TAIL,
		REFLECTION_LIGHT_PYRAMID,
		REFLECTION_LIGHT_PYRAMID_LEVEL,
		VELOCITY,
		BACKDROP,
		SCREEN_QUERY,
		MARKED,
		HIZ_BASE,
		HIZ_TAIL,
		SHADOW_DEPTH_PYRAMID,
		CASCADE_FIT,
		LIGHT_CLUSTERS,
		FOG_LIGHT,
		SKINNING,
		WORK_BUILD,
		SHADOW_WORK_BUILD,
		SUN_VISIBILITY,
		DIRECTIONAL_SHADOWS,
		VIRTUAL_SHADOW_SAMPLING,
	];
	let optional: [(bool, &[Layer]); 11] = [
		(!features.material_evaluation.assembles_materials(), &[MATERIAL_DISPATCH]),
		(features.gtao, &[GTAO]),
		(features.cortao, &[CORTAO_PREPASS, CORTAO]),
		(features.gtao || features.cortao, &[AMBIENT_OCCLUSION_BLUR]),
		(features.ssgi, &[SSGI, SSGI_TRACE, SSGI_TEMPORAL]),
		(features.contact_shadows, &[CONTACT_SHADOWS]),
		(features.virtual_shadows, &[VIRTUAL_SHADOW_PAGES, VIRTUAL_SHADOW_MARK]),
		(features.subsurface, &[SUBSURFACE]),
		(features.decals, &[DECAL_CLUSTERS]),
		(
			features.shading_rate,
			&[SHADING_RATE, SHADING_RATE_FILL, SHADING_RATE_HARDWARE],
		),
		(surfel_gi || probe_gi, &[RAY_TRACED_SCENE, RAY_HITS]),
	];
	layers.extend(
		optional
			.iter()
			.filter(|(built_in, _)| *built_in)
			.flat_map(|(_, layers)| *layers),
	);
	if surfel_gi {
		layers.extend([SURFEL_GI, SURFEL_RESOLVE, SURFEL_TEMPORAL, SURFEL_SPATIAL]);
	}
	if probe_gi {
		layers.extend([PROBE_VOLUME, PROBE_GI, PROBE_RESOLVE]);
	}
	layers.extend(screen_trace(features, ray_tracing));
	layers
}

/// Returns the layer of the screen trace set, or `None` when no pass built with `features` marches screen-space rays.
///
/// Every shader that takes the layer belongs to an optional feature, so its layout is read from one that is built in.
pub(crate) fn screen_trace(features: VisibilityFeatures, ray_tracing: bool) -> Option<Layer> {
	const PATH: &str = "::byte_engine::rendering::visibility::layouts::screen_trace::ScreenTrace";
	let shader = if features.ssgi {
		SSGI.shader()
	} else if features.cortao {
		CORTAO_PREPASS.shader()
	} else if features.surfel_gi && ray_tracing {
		SURFEL_RESOLVE.shader()
	} else if features.probe_gi && ray_tracing {
		PROBE_RESOLVE.shader()
	} else {
		return None;
	};
	Some(Layer::new(PATH, shader))
}

/// Asserts that each `(layer, buffer, size)` host record is as large as the stride the layer reflects for that buffer,
/// so a record that changes on one side fails a test.
#[cfg(test)]
pub(crate) fn assert_strides<L: AsRef<str>>(records: &[(L, &str, usize)]) {
	for (layer, name, size) in records {
		let layer = layer.as_ref();
		let stride = crate::rendering::shaders::set_layout::reflect(layer)
			.interface()
			.binding(name)
			.and_then(|binding| binding.buffer_stride)
			.unwrap_or_else(|| panic!("Expected the layout `{layer}` to declare the buffer `{name}`"));
		assert_eq!(
			stride.get() as usize,
			*size,
			"The host record of `{name}` in `{layer}` has another size than its stride."
		);
	}
}

layouts! {
	/// The scene set every stage that draws or shades the scene binds. The pipeline manager creates it.
	///
	/// This layer and [`OCCLUSION`] name a shader of the visibility pipelines, since an impostor bake reads both and has
	/// only what its model's bake made.
	SCENE, "layouts::scene::Scene", "meshlet-task";
	/// The camera occlusion culling set the task stage reads. See [`super::super::render_pass::occlusion`].
	OCCLUSION, "layouts::occlusion::Occlusion", "meshlet-task";
	/// The per-sink set the depth copy reads the opaque depth through, to fill the transparent phase's depth.
	DEPTH_COPY, "layouts::depth_copy::DepthCopy", "depth-copy";
	/// The per-sink set the material dispatch passes count, sort, and list pixels through.
	MATERIAL_DISPATCH, "layouts::material_dispatch::MaterialDispatch", "material-count";
	/// The per-sink set material evaluation reads the visibility buffer and its pixel lists through.
	VISIBILITY_BUFFER, "layouts::visibility_buffer::VisibilityBuffer", "deferred-background";
	/// The per-sink set of material evaluation: the images it shades into and everything lighting reads.
	MATERIAL_EVALUATION, "layouts::material_evaluation::MaterialEvaluation", "transparent-ssr-temporal";
	/// The per-sink set of half-resolution deferred transparent reflections.
	TRANSPARENT_REFLECTIONS, "layouts::transparent_reflections::TransparentReflections", "transparent-ssr-temporal";
	/// The screen view constants at half the sink resolution, which the min depth pyramid, ambient occlusion, and backdrop
	/// passes share.
	HALF_RESOLUTION_VIEW, "layouts::half_resolution_view::HalfResolutionView", "depth-pyramid";
	GTAO, "layouts::gtao::Gtao", "gtao";
	/// The per-sink set of the CORTAO prepass: the packed image's levels and the normals it writes.
	CORTAO_PREPASS, "layouts::cortao_prepass::CortaoPrepass", "cortao-prepass";
	/// The per-sink set of the CORTAO trace: the packed image, the normals, the lookup tables, and its outputs.
	CORTAO, "layouts::cortao::Cortao", "cortao";
	/// The per-sink sets of the denoise every ambient occlusion technique shares.
	AMBIENT_OCCLUSION_BLUR, "layouts::ambient_occlusion_blur::AmbientOcclusionBlur", "ambient-occlusion-blur-x";
	/// The per-sink set of the subsurface pass, which spreads subsurface pixels' diffuse light.
	SUBSURFACE, "layouts::subsurface::Subsurface", "subsurface";
	DEPTH_PYRAMID, "layouts::depth_pyramid::DepthPyramid", "depth-pyramid";
	/// The set each min depth pyramid mip past the first pass's, and the edges of the first pass's, are reduced from the
	/// mip above through.
	DEPTH_PYRAMID_LEVEL, "layouts::depth_pyramid::DepthPyramidLevel", "depth-pyramid-level";
	/// The set the single-pass min depth pyramid tail reduces up to eight mips down to 1x1 through.
	DEPTH_PYRAMID_TAIL, "layouts::depth_pyramid::DepthPyramidTail", "depth-pyramid-tail";
	/// The per-sink set the reflection light pyramid's first mip is built from the previous frame's lit image through.
	REFLECTION_LIGHT_PYRAMID, "layouts::reflection_light_pyramid::ReflectionLightPyramid", "reflection-light-pyramid";
	/// The set each later mip of the reflection light pyramid is built from the one above it through.
	REFLECTION_LIGHT_PYRAMID_LEVEL, "layouts::reflection_light_pyramid::ReflectionLightPyramidLevel", "reflection-light-pyramid-level";
	/// The per-sink set of the velocity stage, which writes each pixel's motion since the previous frame.
	VELOCITY, "layouts::velocity::Velocity", "velocity-models";
	BACKDROP, "layouts::backdrop::Backdrop", "backdrop";
	/// The per-sink set variable rate shading's rate and fill stages read the visibility buffer and write the rates through.
	SHADING_RATE, "layouts::shading_rate::ShadingRate", "shading-rate-fill";
	/// The per-sink set of the images the shading rate fill copies from each block's anchor.
	SHADING_RATE_FILL, "layouts::shading_rate::ShadingRateFill", "shading-rate-fill";
	/// The per-sink set the hardware rate stage writes the device's rate image through.
	SHADING_RATE_HARDWARE, "layouts::shading_rate::ShadingRateHardware", "shading-rate-hardware";
	/// The per-sink set the screen scene query reads find the instance under each queried pixel through.
	SCREEN_QUERY, "layouts::screen_query::ScreenQuery", "screen-query";
	/// The per-sink set the mask of marked instances is made from their visibility IDs and depth through.
	MARKED, "layouts::marked::Marked", "marked";
	HIZ_BASE, "layouts::hiz_base::HizBase", "hiz-base";
	HIZ_TAIL, "layouts::hiz_tail::HizTail", "hiz-tail";
	SHADOW_DEPTH_PYRAMID, "layouts::shadow_depth_pyramid::ShadowDepthPyramid", "directional-shadow-depth-pyramid";
	/// The set the directional shadow cascade fit rewrites the scene's cascade views through.
	CASCADE_FIT, "layouts::cascade_fit::CascadeFit", "directional-shadow-cascade-fit";
	LIGHT_CLUSTERS, "layouts::light_clusters::LightClusters", "light-clusters";
	/// The per-sink set the decal-cluster pass buckets the decal table into the light clusters' grid through.
	DECAL_CLUSTERS, "layouts::decal_clusters::DecalClusters", "decal-clusters";
	/// The per-sink set the fog light tile pass and march read the light table, the shadow maps, and the fog through.
	FOG_LIGHT, "layouts::fog_light::FogLight", "fog-light-tiles";
	SKINNING, "layouts::skinning::Skinning", "skinning";
	/// The set the passes that build the frame's mesh work read the instance list and write the work items through.
	/// See [`super::super::geometry::mesh_dispatch::MeshWork`].
	WORK_BUILD, "layouts::work_build::WorkBuild", "work-count";
	/// The set the passes that cull shadow casters per shadow run read views/instances and write shadow work items through.
	/// See [`super::super::geometry::mesh_dispatch::MeshWork`].
	SHADOW_WORK_BUILD, "layouts::shadow_work_build::ShadowWorkBuild", "shadow-work-count";
	/// The settings the SSGI trace and its temporal filter share.
	SSGI, "layouts::ssgi::Ssgi", "ssgi-temporal";
	SSGI_TRACE, "layouts::ssgi_trace::SsgiTrace", "ssgi-trace";
	SSGI_TEMPORAL, "layouts::ssgi_temporal::SsgiTemporal", "ssgi-temporal";
	CONTACT_SHADOWS, "layouts::contact_shadows::ContactShadows", "contact-shadows";
	SUN_VISIBILITY, "layouts::sun_visibility::SunVisibility", "sun-visibility";
	/// The per-sink set every receiver of a sun's cascades filters them through: the sun visibility resolve for opaque
	/// pixels, and material evaluation for blended surfaces.
	DIRECTIONAL_SHADOWS, "layouts::directional_shadows::DirectionalShadows", "sun-visibility";
	/// The set the virtual shadow map's page passes and page draw keep the page table and pool through.
	VIRTUAL_SHADOW_PAGES, "layouts::virtual_shadows::VirtualShadowPages", "virtual-shadow-mark";
	/// The set the sun visibility resolve samples the virtual shadow map through.
	VIRTUAL_SHADOW_SAMPLING, "layouts::virtual_shadows::VirtualShadowSampling", "sun-visibility";
	/// The per-sink set the virtual shadow map's marking reads the sink's receivers through.
	VIRTUAL_SHADOW_MARK, "layouts::virtual_shadows::VirtualShadowMark", "virtual-shadow-mark";
	/// The frame-wide surfel GI set: the surfel pool, its grid, the scene's light table, and the settings every surfel
	/// stage shares.
	SURFEL_GI, "layouts::surfel_gi::SurfelGi", "surfel-resolve";
	/// The per-sink set of the surfel resolve, allocation, and reconstruction: their settings, spawn requests, and the
	/// resolve's images.
	SURFEL_RESOLVE, "layouts::surfel_resolve::SurfelResolve", "surfel-resolve";
	/// The per-sink history the surfel resolve reprojects and the history it accumulates.
	SURFEL_TEMPORAL, "layouts::surfel_temporal::SurfelTemporal", "surfel-resolve";
	/// The per-sink images the surfel spatial pass reads and writes.
	SURFEL_SPATIAL, "layouts::surfel_spatial::SurfelSpatial", "surfel-spatial";
	/// The set the frame's rays trace the scene through: the top-level acceleration structure, the flat triangles, and
	/// the geometry table. See [`super::super::geometry::acceleration_structures`].
	RAY_TRACED_SCENE, "layouts::ray_traced_scene::RayTracedScene", "default-hit";
	/// The hits of the rays of whichever ray-traced technique lights the frame, and the sort that orders them by
	/// material. See [`super::super::render_pass::RayHits`].
	RAY_HITS, "layouts::ray_hits::RayHits", "ray-hit-sort-scan";
	/// The probe volume as its readers see it: the cascades, the probe records and their seen marks, and the atlases
	/// they sample.
	PROBE_VOLUME, "layouts::probe_volume::ProbeVolume", "probe-schedule";
	/// The frame-wide probe GI set the schedule, trace, shade, and update passes write.
	PROBE_GI, "layouts::probe_gi::ProbeGi", "probe-schedule";
	/// The per-sink set of the probe resolve: its settings and output images.
	PROBE_RESOLVE, "layouts::probe_resolve::ProbeResolve", "probe-resolve";

}

#[cfg(test)]
mod tests {
	use std::mem::size_of;

	use super::super::super::layout::{ShaderMeshletData, ShaderPrimitiveLod};
	use super::super::super::materials::features::MaterialEvaluationMode;
	use super::super::super::render_pass::{CortaoShaderParameters, FogLightShaderParameters, ScreenViewData};
	use super::super::shader_data::{
		DecalTable, LightClusterParameters, LightingData, MaterialData, ReflectionShaderParameters, ShaderFrame,
		ShaderMeshInstance, ShaderViewData,
	};
	use super::*;
	use crate::rendering::shaders::set_layout::reflect;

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
		let assembled = [GBUFFER, DISPLACEMENT];
		for layer in ALL.iter().map(|layer| layer.path()).chain(assembled) {
			assert!(!reflect(layer).interface().bindings.is_empty());
		}
	}

	/// A shipped store leaves out the shaders of left-out features, so a layout read from one would stop every frame.
	#[test]
	fn layouts_are_read_only_from_shaders_the_features_bake() {
		for bits in 0u32..1 << 10 {
			let on = |bit: u32| bits & 1 << bit != 0;
			for material_evaluation in [
				MaterialEvaluationMode::Pipelines,
				MaterialEvaluationMode::Uber,
				MaterialEvaluationMode::Deferred,
			] {
				let features = VisibilityFeatures {
					gtao: on(0),
					cortao: on(1),
					ssgi: on(2),
					surfel_gi: on(3),
					probe_gi: on(4),
					contact_shadows: on(5),
					virtual_shadows: on(6),
					subsurface: on(7),
					decals: on(8),
					shading_rate: on(9),
					material_evaluation,
					..VisibilityFeatures::default()
				};
				for ray_tracing in [false, true] {
					for (layer, pipeline) in layout_pipelines(features, ray_tracing) {
						assert!(
							!features.excludes(pipeline),
							"{layer} is read from {pipeline}, which {features:?} leaves out"
						);
					}
				}
			}
		}
	}
}
