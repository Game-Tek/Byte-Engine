//! The visibility-buffer scene pipeline: meshlet culling, a compact visibility buffer, per-material compute
//! shading, cascaded and local shadows, and ambient occlusion.
//!
//! Read the module in this order:
//!
//! * `features`: [`VisibilityFeatures`], the optional features a project's `config.json` builds into its shaders.
//! * `manager`: [`VisibilityPipelineManager`] owns the scene, adopts loaded resources, and prepares each frame.
//! * `scene`: what the renderer retains between frames, and the per-frame instance lists it derives.
//! * `loader`: the single loader object and request protocol that make every pipeline resource resident.
//! * `geometry`: GPU geometry buffers, sized by [`GeometryCapacity`], and the worker-side conversion of meshes into
//!   them.
//! * `lod`: which of a primitive's baked detail levels each instance draws.
//! * `terrain`: which nodes of each renderable terrain draw, and which node meshes load and go.
//! * `render_pass`: the per-sink GPU passes.
//! * `shader_generator`: [`VisibilityShaderGenerator`] turns authored materials into material-evaluation compute
//!   shaders.
//! * `layout` and `shader_data`: the binding slots, limits, and GPU records everything above shares.
//!
//! Application wiring lives in `crate::application::graphics::GraphicsApplication::setup_pbr_visibility_shading_render_pipeline`.

pub(crate) mod acceleration_structures;
mod builders;
mod features;
pub(crate) mod geometry;
mod instance_rebuild;
pub(crate) mod layout;
mod lightmaps;
pub(crate) mod loader;
mod lod;
pub(crate) mod manager;
pub(crate) mod material_parameters;
mod mesh_dispatch;
pub(crate) mod ray_tracing;
mod render_pass;
mod renderables;
mod residency;
pub(crate) mod scene;
mod screen_queries;
pub(crate) mod set_layouts;
pub(crate) mod shader_data;
mod shader_generator;
pub(crate) mod shadow_selection;
mod shadow_updates;
mod skinning;
mod terrain;
#[cfg(test)]
mod tests;
pub(crate) mod virtual_shadows;

pub use features::{
	CORTAO_ENABLED_PARAMETER, CommonShaderGenerator, GTAO_ENABLED_PARAMETER, MATERIAL_EVALUATION_PARAMETER,
	MaterialEvaluationMode, PROBE_GI_ENABLED_PARAMETER, RENDER_PARAMETERS, SURFEL_GI_ENABLED_PARAMETER, VisibilityFeatures,
};
pub use geometry::GeometryCapacity;
pub(crate) use geometry::GeometryHandles;
pub(crate) use loader::spawn as spawn_loader;
pub use manager::{
	DIRECTIONAL_SHADOW_DISTANCE_PARAMETER, DIRECTIONAL_SHADOW_FITTING_PARAMETER, DIRECTIONAL_SHADOW_RESOLUTION_PARAMETER,
	DIRECTIONAL_SHADOW_SPLIT_BLEND_PARAMETER, DIRECTIONAL_SHADOW_TECHNIQUE_PARAMETER, GEOMETRY_CAPACITY_PARAMETER_PREFIX,
	INSTANCE_CAPACITY_PARAMETER_PREFIX, INSTANCE_REBUILD_LANES_PARAMETER, MESHLET_VERTICES_PARAMETER,
	PROBE_RAY_BUDGET_PARAMETER, PROBE_SPACING_PARAMETER, SHADOW_MAP_BUDGET_PARAMETER, SURFEL_CAPACITY_PARAMETER,
	SURFEL_RAY_BUDGET_PARAMETER, VIRTUAL_SHADOW_LEVEL_BIAS_PARAMETER, VIRTUAL_SHADOW_LEVEL_SIZE_PARAMETER,
	VIRTUAL_SHADOW_POOL_PAGES_PARAMETER, VisibilityPipelineManager, VisibilityPipelineSettings,
};
pub use scene::InstanceCapacity;
pub use shader_generator::VisibilityShaderGenerator;
pub use virtual_shadows::{DirectionalShadowTechnique, VirtualShadowSettings};
