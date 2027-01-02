//! Owns the visibility scene, adopts loaded resources, and prepares per-frame passes.
//! [`VisibilityPipelineManager`] gates renderables on full mesh/material/texture closure in [`readiness::ResourceReadiness`] via the loader façade.

#![expect(
	clippy::disallowed_types,
	reason = "Not given one owner yet; see \"Give the remaining shared state one owner\" in todo.md"
)]

use std::sync::Arc;

use ghi::context::{Context as _, ContextCreate as _};
use ghi::submission::frame::Frame as _;
use log::{error, warn};
use resource_management::parameters::Parameters;
use resource_management::resources::geometry::skeleton::{SkinBinding, SkinPaletteError};
use resource_management::types::AlphaMode;
use smallvec::SmallVec;
use tracing::debug_span;
use utils::hash::{HashMap, HashSet};
use utils::{Extent, StableVec};

use super::geometry::acceleration_structures::{SceneAccelerationStructures, TracedPrimitive};
use super::geometry::displacement::{DisplacementDispatch, DisplacementFrame, DisplacementPass, DisplacementPrevious};
use super::geometry::frustum::{ViewFrustum, any_view_sees};
use super::geometry::instance_rebuild::{
	Admission, Deferred, Followed, InstanceOutputs, InstanceSources, Kept, LaneScratch, follow_instances, instance_phase,
	rebuild_instances, rebuild_lanes,
};
use super::geometry::lod::{LodSettings, LodView, LodViews, ResidentLods, WorldSphere};
use super::geometry::mesh_dispatch::MeshWork;
use super::geometry::residency::MeshResidencies;
use super::geometry::skinning::{
	DualQuaternion, MAX_SKINNING_MATRICES, SkinningDispatch, SkinningPaletteKind, SkinningPass, skinned_object_sphere,
	write_dual_quaternion_palette,
};
use super::geometry::terrain::{TerrainChange, TerrainStreams};
use super::geometry::{GeometryCapacity, GeometryHandles, allocate_deformed_vertices};
use super::layout::set_layouts;
use super::layout::shader_data::{
	FIXED_CUTOFF, IesProfileTexture, MaterialData, ShaderFrame, ShaderMeshInstance, ShaderViewData,
};
use super::layout::{
	CAMERA_VIEW_OFFSET, CONE_SHADOW_VIEW_OFFSET, DEFAULT_SHADOW_MAP_BUDGET_MIB, DEFAULT_SHADOW_MAP_RESOLUTION,
	DIRECTIONAL_SHADOW_VIEW_OFFSET, MARKED_VIEW_OFFSET, MAX_BINDLESS_TEXTURES, MAX_DECALS, MAX_LIGHTMAPS, MAX_LIGHTS,
	MAX_MATERIAL_PARAMETERS, MAX_MATERIALS, MAX_SINK_CAMERAS, NO_EVALUATION, POINT_SHADOW_FACE_COUNT, POINT_SHADOW_VIEW_OFFSET,
	SHADOW_CASCADE_COUNT, SHADOW_VIEW_COUNT, VERTEX_UV_BUFFER_STRIDE,
};
use super::lightmaps::Lightmaps;
use super::loader::{
	AssembledShaderKind, CompiledAssembledShader, FailedSlot, MaterialDisplacement, MaterialEvaluator, ResidentEnvironment,
	ResidentMaterial, ResidentTexture, TextureArray, VisibilityLoaderClient, VisibilityLoaderEvent,
};
use super::materials::features::{
	CONTACT_SHADOWS_ENABLED_PARAMETER, DECALS_ENABLED_PARAMETER, DIRECTIONAL_LIGHTS_MAX_PARAMETER, MaterialEvaluationMode,
	RENDER_PARAMETERS, UberVariant, VisibilityFeatures,
};
use super::materials::material_parameters::MaterialParameters;
use super::ray_tracing::{HitShading, PROBE_SHADE_SHADER, SURFEL_SHADE_SHADER};
use super::ready_queries::ReadyQueries;
use super::render_pass::{
	AmbientOcclusion, AmbientOcclusionSettings, AmbientOcclusionTechnique, ContactShadowSettings, CortaoSettings, CortaoTables,
	DEFAULT_PROBE_RAY_BUDGET, DEFAULT_PROBE_SPACING, DEFAULT_SURFEL_CAPACITY, DEFAULT_SURFEL_RAY_BUDGET,
	DIRECTIONAL_SHADOW_RESOLUTION_MULTIPLE, FrameWork, GiSettings, GtaoSettings, IndirectDiffuseSource, MAX_SURFEL_RAY_BUDGET,
	PROBE_RAY_BUDGET_RANGE, PROBE_RAYS, PROBE_SPACING_RANGE, ProbeGiSettings, ProbeVolume, RayHits, RayTracing,
	ReflectionSettings, SURFEL_CAPACITY_RANGE, SURFEL_RAY_BUDGET_STEP, ShadingRateSettings, ShadowMaps, ShadowWork,
	SinkHistory, SinkTargets, SunCascades, SurfelGiSettings, SurfelLight, SurfelPool, VirtualShadowMaps, VisibilityRenderPass,
	create_ambient_occlusion_targets, create_backdrop_target, create_diffuse_radiance_target, create_fog_light_target,
	create_indirect_diffuse_targets, create_marked_targets, create_shading_rate_targets, create_subsurface_targets,
	create_sun_visibility_targets, create_surfel_targets, create_transparent_reflection_targets, create_velocity_targets,
};
use super::scene::{
	DeformState, DeformStates, InstanceCapacity, MaterialEvaluation, OwnVertices, RenderInfo, RenderSkin, SceneMeshInstance,
	VisibilityScene,
};
use super::screen_queries::ScreenQueries;
use super::shadows::shadow_selection::{
	SHADOW_DEFAULT_EXPOSURE_SCALE, ShadowBudget, ShadowLayout, ShadowLightSelection, ShadowSlots, make_cone_shadow_view,
	make_point_shadow_view, retain_layout, sun_cascade_view,
};
use super::shadows::shadow_updates::{
	DEFAULT_SHADOW_UPDATE_TEXELS, ShadowMapStates, ShadowUpdatePlan, ShadowViews, drawn_cascade_view, undrawn_cascade_view,
};
use super::shadows::virtual_shadows::{
	DirectionalShadowTechnique, ShaderVirtualShadowFrame, VirtualShadowLevels, VirtualShadowSettings,
	place_virtual_shadow_levels, range_union,
};
use crate::configuration::ConfigurationPort;
use crate::core::execution::alley::Alley;
use crate::core::messaging::listener::{DefaultListener, Listener as _};
use crate::core::messaging::message::DeleteMessage;
use crate::core::messaging::message_bus::MessageScope;
use crate::core::{
	factory::{CreateMessage, Factory},
	handle::Handle,
};
use crate::rendering::fields::{FieldKind, Fields};
use crate::rendering::lighting::csm::{self, CascadeFitting, CascadeSplits};
use crate::rendering::lighting::lights::{ConeLight, DirectionalLight, Lights, LocalEmission, PointLight};
use crate::rendering::pipelines::pipeline_manager::PipelineManager;
use crate::rendering::render_pass::{PendingCommands, RenderPassBuilder};
use crate::rendering::scene::renderable::mesh::MeshKey;
use crate::rendering::shaders::lookup_textures::{blue_noise_slice, create_blue_noise_texture, create_lookup_texture};
use crate::rendering::shaders::set_layout::SetLayouts;
use crate::rendering::{Configured, Decal};
use crate::rendering::{
	Environment, Lightmap, PipelineManagerClient, RenderableMesh, RenderableTerrain, Resource, SetBinder, SetMaterialParameter,
	ShownTransforms, Sink, UpdatePose,
};
use crate::simulation::space::Transform;

/// `render` param: non-zero shared shadow-map memory budget in MiB (first sun, then cones/points by screen share, then extra suns; see [`DIRECTIONAL_SHADOW_RESOLUTION_PARAMETER`]).
pub const SHADOW_MAP_BUDGET_PARAMETER: &str = "shadow-maps.budget-mb";
/// `render` param: non-zero per-frame shadow-map texel update budget; cascades 0–1 draw every frame, remainder updates by need with carryover.
pub const SHADOW_UPDATE_TEXELS_PARAMETER: &str = "shadow-maps.update-texels";
/// `render` param prefix for scene-wide geometry buffer capacities; overflowing meshes are rejected at upload. See [`GeometryCapacity`].
pub const GEOMETRY_CAPACITY_PARAMETER_PREFIX: &str = "geometry.";
/// [`RENDER_PARAMETERS`] toggle for the meshlet vertex stream; see [`GeometryCapacity::meshlet_vertices`].
pub const MESHLET_VERTICES_PARAMETER: &str = "geometry.meshlet-vertices";
/// `render` param prefix for per-frame instance table sizes (`capacity`, `meshlet-group-capacity`); excess instances are omitted. See [`InstanceCapacity`].
pub const INSTANCE_CAPACITY_PARAMETER_PREFIX: &str = "instances.";
/// `render` param capping instance-rebuild worker lanes (`1` stays on render thread; default scales per 8,192 instances).
pub const INSTANCE_REBUILD_LANES_PARAMETER: &str = "instances.rebuild-lanes";
/// `render` params for directional shadow distance (meters) and logarithmic split blend; see [`CascadeSplits`].
pub const DIRECTIONAL_SHADOW_DISTANCE_PARAMETER: &str = "directional-shadows.distance";
pub const DIRECTIONAL_SHADOW_SPLIT_BLEND_PARAMETER: &str = "directional-shadows.split-blend";
/// `render` param selecting directional cascade fitting (`receivers` or `frustum`); see [`CascadeFitting`].
pub const DIRECTIONAL_SHADOW_FITTING_PARAMETER: &str = "directional-shadows.fitting";
/// `render` param for cascade resolution in texels/side (positive multiple of 32 so depth pyramids divide evenly).
pub const DIRECTIONAL_SHADOW_RESOLUTION_PARAMETER: &str = "directional-shadows.resolution";
/// `render` param selecting directional shadow technique (`cascades` or `virtual`); see [`DirectionalShadowTechnique`].
pub const DIRECTIONAL_SHADOW_TECHNIQUE_PARAMETER: &str = "directional-shadows.technique";
/// `render` params sizing virtual shadow maps (finest level meters, level bias, pool pages); see [`VirtualShadowSettings`].
pub const VIRTUAL_SHADOW_LEVEL_SIZE_PARAMETER: &str = "directional-shadows.first-level-size";
pub const VIRTUAL_SHADOW_LEVEL_BIAS_PARAMETER: &str = "directional-shadows.level-bias";
pub const VIRTUAL_SHADOW_POOL_PAGES_PARAMETER: &str = "directional-shadows.pool-pages";
/// `render` param: live surfel GI capacity (power of two, 1,024..=16,777,216).
pub const SURFEL_CAPACITY_PARAMETER: &str = "surfel-gi.surfel-capacity";
/// `render` param: surfel GI rays per frame (multiple of 1,024, 1,024..=1,048,576).
pub const SURFEL_RAY_BUDGET_PARAMETER: &str = "surfel-gi.ray-budget";
/// `render` param: probe GI rays per frame (multiple of 128, 128..=1,048,576).
pub const PROBE_RAY_BUDGET_PARAMETER: &str = "probe-gi.ray-budget";
/// `render` param: finest probe cascade spacing in meters (0.05..=100; each coarser cascade doubles).
pub const PROBE_SPACING_PARAMETER: &str = "probe-gi.spacing";

/// Memory limits, shadow coverage, and baked features for the visibility pipeline; load via [`Self::from_parameters`].
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct VisibilityPipelineSettings {
	geometry_capacity: GeometryCapacity,
	instance_capacity: InstanceCapacity,
	instance_rebuild_lanes: Option<std::num::NonZeroUsize>,
	shadow_map_budget_mib: u32,
	shadow_update_texels: u64,
	cascade_splits: CascadeSplits,
	cascade_fitting: CascadeFitting,
	directional_shadow_map_resolution: u32,
	directional_shadow_technique: DirectionalShadowTechnique,
	virtual_shadows: VirtualShadowSettings,
	surfel_capacity: u32,
	surfel_ray_budget: u32,
	probe_ray_budget: u32,
	probe_spacing: f32,
	/// Shader features baked by BELD; omitted features create no passes and cannot be enabled at runtime.
	features: VisibilityFeatures,
}

impl Default for VisibilityPipelineSettings {
	fn default() -> Self {
		Self {
			geometry_capacity: GeometryCapacity::default(),
			instance_capacity: InstanceCapacity::default(),
			instance_rebuild_lanes: None,
			shadow_map_budget_mib: DEFAULT_SHADOW_MAP_BUDGET_MIB,
			shadow_update_texels: DEFAULT_SHADOW_UPDATE_TEXELS,
			cascade_splits: CascadeSplits::default(),
			cascade_fitting: CascadeFitting::default(),
			directional_shadow_map_resolution: DEFAULT_SHADOW_MAP_RESOLUTION,
			directional_shadow_technique: DirectionalShadowTechnique::default(),
			virtual_shadows: VirtualShadowSettings::default(),
			surfel_capacity: DEFAULT_SURFEL_CAPACITY,
			surfel_ray_budget: DEFAULT_SURFEL_RAY_BUDGET,
			probe_ray_budget: DEFAULT_PROBE_RAY_BUDGET,
			probe_spacing: DEFAULT_PROBE_SPACING,
			features: VisibilityFeatures::default(),
		}
	}
}

impl VisibilityPipelineSettings {
	/// Parses and validates `render` startup parameters, panicking on invalid values so runtime passes match BELD-baked shaders.
	pub fn from_parameters(parameters: impl Parameters) -> Self {
		fn parse<T: std::str::FromStr>(parameters: &impl Parameters, name: &str) -> Option<T>
		where
			T::Err: std::fmt::Display,
		{
			parameters
				.get_parameter(name)
				.map(|parameter| parameter.parse().unwrap_or_else(|error| panic!("{error}")))
		}
		fn set<T: std::str::FromStr>(parameters: &impl Parameters, name: &str, target: &mut T)
		where
			T::Err: std::fmt::Display,
		{
			if let Some(value) = parse(parameters, name) {
				*target = value;
			}
		}
		let mut settings = Self::default();
		set(&parameters, SHADOW_MAP_BUDGET_PARAMETER, &mut settings.shadow_map_budget_mib);
		set(
			&parameters,
			SHADOW_UPDATE_TEXELS_PARAMETER,
			&mut settings.shadow_update_texels,
		);
		// Geometry capacity: each parameter overrides one scene-wide geometry buffer's element count.
		let geometry_capacity = &mut settings.geometry_capacity;
		for (stream, capacity) in [
			("vertex", &mut geometry_capacity.vertices),
			("vertex-index", &mut geometry_capacity.vertex_indices),
			("triangle", &mut geometry_capacity.triangles),
			("meshlet", &mut geometry_capacity.meshlets),
			("level", &mut geometry_capacity.levels),
			("skinning-vertex", &mut geometry_capacity.skinning_vertices),
		] {
			set(
				&parameters,
				&format!("{GEOMETRY_CAPACITY_PARAMETER_PREFIX}{stream}-capacity"),
				capacity,
			);
		}
		if let Some(value) = parse(
			&parameters,
			&format!("{GEOMETRY_CAPACITY_PARAMETER_PREFIX}deformed-vertex-capacity"),
		) {
			geometry_capacity.deformed_vertices = value;
		} else {
			// Scale default deformed prefix to 1/4 of raised `vertex-capacity` so skinned/displaced scenes still fit.
			geometry_capacity.deformed_vertices = geometry_capacity.deformed_vertices.max(geometry_capacity.vertices / 4);
		}
		set(
			&parameters,
			MESHLET_VERTICES_PARAMETER,
			&mut geometry_capacity.meshlet_vertices,
		);
		let instance_capacity = &mut settings.instance_capacity;
		for (table, capacity) in [
			("capacity", &mut instance_capacity.instances),
			("meshlet-group-capacity", &mut instance_capacity.meshlet_groups),
		] {
			set(&parameters, &format!("{INSTANCE_CAPACITY_PARAMETER_PREFIX}{table}"), capacity);
		}
		settings.instance_rebuild_lanes = parse(&parameters, INSTANCE_REBUILD_LANES_PARAMETER);
		// Directional shadow coverage: each parameter overrides one part of the default splits.
		let default_splits = settings.cascade_splits;
		settings.cascade_splits = CascadeSplits::new(
			parse(&parameters, DIRECTIONAL_SHADOW_DISTANCE_PARAMETER).unwrap_or(default_splits.distance()),
			parse(&parameters, DIRECTIONAL_SHADOW_SPLIT_BLEND_PARAMETER).unwrap_or(default_splits.logarithmic_share()),
		)
		.unwrap_or_else(|reason| panic!("{reason}"));
		set(
			&parameters,
			DIRECTIONAL_SHADOW_FITTING_PARAMETER,
			&mut settings.cascade_fitting,
		);
		set(
			&parameters,
			DIRECTIONAL_SHADOW_RESOLUTION_PARAMETER,
			&mut settings.directional_shadow_map_resolution,
		);
		set(
			&parameters,
			DIRECTIONAL_SHADOW_TECHNIQUE_PARAMETER,
			&mut settings.directional_shadow_technique,
		);
		// Virtual shadow map sizing: each parameter overrides one part of the defaults.
		let virtual_defaults = settings.virtual_shadows;
		settings.virtual_shadows = VirtualShadowSettings::new(
			parse(&parameters, VIRTUAL_SHADOW_LEVEL_SIZE_PARAMETER).unwrap_or(virtual_defaults.first_level_size()),
			parse(&parameters, VIRTUAL_SHADOW_LEVEL_BIAS_PARAMETER).unwrap_or(virtual_defaults.level_bias()),
			parse(&parameters, VIRTUAL_SHADOW_POOL_PAGES_PARAMETER).unwrap_or(virtual_defaults.pool_pages()),
		)
		.unwrap_or_else(|reason| panic!("{reason}"));
		set(&parameters, SURFEL_CAPACITY_PARAMETER, &mut settings.surfel_capacity);
		set(&parameters, SURFEL_RAY_BUDGET_PARAMETER, &mut settings.surfel_ray_budget);
		set(&parameters, PROBE_RAY_BUDGET_PARAMETER, &mut settings.probe_ray_budget);
		set(&parameters, PROBE_SPACING_PARAMETER, &mut settings.probe_spacing);
		settings.features = VisibilityFeatures::from_parameters(parameters);
		settings.validate().unwrap_or_else(|reason| panic!("{reason}"));
		settings
	}

	/// Clamps geometry, instance, shadow, and GI capacities for a small preview scene (such as the editor's resource
	/// preview stage) while preserving every shader-baked feature flag.
	pub(crate) fn for_preview(mut self) -> Self {
		// Every open preview shares the scene, so several models and their detail levels have to fit, each part of them
		// an instance. Few of them deform.
		let most = GeometryCapacity::default();
		self.geometry_capacity = GeometryCapacity {
			vertices: self.geometry_capacity.vertices.min(most.vertices),
			deformed_vertices: self.geometry_capacity.deformed_vertices.min(16384),
			vertex_indices: self.geometry_capacity.vertex_indices.min(most.vertex_indices),
			triangles: self.geometry_capacity.triangles.min(most.triangles),
			meshlets: self.geometry_capacity.meshlets.min(most.meshlets),
			levels: self.geometry_capacity.levels.min(most.levels),
			skinning_vertices: self.geometry_capacity.skinning_vertices.min(16384),
			meshlet_vertices: self.geometry_capacity.meshlet_vertices,
		};
		self.instance_capacity = InstanceCapacity {
			instances: self.instance_capacity.instances.min(InstanceCapacity::default().instances),
			meshlet_groups: self.instance_capacity.meshlet_groups.min(4096),
		};
		self.shadow_map_budget_mib = self.shadow_map_budget_mib.min(4);
		self.directional_shadow_map_resolution = self.directional_shadow_map_resolution.min(512);
		self.surfel_capacity = self.surfel_capacity.min(*SURFEL_CAPACITY_RANGE.start());
		self.surfel_ray_budget = self.surfel_ray_budget.min(SURFEL_RAY_BUDGET_STEP);
		self.probe_ray_budget = self.probe_ray_budget.min(*PROBE_RAY_BUDGET_RANGE.start());
		self.validate().unwrap_or_else(|reason| panic!("{reason}"));
		self
	}

	/// Validates cross-field and range invariants, returning an error on the first violation.
	fn validate(&self) -> Result<(), String> {
		self.geometry_capacity.validate()?;
		self.instance_capacity.validate()?;
		let resolution = self.directional_shadow_map_resolution;
		let (capacity, rays, probe_rays, spacing) = (
			self.surfel_capacity,
			self.surfel_ray_budget,
			self.probe_ray_budget,
			self.probe_spacing,
		);
		let rejection = if self.shadow_map_budget_mib == 0 {
			"Shadow map budget was not set. The most likely cause is a budget of 0 MiB, which holds no shadow map.".to_owned()
		} else if self.shadow_update_texels == 0 {
			"Shadow update budget was not set. The most likely cause is a budget of 0 texels, which draws no shadow map."
				.to_owned()
		} else if resolution == 0 || !resolution.is_multiple_of(DIRECTIONAL_SHADOW_RESOLUTION_MULTIPLE) {
			format!(
				"Directional shadow resolution was not set. The most likely cause is that {resolution} is not a positive multiple of {DIRECTIONAL_SHADOW_RESOLUTION_MULTIPLE} texels."
			)
		} else if !capacity.is_power_of_two() || !SURFEL_CAPACITY_RANGE.contains(&capacity) {
			format!(
				"Surfel capacity was not set. The most likely cause is that {capacity} is not a power of two from {} through {}. Set `{RENDER_PARAMETERS}.{SURFEL_CAPACITY_PARAMETER}` to a power of two in that range, such as {DEFAULT_SURFEL_CAPACITY}.",
				SURFEL_CAPACITY_RANGE.start(),
				SURFEL_CAPACITY_RANGE.end(),
			)
		} else if rays == 0 || !rays.is_multiple_of(SURFEL_RAY_BUDGET_STEP) || rays > MAX_SURFEL_RAY_BUDGET {
			format!(
				"Surfel ray budget was not set. The most likely cause is that {rays} is not a multiple of {SURFEL_RAY_BUDGET_STEP} from {SURFEL_RAY_BUDGET_STEP} through {MAX_SURFEL_RAY_BUDGET}. Set `{RENDER_PARAMETERS}.{SURFEL_RAY_BUDGET_PARAMETER}` to a multiple of {SURFEL_RAY_BUDGET_STEP} in that range, such as {DEFAULT_SURFEL_RAY_BUDGET}."
			)
		} else if !probe_rays.is_multiple_of(PROBE_RAYS) || !PROBE_RAY_BUDGET_RANGE.contains(&probe_rays) {
			format!(
				"Probe ray budget was not set. The most likely cause is that {probe_rays} is not a multiple of {PROBE_RAYS} from {} through {}. Set `{RENDER_PARAMETERS}.{PROBE_RAY_BUDGET_PARAMETER}` to a multiple of {PROBE_RAYS} in that range, such as {DEFAULT_PROBE_RAY_BUDGET}.",
				PROBE_RAY_BUDGET_RANGE.start(),
				PROBE_RAY_BUDGET_RANGE.end(),
			)
		} else if !PROBE_SPACING_RANGE.contains(&spacing) {
			format!(
				"Probe spacing was not set. The most likely cause is that {spacing} meters is outside {} through {} meters. Set `{RENDER_PARAMETERS}.{PROBE_SPACING_PARAMETER}` to a distance in that range, such as {DEFAULT_PROBE_SPACING}.",
				PROBE_SPACING_RANGE.start(),
				PROBE_SPACING_RANGE.end(),
			)
		} else {
			return Ok(());
		};
		Err(rejection)
	}

	/// Returns how many vertices, triangles, and meshlets the scene-wide geometry buffers hold.
	pub fn geometry_capacity(&self) -> GeometryCapacity {
		self.geometry_capacity
	}

	/// Returns the optional features built into this project's shaders.
	pub fn features(&self) -> VisibilityFeatures {
		self.features
	}

	/// Returns how the sun's view distance splits into shadow cascades.
	pub(crate) fn cascade_splits(&self) -> CascadeSplits {
		self.cascade_splits
	}

	/// Returns how virtual shadow maps are sized, when the suns use them.
	pub(crate) fn virtual_shadows(&self) -> VirtualShadowSettings {
		self.virtual_shadows
	}

	/// Returns the most lanes that rebuild the frame's instances; see [`INSTANCE_REBUILD_LANES_PARAMETER`].
	fn instance_rebuild_lanes(&self) -> usize {
		self.instance_rebuild_lanes
			.map_or_else(crate::core::machine::performance_parallelism, std::num::NonZeroUsize::get)
	}

	/// Returns what one light of each kind costs from the shadow-map budget.
	fn shadow_budget(&self) -> ShadowBudget {
		ShadowBudget::new(
			self.shadow_map_budget_mib,
			self.directional_shadow_map_resolution,
			self.directional_shadow_technique,
			self.features.shadowed_suns,
		)
	}
}

use self::readiness::ResourceReadiness;

/// Runtime-configurable pass settings drained each frame before sink recording.
pub(crate) struct VisibilityRuntimeSettings {
	ambient_occlusion: Configured<AmbientOcclusionSettings>,
	gtao: Configured<GtaoSettings>,
	cortao: Configured<CortaoSettings>,
	gi: Configured<GiSettings>,
	surfel_gi: Configured<SurfelGiSettings>,
	probe_gi: Configured<ProbeGiSettings>,
	contact_shadow: Configured<ContactShadowSettings>,
	reflections: Configured<ReflectionSettings>,
	shading_rate: Configured<ShadingRateSettings>,
	lod: Configured<LodSettings>,
}

impl VisibilityRuntimeSettings {
	/// Registers all visibility runtime configuration ports through `configure` with defaults matching `settings`.
	pub(crate) fn new(mut configure: impl FnMut(&str) -> ConfigurationPort, settings: &VisibilityPipelineSettings) -> Self {
		Self {
			ambient_occlusion: Configured::new(
				configure("render.ambient-occlusion."),
				AmbientOcclusionSettings::SETTINGS,
				AmbientOcclusionSettings::new(settings.features()),
			),
			gtao: Configured::new(
				configure("render.gtao."),
				GtaoSettings::SETTINGS,
				GtaoSettings::new(settings.features().gtao),
			),
			cortao: Configured::new(
				configure("render.cortao."),
				CortaoSettings::SETTINGS,
				CortaoSettings::new(settings.features().cortao),
			),
			gi: Configured::new(
				configure("render.gi."),
				GiSettings::SETTINGS,
				GiSettings::new(settings.features()),
			),
			surfel_gi: Configured::new(
				configure("render.surfel-gi."),
				SurfelGiSettings::SETTINGS,
				SurfelGiSettings::new(
					settings.features().surfel_gi,
					settings.surfel_capacity,
					settings.surfel_ray_budget,
				),
			),
			probe_gi: Configured::new(
				configure("render.probe-gi."),
				ProbeGiSettings::SETTINGS,
				ProbeGiSettings::new(
					settings.features().probe_gi,
					settings.probe_ray_budget,
					settings.probe_spacing,
				),
			),
			contact_shadow: Configured::new(
				configure("render.contact-shadows."),
				ContactShadowSettings::SETTINGS,
				ContactShadowSettings::default(),
			),
			reflections: Configured::new(
				configure("render.reflections."),
				ReflectionSettings::SETTINGS,
				ReflectionSettings::default(),
			),
			shading_rate: Configured::new(
				configure("render.shading-rate."),
				ShadingRateSettings::SETTINGS,
				ShadingRateSettings::default(),
			),
			lod: Configured::new(configure("render.lod."), LodSettings::SETTINGS, LodSettings::default()),
		}
	}

	/// Drains every runtime configuration port, constraining features left out of the baked shaders.
	/// Returns whether any runtime setting was applied.
	fn drain(&mut self, features: VisibilityFeatures) -> bool {
		let mut changed = false;
		changed |= self.lod.drain();
		changed |= self.ambient_occlusion.drain();
		changed |= self.gtao.drain();
		changed |= self.cortao.drain();
		changed |= self.gi.drain();
		changed |= self.surfel_gi.drain();
		changed |= self.probe_gi.drain();
		changed |= self.reflections.drain();
		changed |= self.shading_rate.drain();
		// A feature left out of the shaders stays off, whatever the runtime asks for.
		changed |= self.contact_shadow.drain_constrained(|mut settings| {
			settings.enabled = built_in_or_off(settings.enabled, features.contact_shadows, CONTACT_SHADOWS_ENABLED_PARAMETER);
			settings
		});
		changed
	}
}

/// Tracks one-shot diagnostic warnings while their triggering condition holds.
#[derive(Default)]
struct ReportedWarnings {
	light_limit: bool,
	shadow_budget: bool,
	instance_limit: bool,
	surfel_gi_fallback: bool,
	sink_cameras: bool,
	decal_overflow: bool,
	decals_left_out: bool,
}

/// Tracks a shared assembled shader (coverage, displacement, or uber) so materials wait until their arm is published.
struct PublishedArms<T = ()> {
	/// The sorted arm keys and payload of the published shader once it compiled.
	published: Option<(Box<[u32]>, T)>,
	/// Prevents duplicate rebakes while the shader is already loading or baking.
	loading: bool,
}

impl<T> PublishedArms<T> {
	/// A shader that is loading and holds no arm yet.
	const LOADING: Self = Self {
		published: None,
		loading: true,
	};

	/// A shader that is not loading and holds no arm.
	const IDLE: Self = Self {
		published: None,
		loading: false,
	};

	/// Creates a tracker in the initial `loading` state with no published arms.
	const fn new(loading: bool) -> Self {
		if loading { Self::LOADING } else { Self::IDLE }
	}

	/// Publishes the newly compiled shader, which holds the sorted arms of `keys` and `payload`.
	fn publish(&mut self, keys: Box<[u32]>, payload: T) {
		self.published = Some((keys, payload));
		self.loading = false;
	}

	/// Returns the published payload, if the shader has compiled.
	fn payload(&self) -> Option<&T> {
		self.published.as_ref().map(|(_, payload)| payload)
	}

	/// Returns the dense `0..N-1` position of `key` in the shader's sorted arm table, if published and present.
	fn index_of(&self, key: u32) -> Option<u32> {
		self.published
			.as_ref()
			.and_then(|(keys, _)| keys.binary_search(&key).ok())
			.map(|index| index as u32)
	}

	/// Returns whether the shader is loading, or baking again, so a material it lacks waits for it.
	fn is_loading(&self) -> bool {
		self.loading
	}

	/// Marks the shader as rebaking until [`Self::publish`] or [`Self::abandon`] (dev builds only).
	#[cfg(debug_assertions)]
	fn start_loading(&mut self) {
		self.loading = true;
	}

	/// Marks the shader as no longer loading, after it failed, keeping the arms it last published.
	fn abandon(&mut self) {
		self.loading = false;
	}

	/// Returns whether the shader lacks `arm` and isn't loading, so it won't hold it.
	fn failed(&self, arm: Option<u32>) -> bool {
		!self.loading && !self.holds(arm)
	}

	/// Returns whether the published shader holds `arm`: always for a material without one.
	fn holds(&self, arm: Option<u32>) -> bool {
		arm.is_none_or(|arm| {
			self.published
				.as_ref()
				.is_some_and(|(keys, _)| keys.binary_search(&arm).is_ok())
		})
	}
}

/// One material's render-thread pipeline and authored alpha and sidedness contract.
struct LoadedMaterial {
	index: u32,
	evaluation: MaterialEvaluator<ghi::PipelineHandle>,
	/// Shared with the material lists, so rebuilding them does not copy names.
	name: Arc<str>,
	alpha_mode: AlphaMode,
	double_sided: bool,
	/// The material's key in the coverage shaders, when it is masked, or in the impostor raster shaders, for an impostor.
	coverage_arm: Option<u32>,
	/// Whether the material is an `Impostor` domain material, whose instances draw in the impostor layer.
	impostor: bool,
	/// Whether the material is a `Decal` domain material, which decals draw with and no mesh does.
	decal: bool,
	/// How the material moves its instances' vertices, when its graph displaces them.
	displacement: Option<MaterialDisplacement>,
	/// Whether the material's graph reads the opaque scene behind its surface.
	reads_backdrop: bool,
	/// Whether the material's graph sets `subsurface_radius`.
	scatters: bool,
}

/// Compiled uber material-evaluation shader pipeline and dispatch name for one phase.
struct UberShaderPayload {
	pipeline: ghi::PipelineHandle,
	compact_pipeline: Option<ghi::PipelineHandle>,
	/// The name of its dispatch in the material lists, made once so rebuilding the lists does not allocate it.
	name: Arc<str>,
}

impl ResidentEnvironment {
	/// Returns the writes that bind this environment's maps in a sink's material evaluation set.
	fn descriptor_writes(self, set: SetBinder<'_>) -> [ghi::DescriptorWrite; 2] {
		[
			set.sampled("environment_irradiance", self.irradiance_image, self.sampler),
			set.sampled("environment_specular", self.specular_image, self.sampler),
		]
	}
}

/// Creates the opaque black environment sampled while no HDR environment is configured or its upload is pending.
pub(crate) fn create_fallback_environment(
	context: &mut ghi::implementation::Context,
	pending: &mut PendingCommands,
	sampler: ghi::SamplerHandle,
) -> ResidentEnvironment {
	// Opaque alpha keeps evaluation on this black map instead of the transparent-texel analytical fallback.
	const FACE: [u8; 4] = [0, 0, 0, u8::MAX];
	let image = create_lookup_texture(
		context,
		pending,
		ghi::resources::image::Builder::new(ghi::Formats::RGBA8UNORM, ghi::Uses::Image)
			.name("Visibility Environment Fallback")
			.extent(Extent::square(1))
			// Materials sample the environment as a cubemap.
			.cube_compatible(),
		[FACE; 6].as_flattened(),
	);
	ResidentEnvironment {
		irradiance_image: image.into(),
		specular_image: image.into(),
		sampler,
		upward_illuminance: 0.0,
		intensity: 1.0,
	}
}

/// Tracks the scene's requested and currently bound IBL environment while uploads complete.
struct EnvironmentState {
	requested: Option<RequestedEnvironment>,
	bound: ResidentEnvironment,
	/// Target upward lux tied to `bound` so a pending request never scales the previous map.
	illuminance: Option<f32>,
	/// The bound environment changed and existing sinks must be rewritten.
	descriptors_dirty: bool,
}

/// The `RequestedEnvironment` struct is an environment the scene selected and the lux it should deliver once bound.
struct RequestedEnvironment {
	id: String,
	illuminance: Option<f32>,
}

impl EnvironmentState {
	/// Binds the resident maps of the requested environment, with the lux it was requested with.
	fn bind(&mut self, environment: ResidentEnvironment) {
		self.bound = environment;
		self.illuminance = self.requested.as_ref().and_then(|requested| requested.illuminance);
		self.descriptors_dirty = true;
	}

	/// Scale factor delivering requested upward lux, or the map's own intensity if uncalibrated or black.
	fn intensity(&self) -> f32 {
		match self.illuminance {
			Some(lux) if self.bound.upward_illuminance > 0.0 => lux / self.bound.upward_illuminance,
			_ => self.bound.intensity,
		}
	}
}

/// The `PaletteSource` struct names one palette a frame needs: the binding of a skin and the pose that poses it.
#[derive(Clone, Copy)]
struct PaletteSource<'a> {
	binding: &'a SkinBinding,
	pose: &'a [math::AffineMatrix],
}

/// The `PaletteJob` struct is one palette a lane writes: its source, the scratch the lane writes it to, and the kind
/// it came out as.
struct PaletteJob<'a> {
	source: PaletteSource<'a>,
	matrices: &'a mut [math::AffineMatrix],
	dual_quaternions: &'a mut [DualQuaternion],
	written: Result<SkinningPaletteKind, SkinPaletteError>,
}

/// Fewest palettes a lane takes on: fewer than this per lane don't pay for waking the lanes.
const PALETTES_PER_LANE: usize = 16;

/// Returns how many lanes write `palettes` palettes, at most `max_lanes`.
fn palette_lanes(palettes: usize, max_lanes: usize) -> usize {
	(palettes / PALETTES_PER_LANE).clamp(1, max_lanes.max(1))
}

/// The `SkinningFrame` struct accumulates this frame's palettes without allocating after the scene's high-water mark.
///
/// Ask for each instance's palette with [`Self::palette_index`], then write them all with [`Self::write`].
#[derive(Default)]
struct SkinningFrame {
	matrices: Vec<math::AffineMatrix>,
	dual_quaternions: Vec<DualQuaternion>,
	/// The frame's palette of each `(renderable, mesh, skin)`, as its index among the frame's sources, so primitives
	/// share one upload.
	cache: HashMap<(Handle, MeshKey, u32), usize>,
	/// Where the lanes write the palettes, each in a range of its own, before they are packed in source order.
	scratch_matrices: Vec<math::AffineMatrix>,
	scratch_dual_quaternions: Vec<DualQuaternion>,
}

impl SkinningFrame {
	/// Writes this frame's palettes into the skinning pass's buffers for `frame`.
	fn upload(&self, frame: &mut ghi::implementation::Frame, pass: &SkinningPass) {
		pass.write_palettes(frame, &self.matrices, &self.dual_quaternions);
	}

	/// Frame caches retain capacity but never retain entity or resource pointers beyond one rebuild.
	fn clear(&mut self) {
		self.matrices.clear();
		self.dual_quaternions.clear();
		self.cache.clear();
	}

	/// Returns the index of a renderable's skin palette among the frame's sources. An index equal to `next`, the
	/// number of sources so far, is a new palette, whose source the caller adds.
	fn palette_index(&mut self, handle: Handle, key: (MeshKey, u32), next: usize) -> usize {
		*self.cache.entry((handle, key.0, key.1)).or_insert(next)
	}

	/// Writes the palette of every source, on several lanes of `alley` when there are enough of them, and returns
	/// where each one starts in its buffer and its kind (dual quaternions for rigid poses, matrices otherwise), or
	/// `None` for a palette that couldn't be written.
	///
	/// The palettes are packed in source order, so the buffers hold what writing them one after another would.
	fn write<'a>(
		&mut self,
		sources: &[PaletteSource<'_>],
		alley: &mut Alley,
		frame_allocator: &'a bumpalo::Bump,
	) -> Vec<Option<(u32, SkinningPaletteKind)>, &'a bumpalo::Bump> {
		let entries = sources.iter().map(|source| source.binding.entries.len()).sum::<usize>();
		if self.scratch_matrices.len() < entries {
			self.scratch_matrices.resize(entries, math::AffineMatrix::identity());
			self.scratch_dual_quaternions.resize(entries, DualQuaternion::default());
		}
		// Each palette takes the next range of both scratch buffers, so no two lanes write the same entries.
		let mut jobs = Vec::with_capacity_in(sources.len(), frame_allocator);
		let (mut matrices, mut dual_quaternions) = (&mut self.scratch_matrices[..], &mut self.scratch_dual_quaternions[..]);
		for source in sources {
			let (job_matrices, rest_matrices) = matrices.split_at_mut(source.binding.entries.len());
			let (job_dual_quaternions, rest_dual_quaternions) = dual_quaternions.split_at_mut(source.binding.entries.len());
			(matrices, dual_quaternions) = (rest_matrices, rest_dual_quaternions);
			jobs.push(PaletteJob {
				source: *source,
				matrices: job_matrices,
				dual_quaternions: job_dual_quaternions,
				written: Ok(SkinningPaletteKind::Matrix),
			});
		}
		let lanes = palette_lanes(jobs.len(), crate::core::machine::performance_parallelism());
		alley.for_each_mut(&mut jobs, lanes, |_, jobs| {
			for job in jobs {
				job.written = job
					.source
					.binding
					.write_matrix_palette(job.source.pose, job.matrices)
					.map(|()| {
						if write_dual_quaternion_palette(job.matrices, job.dual_quaternions) {
							SkinningPaletteKind::DualQuaternion
						} else {
							SkinningPaletteKind::Matrix
						}
					});
			}
		});
		let mut palettes = Vec::with_capacity_in(jobs.len(), frame_allocator);
		for job in &jobs {
			palettes.push(match job.written {
				Ok(kind) => {
					let end = match kind {
						SkinningPaletteKind::DualQuaternion => {
							self.dual_quaternions.extend_from_slice(job.dual_quaternions);
							self.dual_quaternions.len()
						}
						SkinningPaletteKind::Matrix => {
							self.matrices.extend_from_slice(job.matrices);
							self.matrices.len()
						}
					};
					assert!(
						end <= MAX_SKINNING_MATRICES,
						"Visibility skin palette limit exceeded. The most likely cause is that active skins require more joint transforms than the visibility pipeline supports."
					);
					Some(((end - job.matrices.len()) as u32, kind))
				}
				Err(error) => {
					error!("Visibility skin palette could not be written: {error}");
					None
				}
			});
		}
		palettes
	}
}

/// The `Deforming` struct is an instance that deforms this frame, kept between choosing it and finishing its record
/// once the frame's palettes are written.
#[derive(Clone, Copy)]
struct Deforming {
	deferred: Deferred,
	/// The instance's record before the frame touched it, to tell whether it changed.
	before: ShaderMeshInstance,
	/// The instance's palette among the frame's sources, when a skin poses it.
	palette: Option<usize>,
	/// The first vertex of the instance's own range.
	vertex_start: u32,
	/// How many vertices the instance's skin, or its finest level, has.
	vertex_count: u32,
}

/// Resolves a light's IES profile to `(intensity_scale, Option<texture>)`, falling back to its dimmer while loading.
fn resolve_ies_profile(light: &Lights, profiles: &HashMap<String, IesProfileTexture>) -> (f32, Option<IesProfileTexture>) {
	let Some(profile) = light.local().and_then(LocalEmission::ies_profile) else {
		return (1.0, None);
	};
	match profiles.get(profile.resource_id()) {
		Some(texture) => {
			let texture = IesProfileTexture {
				intensity_scale_candela: texture.intensity_scale_candela * profile.dimmer(),
				..*texture
			};
			(texture.intensity_scale_candela, Some(texture))
		}
		None => (profile.dimmer(), None),
	}
}

/// Keeps a runtime-enabled feature off (with a warning) if it was stripped from the baked shaders.
fn built_in_or_off(enabled: bool, built_in: bool, parameter: &str) -> bool {
	if enabled && !built_in {
		log::warn!(
			"`{RENDER_PARAMETERS}.{parameter}` was not enabled. The most likely cause is that it was `false` at startup, so its feature was left out of the project's shaders. Set it to `true` in `config.json`, then bake again with `beld bake`. See {}.",
			crate::online_docs_url("use/resources/bake#leave-render-features-out-of-the-bake")
		);
	}
	enabled && built_in
}

/// The frames between two logs of the surfel pool's counts, of the probe volume's, and of the kept meshlets.
const GI_LOG_INTERVAL: u64 = 256;

/// Logs kept meshlet counts for `sink`'s camera and shadow views (`render.lod.count-meshlets`).
fn log_kept_meshlets(sink: usize, camera_view: usize, kept: &[u32]) {
	use std::fmt::Write as _;

	let (camera, shadows) = (kept[camera_view], &kept[1..SHADOW_VIEW_COUNT]);
	let mut views = String::new();
	for (view, count) in shadows.iter().enumerate().filter(|(_, count)| **count > 0) {
		// Writing to a string can't fail.
		let _ = write!(views, " view {} kept {count};", view + 1);
	}
	log::info!(
		"Sink {sink} kept {camera} meshlets for its camera and {} for its shadow views.{views}",
		shadows.iter().map(|count| u64::from(*count)).sum::<u64>()
	);
}

/// Material debug views followed by two GI resolve debug views.
type ResolveDebugViewNames = [&'static str; super::materials::shader_generator::MATERIAL_DEBUG_VIEW_NAMES.len() + 2];

/// Returns material evaluation's debug view names followed by a resolve's `views`.
const fn resolve_debug_view_names(views: [&'static str; 2]) -> ResolveDebugViewNames {
	let material = super::materials::shader_generator::MATERIAL_DEBUG_VIEW_NAMES;
	let mut names = [""; super::materials::shader_generator::MATERIAL_DEBUG_VIEW_NAMES.len() + 2];
	let mut index = 0;
	while index < material.len() {
		names[index] = material[index];
		index += 1;
	}
	names[index] = views[0];
	names[index + 1] = views[1];
	names
}

/// The debug views of a sink that surfel GI can light.
const SURFEL_DEBUG_VIEW_NAMES: ResolveDebugViewNames = resolve_debug_view_names(["surfels", "surfel-coverage"]);
/// The debug views of a sink that probe GI, and not surfel GI, can light.
const PROBE_DEBUG_VIEW_NAMES: ResolveDebugViewNames = resolve_debug_view_names(["probes", "probe-light"]);

/// Picks the active indirect-diffuse source, falling back from ray-traced GI to SSGI when the device lacks ray tracing.
fn indirect_diffuse_source(gi: GiSettings, features: VisibilityFeatures, ray_tracing: bool) -> Option<IndirectDiffuseSource> {
	if !gi.enabled {
		return None;
	}
	let technique = match gi.technique {
		technique if technique.traces_rays() && !ray_tracing => IndirectDiffuseSource::ScreenSpace,
		technique => technique,
	};
	technique.built_in(features).then_some(technique)
}

/// The `SinkState` struct pairs one sink with the visibility render pass that draws it.
struct SinkState {
	id: usize,
	render_pass: VisibilityRenderPass,
}

/// Sink targets and counters created before [`VisibilityWorld`] finished building its descriptor sets.
struct PendingSink {
	id: usize,
	targets: SinkTargets,
	stage_counters: super::render_pass::StageCounters,
	debug_views: crate::rendering::DebugViews,
}

/// Visibility-buffer world [`PipelineManager`]; register via [`crate::rendering::Renderer::add_pipeline_manager`].
///
/// It listens to its world from the start, requests its layout-provider pipelines immediately, and builds its GPU
/// state once those compiled pipelines publish their descriptor set layouts.
pub struct VisibilityPipelineManager {
	settings: VisibilityPipelineSettings,
	ray_tracing: bool,
	pipeline_manager: PipelineManagerClient,
	/// `(layer_path, pipeline_ref)` pairs whose published layouts build [`Self::world`].
	layout_pipelines: Vec<(&'static str, crate::rendering::PipelineRef)>,
	/// Builds [`Self::world`] from what [`Self::new`] started. Taken by [`PipelineManager::try_build`].
	build: Option<Box<dyn FnOnce(&mut ghi::implementation::Context, &mut PendingCommands, SetLayouts) -> VisibilityWorld>>,
	/// Sinks created before [`Self::world`] was built; promoted in [`PipelineManager::try_build`].
	pending_sinks: Vec<PendingSink>,
	/// The entities marked before [`Self::world`] was built.
	pending_marks: Vec<Handle>,
	world: Option<VisibilityWorld>,
}

/// The `VisibilityWorld` struct is a built visibility pipeline: its scene, its passes, and the GPU state every sink
/// shares.
struct VisibilityWorld {
	/// Resolved descriptor set layouts, kept so sinks added after startup build immediately.
	layouts: SetLayouts,
	/// Domain façade for requesting resources and consuming readiness changes.
	loader: VisibilityLoaderClient,
	/// Retained storage for readiness events awaiting renderer adoption.
	resource_events: Vec<VisibilityLoaderEvent>,
	pipeline_manager: PipelineManagerClient,
	/// World creation messages adopted by [`PipelineManager::update`].
	resource_listener: DefaultListener<CreateMessage<Resource>>,
	cone_light_listener: DefaultListener<CreateMessage<ConeLight>>,
	directional_light_listener: DefaultListener<CreateMessage<DirectionalLight>>,
	point_light_listener: DefaultListener<CreateMessage<PointLight>>,
	decal_listener: DefaultListener<CreateMessage<Decal>>,
	mesh_listener: DefaultListener<CreateMessage<RenderableMesh>>,
	terrain_listener: DefaultListener<CreateMessage<RenderableTerrain>>,
	/// Debug data stream writers attached to renderable terrain entities.
	terrain_debug_stream_listener: DefaultListener<CreateMessage<crate::inspector::DebugDataStreamWriter>>,
	terrain_debug_streams: Vec<(Handle, crate::inspector::DebugDataStreamWriter)>,
	/// Every renderable terrain, the nodes each one draws, and when each node mesh was last needed.
	terrains: TerrainStreams,
	/// The scene changes terrains asked for, kept so frames reuse the room.
	terrain_changes: Vec<TerrainChange>,
	/// The node meshes terrains asked for this frame, kept so frames reuse the room.
	terrain_requests: Vec<crate::rendering::scene::renderable::mesh::MeshSource>,
	environment_listener: DefaultListener<CreateMessage<Environment>>,
	lightmap_listener: DefaultListener<CreateMessage<Lightmap>>,
	/// The screen scene queries the world creates, which [`ScreenQueries`] keeps until a completed frame answers them.
	screen_query_listener: DefaultListener<CreateMessage<crate::rendering::ScreenSceneQuery>>,
	screen_queries: ScreenQueries,
	/// Where the answers to screen scene queries are created.
	screen_query_hits: Factory<crate::rendering::ScreenSceneHit>,
	/// The draw ready queries the world creates, which [`ReadyQueries`] keeps until their entities draw.
	ready_query_listener: DefaultListener<CreateMessage<crate::rendering::DrawReadyQuery>>,
	ready_queries: ReadyQueries,
	/// Where the answers to draw ready queries are created.
	ready_answers: Factory<crate::rendering::DrawReady>,
	/// The lightmap the world names, and where each lit primitive lies in it once it loaded.
	lightmaps: Lightmaps,
	/// The page each slot of the scene set's `lightmaps` binds, so binding another page there deletes it.
	lightmap_pages: [Option<ghi::ImageHandle>; MAX_LIGHTMAPS],
	fog_listener: DefaultListener<CreateMessage<crate::rendering::ExponentialHeightFog>>,
	/// The newest height fog, which each sink's fog light march lights.
	fog: Option<crate::rendering::ExponentialHeightFog>,
	/// World edits adopted at the start of [`PipelineManager::prepare`].
	pose_listener: DefaultListener<UpdatePose>,
	material_parameter_listener: DefaultListener<SetMaterialParameter>,
	/// Canonical dynamic material parameter values, copied into each frame-local buffer after they change.
	material_parameters: MaterialParameters,
	material_parameters_buffer: ghi::BufferHandle<[[f32; 4]; MAX_MATERIAL_PARAMETERS]>,
	deletions_listener: DefaultListener<DeleteMessage>,
	/// Canonical material table, copied into each frame-local buffer after it changes.
	materials: Box<[MaterialData; MAX_MATERIALS]>,
	materials_buffer: ghi::BufferHandle<[MaterialData; MAX_MATERIALS]>,
	/// Evaluation slot per material assigned by [`Self::rebuild_material_lists`], uploaded alongside `materials`.
	material_evaluations: Box<[u32; MAX_MATERIALS]>,
	material_evaluations_buffer: ghi::BufferHandle<[u32; MAX_MATERIALS]>,
	/// Per-frame-in-flight dirty flags for material/evaluation buffer copies.
	materials_copies_current: [bool; ghi::MAX_FRAMES_IN_FLIGHT],
	/// The materials whose graphs read vector fields, each with its table index and the fields' names in the order its
	/// table entry holds their slots.
	material_fields: Vec<(u32, Box<[String]>)>,
	/// The [`crate::rendering::fields::Fields::generation`] the scene set's field bindings and the materials' field
	/// slots were last brought up to. `None` until the first frame, and whenever a material that reads fields loads.
	fields_generation: Option<u64>,
	/// Canonical instance table so frames can patch changed ranges instead of rewriting every record.
	instance_records: Vec<ShaderMeshInstance>,
	/// What the instances were rebuilt with, which following the camera reads; see [`super::geometry::instance_rebuild`].
	instance_kept: Vec<Kept>,
	/// Set when scene, resource, material, or LOD error-scale changes require a full instance rebuild.
	instances_stale: bool,
	/// Set when a primitive moved or changed resident LODs so next frame follows and re-picks only those slots.
	instances_moved: bool,
	/// Meshes baked again since they loaded, which load again once no load of theirs is in flight.
	rebaked_meshes: Vec<MeshKey>,
	/// The mesh primitives whose resident detail levels changed this frame, kept across frames to reuse its room.
	refreshed_lods: HashSet<(MeshKey, u32)>,
	/// The slots of the instance table that changed since each frame sequence's copy was last brought up to date.
	stale_records: [std::ops::Range<usize>; ghi::MAX_FRAMES_IN_FLIGHT],
	/// Which frame sequences' copies of the phases' instance lists are older than the lists.
	stale_work: [bool; ghi::MAX_FRAMES_IN_FLIGHT],
	/// The entities every sink draws again into its mask; see [`PipelineManager::mark_entities`].
	marked: Vec<Handle>,
	/// Whether the marks changed since a frame last adopted them.
	marks_changed: bool,
	/// The detail views the instances were last rebuilt or followed for.
	instances_lod_views: LodViews,
	/// The work ranges of the current instances.
	mesh_work: MeshWork,
	skinning_pass: SkinningPass,
	skinning_frame: SkinningFrame,
	displacement_pass: DisplacementPass,
	/// This frame's displaced instances, which [`DisplacementPass::upload`] writes for the displacement pass.
	displacement_frame: DisplacementFrame,
	/// The resident streams, whose vertex ranges deformed instances take and give back.
	geometry: GeometryHandles,
	/// Whether the last frame recorded the pending UV copies of new posed ranges, so the next one drops them.
	posed_uv_copies_recorded: bool,
	/// Adopted materials indexed by material table slot.
	loaded_materials: Vec<Option<LoadedMaterial>>,
	/// Compiled uber shaders in [`UberVariant::ALL`] order (uber evaluation mode only).
	uber_shaders: [PublishedArms<UberShaderPayload>; 4],
	/// The coverage shaders, which test masked materials.
	coverage_arms: PublishedArms,
	/// The displacement shader, which moves displacing materials' vertices.
	displacement_arms: PublishedArms,
	/// Calibrated IES profile textures that completed their GPU upload, keyed by resource ID.
	loaded_ies_profiles: HashMap<String, IesProfileTexture>,
	readiness: ResourceReadiness,
	environment: EnvironmentState,
	/// The startup limits and shadow coverage.
	settings: VisibilityPipelineSettings,
	/// The shadow maps every sink samples. The first recorded sink renders them each frame.
	shadow_maps: ShadowMaps,
	/// The first sun's virtual shadow map, which it samples instead of cascades under the virtual technique.
	virtual_shadow_maps: VirtualShadowMaps,
	/// How many maps of each kind the shadow-map images hold, kept across frames by [`retain_layout`].
	shadow_layout: ShadowLayout,
	/// Prior shadow-map slot assignments to stabilize size classes and layers across frames.
	shadow_slots: ShadowSlots,
	/// What every shadow map was drawn with, so maps that don't draw this frame keep their view.
	shadow_states: ShadowMapStates,
	/// Reusable per-frame shadow view buffers filled during preparation and read on commit.
	shadow_views: ShadowViews,
	/// The virtual shadow map's level placement the GPU last recorded, which the next placement scrolls from.
	virtual_shadow_levels: Option<VirtualShadowLevels>,
	/// Instance range and prior count changed since the last VSM update so removals also invalidate pages.
	virtual_shadow_changes: std::ops::Range<usize>,
	virtual_shadow_records: usize,
	/// Bindless texture slots sampled by masked materials; mip refinements on these slots invalidate static VSM pages.
	masked_texture_slots: HashSet<u32>,
	/// Set whenever world creation messages arrive in [`Self::update`] so static scene caching invalidates.
	scene_dirty: bool,
	/// Frame key already adopted by [`Self::adopt_and_check_dirty`] so [`Self::prepare`] avoids double-adopting it.
	adopted_frame: Option<ghi::FrameKey>,
	/// Runtime-configurable pass settings drained before sink recording.
	runtime_settings: VisibilityRuntimeSettings,
	/// Whether the device traces rays, which surfel GI and probe GI need to light a frame.
	ray_tracing: bool,
	/// Shared surfel GI pool; `None` if stripped from shaders or ray tracing is unavailable.
	surfel_pool: Option<SurfelPool>,
	/// Shared probe GI volume; `None` if stripped from shaders or ray tracing is unavailable.
	probe_volume: Option<ProbeVolume>,
	/// Ray-tracing acceleration structures for surfel/probe GI.
	acceleration_structures: Option<SceneAccelerationStructures>,
	/// Shared ray-hit buffer for whichever ray-traced GI technique is active.
	ray_hits: Option<RayHits>,
	/// Ray-tracing closest-hit pipeline for surfel GI hits.
	surfel_shading: Option<HitShading>,
	/// The ray tracing pipeline that shades probe hits. Absent without acceleration structures or a probe volume.
	probe_shading: Option<HitShading>,
	/// Reusable scratch buffer of primitives placed in acceleration structures.
	traced_primitives: Vec<TracedPrimitive>,
	/// What each instance rebuild lane lists, kept so frames reuse the room.
	rebuild_scratch: Vec<LaneScratch>,
	/// Slot-ordered instances finished per frame by [`Self::deform_instances`] (skinned, displaced, or pending parameter blocks).
	deformed: Vec<Deferred>,
	/// Decides which meshes load finer detail levels and whose finer levels to release for room.
	mesh_residencies: MeshResidencies,
	/// Sinks recorded last frame with their view/extent; per-frame history is only valid while extent matches.
	recorded_sinks: SmallVec<[RecordedSink; 4]>,
	/// The exposure the previous frame's light was multiplied by. Every recorded sink shares it.
	recorded_exposure: f32,
	/// The exposure the surfel pool's light was stored at by the last frame surfel GI lit.
	surfel_exposure: f32,
	/// Previous frame's indirect-diffuse source, determining which history images are valid.
	recorded_indirect_diffuse: Option<IndirectDiffuseSource>,
	/// Suppresses duplicate diagnostic warnings while each triggering condition holds.
	warnings: ReportedWarnings,
	pub(crate) scene: VisibilityScene,
	/// Each sink's visibility render pass, by sink id.
	sink_states: Vec<SinkState>,
	/// The blue noise every sink's screen-space passes draw their per-pixel random numbers from.
	blue_noise: ghi::ImageHandle,
	/// The lookup tables every sink's CORTAO trace reads. Absent when the project left CORTAO out of its shaders.
	cortao_tables: Option<CortaoTables>,
}

/// The `RecordedSink` struct retains only the per-sink history fields needed to match and reproject the next frame.
#[derive(Clone, Copy)]
struct RecordedSink {
	index: usize,
	extent: Extent,
	view: crate::rendering::View,
	read_targets: crate::rendering::TargetSet,
}

impl RecordedSink {
	fn from_sink(sink: &Sink) -> Self {
		Self {
			index: sink.index(),
			extent: sink.extent(),
			view: sink.view(),
			read_targets: sink.read_targets(),
		}
	}
}

impl VisibilityPipelineManager {
	/// Subscribes to `world`, takes the runtime settings, and requests the shaders and layout-provider pipelines every
	/// scene needs. The scene's buffers and sets follow in [`PipelineManager::try_build`].
	pub(crate) fn new(
		context: &mut ghi::implementation::Context,
		world: &MessageScope,
		geometry: GeometryHandles,
		mut loader: VisibilityLoaderClient,
		pipeline_manager: PipelineManagerClient,
		runtime_settings: VisibilityRuntimeSettings,
		settings: VisibilityPipelineSettings,
	) -> Self {
		// Every mode draws the transparent phase with its uber shaders; only the uber modes shade the opaque one with them.
		for variant in UberVariant::ALL
			.into_iter()
			.filter(|variant| variant.loads_in(settings.features().material_evaluation))
		{
			loader.request_uber_shader(variant);
		}
		if settings.features().material_evaluation == MaterialEvaluationMode::Deferred {
			loader.request_lighting_shader();
		}
		// All modes share coverage and displacement shaders.
		loader.request_coverage_shaders();
		loader.request_displacement_shader();
		// The world's messages wait in these until the scene is built.
		let resource_listener = world.factory::<Resource>().listener();
		let cone_light_listener = world.factory::<ConeLight>().listener();
		let directional_light_listener = world.factory::<DirectionalLight>().listener();
		let point_light_listener = world.factory::<PointLight>().listener();
		let decal_listener = world.factory::<Decal>().listener();
		let mesh_listener = world.factory::<RenderableMesh>().listener();
		let terrain_listener = world.factory::<RenderableTerrain>().listener();
		let terrain_debug_stream_listener = world.factory::<crate::inspector::DebugDataStreamWriter>().listener();
		let environment_listener = world.factory::<Environment>().listener();
		let lightmap_listener = world.factory::<Lightmap>().listener();
		let screen_query_listener = world.factory::<crate::rendering::ScreenSceneQuery>().listener();
		let screen_query_hits = world.factory();
		let ready_query_listener = world.factory::<crate::rendering::DrawReadyQuery>().listener();
		let ready_answers = world.factory();
		let fog_listener = world.factory::<crate::rendering::ExponentialHeightFog>().listener();
		let pose_listener = world.channel::<UpdatePose>().listener();
		let material_parameter_listener = world.channel::<SetMaterialParameter>().listener();
		let deletions_listener = world.channel::<DeleteMessage>().listener();
		let ray_tracing = context.supports_ray_tracing();
		let layout_pipelines: Vec<(&'static str, crate::rendering::PipelineRef)> =
			set_layouts::layout_pipelines(settings.features(), ray_tracing)
				.into_iter()
				.map(|(layer, pipeline)| (layer, pipeline_manager.request_pipeline(pipeline)))
				.collect();
		let manager_pipeline_client = pipeline_manager.clone();
		let build = move |context: &mut ghi::implementation::Context, pending: &mut PendingCommands, layouts: SetLayouts| {
			let environment = create_fallback_environment(context, pending, loader.environment_sampler);
			let blue_noise = create_blue_noise_texture(context, pending);
			let cortao_tables = settings.features().cortao.then(|| CortaoTables::new(context, pending));
			let skinning_pass = SkinningPass::new(context, &layouts, &pipeline_manager, &geometry);
			let displacement_pass = DisplacementPass::new(context);
			// The CPU writes each table into each frame's copy; the ones it copies whole are transfer destinations too.
			let host_buffer = |name, uses| {
				ghi::resources::buffer::Builder::new(ghi::Uses::Storage | uses)
					.name(name)
					.host_access(ghi::HostAccess::Write)
					.copies(ghi::Copies::PerFrame)
			};
			let copied = ghi::Uses::TransferDestination;
			let materials_buffer = context.build_buffer(host_buffer("Materials Data", copied));
			let material_evaluations_buffer = context.build_buffer(host_buffer("Material Evaluations", copied));
			let material_parameters_buffer = context.build_buffer(host_buffer("Material Parameters", copied));
			let views_buffer = context.build_buffer(host_buffer("Visibility Views Data", ghi::Uses::empty()));
			let frame_buffer = context.build_buffer(host_buffer("Visibility Frame Data", ghi::Uses::empty()));
			let instances = settings.instance_capacity.instances as usize;
			let mesh_instances_buffer =
				context.build_buffer(host_buffer("Visibility Mesh Instances", ghi::Uses::empty()).length(instances));
			let lighting_data = context.build_buffer(host_buffer("Lighting Data", copied));
			let decal_table = context.build_buffer(host_buffer("Decal Table", ghi::Uses::empty()));
			let scene_layout = layouts.get(set_layouts::SCENE).clone();
			let descriptor_set = scene_layout.create_set(context, "Scene Descriptor Set");
			let mesh_work = MeshWork::new(
				context,
				&layouts,
				&pipeline_manager,
				scene_layout.binder(descriptor_set),
				mesh_instances_buffer,
				geometry.primitive_lods,
				views_buffer.into(),
				frame_buffer.into(),
				settings.instance_capacity.instances,
				settings.instance_capacity.meshlet_groups,
			);
			let shadow_maps = ShadowMaps::new(
				context,
				&layouts,
				&pipeline_manager,
				settings.directional_shadow_map_resolution,
			);
			// The first sun samples a virtual shadow map instead of cascades under the virtual technique.
			let virtual_shadow_maps = VirtualShadowMaps::new(
				context,
				&layouts,
				&pipeline_manager,
				settings.directional_shadow_technique == DirectionalShadowTechnique::Virtual,
				settings.virtual_shadows(),
				settings.instance_capacity.instances,
			);
			let surfel_pool = (settings.features().surfel_gi && ray_tracing).then(|| {
				SurfelPool::new(
					context,
					&layouts,
					&pipeline_manager,
					settings.surfel_capacity,
					settings.surfel_ray_budget,
					environment,
					lighting_data,
				)
			});
			let probe_volume = (settings.features().probe_gi && ray_tracing).then(|| {
				ProbeVolume::new(
					context,
					&layouts,
					&pipeline_manager,
					settings.probe_ray_budget,
					settings.probe_spacing,
					environment,
					lighting_data,
				)
			});
			let acceleration_structures = (surfel_pool.is_some() || probe_volume.is_some())
				.then(|| SceneAccelerationStructures::new(context, &layouts, &geometry, settings.instance_capacity.instances))
				.flatten();
			// Only one technique lights a frame, so they share room for the hits of the larger ray budget.
			let ray_hits = [
				surfel_pool.as_ref().map(|_| settings.surfel_ray_budget),
				probe_volume.as_ref().map(|_| settings.probe_ray_budget),
			]
			.into_iter()
			.flatten()
			.max()
			.map(|ray_budget| RayHits::new(context, &layouts, &pipeline_manager, ray_budget));
			let surfel_shading = acceleration_structures
				.as_ref()
				.filter(|_| surfel_pool.is_some())
				.map(|_| HitShading::new(context, SURFEL_SHADE_SHADER, "surfel GI"));
			let probe_shading = acceleration_structures
				.as_ref()
				.filter(|_| probe_volume.is_some())
				.map(|_| HitShading::new(context, PROBE_SHADE_SHADER, "probe GI"));
			let scene = scene_layout.binder(descriptor_set);
			context.write(&[
				scene.buffer("views", views_buffer),
				scene.buffer("frame", frame_buffer),
				scene.texture("blue_noise", blue_noise),
				scene.buffer("mesh_instances", mesh_instances_buffer),
				scene.buffer("vertex_positions", geometry.vertex_positions),
				scene.buffer("vertex_normals", geometry.vertex_normals),
				scene.buffer("vertex_uvs", geometry.vertex_uvs),
				scene.buffer("vertex_indices", geometry.vertex_indices),
				scene.buffer("meshlet_vertices", geometry.meshlet_vertices),
				scene.buffer("meshlet_triangles", geometry.meshlet_triangles),
				scene.buffer("meshlets", geometry.meshlets),
				scene.buffer("primitive_lods", geometry.primitive_lods),
				scene.buffer("materials", materials_buffer),
				scene.buffer("material_evaluations", material_evaluations_buffer),
				scene.buffer("material_parameters", material_parameters_buffer),
				scene.buffer("vertex_lightmap_uvs", geometry.vertex_lightmap_uvs),
			]);
			VisibilityWorld {
				layouts,
				blue_noise,
				cortao_tables,
				loader,
				resource_events: Vec::new(),
				pipeline_manager,
				resource_listener,
				cone_light_listener,
				directional_light_listener,
				point_light_listener,
				decal_listener,
				mesh_listener,
				terrain_listener,
				terrain_debug_stream_listener,
				terrain_debug_streams: Vec::new(),
				terrains: TerrainStreams::default(),
				terrain_changes: Vec::new(),
				terrain_requests: Vec::new(),
				environment_listener,
				lightmap_listener,
				screen_query_listener,
				screen_queries: ScreenQueries::default(),
				screen_query_hits,
				ready_query_listener,
				ready_queries: ReadyQueries::default(),
				ready_answers,
				lightmaps: Lightmaps::default(),
				lightmap_pages: [None; MAX_LIGHTMAPS],
				fog_listener,
				fog: None,
				pose_listener,
				material_parameter_listener,
				material_parameters: MaterialParameters::new(),
				material_parameters_buffer,
				deletions_listener,
				materials: Box::new([MaterialData::default(); MAX_MATERIALS]),
				materials_buffer,
				material_evaluations: Box::new([NO_EVALUATION; MAX_MATERIALS]),
				material_evaluations_buffer,
				// The default tables must reach every frame sequence too.
				materials_copies_current: [false; ghi::MAX_FRAMES_IN_FLIGHT],
				material_fields: Vec::new(),
				fields_generation: None,
				instance_records: vec![bytemuck::Zeroable::zeroed(); settings.instance_capacity.instances as usize],
				instance_kept: Vec::new(),
				instances_stale: true,
				instances_moved: false,
				rebaked_meshes: Vec::new(),
				refreshed_lods: HashSet::default(),
				stale_records: std::array::from_fn(|_| 0..0),
				stale_work: [true; ghi::MAX_FRAMES_IN_FLIGHT],
				marked: Vec::new(),
				marks_changed: false,
				instances_lod_views: LodViews::default(),
				mesh_work,
				skinning_pass,
				skinning_frame: SkinningFrame::default(),
				displacement_pass,
				displacement_frame: DisplacementFrame::default(),
				geometry,
				posed_uv_copies_recorded: false,
				loaded_materials: Vec::new(),
				uber_shaders: UberVariant::ALL
					.map(|variant| PublishedArms::new(variant.loads_in(settings.features().material_evaluation))),
				coverage_arms: PublishedArms::LOADING,
				displacement_arms: PublishedArms::LOADING,
				loaded_ies_profiles: HashMap::default(),
				readiness: ResourceReadiness::new(MAX_BINDLESS_TEXTURES, MAX_MATERIALS),
				environment: EnvironmentState {
					requested: None,
					bound: environment,
					illuminance: None,
					descriptors_dirty: false,
				},
				settings,
				shadow_maps,
				virtual_shadow_maps,
				shadow_layout: ShadowLayout::default(),
				shadow_slots: ShadowSlots::new(),
				shadow_states: ShadowMapStates::default(),
				shadow_views: ShadowViews::default(),
				virtual_shadow_levels: None,
				virtual_shadow_changes: 0..0,
				virtual_shadow_records: 0,
				masked_texture_slots: HashSet::default(),
				runtime_settings,
				ray_tracing,
				surfel_pool,
				probe_volume,
				acceleration_structures,
				ray_hits,
				surfel_shading,
				probe_shading,
				traced_primitives: Vec::new(),
				rebuild_scratch: Vec::new(),
				deformed: Vec::new(),
				mesh_residencies: MeshResidencies::default(),
				recorded_sinks: SmallVec::new(),
				recorded_exposure: 1.0,
				surfel_exposure: 1.0,
				recorded_indirect_diffuse: None,
				warnings: ReportedWarnings::default(),
				scene_dirty: true,
				adopted_frame: None,
				scene: VisibilityScene {
					scene_mesh_instances: StableVec::new(),
					mesh_primitives: Default::default(),
					deform_states: DeformStates::default(),
					skinning_poses: HashMap::default(),
					renderables: Default::default(),
					lights: StableVec::new(),
					light_handles: HashMap::default(),
					decals: Vec::with_capacity(MAX_DECALS),
					decal_table,
					layout: scene_layout.clone(),
					descriptor_set,
					views_buffer,
					frame_buffer,
					mesh_instances_buffer,
					lighting_data,
					render_info: Default::default(),
				},
				sink_states: Vec::new(),
			}
		};
		Self {
			settings,
			ray_tracing,
			pipeline_manager: manager_pipeline_client,
			layout_pipelines,
			build: Some(Box::new(build)),
			pending_sinks: Vec::new(),
			pending_marks: Vec::new(),
			world: None,
		}
	}
}

impl VisibilityWorld {
	/* Scene changes */

	/// Applies per-frame scene edits (poses, transforms, deletions) before drawing, returning whether anything changed.
	fn adopt_scene_updates(&mut self, transforms: &ShownTransforms) -> bool {
		// Whether anything the instances are rebuilt from changed.
		let mut changed = false;
		let mut pose_changed = false;
		// Skinned poses are read each frame in `deform_instances`, so pose updates do not stale instance lists.
		while let Some(message) = self.pose_listener.read() {
			pose_changed |= self
				.scene
				.write_skinned_pose(message.handle(), message.global_matrices());
		}
		while let Some(message) = self.material_parameter_listener.read() {
			self.material_parameters.receive(message);
			changed = true;
		}
		// A primitive that moved keeps its place among the instances, so only its own pick is made again.
		let kept = &mut self.instance_kept;
		let mut moved = false;
		for (handle, transform) in transforms.changed() {
			// A terrain's nodes draw at its transform.
			for handle in std::iter::once(*handle).chain(self.terrains.instances(*handle)) {
				moved |= self.scene.update_transform(handle, transform, |slot| {
					// A primitive added since the last rebuild has no kept slot yet, and the rebuild it waits for picks it.
					if let Some(kept) = kept.get_mut(slot) {
						kept.release();
					}
					self.instances_moved = true;
				});
			}
		}
		while let Some(message) = self.deletions_listener.read() {
			changed = true;
			let handle = message.into_handle();
			self.terrain_debug_streams
				.retain(|(owner, writer)| *owner != handle && writer.entity() != handle);
			self.terrains.remove(handle, &mut self.terrain_changes);
			self.scene.remove_light(handle);
			self.scene.remove_decal(handle);
			// A deleted renderable also drops the material parameters set on it.
			self.remove_mesh_instance(handle);
			self.material_parameters.forget_entity(handle);
			if self.lightmaps.forget(handle) {
				self.refresh_instance_lightmaps();
			}
		}
		let terrain_changed = !self.terrain_changes.is_empty();
		self.flush_terrain_changes(transforms);
		if changed {
			self.instances_changed();
		}
		changed || pose_changed || moved || terrain_changed
	}

	/// Marks instance lists stale for full rebuild next frame (call on entity/resource/material changes).
	fn instances_changed(&mut self) {
		self.instances_stale = true;
	}

	/// Adds one light where its handle is shown and requests its optional photometric texture dependency.
	fn create_light(&mut self, handle: Handle, light: Lights, transforms: &ShownTransforms) {
		if let Some(profile) = light.local().and_then(LocalEmission::ies_profile) {
			self.loader.request_ies_profile(profile.resource_id().to_owned());
		}
		self.scene.add_light(handle, light);
		if let Some(transform) = transforms.get(handle) {
			self.scene.update_transform(handle, transform, |_| {});
		}
	}

	/// Adds one decal where its handle is shown and requests its material, which it waits for before it draws.
	fn create_decal(&mut self, handle: Handle, decal: Decal, transforms: &ShownTransforms) {
		self.loader.request_material(decal.material.clone());
		self.scene.add_decal(handle, decal);
		if let Some(transform) = transforms.get(handle) {
			self.scene.update_transform(handle, transform, |_| {});
		}
	}

	/// Uploads resident decals to the frame's decal table and returns the count (warns once on overflow, or when the project left decals out).
	fn write_decals(&mut self, frame: &mut ghi::implementation::Frame) -> u32 {
		let decals = self.scene.decals.len();
		crate::rendering::warn_once(&mut self.warnings.decal_overflow, decals > MAX_DECALS, || {
			format!(
				"Drew only the first {MAX_DECALS} of the scene's {decals} decals. The most likely cause is that the application creates decals without deleting old ones. Delete the oldest decal's handle when you create a new one, for example by keeping the last 64 handles in a ring. See {}.",
				crate::online_docs_url("use/decals#place-a-decal")
			)
		});
		let built_in = self.settings.features().decals;
		crate::rendering::warn_once(&mut self.warnings.decals_left_out, decals > 0 && !built_in, || {
			format!(
				"Decals were not drawn. The most likely cause is `{RENDER_PARAMETERS}.{DECALS_ENABLED_PARAMETER} = false` at startup, which leaves decals out of the project's shaders. Use `{RENDER_PARAMETERS}.{DECALS_ENABLED_PARAMETER} = true` in `config.json`, then bake again with `beld bake`. See {}.",
				crate::online_docs_url("use/decals#leave-decals-out-of-the-bake")
			)
		});
		// No shader reads the table without the decal block, so nothing uploads it.
		if !built_in {
			return 0;
		}
		let loaded_materials = &self.loaded_materials;
		let readiness = &self.readiness;
		let material_parameters = &mut self.material_parameters;
		self.scene.write_decals(frame, |decal| {
			// A material keeps its table slot once it has one, so each decal looks its material up until it loads.
			let slot = match decal.material {
				Some(slot) => slot,
				None => *decal.material.insert(
					loaded_materials
						.iter()
						.flatten()
						.find(|material| *material.name == *decal.decal.material)?
						.index,
				),
			};
			// Only a `Decal` domain material has an arm in the decal loop; a decal that names another never draws.
			let material = loaded_materials[slot as usize].as_ref().filter(|material| material.decal)?;
			let (MaterialEvaluator::Embedded(arm) | MaterialEvaluator::Arm(arm)) = material.evaluation else {
				return None;
			};
			if !readiness.is_material_ready(slot) {
				return None;
			}
			// The decal reads its own parameter block once the application set values on its handle.
			Some((slot | material_parameters.block(decal.handle, slot) << 16, arm))
		})
	}

	/// Selects an environment and requests its baked lighting resources.
	fn create_environment(&mut self, environment: Environment) {
		let id = environment.resource_id().to_owned();
		self.environment.requested = Some(RequestedEnvironment {
			id: id.clone(),
			illuminance: environment.illuminance(),
		});
		if let Some(resident) = self.loader.request_environment(id) {
			self.environment.bind(resident);
		}
	}

	/// Requests the renderable's mesh and keeps the scene instance pending until the mesh is resident.
	fn request_mesh(&mut self, handle: Handle, renderable: RenderableMesh, transforms: &ShownTransforms) {
		// Creation messages are upserts; the replacement starts where the handle is shown.
		self.remove_mesh_instance(handle);
		let source = renderable.source().clone();
		let mesh_key = self.loader.request_mesh(source);
		if self.loader.mesh(mesh_key).is_some() {
			self.scene.renderables.insert_resident(handle, mesh_key);
			self.add_renderable(handle, mesh_key, model_of(handle, transforms));
		} else {
			self.scene.renderables.wait(handle, mesh_key);
		}
	}

	/// Removes only the lifecycle state this handle owns; new handles need no cleanup.
	fn remove_mesh_instance(&mut self, handle: Handle) {
		if self.withdraw_mesh_instance(handle) {
			self.material_parameters.release_entity(handle);
		}
	}

	/// Stops drawing `handle`'s mesh but keeps the material parameters set on it, for an instance that comes back.
	/// Returns whether it had one.
	fn withdraw_mesh_instance(&mut self, handle: Handle) -> bool {
		let ranges = &self.geometry.ranges;
		// Deformed ranges can return immediately; backends order future writes after in-flight reads.
		let Some(materials) = self.scene.remove_renderable(handle, |range| {
			ranges
				.lock()
				.unwrap_or_else(|error| error.into_inner())
				.give_back_deformed_vertices(range);
		}) else {
			return false;
		};
		self.instances_changed();
		if let Some(materials) = materials {
			self.readiness.remove_renderable(materials);
		}
		true
	}

	/// Loads every rebaked mesh again. Its instances wait for the new geometry as if they were just created, so none
	/// reads detail levels or primitives the rebake changed.
	fn reload_rebaked_meshes(&mut self) {
		// Acceleration structures can't release a mesh's bottom level yet, so a mesh rays may hit keeps its geometry.
		if self.acceleration_structures.is_some() {
			self.rebaked_meshes.clear();
			return;
		}
		let mut rebaked = std::mem::take(&mut self.rebaked_meshes);
		rebaked.retain(|&mesh| {
			// A mesh released since then loads the new geometry when something uses it again.
			let Some(source) = self.loader.mesh_source(mesh).cloned() else {
				return false;
			};
			// What is still loading may hold the old geometry, so it finishes first.
			if self.loader.mesh(mesh).is_none() || !self.mesh_residencies.release(mesh) {
				return true;
			}
			for handle in self.scene.renderables.resident(mesh) {
				self.withdraw_mesh_instance(handle);
				self.scene.renderables.wait(handle, mesh);
			}
			self.loader.release_mesh(mesh);
			self.loader.request_mesh(source);
			false
		});
		self.rebaked_meshes = rebaked;
	}

	/// Updates entity LOD tables for `refreshed_lods` and marks those slots for re-picking next frame.
	fn refresh_entity_lods(&mut self) {
		if self.refreshed_lods.is_empty() {
			return;
		}
		// Release kept picks for only the entities whose `(mesh, primitive)` residency changed instead of scanning all
		// scene instances.
		for &(mesh, primitive) in &self.refreshed_lods {
			let Some(lods) = self.loader.primitive_lods(mesh, primitive as usize) else {
				continue;
			};
			for &handle in self.scene.mesh_primitives.slots((mesh, primitive)) {
				if let Some(entity) = self.scene.scene_mesh_instances.get_mut(handle) {
					entity.lods = lods;
				}
				// An entity added since the last rebuild has no kept slot yet, and the rebuild it waits for picks it.
				if let Some(kept) = self.instance_kept.get_mut(handle.index()) {
					kept.release();
				}
			}
		}
		self.refreshed_lods.clear();
		self.instances_moved = true;
	}

	/// Adds one resident renderable at `model`.
	fn add_renderable(&mut self, handle: Handle, key: MeshKey, model: ghi::pod::Mat4x3f) {
		// The mesh stays borrowed from the loader while the other fields change, so nothing copies it.
		let Some(mesh) = self.loader.mesh(key) else {
			return;
		};
		if let Some(structures) = &mut self.acceleration_structures {
			structures.register_mesh(key, mesh);
		}
		let Some(materials) = self
			.readiness
			.add_renderable(mesh.primitives.iter().map(|primitive| primitive.material_index))
		else {
			return;
		};
		for (index, primitive) in mesh.primitives.iter().enumerate() {
			// The mesh may already hold finer levels another renderable asked for.
			let lods: ResidentLods = self.loader.primitive_lods(key, index).unwrap_or(primitive.lods);
			let skinning = primitive.skin.map(|skin| RenderSkin {
				skin,
				source_vertex_offset: primitive
					.skinning_source_vertex_offset
					.expect("Skinned primitive has no GPU source range. The most likely cause is that skin streams were not uploaded with the mesh resource."),
				vertex_count: primitive.skinning_vertex_count,
				skeleton_node_count: mesh.skeleton_node_count,
				bounds_min: primitive.skinning_bounds_min,
				bounds_extent: primitive.skinning_bounds_extent,
			});
			let has_skin = skinning.is_some();
			let deform = skinning.map(|skin| {
				self.scene.deform_states.insert(DeformState {
					skinning: Some(skin),
					own_vertices: OwnVertices::Unallocated,
					deformed_last_frame: false,
				})
			});
			self.scene.add_render_entity(SceneMeshInstance {
				handle,
				mesh: key,
				primitive: index as u32,
				materials,
				// Each frame names the level and the parameter block the instance reads.
				shader_mesh_instance: ShaderMeshInstance::new(model, primitive.material_index),
				bounding_sphere: primitive.bounding_sphere,
				bounds_min: primitive.bounds_min,
				bounds_max: primitive.bounds_max,
				lods,
				residency: self.mesh_residencies.slot(key, index as u32),
				lightmap: self.lightmaps.instance(handle, index as u32),
				deform,
				has_skin,
			});
		}
		// A renderable of a mesh that is already resident arrives with no loader event.
		self.instances_changed();
	}

	/// Starts drawing the renderable terrain `handle`, and requests its node tree when no other terrain drew it yet.
	fn create_terrain(&mut self, handle: Handle, terrain: RenderableTerrain, transforms: &ShownTransforms) {
		let id = terrain.resource_id().clone();
		if self.terrains.add(handle, id.clone(), &mut self.terrain_changes) {
			self.loader.request_terrain(id);
		}
		self.flush_terrain_changes(transforms);
	}

	/// Selects every terrain's nodes for frame `frame` from the cameras of `lod_views`, adds and removes their instances,
	/// requests the node meshes they want, and writes any open terrain debug data streams.
	fn stream_terrains(&mut self, frame: u64, lod_views: &LodViews, transforms: &ShownTransforms) {
		while let Some(created) = self.terrain_debug_stream_listener.read() {
			let owner = created.handle();
			let writer = created.data().clone();
			if let Some(existing) = self.terrain_debug_streams.iter_mut().find(|(handle, _)| *handle == owner) {
				existing.1 = writer;
			} else {
				self.terrain_debug_streams.push((owner, writer));
			}
		}
		if lod_views.is_empty() {
			return;
		}
		let mut requests = std::mem::take(&mut self.terrain_requests);
		let loader = &self.loader;
		self.terrains.select(
			frame,
			|terrain| lod_views.in_space(&model_of(terrain, transforms)),
			|source| requests.push(source),
			|key| loader.mesh(key).is_some(),
			&mut self.terrain_changes,
		);
		if !self.terrain_debug_streams.is_empty() {
			let lod_bias = self.runtime_settings.lod.settings().bias;
			for (_, writer) in &mut self.terrain_debug_streams {
				if let Some(snapshot) = self
					.terrains
					.snapshot(writer.entity(), lod_bias, |key| loader.mesh(key).is_some())
				{
					writer.write(
						"terrain",
						&(&snapshot.wanted_by_level, &snapshot.resident_by_level, &snapshot.drawn_by_level),
						&snapshot,
					);
				}
			}
		}
		// A wanted node uses its mesh without an instance, since it may be refined or still loading.
		for source in requests.drain(..) {
			let mesh = self.loader.request_mesh(source);
			self.scene.renderables.uses.add(mesh);
		}
		self.terrain_requests = requests;
		self.flush_terrain_changes(transforms);
	}

	/// Applies queued [`Self::terrain_changes`] while preserving its allocated capacity.
	fn flush_terrain_changes(&mut self, transforms: &ShownTransforms) {
		let mut changes = std::mem::take(&mut self.terrain_changes);
		self.apply_terrain_changes(&mut changes, transforms);
		self.terrain_changes = changes;
	}

	/// Releases every mesh nothing used for a while before frame `frame`.
	fn release_unused_meshes(&mut self, frame: u64) {
		while let Some(mesh) = self.scene.renderables.uses.expired(frame) {
			// Rays hit a mesh through acceleration structures that stay built while the mesh is resident, so meshes that
			// rays may hit stay.
			if self.acceleration_structures.is_some() {
				continue;
			}
			// A mesh that's still loading, or whose finer levels are, waits again.
			if self.loader.mesh(mesh).is_none() || !self.mesh_residencies.release(mesh) {
				self.scene.renderables.uses.wait(mesh);
				continue;
			}
			self.loader.release_mesh(mesh);
		}
	}

	/// Applies the scene changes terrains asked for, and empties `changes`.
	fn apply_terrain_changes(&mut self, changes: &mut Vec<TerrainChange>, transforms: &ShownTransforms) {
		for change in changes.drain(..) {
			match change {
				TerrainChange::Remove(instance) => self.remove_mesh_instance(instance),
				TerrainChange::GiveBack(mesh) => self.scene.renderables.uses.remove(mesh),
				TerrainChange::Add { terrain, instance, mesh } => {
					if self.loader.mesh(mesh).is_none() {
						continue;
					}
					self.scene.renderables.insert_resident(instance, mesh);
					self.add_renderable(instance, mesh, model_of(terrain, transforms));
				}
			}
		}
	}

	/* Frame preparation */

	/// Completes prior `sequence` screen queries, queues newly created ones, and answers unshown cameras immediately.
	fn adopt_screen_queries(&mut self, frame: &ghi::implementation::Frame, sequence: usize, sinks: &[Sink]) {
		let hits = &self.screen_query_hits;
		if self.screen_queries.has_recorded(sequence) {
			let sink_states = &self.sink_states;
			self.screen_queries.complete(
				sequence,
				|sink| {
					let state = sink_states.iter().find(|state| state.id == sink)?;
					state.render_pass.read_screen_queries(frame).copied()
				},
				|hit| {
					hits.create(hit);
				},
			);
		}
		let mut created = false;
		while let Some(message) = self.screen_query_listener.read() {
			self.screen_queries.push(message.handle(), *message.data());
			created = true;
		}
		if created {
			let shown = sinks
				.iter()
				.filter(|sink| self.sink_states.iter().any(|state| state.id == sink.index()))
				.filter_map(Sink::camera)
				.collect::<SmallVec<[Handle; 16]>>();
			self.screen_queries.answer_unshown(&shown, |hit| {
				hits.create(hit);
			});
		}
	}

	/// Drains runtime AO/GI/shadow/LOD configuration ports before sink recording, returning whether any setting changed.
	fn apply_runtime_settings(&mut self) -> bool {
		let changed = self.runtime_settings.drain(self.settings.features());
		let gi = self.runtime_settings.gi.settings();
		crate::rendering::warn_once(
			&mut self.warnings.surfel_gi_fallback,
			gi.enabled && gi.technique.traces_rays() && !self.ray_tracing,
			|| {
				let technique = match gi.technique {
					IndirectDiffuseSource::Probes => "Probe GI",
					_ => "Surfel GI",
				};
				format!(
					"{technique} can't light frames on this device. The most likely cause is that the device doesn't trace rays: only the Metal backend does, and only when `{RENDER_PARAMETERS}.ghi.features.ray-tracing` is on. SSGI lights indirect diffuse light in its place while it is built in; run on a Mac with Apple silicon, or set `{RENDER_PARAMETERS}.ghi.features.ray-tracing` to `true` in `config.json` and restart. See {}.",
					crate::online_docs_url("use/ghi#parameters")
				)
			},
		);
		changed
	}

	/// Rebuilds or incrementally follows active instance lists from ready renderables across `alley` lanes ([`super::geometry::instance_rebuild`]),
	/// feeding [`MeshResidencies`] and populating [`Self::deformed`] for [`Self::deform_instances`].
	fn update_active_instances(&mut self, lod_views: &LodViews, follow: bool, alley: &mut Alley) -> Followed {
		let _span = debug_span!(
			"Visibility::rebuild_active_instances",
			entities = self.scene.scene_mesh_instances.len()
		)
		.entered();
		let capacity = self.instance_records.len();

		let readiness = &self.readiness;
		let loaded_materials = &self.loaded_materials;
		let material_evaluations = &self.material_evaluations;
		let sources = InstanceSources {
			entities: &self.scene.scene_mesh_instances,
			// A renderable enters a frame as one object; never expose the subset whose materials loaded first.
			admit: |entity: &SceneMeshInstance| {
				if !readiness.is_renderable_ready(entity.materials) {
					return None;
				}
				let material = loaded_materials
					.get(entity.shader_mesh_instance.material_index() as usize)
					.and_then(Option::as_ref)?;
				// A decal material has no evaluation of its own, so a mesh that names one never draws.
				if material.decal {
					return None;
				}
				Some(Admission {
					phase: instance_phase(&material.alpha_mode, material.double_sided, material.impostor),
					evaluation: match material.evaluation {
						MaterialEvaluator::Pipeline(_) | MaterialEvaluator::Embedded(_) => {
							material_evaluations[entity.shader_mesh_instance.material_index() as usize]
						}
						// The phase has one uber shader for its translucent materials and one for the others.
						MaterialEvaluator::Arm(key) => {
							UberVariant::of_arm(key, matches!(material.alpha_mode, AlphaMode::Blend)).evaluation_index()
						}
					},
					double_sided: material.double_sided,
					displacement: material.displacement,
				})
			},
			lod_views,
			residencies: &self.mesh_residencies,
			parameters: &self.material_parameters,
			traces_rays: self.acceleration_structures.is_some(),
			virtual_shadows: self.virtual_shadow_maps.enabled(),
		};

		let lanes = rebuild_lanes(sources.entities.slots_len(), self.settings.instance_rebuild_lanes());
		let render_info = &mut self.scene.render_info;
		fn instance_outputs<'a>(
			render_info: &'a mut RenderInfo,
			mesh_instances: &'a mut [ShaderMeshInstance],
			traced: &'a mut Vec<TracedPrimitive>,
			lanes: &'a mut Vec<LaneScratch>,
			kept: &'a mut Vec<Kept>,
		) -> InstanceOutputs<'a> {
			InstanceOutputs {
				mesh_instances,
				traced,
				phases: [
					&mut render_info.opaque_instances,
					&mut render_info.masked_instances,
					&mut render_info.double_sided_instances,
					&mut render_info.double_sided_masked_instances,
					&mut render_info.transparent_instances,
					&mut render_info.impostor_instances,
				],
				masks: [
					&mut render_info.opaque_evaluation_mask,
					&mut render_info.transparent_evaluation_mask,
				],
				lanes,
				kept,
			}
		}
		// Following measures each kept pick against the camera, so a frame without one rebuilds.
		let followed = if follow && !lod_views.is_empty() {
			let followed = follow_instances(
				alley,
				&sources,
				lanes,
				instance_outputs(
					render_info,
					&mut self.instance_records,
					&mut self.traced_primitives,
					&mut self.rebuild_scratch,
					&mut self.instance_kept,
				),
			);
			if !followed.outdated {
				// A picked-again instance replaces its entry, or joins the list where its slot goes.
				for picked in self.rebuild_scratch.iter().flat_map(|lane| &lane.deferred) {
					match self.deformed.binary_search_by_key(&picked.slot, |deformed| deformed.slot) {
						Ok(index) => self.deformed[index] = *picked,
						Err(index) => self.deformed.insert(index, *picked),
					}
				}
				Some(followed)
			} else {
				None
			}
		} else {
			None
		};
		let result = followed.unwrap_or_else(|| {
			render_info.clear_active_instances();
			let left_out = rebuild_instances(
				alley,
				&sources,
				lanes,
				instance_outputs(
					render_info,
					&mut self.instance_records,
					&mut self.traced_primitives,
					&mut self.rebuild_scratch,
					&mut self.instance_kept,
				),
			);
			render_info.instance_slots = self.instance_kept.len() as u32;
			self.deformed.clear();
			self.deformed
				.extend(self.rebuild_scratch.iter().flat_map(|lane| &lane.deferred).copied());
			crate::rendering::warn_once(&mut self.warnings.instance_limit, left_out > 0, || {
				format!(
					"Visibility left {left_out} instances out of a frame. The most likely cause is that the scene shows more mesh primitives than the {capacity} instances the pipeline holds; raise `render.instances.capacity`."
				)
			});
			Followed {
				records: 0..self.instance_kept.len(),
				relisted: true,
				outdated: false,
			}
		});
		self.mesh_residencies
			.end_frame(|key, primitives| self.loader.request_mesh_levels(key, primitives));
		result
	}

	/// Resolves parameter blocks and queues skinning/displacement for visible [`Self::deformed`] instances, returning
	/// `(rewritten_slots, moved_vertex_slots)` and pruning non-deforming entries.
	///
	/// It first chooses the instances that deform and the palettes they need, then writes the palettes on `alley`'s
	/// lanes, and then finishes each chosen instance's record and dispatches in the order it chose them.
	fn deform_instances(
		&mut self,
		frame: &mut ghi::implementation::Frame,
		active_views: &[ViewFrustum],
		alley: &mut Alley,
		frame_allocator: &bumpalo::Bump,
	) -> (std::ops::Range<usize>, std::ops::Range<usize>) {
		let render_info = &mut self.scene.render_info;
		// The last recorded frame copied the new ranges' UVs.
		if std::mem::take(&mut self.posed_uv_copies_recorded) {
			render_info.posed_uv_copies.clear();
		}
		render_info.skinning_dispatches.clear();
		render_info.displacement_chunks = 0;
		self.skinning_frame.clear();
		self.displacement_frame.clear();
		if self.deformed.is_empty() {
			return (0..0, 0..0);
		}
		let _span = debug_span!("Visibility::deform_instances", instances = self.deformed.len()).entered();
		let mesh_data = &mut self.instance_records;
		let mut rewritten = 0..0;
		let mut moved = 0..0;
		// The palettes the frame needs, in the order instances first ask for them.
		let mut sources = Vec::new_in(frame_allocator);
		// The instances that deform this frame, in the order of `self.deformed`.
		let mut deforming = Vec::with_capacity_in(self.deformed.len(), frame_allocator);
		for deferred in &self.deformed {
			let slot = deferred.slot as usize;
			let entity = self
				.scene
				.scene_mesh_instances
				.get_slot_mut(slot)
				.expect("a deferred instance's entity is in the scene");
			let shader_mesh_instance = &mut mesh_data[slot];
			let before = *shader_mesh_instance;
			// Every way out of this block but its end leaves the record finished; the comparison after it says whether
			// it changed. An instance that reaches the end deforms, and is finished once its palette is written.
			let finished = 'finish: {
				shader_mesh_instance.set_parameter_block(
					self.material_parameters
						.block(entity.handle, shader_mesh_instance.material_index()),
				);
				// An instance hidden by detail level selection draws in no view.
				if self.instance_kept[slot].is_hidden() {
					if let Some(deform) = entity.deform.and_then(|id| self.scene.deform_states.get_mut(id)) {
						deform.deformed_last_frame = false;
					}
					break 'finish true;
				}
				let pose = entity
					.has_skin
					.then(|| self.scene.skinning_poses.get(&entity.handle))
					.flatten();
				if pose.is_none() && deferred.displacement.is_none() {
					shader_mesh_instance.set_hidden(false);
					if let Some(deform) = entity.deform.and_then(|id| self.scene.deform_states.get_mut(id)) {
						deform.deformed_last_frame = false;
					}
					break 'finish true;
				}
				let skin_binding = match (
					entity
						.deform
						.and_then(|id| self.scene.deform_states.get(id))
						.and_then(|deform| deform.skinning.as_ref()),
					pose,
				) {
					(Some(skin), Some(pose)) => {
						assert_eq!(
							pose.len(),
							skin.skeleton_node_count as usize,
							"Visibility skin pose has the wrong matrix count. The most likely cause is that the pose was written for a different skeleton."
						);
						// The entity's mesh stays resident while the entity is in the scene, so its binding is there.
						let binding = self
							.loader
							.mesh(entity.mesh)
							.and_then(|mesh| mesh.skins.get(skin.skin as usize))
							.expect("Skinned instance's mesh holds no binding at its skin index. The most likely cause is that the mesh was released while an instance still drew it.");
						Some((skin.skin, skin.vertex_count, pose, binding))
					}
					_ => None,
				};
				// A skin whose pose cannot be bounded safely stays visible so it is never dropped.
				let visible = !active_views.is_empty()
					&& match skin_binding {
						Some((_, _, pose, binding)) => skinned_object_sphere(binding, pose, entity.bounding_sphere),
						None => Some(entity.bounding_sphere),
					}
					.is_none_or(|sphere| {
						let bound = deferred.displacement.map_or(0.0, |displacement| displacement.bound);
						any_view_sees(
							active_views,
							WorldSphere::new(&shader_mesh_instance.model(), sphere).grown(bound),
						)
					});
				if !visible {
					shader_mesh_instance.set_hidden(true);
					if let Some(deform) = entity.deform.and_then(|id| self.scene.deform_states.get_mut(id)) {
						deform.deformed_last_frame = false;
					}
					break 'finish true;
				}
				shader_mesh_instance.set_hidden(false);
				// Allocate enough vertices for the skin or the finest LOD (which holds the most vertices).
				let vertex_count = match skin_binding {
					Some((_, vertex_count, ..)) => vertex_count,
					None => entity.lods.levels()[0].vertex_count,
				};
				let deform_id = *entity.deform.get_or_insert_with(|| {
					self.scene.deform_states.insert(DeformState {
						skinning: None,
						own_vertices: OwnVertices::Unallocated,
						deformed_last_frame: false,
					})
				});
				let deform = self
					.scene
					.deform_states
					.get_mut(deform_id)
					.expect("a deformed instance's state is in the side table");
				// Lazily allocate a per-instance deformed vertex range; keep rest pose if full.
				if deform.own_vertices == OwnVertices::Unallocated && vertex_count > 0 {
					deform.own_vertices =
						allocate_deformed_vertices(&self.geometry.ranges, vertex_count, "a deformed instance")
							.map_or(OwnVertices::Unavailable, |range| OwnVertices::Allocated { range, uvs: 0 });
				}
				let OwnVertices::Allocated { range, uvs } = &mut deform.own_vertices else {
					deform.deformed_last_frame = false;
					break 'finish true;
				};
				// Deformation only writes positions/normals; copy only newly reached rest UVs since LOD vertices are prefix-ordered.
				let drawn = deferred.vertex_count.min(vertex_count);
				if drawn > *uvs {
					let uv_stride = VERTEX_UV_BUFFER_STRIDE as usize;
					self.scene.render_info.posed_uv_copies.push(ghi::BufferCopyDescriptor::new(
						self.geometry.vertex_uvs.into(),
						(deferred.vertex_base + *uvs) as usize * uv_stride,
						self.geometry.vertex_uvs.into(),
						(range.start + *uvs) as usize * uv_stride,
						(drawn - *uvs) as usize * uv_stride,
					));
					*uvs = drawn;
				}
				let palette = skin_binding.map(|(skin_index, _, pose, binding)| {
					let index = self
						.skinning_frame
						.palette_index(entity.handle, (entity.mesh, skin_index), sources.len());
					if index == sources.len() {
						sources.push(PaletteSource { binding, pose });
					}
					index
				});
				deforming.push(Deforming {
					deferred: *deferred,
					before,
					palette,
					vertex_start: range.start,
					vertex_count,
				});
				false
			};
			if finished && bytemuck::bytes_of(&*shader_mesh_instance) != bytemuck::bytes_of(&before) {
				rewritten = range_union(rewritten, slot..slot + 1);
			}
		}
		let palettes = self.skinning_frame.write(&sources, alley, frame_allocator);
		for &Deforming {
			deferred,
			before,
			palette,
			vertex_start,
			vertex_count,
		} in &deforming
		{
			let slot = deferred.slot as usize;
			let entity = self
				.scene
				.scene_mesh_instances
				.get_slot(slot)
				.expect("a deferred instance's entity is in the scene");
			let deform = entity
				.deform
				.and_then(|id| self.scene.deform_states.get_mut(id))
				.expect("a deforming instance has a side-table state");
			let shader_mesh_instance = &mut mesh_data[slot];
			let previous_valid = deform.deformed_last_frame;
			let mut posed = false;
			if let Some(index) = palette
				&& let Some((palette_base, kind)) = palettes[index]
				&& let Some(skin) = &deform.skinning
			{
				self.scene.render_info.skinning_dispatches.push(SkinningDispatch {
					source_vertex_base: skin.source_vertex_offset,
					destination_vertex_base: vertex_start,
					palette_base,
					palette_count: sources[index].binding.entries.len() as u32,
					vertex_count: skin.vertex_count,
					palette_kind: kind as u32,
					previous_valid: u32::from(previous_valid),
					bounds_min_x: skin.bounds_min[0],
					bounds_min_y: skin.bounds_min[1],
					bounds_min_z: skin.bounds_min[2],
					bounds_extent_x: skin.bounds_extent[0],
					bounds_extent_y: skin.bounds_extent[1],
					bounds_extent_z: skin.bounds_extent[2],
				});
				posed = true;
			}
			// Displace posed vertices in place or rest vertices into the range; keep rest pose if dispatch table is full.
			let displaced = deferred
				.displacement
				.filter(|_| self.scene.render_info.displacement_pipeline.is_some())
				.filter(|displacement| {
					let previous = if !previous_valid {
						DisplacementPrevious::IsCurrent
					} else if posed {
						DisplacementPrevious::FromSkinning
					} else {
						DisplacementPrevious::FromRange
					};
					self.displacement_frame.push(DisplacementDispatch {
						source_vertex_base: if posed { vertex_start } else { deferred.vertex_base },
						destination_vertex_base: vertex_start,
						vertex_count: if posed {
							vertex_count
						} else {
							deferred.vertex_count.min(vertex_count)
						},
						instance_index: deferred.slot,
						displacement_arm: displacement.arm,
						previous: previous as u32,
						first_chunk: 0,
					})
				});
			deform.deformed_last_frame = posed || displaced.is_some();
			// A skinned instance's pose may move its vertices anywhere; a displaced one's stay within its bound.
			match (posed, displaced) {
				(true, _) => shader_mesh_instance.set_own_vertices(vertex_start, None),
				(false, Some(displacement)) => shader_mesh_instance.set_own_vertices(vertex_start, Some(displacement.bound)),
				(false, None) => {}
			}
			if posed || displaced.is_some() {
				moved = range_union(moved, slot..slot + 1);
			}
			if bytemuck::bytes_of(&*shader_mesh_instance) != bytemuck::bytes_of(&before) {
				rewritten = range_union(rewritten, slot..slot + 1);
			}
		}
		// Only skinned and displaced instances deform again; the rest have their parameter block now.
		let entities = &self.scene.scene_mesh_instances;
		self.deformed.retain(|deferred| {
			deferred.displacement.is_some()
				|| entities
					.get_slot(deferred.slot as usize)
					.is_some_and(|entity| entity.has_skin)
		});
		self.skinning_frame.upload(frame, &self.skinning_pass);
		self.displacement_pass.upload(frame, &self.displacement_frame);
		self.scene.render_info.displacement_chunks = self.displacement_frame.chunk_count();
		(rewritten, moved)
	}

	/// Keep a fixed correspondence between samples across frames without scanning the scene or a whole palette.
	#[cfg(debug_assertions)]
	fn shadow_probes(&self, sink: &Sink) -> super::shadows::shadow_updates::Probes {
		use super::shadows::shadow_updates::Probes;

		let mut probes = Probes {
			camera: sink.camera_view().view_projection().into(),
			half_extent: [sink.extent().width() as f32 * 0.5, sink.extent().height() as f32 * 0.5],
			..Default::default()
		};
		let visible = |slot: usize| {
			let entity = self.scene.scene_mesh_instances.get_slot(slot)?;
			(!self.instance_kept.get(slot)?.is_hidden()).then(|| (entity, self.instance_records[slot].model()))
		};
		let (joints, centers) = probes.samples.split_at_mut(6);
		for (samples, deferred) in joints.chunks_exact_mut(3).zip(&self.deformed) {
			let Some((entity, model)) = visible(deferred.slot as usize) else {
				continue;
			};
			let Some(pose) = self.scene.skinning_poses.get(&entity.handle).filter(|pose| !pose.is_empty()) else {
				continue;
			};
			for (i, sample) in samples.iter_mut().enumerate() {
				let [x, y, z] = pose[(pose.len() - 1) * (i + 1) / 3].columns()[3];
				*sample = Some((entity.handle, WorldSphere::new(&model, [x, y, z, 0.0]).center()));
			}
		}
		for (slot, sample) in centers.iter_mut().enumerate() {
			if let Some((entity, model)) = visible(slot) {
				*sample = Some((entity.handle, WorldSphere::new(&model, entity.bounding_sphere).center()));
			}
		}
		probes
	}

	/// Uploads camera views (view 0 = first sink) and shadow views (drawn view for cached maps, or CPU fit for [`super::render_pass::CascadeFitPass`]).
	fn write_views(&self, frame: &mut ghi::implementation::Frame, sinks: &[Sink], plan: &ShadowUpdatePlan) {
		if sinks.is_empty() {
			return;
		}
		// Rasterize and shade through each sink's jittered view (`layout::CAMERA_VIEW_OFFSET`).
		let views = frame.map(self.scene.views_buffer);
		let (sink_views, marked_views) = views[CAMERA_VIEW_OFFSET..].split_at_mut(MAX_SINK_CAMERAS);
		for ((view, marked), sink) in sink_views.iter_mut().zip(marked_views).zip(sinks) {
			*view = ShaderViewData::from(sink.jittered_view());
			// The mask is drawn over the image after the temporal blend, so it takes the view without jitter.
			*marked = ShaderViewData::from(sink.view());
		}
		// The shadow views a frame doesn't place below hold the first sink's camera.
		let first = sink_views[0];
		views[..CAMERA_VIEW_OFFSET].fill(first);
		let gpu_fit = self.settings.cascade_fitting == CascadeFitting::Receivers;
		let current = &self.shadow_views;
		let states = &self.shadow_states;
		for (slot, cascades) in current.cascades.iter().enumerate() {
			for (cascade, current_view) in cascades.iter().enumerate() {
				views[sun_cascade_view(slot) + cascade] = match plan.cascade_view(states, current, slot, cascade) {
					_ if gpu_fit => *current_view,
					Some(drawn) => drawn_cascade_view(&drawn, current_view.far),
					None => undrawn_cascade_view(current_view),
				};
			}
		}
		for (position, current_view) in current.cones.iter().enumerate() {
			views[CONE_SHADOW_VIEW_OFFSET + position] = plan.cone_view(states, current, position).unwrap_or(*current_view);
		}
		for (position, faces) in current.points.iter().enumerate() {
			for (face, current_view) in faces.iter().enumerate() {
				views[POINT_SHADOW_VIEW_OFFSET + position * POINT_SHADOW_FACE_COUNT + face] =
					plan.point_face_view(states, current, position, face).unwrap_or(*current_view);
			}
		}
	}
}

/// Computes frustum-fitted sun cascades (empty for VSM suns) and fills `out` with per-map shadow views using `ies_scales`.
fn fill_shadow_views(
	settings: &VisibilityPipelineSettings,
	sink: &Sink,
	shadows: &ShadowLightSelection<'_>,
	ies_scales: &[(f32, Option<IesProfileTexture>)],
	out: &mut ShadowViews,
) -> SunCascades {
	let cascade_suns = if shadows.virtual_suns { &[][..] } else { &shadows.suns[..] };
	let cascades: SunCascades = cascade_suns
		.iter()
		.map(|sun| {
			csm::make_cascade_frames(
				sink.view(),
				sun.direction,
				SHADOW_CASCADE_COUNT,
				settings.directional_shadow_map_resolution,
				settings.cascade_splits(),
			)
			.collect::<SmallVec<[_; SHADOW_CASCADE_COUNT]>>()
			.into_inner()
			.expect("Cascade count does not match the shadow views. The most likely cause is that make_cascade_frames was called with another cascade count.")
		})
		.collect();
	out.cascades.extend(cascades.iter().map(|frames| {
		std::array::from_fn(|cascade| ShaderViewData {
			far: frames[cascade].slice_far,
			..ShaderViewData::from(frames[cascade].view)
		})
	}));
	out.cones.extend(shadows.cones.iter().map(|cone| {
		let scale = ies_scales[cone.index].0;
		ShaderViewData::from(make_cone_shadow_view(
			cone.light,
			cone.transform,
			SHADOW_DEFAULT_EXPOSURE_SCALE,
			scale,
		))
	}));
	out.points.extend(shadows.points.iter().map(|point| {
		let scale = ies_scales[point.index].0;
		std::array::from_fn(|face| {
			make_point_shadow_view(point.light, point.transform, face, SHADOW_DEFAULT_EXPOSURE_SCALE, scale).into()
		})
	}));
	cascades
}

/// Returns the model matrix `handle` is shown at, or the identity when it has no transform.
fn model_of(handle: Handle, transforms: &ShownTransforms) -> ghi::pod::Mat4x3f {
	transforms
		.get(handle)
		.map_or_else(math::Matrix::identity, Transform::get_matrix)
		.into()
}

mod adoption;
mod pipeline_manager;
pub(super) mod readiness;
#[cfg(test)]
mod tests;
