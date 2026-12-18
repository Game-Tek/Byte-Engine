//! Owns the visibility scene, adopts asynchronously loaded resources, and prepares each frame's passes.
//!
//! Loading completion is not the same as scene readiness: a renderable enters a frame only when its mesh, every
//! material, and every texture those materials sample are resident. [`VisibilityPipelineManager`] tracks that
//! closure in [`readiness::ResourceReadiness`] and rebuilds the frame's instance lists from it.
//! It requests resources through the visibility loader façade and consumes only ready or unavailable domain
//! events; worker protocol and compilation state do not cross into this renderer-owned scene layer.

#![expect(
	clippy::disallowed_types,
	reason = "Not given one owner yet; see \"Give the remaining shared state one owner\" in todo.md"
)]

use std::sync::Arc;

use ghi::context::{Context as _, ContextCreate as _};
use ghi::submission::frame::Frame as _;
use log::{error, warn};
use resource_management::parameters::Parameters;
use resource_management::resources::geometry::skeleton::SkinBinding;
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
use super::geometry::lod::{LodSettings, LodView, ResidentLods, WorldSphere};
use super::geometry::mesh_dispatch::MeshWork;
use super::geometry::residency::MeshResidencies;
use super::geometry::skinning::{
	DualQuaternion, MAX_SKINNING_MATRICES, SkinningDispatch, SkinningPaletteKind, SkinningPass, append_dual_quaternion_palette,
	skinned_object_sphere,
};
use super::geometry::terrain::{TerrainChange, TerrainStreams};
use super::geometry::{GeometryCapacity, GeometryHandles, allocate_deformed_vertices};
use super::layout::set_layouts;
use super::layout::shader_data::{
	FIXED_CUTOFF, IesProfileTexture, MaterialData, ShaderFrame, ShaderMeshInstance, ShaderViewData,
};
use super::layout::{
	CAMERA_VIEW_OFFSET, CONE_SHADOW_VIEW_OFFSET, DEFAULT_SHADOW_MAP_BUDGET_MIB, DEFAULT_SHADOW_MAP_RESOLUTION,
	DIRECTIONAL_SHADOW_VIEW_OFFSET, MAX_BINDLESS_TEXTURES, MAX_DECALS, MAX_LIGHTMAPS, MAX_LIGHTS, MAX_MATERIAL_PARAMETERS,
	MAX_MATERIALS, MAX_SINK_CAMERAS, NO_DECAL_TEXTURE, NO_EVALUATION, POINT_SHADOW_FACE_COUNT, POINT_SHADOW_VIEW_OFFSET,
	SHADOW_CASCADE_COUNT, SHADOW_VIEW_COUNT, VERTEX_UV_BUFFER_STRIDE,
};
use super::lightmaps::Lightmaps;
use super::loader::{
	FailedSlot, MaterialDisplacement, MaterialEvaluator, ResidentEnvironment, ResidentMaterial, ResidentTexture, TextureArray,
	VisibilityLoaderClient, VisibilityLoaderEvent,
};
use super::materials::features::{
	CONTACT_SHADOWS_ENABLED_PARAMETER, DIRECTIONAL_LIGHTS_MAX_PARAMETER, MATERIAL_EVALUATION_PARAMETER, MaterialEvaluationMode,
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
	create_indirect_diffuse_targets, create_shading_rate_targets, create_subsurface_targets, create_sun_visibility_targets,
	create_surfel_targets, create_transparent_reflection_targets, create_velocity_targets,
};
use super::scene::{
	InstanceCapacity, MaterialEvaluation, OwnVertices, RenderInfo, RenderSkin, SceneMeshInstance, VisibilityScene,
};
use super::screen_queries::ScreenQueries;
use super::shadows::shadow_selection::{
	SHADOW_DEFAULT_EXPOSURE_SCALE, ShadowBudget, ShadowLayout, ShadowLightSelection, ShadowSlots, make_cone_shadow_view,
	make_point_shadow_view, retain_layout, sun_cascade_view,
};
use super::shadows::shadow_updates::{
	DEFAULT_SHADOW_UPDATE_TEXELS, ShadowMapStates, ShadowViews, drawn_cascade_view, undrawn_cascade_view,
};
use super::shadows::virtual_shadows::{
	DirectionalShadowTechnique, ShaderVirtualShadowFrame, VirtualShadowLevels, VirtualShadowSettings,
	place_virtual_shadow_levels, range_union,
};
use crate::configuration::{ConfigurationPort, Setting};
use crate::core::execution::alley::Alley;
use crate::core::messaging::listener::{DefaultListener, Listener as _};
use crate::core::messaging::message::DeleteMessage;
use crate::core::messaging::message_bus::MessageScope;
use crate::core::{
	factory::{CreateMessage, Factory},
	handle::Handle,
};
use crate::rendering::Decal;
use crate::rendering::lighting::csm::{self, CascadeFitting, CascadeSplits};
use crate::rendering::lighting::lights::{ConeLight, DirectionalLight, Lights, LocalEmission, PointLight};
use crate::rendering::pipelines::pipeline_manager::PipelineManager;
use crate::rendering::render_pass::{RenderPassBuilder, RenderPassReturn, allocate_render_command};
use crate::rendering::scene::renderable::mesh::MeshKey;
use crate::rendering::shaders::lookup_textures::{blue_noise_slice, create_blue_noise_texture, create_lookup_texture};
use crate::rendering::{
	Environment, Lightmap, PipelineManagerClient, RenderableMesh, RenderableTerrain, Resource, SetBinder, SetMaterialParameter,
	ShownTransforms, Sink, UpdatePose,
};
use crate::simulation::space::Transform;

/// The startup parameter, inside the `render` subtree, that sets the shadow-map memory every light shares, in
/// mebibytes. It must not be zero, which would leave every light without shadows.
///
/// The first directional light takes its cascades first, cone and point lights then share what remains by how much of
/// the screen they light, and other directional lights take what is left after them. Lights that do not fit stay lit
/// without shadows. One sun takes 32 MiB at the default cascade resolution, four times that per doubling of
/// [`DIRECTIONAL_SHADOW_RESOLUTION_PARAMETER`]. A cone light takes 32 KiB to 8 MiB and a point light 192 KiB to 48 MiB,
/// by how large it looks in the largest sink that sees it.
pub const SHADOW_MAP_BUDGET_PARAMETER: &str = "shadow-maps.budget-mb";
/// The startup parameter, inside the `render` subtree, that sets how many shadow-map texels each frame draws: a cascade
/// costs its resolution squared, and a cone map or point cube face its size class's texels per side squared. It must
/// not be zero.
///
/// Cascades 0 and 1 of every shadowed sun draw every frame and count first. The other cascades, cone maps, and point
/// cube faces then draw by need within what's left, so a smaller budget spreads their updates over more frames. Texels
/// a frame leaves unspent carry over to the next. The rules are specified in the
/// [shadow map updates](/docs/reference/rendering/visibility/lights-and-shadows#shadow-map-updates) of the visibility pipeline reference.
pub const SHADOW_UPDATE_TEXELS_PARAMETER: &str = "shadow-maps.update-texels";
/// The prefix, inside the `render` subtree, of the startup parameters that set each scene-wide geometry buffer's
/// element count, such as `render.geometry.triangle-capacity`. Meshes that would overflow a buffer are rejected at
/// upload, so size them for the largest resident scene. See [`GeometryCapacity`].
pub const GEOMETRY_CAPACITY_PARAMETER_PREFIX: &str = "geometry.";
/// The startup parameter, inside [`RENDER_PARAMETERS`], that turns the meshlet vertex stream on or off:
/// `render.geometry.meshlet-vertices`. See [`GeometryCapacity::meshlet_vertices`].
pub const MESHLET_VERTICES_PARAMETER: &str = "geometry.meshlet-vertices";
/// The prefix, inside the `render` subtree, of the startup parameters that size the per-frame instance tables:
/// `render.instances.capacity` and `render.instances.meshlet-group-capacity`. Instances past the capacity are left out
/// of the frame, so size them for the most instances shown at once. See [`InstanceCapacity`].
pub const INSTANCE_CAPACITY_PARAMETER_PREFIX: &str = "instances.";
/// The startup parameter, inside the `render` subtree, that caps how many lanes rebuild the frame's instances. One
/// keeps the rebuild on the render thread. By default the rebuild takes a lane for every 8,192 scene mesh instances, up to
/// the machine's performance cores.
pub const INSTANCE_REBUILD_LANES_PARAMETER: &str = "instances.rebuild-lanes";
/// The startup parameters, inside the `render` subtree, that set how far directional shadows reach, in meters, and
/// the share of their cascade splits that is logarithmic. See [`CascadeSplits`].
pub const DIRECTIONAL_SHADOW_DISTANCE_PARAMETER: &str = "directional-shadows.distance";
pub const DIRECTIONAL_SHADOW_SPLIT_BLEND_PARAMETER: &str = "directional-shadows.split-blend";
/// The startup parameter, inside the `render` subtree, that sets what directional shadow cascades cover:
/// `receivers` or `frustum`. See [`CascadeFitting`].
pub const DIRECTIONAL_SHADOW_FITTING_PARAMETER: &str = "directional-shadows.fitting";
/// The startup parameter, inside the `render` subtree, that sets the directional cascades' resolution in texels per
/// side, a positive multiple of 32, which every level of the cascade depth pyramids reduces in whole cells. Halving it quarters the
/// shadow map raster and depth pyramid work and doubles the size of a shadow texel on the ground.
pub const DIRECTIONAL_SHADOW_RESOLUTION_PARAMETER: &str = "directional-shadows.resolution";
/// The startup parameter, inside the `render` subtree, that chooses how directional lights cast shadows: `cascades` or
/// `virtual`. See [`DirectionalShadowTechnique`].
pub const DIRECTIONAL_SHADOW_TECHNIQUE_PARAMETER: &str = "directional-shadows.technique";
/// The startup parameters, inside the `render` subtree, that size a virtual shadow map: its finest level's side in
/// meters, the scale on the distance receivers pick their level by, and the pages its pool holds. See
/// [`VirtualShadowSettings`].
pub const VIRTUAL_SHADOW_LEVEL_SIZE_PARAMETER: &str = "directional-shadows.first-level-size";
pub const VIRTUAL_SHADOW_LEVEL_BIAS_PARAMETER: &str = "directional-shadows.level-bias";
pub const VIRTUAL_SHADOW_POOL_PAGES_PARAMETER: &str = "directional-shadows.pool-pages";
/// The startup parameter, inside the `render` subtree, that sets how many surfels surfel GI keeps alive at once: a
/// power of two from 1,024 through 16,777,216. More surfels cover more of what the camera sees in finer detail, and
/// take more memory.
pub const SURFEL_CAPACITY_PARAMETER: &str = "surfel-gi.surfel-capacity";
/// The startup parameter, inside the `render` subtree, that sets how many rays surfels trace each frame: a multiple of
/// 1,024 from 1,024 through 1,048,576. A larger budget converges faster after the camera or the lighting changes.
pub const SURFEL_RAY_BUDGET_PARAMETER: &str = "surfel-gi.ray-budget";
/// The startup parameter, inside the `render` subtree, that sets how many rays probes trace each frame: a multiple of
/// 128, the rays of one probe update, from 128 through 1,048,576. A larger budget follows lighting changes faster.
pub const PROBE_RAY_BUDGET_PARAMETER: &str = "probe-gi.ray-budget";
/// The startup parameter, inside the `render` subtree, that sets how far apart the finest probe cascade's probes stand:
/// from 0.05 through 100 meters. Each coarser cascade doubles it. Closer probes resolve smaller rooms and keep light from
/// leaking through thinner walls; the four cascades then reach less far.
pub const PROBE_SPACING_PARAMETER: &str = "probe-gi.spacing";

/// The `VisibilityPipelineSettings` struct configures memory limits and shadow coverage for the visibility rendering
/// pipeline.
///
/// Read it with [`Self::from_parameters`], then hand it to the visibility pipeline manager.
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
	/// The optional features built into this project's shaders, the same ones BELD baked the material shaders with. A
	/// left-out feature creates no pass, and runtime configuration cannot turn it on.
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
	/// Reads the settings from the `render` subtree of the startup parameters, such as
	/// `app.parameters().scope("render")`, panicking on any value it cannot use.
	///
	/// Every setting rejects a value it cannot parse or use instead of silently keeping its default. The features read
	/// here are the ones BELD baked from the same parameters, so the runtime creates exactly the passes the shaders
	/// expect.
	pub fn from_parameters(parameters: impl Parameters) -> Self {
		fn parse<T: std::str::FromStr>(parameters: &impl Parameters, name: &str) -> Option<T>
		where
			T::Err: std::fmt::Display,
		{
			parameters
				.get_parameter(name)
				.map(|parameter| parameter.parse().unwrap_or_else(|error| panic!("{error}")))
		}
		let mut settings = Self::default();
		if let Some(mebibytes) = parse(&parameters, SHADOW_MAP_BUDGET_PARAMETER) {
			settings.shadow_map_budget_mib = mebibytes;
		}
		if let Some(texels) = parse(&parameters, SHADOW_UPDATE_TEXELS_PARAMETER) {
			settings.shadow_update_texels = texels;
		}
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
			if let Some(value) = parse(&parameters, &format!("{GEOMETRY_CAPACITY_PARAMETER_PREFIX}{stream}-capacity")) {
				*capacity = value;
			}
		}
		if let Some(value) = parse(
			&parameters,
			&format!("{GEOMETRY_CAPACITY_PARAMETER_PREFIX}deformed-vertex-capacity"),
		) {
			geometry_capacity.deformed_vertices = value;
		} else {
			// When a scene raises `vertex-capacity` without setting `deformed-vertex-capacity`, scale the deformed
			// prefix to a quarter of `vertices` (at least the default) so existing configs with displaced foliage or
			// many skinned characters keep working out of the box.
			geometry_capacity.deformed_vertices = geometry_capacity.deformed_vertices.max(geometry_capacity.vertices / 4);
		}
		if let Some(kept) = parse(&parameters, MESHLET_VERTICES_PARAMETER) {
			geometry_capacity.meshlet_vertices = kept;
		}
		let instance_capacity = &mut settings.instance_capacity;
		for (table, capacity) in [
			("capacity", &mut instance_capacity.instances),
			("meshlet-group-capacity", &mut instance_capacity.meshlet_groups),
		] {
			if let Some(value) = parse(&parameters, &format!("{INSTANCE_CAPACITY_PARAMETER_PREFIX}{table}")) {
				*capacity = value;
			}
		}
		settings.instance_rebuild_lanes = parse(&parameters, INSTANCE_REBUILD_LANES_PARAMETER);
		// Directional shadow coverage: each parameter overrides one part of the default splits.
		let default_splits = settings.cascade_splits;
		settings.cascade_splits = CascadeSplits::new(
			parse(&parameters, DIRECTIONAL_SHADOW_DISTANCE_PARAMETER).unwrap_or(default_splits.distance()),
			parse(&parameters, DIRECTIONAL_SHADOW_SPLIT_BLEND_PARAMETER).unwrap_or(default_splits.logarithmic_share()),
		)
		.unwrap_or_else(|reason| panic!("{reason}"));
		if let Some(fitting) = parse(&parameters, DIRECTIONAL_SHADOW_FITTING_PARAMETER) {
			settings.cascade_fitting = fitting;
		}
		if let Some(resolution) = parse(&parameters, DIRECTIONAL_SHADOW_RESOLUTION_PARAMETER) {
			settings.directional_shadow_map_resolution = resolution;
		}
		if let Some(technique) = parse(&parameters, DIRECTIONAL_SHADOW_TECHNIQUE_PARAMETER) {
			settings.directional_shadow_technique = technique;
		}
		// Virtual shadow map sizing: each parameter overrides one part of the defaults.
		let virtual_defaults = settings.virtual_shadows;
		settings.virtual_shadows = VirtualShadowSettings::new(
			parse(&parameters, VIRTUAL_SHADOW_LEVEL_SIZE_PARAMETER).unwrap_or(virtual_defaults.first_level_size()),
			parse(&parameters, VIRTUAL_SHADOW_LEVEL_BIAS_PARAMETER).unwrap_or(virtual_defaults.level_bias()),
			parse(&parameters, VIRTUAL_SHADOW_POOL_PAGES_PARAMETER).unwrap_or(virtual_defaults.pool_pages()),
		)
		.unwrap_or_else(|reason| panic!("{reason}"));
		if let Some(capacity) = parse(&parameters, SURFEL_CAPACITY_PARAMETER) {
			settings.surfel_capacity = capacity;
		}
		if let Some(rays) = parse(&parameters, SURFEL_RAY_BUDGET_PARAMETER) {
			settings.surfel_ray_budget = rays;
		}
		if let Some(rays) = parse(&parameters, PROBE_RAY_BUDGET_PARAMETER) {
			settings.probe_ray_budget = rays;
		}
		if let Some(spacing) = parse(&parameters, PROBE_SPACING_PARAMETER) {
			settings.probe_spacing = spacing;
		}
		settings.features = VisibilityFeatures::from_parameters(parameters);
		settings.validate().unwrap_or_else(|reason| panic!("{reason}"));
		settings
	}

	/// Checks every value the defaults or the parameters can't hold on their own, and explains the first one out of
	/// range.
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

/// The `Configured` struct holds one system's runtime settings with the configuration port that changes them, so the
/// manager declares and drains every port the same way.
struct Configured<S: 'static> {
	port: ConfigurationPort,
	table: &'static [Setting<S>],
	settings: S,
}

impl<S: Copy> Configured<S> {
	/// Declares `settings`, as `table` names them, on `port`. Next, call [`Self::drain`] each frame.
	fn new(port: ConfigurationPort, table: &'static [Setting<S>], settings: S) -> Self {
		port.declare(table.iter().map(|setting| setting.parameter(settings)));
		Self { port, table, settings }
	}

	/// Applies the updates the port received since the last drain.
	fn drain(&mut self) {
		self.port.drain(&mut self.settings, self.table);
	}

	/// Applies the updates the port received since the last drain, then `constrain`, which keeps what the pipeline
	/// cannot run turned off whatever the runtime asked for.
	fn drain_constrained(&mut self, constrain: impl FnOnce(S) -> S) {
		self.drain();
		self.settings = constrain(self.settings);
	}

	/// The settings in effect since the last drain.
	fn settings(&self) -> S {
		self.settings
	}
}

use self::readiness::ResourceReadiness;

/// The `PublishedArms` struct tracks an assembled shader that every evaluation mode shares, the coverage shaders or the
/// displacement shader, so the manager draws a material only once that shader holds the material's arm.
struct PublishedArms {
	/// The arm keys of the published shader, in ascending order, once it compiled.
	keys: Option<Box<[u32]>>,
	/// Whether the shader is loading, or baking again, so materials it lacks wait for it instead of starting another
	/// bake.
	loading: bool,
}

impl PublishedArms {
	/// A shader that is loading and holds no arm yet.
	const LOADING: Self = Self {
		keys: None,
		loading: true,
	};

	/// Publishes the newly compiled shader, which holds the arms of `keys`.
	fn publish(&mut self, keys: Box<[u32]>) {
		self.keys = Some(keys);
		self.loading = false;
	}

	/// Returns whether the shader is loading, or baking again, so a material it lacks waits for it.
	fn is_loading(&self) -> bool {
		self.loading
	}

	/// Marks the shader as baking again, until [`Self::publish`] or [`Self::abandon`]. Only development builds bake
	/// shaders again.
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
		arm.is_none_or(|arm| self.keys.as_ref().is_some_and(|keys| keys.binary_search(&arm).is_ok()))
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
	/// How the material moves its instances' vertices, when its graph displaces them.
	displacement: Option<MaterialDisplacement>,
	/// Whether the material's graph reads the opaque scene behind its surface.
	reads_backdrop: bool,
	/// Whether the material's graph sets `subsurface_radius`.
	scatters: bool,
}

/// The `UberShader` struct is one phase's compiled uber material evaluation shader, which evaluates the materials whose
/// arm keys it holds.
struct UberShader {
	/// The keys of its arms, in ascending order.
	keys: Box<[u32]>,
	pipeline: ghi::PipelineHandle,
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
	queue: ghi::QueueHandle,
	sampler: ghi::SamplerHandle,
) -> ResidentEnvironment {
	// Opaque alpha keeps material evaluation on this black environment instead of the analytical fallback reserved for
	// explicitly transparent environment texels.
	const FACE: [u8; 4] = [0, 0, 0, u8::MAX];
	let image = create_lookup_texture(
		context,
		queue,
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

/// The `EnvironmentState` struct keeps the environment the scene selected and the one bound, which shows the selected
/// one once its upload finishes.
struct EnvironmentState {
	requested: Option<RequestedEnvironment>,
	bound: ResidentEnvironment,
	/// The lux `bound` should deliver to an upward-facing surface, if its request was calibrated. It changes only with
	/// `bound`, so a selected environment's lux never scales the map of the one it replaces.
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

	/// Returns the factor material evaluation applies to the bound environment map, which makes it deliver the
	/// requested lux to an upward-facing surface.
	///
	/// Without a request, or for a black map that can't be scaled, the map's own values are used unchanged.
	fn intensity(&self) -> f32 {
		match self.illuminance {
			Some(lux) if self.bound.upward_illuminance > 0.0 => lux / self.bound.upward_illuminance,
			_ => self.bound.intensity,
		}
	}
}

/// The `SkinningFrame` struct accumulates this frame's palettes without allocating after the scene's high-water mark.
#[derive(Default)]
struct SkinningFrame {
	matrices: Vec<math::AffineMatrix>,
	dual_quaternions: Vec<DualQuaternion>,
	/// The palette uploaded this frame for each renderable, mesh, and skin index into that mesh's bindings, shared by
	/// every primitive that uses it.
	cache: HashMap<(Handle, MeshKey, u32), (u32, SkinningPaletteKind)>,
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

	/// Returns the palette range for one renderable's binding, uploading it once per frame. `key` names the binding as
	/// its mesh and its index in that mesh's bindings, and `binding` is that binding.
	///
	/// Rigid poses are converted to dual quaternions; everything else keeps the matrix palette.
	fn palette(
		&mut self,
		handle: Handle,
		key: (MeshKey, u32),
		binding: &SkinBinding,
		pose: &[math::AffineMatrix],
	) -> Option<(u32, SkinningPaletteKind)> {
		let cache_key = (handle, key.0, key.1);
		if let Some(palette) = self.cache.get(&cache_key) {
			return Some(*palette);
		}
		let matrix_base = self.matrices.len();
		let matrix_end = matrix_base + binding.entries.len();
		self.matrices.resize(matrix_end, math::AffineMatrix::identity());
		if let Err(error) = binding.write_matrix_palette(pose, &mut self.matrices[matrix_base..matrix_end]) {
			self.matrices.truncate(matrix_base);
			error!("Visibility skin palette could not be written: {error}");
			return None;
		}
		let dual_quaternion_base = self.dual_quaternions.len();
		let (palette_base, kind, used) =
			if append_dual_quaternion_palette(&self.matrices[matrix_base..matrix_end], &mut self.dual_quaternions) {
				self.matrices.truncate(matrix_base);
				(
					dual_quaternion_base,
					SkinningPaletteKind::DualQuaternion,
					self.dual_quaternions.len(),
				)
			} else {
				(matrix_base, SkinningPaletteKind::Matrix, matrix_end)
			};
		assert!(
			used <= MAX_SKINNING_MATRICES,
			"Visibility skin palette limit exceeded. The most likely cause is that active skins require more joint transforms than the visibility pipeline supports."
		);
		self.cache.insert(cache_key, (palette_base as u32, kind));
		Some((palette_base as u32, kind))
	}
}

/// Resolves one light's IES profile to its intensity scale and, once resident, its texture with the dimmer applied.
///
/// Analytic lights scale by one. A profile light scales by its dimmer while its texture is pending, then by the
/// texture's dimmed calibrated candela scale.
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

/// Returns whether a runtime-enabled feature can run: a feature the project left out of its shaders stays off, with a
/// warning, because `enabled` was turned on after startup.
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

/// Logs how many meshlets the task stage kept for each view of `sink` in one frame, as `render.lod.count-meshlets`
/// asks: its camera's, at `camera_view`, the shadow views' together, and each shadow view that kept any, by its index
/// in the scene's views.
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

/// The debug views of a sink a resolve can light: material evaluation's, then the resolve's two, which the resolve
/// writes from the range after material evaluation's.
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

/// Chooses the source that lights this frame's indirect diffuse light, or `None` when the environment lights it alone.
///
/// `gi` selects the technique, which lights the frame only when `features` built it in. Surfel GI and probe GI need a
/// device that traces rays, `ray_tracing`; elsewhere SSGI lights frames in their place when it is built in, so selecting
/// either never takes away the light SSGI gives.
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

/// The `VisibilityPipelineManager` struct provides the visibility-buffer implementation of the world render domain.
///
/// Register it through [`crate::rendering::Renderer::add_pipeline_manager`]. Scene changes arrive through the
/// world listeners it subscribes to when created; frames flow through the [`PipelineManager`] callbacks.
pub struct VisibilityPipelineManager {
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
	/// Canonical evaluation slot of every material table entry, which [`Self::rebuild_material_lists`] assigns. It is
	/// copied into each frame-local buffer together with `materials`.
	material_evaluations: Box<[u32; MAX_MATERIALS]>,
	material_evaluations_buffer: ghi::BufferHandle<[u32; MAX_MATERIALS]>,
	/// Which frame sequences' copies of the material and evaluation buffers hold the current tables. Every frame
	/// sequence keeps its own copy, so a change reaches each copy on a frame of that copy's sequence.
	materials_copies_current: [bool; ghi::MAX_FRAMES_IN_FLIGHT],
	/// The instance table, which every frame sequence's copy is brought up to date from. Keeping it lets a frame patch
	/// the instances that changed instead of writing them all.
	instance_records: Vec<ShaderMeshInstance>,
	/// What the instances were rebuilt with, which following the camera reads; see [`super::geometry::instance_rebuild`].
	instance_kept: Vec<Kept>,
	/// Whether something the instances are rebuilt from changed, other than where the camera is: the scene, the
	/// loaded resources, the materials, or the detail view's error scale. The next frame rebuilds them.
	instances_stale: bool,
	/// Whether a primitive moved, or its mesh's resident detail levels changed, since the instances were last brought
	/// up to date. The next frame follows them, which picks those primitives again.
	instances_moved: bool,
	/// The mesh primitives whose resident detail levels changed this frame, kept across frames to reuse its room.
	refreshed_lods: HashSet<(MeshKey, u32)>,
	/// The slots of the instance table that changed since each frame sequence's copy was last brought up to date.
	stale_records: [std::ops::Range<usize>; ghi::MAX_FRAMES_IN_FLIGHT],
	/// Which frame sequences' copies of the phases' instance lists are older than the lists.
	stale_work: [bool; ghi::MAX_FRAMES_IN_FLIGHT],
	/// The detail view the instances were last rebuilt or followed for.
	instances_lod_view: Option<LodView>,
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
	/// Each uber material evaluation shader, in the order of [`UberVariant::ALL`], once one compiled. Only the uber
	/// material evaluation mode loads them.
	uber_shaders: [Option<UberShader>; 4],
	/// The variants whose uber shader is loading, or baking again, so materials it lacks wait for it instead of starting
	/// another bake.
	uber_shaders_loading: [bool; 4],
	/// The coverage shaders, which test masked materials.
	coverage_arms: PublishedArms,
	/// The displacement shader, which moves displacing materials' vertices.
	displacement_arms: PublishedArms,
	/// Calibrated IES profile textures that completed their GPU upload, keyed by resource ID.
	loaded_ies_profiles: HashMap<String, IesProfileTexture>,
	/// The `textures` slot of every material texture that completed its GPU upload, keyed by resource ID, which decals
	/// name their images by.
	resident_textures: HashMap<String, u32>,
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
	/// Where each shadowed cone and point light's map lived last frame, which keeps its size class steady while its
	/// span hovers at a power of two, and its layer while it keeps its class.
	shadow_slots: ShadowSlots,
	/// What every shadow map was drawn with, so maps that don't draw this frame keep their view.
	shadow_states: ShadowMapStates,
	/// The virtual shadow map's level placement the GPU last recorded, which the next placement scrolls from.
	virtual_shadow_levels: Option<VirtualShadowLevels>,
	/// The instance records that changed since the virtual shadow map last recorded, and how many records there were
	/// then, so its invalidation also sees the records that left.
	virtual_shadow_changes: std::ops::Range<usize>,
	virtual_shadow_records: usize,
	/// Whether a technique evaluates ambient occlusion, and which one.
	ambient_occlusion: Configured<AmbientOcclusionSettings>,
	gtao: Configured<GtaoSettings>,
	cortao: Configured<CortaoSettings>,
	gi: Configured<GiSettings>,
	surfel_gi: Configured<SurfelGiSettings>,
	probe_gi: Configured<ProbeGiSettings>,
	/// Whether the device traces rays, which surfel GI and probe GI need to light a frame.
	ray_tracing: bool,
	/// The surfels that surfel GI lights every sink from. Absent when the project left surfel GI out of its shaders or
	/// the device doesn't trace rays.
	surfel_pool: Option<SurfelPool>,
	/// The probes that probe GI lights every sink from. Absent when the project left probe GI out of its shaders or
	/// the device doesn't trace rays.
	probe_volume: Option<ProbeVolume>,
	/// The acceleration structures surfel GI and probe GI trace rays through. Absent without a surfel pool or a probe
	/// volume.
	acceleration_structures: Option<SceneAccelerationStructures>,
	/// The hits of the rays of whichever of surfel GI and probe GI lights the frame. Absent without a surfel pool or a
	/// probe volume.
	ray_hits: Option<RayHits>,
	/// The ray tracing pipeline that shades surfel hits with each material's closest-hit shader. Absent without
	/// acceleration structures or a surfel pool.
	surfel_shading: Option<HitShading>,
	/// The ray tracing pipeline that shades probe hits. Absent without acceleration structures or a probe volume.
	probe_shading: Option<HitShading>,
	/// The primitives the frame draws, as the acceleration structures place them. Kept across frames for its
	/// allocation.
	traced_primitives: Vec<TracedPrimitive>,
	/// What each instance rebuild lane lists, kept so frames reuse the room.
	rebuild_scratch: Vec<LaneScratch>,
	/// The instances [`Self::deform_instances`] finishes every frame, in slot order: the skinned and displaced ones,
	/// and for one frame those that wait for their parameter block. A rebuild fills it, and following replaces the
	/// entries it picks again.
	deformed: Vec<Deferred>,
	/// Whether the warning that a ray-traced GI technique can't light frames on this device was reported while one stays
	/// selected.
	reported_surfel_gi_fallback: bool,
	contact_shadow: Configured<ContactShadowSettings>,
	reflections: Configured<ReflectionSettings>,
	shading_rate: Configured<ShadingRateSettings>,
	lod: Configured<LodSettings>,
	/// Decides which meshes load finer detail levels and whose finer levels to release for room.
	mesh_residencies: MeshResidencies,
	/// The sinks whose visibility pass recorded in the previous frame, with the view and extent they used. Only their
	/// per-frame images hold usable history, and only while the extent is unchanged.
	recorded_sinks: SmallVec<[Sink; 4]>,
	/// Whether a scene showed in more sinks than it has camera views for, so that's logged once.
	warned_sink_cameras: bool,
	/// The exposure the previous frame's light was multiplied by. Every recorded sink shares it.
	recorded_exposure: f32,
	/// The exposure the surfel pool's light was stored at by the last frame surfel GI lit.
	surfel_exposure: f32,
	/// The source that lit the previous frame's indirect diffuse light in every recorded sink, which decides whose
	/// history their images hold.
	recorded_indirect_diffuse: Option<IndirectDiffuseSource>,
	/// Whether the light-count, shadow-budget, and left-out-feature warnings were reported while their condition holds.
	reported_limits: [bool; 3],
	/// Whether the warning that the scene holds more than [`MAX_DECALS`] decals was reported while it does.
	reported_decal_overflow: bool,
	/// Whether the warning that decals exist outside `deferred` material evaluation was reported while they do.
	reported_decal_mode: bool,
	pub(crate) scene: VisibilityScene,
	/// Each sink's visibility render pass, by sink id.
	sink_states: Vec<SinkState>,
	/// The blue noise every sink's screen-space passes draw their per-pixel random numbers from.
	blue_noise: ghi::ImageHandle,
	/// The lookup tables every sink's CORTAO trace reads. Absent when the project left CORTAO out of its shaders.
	cortao_tables: Option<CortaoTables>,
}

impl VisibilityPipelineManager {
	/// Creates the scene buffers and base descriptor set around an already running resource client.
	///
	/// The manager subscribes to `world`'s resources, lights, meshes, environments, poses, transforms, and
	/// deletions here, so it sees every message published after setup.
	pub(crate) fn new(
		context: &mut ghi::implementation::Context,
		queue: ghi::QueueHandle,
		world: &MessageScope,
		geometry: GeometryHandles,
		mut loader: VisibilityLoaderClient,
		pipeline_manager: PipelineManagerClient,
		ambient_occlusion_configuration: ConfigurationPort,
		gtao_configuration: ConfigurationPort,
		cortao_configuration: ConfigurationPort,
		gi_configuration: ConfigurationPort,
		surfel_gi_configuration: ConfigurationPort,
		probe_gi_configuration: ConfigurationPort,
		contact_shadow_configuration: ConfigurationPort,
		reflection_configuration: ConfigurationPort,
		shading_rate_configuration: ConfigurationPort,
		lod_configuration: ConfigurationPort,
		settings: VisibilityPipelineSettings,
	) -> Self {
		let ambient_occlusion = Configured::new(
			ambient_occlusion_configuration,
			AmbientOcclusionSettings::SETTINGS,
			AmbientOcclusionSettings::new(settings.features()),
		);
		let gtao = Configured::new(
			gtao_configuration,
			GtaoSettings::SETTINGS,
			GtaoSettings::new(settings.features().gtao),
		);
		let cortao = Configured::new(
			cortao_configuration,
			CortaoSettings::SETTINGS,
			CortaoSettings::new(settings.features().cortao),
		);
		let gi = Configured::new(gi_configuration, GiSettings::SETTINGS, GiSettings::new(settings.features()));
		let surfel_gi = Configured::new(
			surfel_gi_configuration,
			SurfelGiSettings::SETTINGS,
			SurfelGiSettings::new(
				settings.features().surfel_gi,
				settings.surfel_capacity,
				settings.surfel_ray_budget,
			),
		);
		let probe_gi = Configured::new(
			probe_gi_configuration,
			ProbeGiSettings::SETTINGS,
			ProbeGiSettings::new(
				settings.features().probe_gi,
				settings.probe_ray_budget,
				settings.probe_spacing,
			),
		);
		let contact_shadow = Configured::new(
			contact_shadow_configuration,
			ContactShadowSettings::SETTINGS,
			ContactShadowSettings::default(),
		);
		let reflections = Configured::new(
			reflection_configuration,
			ReflectionSettings::SETTINGS,
			ReflectionSettings::default(),
		);
		let shading_rate = Configured::new(
			shading_rate_configuration,
			ShadingRateSettings::SETTINGS,
			ShadingRateSettings::default(),
		);
		let lod = Configured::new(lod_configuration, LodSettings::SETTINGS, LodSettings::default());
		let environment = create_fallback_environment(context, queue, loader.environment_sampler);
		let blue_noise = create_blue_noise_texture(context, queue);
		let cortao_tables = settings.features().cortao.then(|| CortaoTables::new(context, queue));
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
		// Every mode tests masked materials in the coverage shaders, and moves displaced vertices in the displacement
		// shader.
		loader.request_coverage_shaders();
		loader.request_displacement_shader();
		let skinning_pass = SkinningPass::new(context, &pipeline_manager, &geometry);
		let displacement_pass = DisplacementPass::new(context, &geometry);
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
		let scene_layout = set_layouts::layout(set_layouts::SCENE);
		let descriptor_set = scene_layout.create_set(context, "Scene Descriptor Set");
		let mesh_work = MeshWork::new(
			context,
			&pipeline_manager,
			scene_layout.binder(descriptor_set),
			mesh_instances_buffer,
			geometry.primitive_lods,
			settings.instance_capacity.instances,
			settings.instance_capacity.meshlet_groups,
		);
		let shadow_maps = ShadowMaps::new(context, &pipeline_manager, settings.directional_shadow_map_resolution);
		// The first sun samples a virtual shadow map instead of cascades under the virtual technique.
		let virtual_shadow_maps = VirtualShadowMaps::new(
			context,
			&pipeline_manager,
			settings.directional_shadow_technique == DirectionalShadowTechnique::Virtual,
			settings.virtual_shadows(),
			settings.instance_capacity.instances,
		);
		let ray_tracing = context.supports_ray_tracing();
		let surfel_pool = (settings.features().surfel_gi && ray_tracing).then(|| {
			SurfelPool::new(
				context,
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
				&pipeline_manager,
				settings.probe_ray_budget,
				settings.probe_spacing,
				environment,
				lighting_data,
			)
		});
		let acceleration_structures = (surfel_pool.is_some() || probe_volume.is_some())
			.then(|| SceneAccelerationStructures::new(context, &geometry, settings.instance_capacity.instances))
			.flatten();
		// Only one technique lights a frame, so they share room for the hits of the larger ray budget.
		let ray_hits = [
			surfel_pool.as_ref().map(|_| settings.surfel_ray_budget),
			probe_volume.as_ref().map(|_| settings.probe_ray_budget),
		]
		.into_iter()
		.flatten()
		.max()
		.map(|ray_budget| RayHits::new(context, &pipeline_manager, ray_budget));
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
		Self {
			blue_noise,
			cortao_tables,
			loader,
			resource_events: Vec::new(),
			pipeline_manager,
			resource_listener: world.factory::<Resource>().listener(),
			cone_light_listener: world.factory::<ConeLight>().listener(),
			directional_light_listener: world.factory::<DirectionalLight>().listener(),
			point_light_listener: world.factory::<PointLight>().listener(),
			decal_listener: world.factory::<Decal>().listener(),
			mesh_listener: world.factory::<RenderableMesh>().listener(),
			terrain_listener: world.factory::<RenderableTerrain>().listener(),
			terrains: TerrainStreams::default(),
			terrain_changes: Vec::new(),
			terrain_requests: Vec::new(),
			environment_listener: world.factory::<Environment>().listener(),
			lightmap_listener: world.factory::<Lightmap>().listener(),
			screen_query_listener: world.factory::<crate::rendering::ScreenSceneQuery>().listener(),
			screen_queries: ScreenQueries::default(),
			screen_query_hits: world.factory(),
			ready_query_listener: world.factory::<crate::rendering::DrawReadyQuery>().listener(),
			ready_queries: ReadyQueries::default(),
			ready_answers: world.factory(),
			lightmaps: Lightmaps::default(),
			lightmap_pages: [None; MAX_LIGHTMAPS],
			fog_listener: world.factory::<crate::rendering::ExponentialHeightFog>().listener(),
			fog: None,
			pose_listener: world.channel::<UpdatePose>().listener(),
			material_parameter_listener: world.channel::<SetMaterialParameter>().listener(),
			material_parameters: MaterialParameters::new(),
			material_parameters_buffer,
			deletions_listener: world.channel::<DeleteMessage>().listener(),
			materials: Box::new([MaterialData::default(); MAX_MATERIALS]),
			materials_buffer,
			material_evaluations: Box::new([NO_EVALUATION; MAX_MATERIALS]),
			material_evaluations_buffer,
			// The default tables must reach every frame sequence too.
			materials_copies_current: [false; ghi::MAX_FRAMES_IN_FLIGHT],
			instance_records: vec![bytemuck::Zeroable::zeroed(); settings.instance_capacity.instances as usize],
			instance_kept: Vec::new(),
			instances_stale: true,
			instances_moved: false,
			refreshed_lods: HashSet::default(),
			stale_records: std::array::from_fn(|_| 0..0),
			stale_work: [true; ghi::MAX_FRAMES_IN_FLIGHT],
			instances_lod_view: None,
			mesh_work,
			skinning_pass,
			skinning_frame: SkinningFrame::default(),
			displacement_pass,
			displacement_frame: DisplacementFrame::default(),
			geometry,
			posed_uv_copies_recorded: false,
			loaded_materials: Vec::new(),
			uber_shaders: [None, None, None, None],
			uber_shaders_loading: UberVariant::ALL.map(|variant| variant.loads_in(settings.features().material_evaluation)),
			coverage_arms: PublishedArms::LOADING,
			displacement_arms: PublishedArms::LOADING,
			loaded_ies_profiles: HashMap::default(),
			resident_textures: HashMap::default(),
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
			virtual_shadow_levels: None,
			virtual_shadow_changes: 0..0,
			virtual_shadow_records: 0,
			ambient_occlusion,
			gtao,
			cortao,
			gi,
			surfel_gi,
			probe_gi,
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
			reported_surfel_gi_fallback: false,
			contact_shadow,
			reflections,
			shading_rate,
			lod,
			mesh_residencies: MeshResidencies::default(),
			recorded_sinks: SmallVec::new(),
			warned_sink_cameras: false,
			recorded_exposure: 1.0,
			surfel_exposure: 1.0,
			recorded_indirect_diffuse: None,
			reported_limits: [false; 3],
			reported_decal_overflow: false,
			reported_decal_mode: false,
			scene: VisibilityScene {
				scene_mesh_instances: StableVec::new(),
				skinning_poses: HashMap::default(),
				renderables: Default::default(),
				lights: StableVec::new(),
				light_handles: HashMap::default(),
				decals: Vec::with_capacity(MAX_DECALS),
				decal_table,
				layout: scene_layout,
				descriptor_set,
				views_buffer,
				frame_buffer,
				mesh_instances_buffer,
				lighting_data,
				render_info: Default::default(),
			},
			sink_states: Vec::new(),
		}
	}

	/* Scene changes */

	/// Applies the frame's scene edits before anything is drawn: poses, then the transforms the frame shows, then
	/// deletions.
	fn adopt_scene_updates(&mut self, transforms: &ShownTransforms) {
		// Whether anything the instances are rebuilt from changed.
		let mut changed = false;
		// Skinned instances stay in `self.deformed` and read their poses every frame in `deform_instances`, so a pose
		// update does not require rebuilding the scene's instance list.
		while let Some(message) = self.pose_listener.read() {
			self.scene.write_skinned_pose(message.handle(), message.global_matrices());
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
				self.scene.update_transform(handle, transform, |slot| {
					// A primitive added since the last rebuild has no kept slot yet, and the rebuild it waits for picks it.
					if let Some(kept) = kept.get_mut(slot) {
						kept.release();
					}
					moved = true;
				});
			}
		}
		self.instances_moved |= moved;
		let mut changes = std::mem::take(&mut self.terrain_changes);
		while let Some(message) = self.deletions_listener.read() {
			changed = true;
			let handle = message.into_handle();
			self.terrains.remove(handle, &mut changes);
			self.scene.remove_light(handle);
			self.scene.remove_decal(handle);
			// A deleted renderable also drops the material parameters set on it.
			self.remove_mesh_instance(handle);
			self.material_parameters.forget_entity(handle);
			if self.lightmaps.forget(handle) {
				self.refresh_instance_lightmaps();
			}
		}
		self.apply_terrain_changes(&mut changes, transforms);
		self.terrain_changes = changes;
		if changed {
			self.instances_changed();
		}
	}

	/// Records that something the frame's instances are rebuilt from changed, so the next frame rebuilds them. Call
	/// it wherever the scene's entities, their resources, or their materials change.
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

	/// Adds one decal where its handle is shown and requests its images, which it waits for before it draws.
	fn create_decal(&mut self, handle: Handle, decal: Decal, transforms: &ShownTransforms) {
		self.loader.request_texture(decal.albedo.clone());
		if let Some(normal) = &decal.normal {
			self.loader.request_texture(normal.clone());
		}
		self.scene.add_decal(handle, decal);
		if let Some(transform) = transforms.get(handle) {
			self.scene.update_transform(handle, transform, |_| {});
		}
	}

	/// Writes this frame's decal table from the decals whose images are resident, and returns how many it holds.
	///
	/// It warns once while more decals exist than the table holds, and once while decals exist in a mode that doesn't
	/// draw them.
	fn write_decals(&mut self, frame: &mut ghi::implementation::Frame) -> u32 {
		let decals = self.scene.decals.len();
		crate::rendering::warn_once(&mut self.reported_decal_overflow, decals > MAX_DECALS, || {
			format!(
				"Drew only the first {MAX_DECALS} of the scene's {decals} decals. The most likely cause is that the application creates decals without deleting old ones. Delete the oldest decal's handle when you create a new one, for example by keeping the last 64 handles in a ring. See {}.",
				crate::online_docs_url("use/decals#place-a-decal")
			)
		});
		let deferred = self.settings.features().material_evaluation == MaterialEvaluationMode::Deferred;
		crate::rendering::warn_once(&mut self.reported_decal_mode, decals > 0 && !deferred, || {
			format!(
				"Decals were not drawn. The most likely cause is that `{RENDER_PARAMETERS}.{MATERIAL_EVALUATION_PARAMETER}` isn't `deferred`, the only material evaluation that draws decals. Set it to `deferred` in `config.json`, then bake again. See {}.",
				crate::online_docs_url("use/decals#turn-on-deferred-material-evaluation")
			)
		});
		if !deferred {
			return 0;
		}
		let resident = &self.resident_textures;
		self.scene.write_decals(frame, |decal| {
			let albedo = *resident.get(&decal.albedo)?;
			let normal = match &decal.normal {
				Some(normal) => *resident.get(normal)?,
				None => NO_DECAL_TEXTURE,
			};
			Some((albedo, normal))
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
		let ranges = &self.geometry.ranges;
		// Nothing reads a range after its instance leaves the frame, except frames still in flight, and the backends
		// order the next owner's writes after those reads.
		let Some(materials) = self.scene.remove_renderable(handle, |range| {
			ranges
				.lock()
				.unwrap_or_else(|error| error.into_inner())
				.give_back_deformed_vertices(range);
		}) else {
			return;
		};
		self.instances_changed();
		self.material_parameters.release_entity(handle);
		if let Some(materials) = materials {
			self.readiness.remove_renderable(materials);
		}
	}

	/// Gives the scene mesh instances of every primitive in `refreshed_lods` the detail levels they hold now, after finer
	/// levels arrived or left, and has the next frame pick those entities again.
	fn refresh_entity_lods(&mut self) {
		if self.refreshed_lods.is_empty() {
			return;
		}
		// One pass over the entities serves every primitive refreshed this frame. Each refreshed entity gives up its
		// pick, so the next frame follows it like a moved one and rewrites only its record.
		let (refreshed, loader, kept) = (&self.refreshed_lods, &self.loader, &mut self.instance_kept);
		for (slot, entity) in self.scene.scene_mesh_instances.indexed_iter_mut() {
			if !refreshed.contains(&(entity.mesh, entity.primitive)) {
				continue;
			}
			if let Some(lods) = loader.primitive_lods(entity.mesh, entity.primitive as usize) {
				entity.lods = lods;
			}
			// An entity added since the last rebuild has no kept slot yet, and the rebuild it waits for picks it.
			if let Some(kept) = kept.get_mut(slot) {
				kept.release();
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
			self.scene.add_render_entity(SceneMeshInstance {
				handle,
				mesh: key,
				primitive: index as u32,
				materials,
				// Each frame names the level and the parameter block the instance reads.
				shader_mesh_instance: ShaderMeshInstance::new(model, primitive.material_index),
				bounding_sphere: primitive.bounding_sphere,
				lods,
				residency: self.mesh_residencies.slot(key, index as u32),
				lightmap: self.lightmaps.instance(handle, index as u32),
				skinning: primitive.skin.map(|skin| RenderSkin {
					skin,
					source_vertex_offset: primitive
						.skinning_source_vertex_offset
						.expect("Skinned primitive has no GPU source range. The most likely cause is that skin streams were not uploaded with the mesh resource."),
					vertex_count: primitive.skinning_vertex_count,
					skeleton_node_count: mesh.skeleton_node_count,
					bounds_min: primitive.skinning_bounds_min,
					bounds_extent: primitive.skinning_bounds_extent,
				}),
				own_vertices: OwnVertices::Unallocated,
				deformed_last_frame: false,
			});
		}
		// A renderable of a mesh that is already resident arrives with no loader event.
		self.instances_changed();
	}

	/// Starts drawing the renderable terrain `handle`, and requests its node tree when no other terrain drew it yet.
	fn create_terrain(&mut self, handle: Handle, terrain: RenderableTerrain, transforms: &ShownTransforms) {
		let mut changes = std::mem::take(&mut self.terrain_changes);
		let id = terrain.resource_id().clone();
		if self.terrains.add(handle, id.clone(), &mut changes) {
			self.loader.request_terrain(id);
		}
		self.apply_terrain_changes(&mut changes, transforms);
		self.terrain_changes = changes;
	}

	/// Selects every terrain's nodes for frame `frame` from `lod_view`'s camera, adds and removes their instances,
	/// and requests the node meshes they want.
	fn stream_terrains(&mut self, frame: u64, lod_view: Option<LodView>, transforms: &ShownTransforms) {
		let Some(lod_view) = lod_view else {
			return;
		};
		let mut changes = std::mem::take(&mut self.terrain_changes);
		let mut requests = std::mem::take(&mut self.terrain_requests);
		let loader = &self.loader;
		self.terrains.select(
			frame,
			|terrain| Some(lod_view.in_space(&model_of(terrain, transforms))),
			|source| requests.push(source),
			|key| loader.mesh(key).is_some(),
			&mut changes,
		);
		// A wanted node uses its mesh without an instance, since it may be refined or still loading.
		for source in requests.drain(..) {
			let mesh = self.loader.request_mesh(source);
			self.scene.renderables.uses.add(mesh);
		}
		self.terrain_requests = requests;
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

	/// Answers the screen scene queries the frame of `sequence` read when it last ran, which completed before this one
	/// started, then queues the queries the world created since and answers those no sink of `sinks` shows.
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

	/// Applies queued ambient occlusion, GI, surfel GI, probe GI, contact-shadow, and detail level controls before any
	/// sink records this frame's commands.
	fn apply_runtime_settings(&mut self) {
		self.lod.drain();
		self.ambient_occlusion.drain();
		self.gtao.drain();
		self.cortao.drain();
		self.gi.drain();
		self.surfel_gi.drain();
		self.probe_gi.drain();
		self.reflections.drain();
		self.shading_rate.drain();
		let features = self.settings.features();
		// A feature left out of the shaders stays off, whatever the runtime asks for.
		self.contact_shadow.drain_constrained(|mut settings| {
			settings.enabled = built_in_or_off(settings.enabled, features.contact_shadows, CONTACT_SHADOWS_ENABLED_PARAMETER);
			settings
		});
		crate::rendering::warn_once(
			&mut self.reported_surfel_gi_fallback,
			self.gi.settings().enabled && self.gi.settings().technique.traces_rays() && !self.ray_tracing,
			|| {
				let technique = match self.gi.settings().technique {
					IndirectDiffuseSource::Probes => "Probe GI",
					_ => "Surfel GI",
				};
				format!(
					"{technique} can't light frames on this device. The most likely cause is that the device doesn't trace rays: only the Metal backend does, and only when `{RENDER_PARAMETERS}.ghi.features.ray-tracing` is on. SSGI lights indirect diffuse light in its place while it is built in; run on a Mac with Apple silicon, or set `{RENDER_PARAMETERS}.ghi.features.ray-tracing` to `true` in `config.json` and restart. See {}.",
					crate::online_docs_url("use/ghi#parameters")
				)
			},
		);
	}

	/// Rebuilds the frame's instance lists from whole renderables whose dependencies are ready, and uploads skin palettes.
	///
	/// Each instance draws the detail level `lod_view` picks for it when it is resident, or the finest resident level
	/// coarser than it. Without a camera it draws the finest resident level. The levels instances want go to
	/// [`MeshResidencies`], which decides what loads next. Large scenes rebuild on several of `alley`'s lanes, with the
	/// same result as one; see [`super::geometry::instance_rebuild`].
	///
	/// With `follow`, nothing but the camera changed since the instances were rebuilt or last followed, so they are
	/// brought up to date by picking again only the ones whose pick expired; an entity that can't be followed
	/// rebuilds them all after all.
	///
	/// Returns what changed in the kept instances, which the caller copies to the frame's buffers. The instances that
	/// need finishing go to [`Self::deformed`]; next, call [`Self::deform_instances`], which every frame does.
	fn update_active_instances(&mut self, lod_view: Option<LodView>, follow: bool, alley: &mut Alley) -> Followed {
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
				Some(Admission {
					phase: instance_phase(&material.alpha_mode, material.double_sided, material.impostor),
					evaluation: match material.evaluation {
						MaterialEvaluator::Pipeline(_) => {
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
			lod_view,
			residencies: &self.mesh_residencies,
			parameters: &self.material_parameters,
			traces_rays: self.acceleration_structures.is_some(),
		};

		let lanes = rebuild_lanes(sources.entities.slots_len(), self.settings.instance_rebuild_lanes());
		let render_info = &mut self.scene.render_info;
		/// Returns the phase lists and the evaluation masks of `render_info`, in the order the rebuild fills them.
		fn outputs(
			render_info: &mut RenderInfo,
		) -> (
			[&mut Vec<super::scene::DrawnMeshInstance>; super::geometry::instance_rebuild::PHASES],
			[&mut super::layout::ActiveEvaluationMask; 2],
		) {
			let RenderInfo {
				opaque_instances,
				masked_instances,
				double_sided_instances,
				double_sided_masked_instances,
				transparent_instances,
				impostor_instances,
				opaque_evaluation_mask,
				transparent_evaluation_mask,
				..
			} = render_info;
			(
				[
					opaque_instances,
					masked_instances,
					double_sided_instances,
					double_sided_masked_instances,
					transparent_instances,
					impostor_instances,
				],
				[opaque_evaluation_mask, transparent_evaluation_mask],
			)
		}
		// Following measures each kept pick against the camera, so a frame without one rebuilds.
		if follow && lod_view.is_some() {
			let (phases, masks) = outputs(render_info);
			let followed = follow_instances(
				alley,
				&sources,
				lanes,
				InstanceOutputs {
					mesh_instances: &mut self.instance_records,
					traced: &mut self.traced_primitives,
					phases,
					masks,
					lanes: &mut self.rebuild_scratch,
					kept: &mut self.instance_kept,
				},
			);
			if !followed.outdated {
				// A picked-again instance replaces its entry, or joins the list where its slot goes.
				for picked in self.rebuild_scratch.iter().flat_map(|lane| &lane.deferred) {
					match self.deformed.binary_search_by_key(&picked.slot, |deformed| deformed.slot) {
						Ok(index) => self.deformed[index] = *picked,
						Err(index) => self.deformed.insert(index, *picked),
					}
				}
				self.mesh_residencies
					.end_frame(|key, primitives| self.loader.request_mesh_levels(key, primitives));
				return followed;
			}
		}

		render_info.clear_active_instances();
		let (phases, masks) = outputs(render_info);
		let left_out = rebuild_instances(
			alley,
			&sources,
			lanes,
			InstanceOutputs {
				mesh_instances: &mut self.instance_records,
				traced: &mut self.traced_primitives,
				phases,
				masks,
				lanes: &mut self.rebuild_scratch,
				kept: &mut self.instance_kept,
			},
		);
		self.scene.render_info.instance_slots = self.instance_kept.len() as u32;
		self.deformed.clear();
		self.deformed
			.extend(self.rebuild_scratch.iter().flat_map(|lane| &lane.deferred).copied());
		crate::rendering::warn_once(&mut self.reported_limits[2], left_out > 0, || {
			format!(
				"Visibility left {left_out} instances out of a frame. The most likely cause is that the scene shows more mesh primitives than the {capacity} instances the pipeline holds; raise `render.instances.capacity`."
			)
		});
		self.mesh_residencies
			.end_frame(|key, primitives| self.loader.request_mesh_levels(key, primitives));
		Followed {
			records: 0..self.instance_kept.len(),
			relisted: true,
			outdated: false,
		}
	}

	/// Finishes the instances in [`Self::deformed`], in slot order: gives each its parameter block, and records the
	/// skinning and displacement dispatches that move the vertices of the posed and displaced ones visible in at least
	/// one of `active_views`. Instances outside every view skip vertex deformation until they re-enter a view. Instances
	/// that only waited for their parameter block leave the list.
	///
	/// Returns the slots whose records changed, which every frame sequence's copy of the instance table takes, and the
	/// slots of the instances whose vertices moved, from the first to one past the last.
	fn deform_instances(
		&mut self,
		frame: &mut ghi::implementation::Frame,
		active_views: &[ViewFrustum],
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
		for deferred in &self.deformed {
			let slot = deferred.slot as usize;
			let entity = self
				.scene
				.scene_mesh_instances
				.get_slot_mut(slot)
				.expect("a deferred instance's entity is in the scene");
			let shader_mesh_instance = &mut mesh_data[slot];
			let before = *shader_mesh_instance;
			// Every way out of this block leaves the record finished; the comparison after it says whether it changed.
			'finish: {
				shader_mesh_instance.set_parameter_block(
					self.material_parameters
						.block(entity.handle, shader_mesh_instance.material_index()),
				);
				// An instance hidden by detail level selection draws in no view.
				if self.instance_kept[slot].is_hidden() {
					entity.deformed_last_frame = false;
					break 'finish;
				}
				let pose = entity
					.skinning
					.as_ref()
					.and_then(|_| self.scene.skinning_poses.get(&entity.handle));
				if pose.is_none() && deferred.displacement.is_none() {
					shader_mesh_instance.set_hidden(false);
					entity.deformed_last_frame = false;
					break 'finish;
				}
				let skin_binding = match (&entity.skinning, pose) {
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
						Some((skin, pose, binding))
					}
					_ => None,
				};
				// A skin whose pose cannot be bounded safely stays visible so it is never dropped.
				let visible = !active_views.is_empty()
					&& match skin_binding {
						Some((_, pose, binding)) => skinned_object_sphere(binding, pose, entity.bounding_sphere),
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
					entity.deformed_last_frame = false;
					break 'finish;
				}
				shader_mesh_instance.set_hidden(false);
				// A posed skinned instance's range holds its skin's vertices; a displaced one's the finest level's, which
				// holds the most.
				let vertex_count = match skin_binding {
					Some((skin, ..)) => skin.vertex_count,
					None => entity.lods.levels()[0].vertex_count,
				};
				// The first deformed frame takes the instance's own vertices, which every later stage reads in place of the
				// mesh's rest pose. Without room it keeps drawing the rest pose; the allocator logged why.
				if entity.own_vertices == OwnVertices::Unallocated && vertex_count > 0 {
					entity.own_vertices =
						allocate_deformed_vertices(&self.geometry.ranges, vertex_count, "a deformed instance")
							.map_or(OwnVertices::Unavailable, |range| OwnVertices::Allocated { range, uvs: 0 });
				}
				let OwnVertices::Allocated { range, uvs } = &mut entity.own_vertices else {
					entity.deformed_last_frame = false;
					break 'finish;
				};
				// Skinning and displacement write only positions and normals, so the rest UVs are copied beside them. A
				// level's vertices start with every coarser level's, so a finer level drawn later copies only the ones it adds.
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
				let previous_valid = entity.deformed_last_frame;
				let mut posed = false;
				if let Some((skin, pose, binding)) = skin_binding
					&& let Some((palette_base, kind)) =
						self.skinning_frame
							.palette(entity.handle, (entity.mesh, skin.skin), binding, pose)
				{
					self.scene.render_info.skinning_dispatches.push(SkinningDispatch {
						source_vertex_base: skin.source_vertex_offset,
						destination_vertex_base: range.start,
						palette_base,
						palette_count: binding.entries.len() as u32,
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
				// Displacement moves what skinning posed in place, or else the drawn level's rest vertices into the range.
				// An instance the displacement pass has no room for keeps its rest shape; the frame logged why.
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
							source_vertex_base: if posed { range.start } else { deferred.vertex_base },
							destination_vertex_base: range.start,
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
				entity.deformed_last_frame = posed || displaced.is_some();
				// A skinned instance's pose may move its vertices anywhere; a displaced one's stay within its bound.
				match (posed, displaced) {
					(true, _) => shader_mesh_instance.set_own_vertices(range.start, None),
					(false, Some(displacement)) => shader_mesh_instance.set_own_vertices(range.start, Some(displacement.bound)),
					(false, None) => {}
				}
				if posed || displaced.is_some() {
					moved = range_union(moved, slot..slot + 1);
				}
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
					.is_some_and(|entity| entity.skinning.is_some())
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

	/// Returns each shadowed sun's cascades, fitted to the camera frustum, by sun slot, and the view every map of
	/// `shadows` would be drawn from this frame. A sun under a virtual shadow map has no cascades.
	///
	/// `ies_scales` holds each light's IES intensity scale by light index.
	fn shadow_views(
		&self,
		sink: &Sink,
		shadows: &ShadowLightSelection<'_>,
		ies_scales: &[(f32, Option<IesProfileTexture>)],
	) -> (SunCascades, ShadowViews) {
		let cascade_suns = if shadows.virtual_suns { &[][..] } else { &shadows.suns[..] };
		let cascades: SunCascades = cascade_suns
			.iter()
			.map(|sun| {
				csm::make_cascade_frames(
					sink.view(),
					sun.direction,
					SHADOW_CASCADE_COUNT,
					self.settings.directional_shadow_map_resolution,
					self.settings.cascade_splits(),
				)
				.collect::<SmallVec<[_; SHADOW_CASCADE_COUNT]>>()
				.into_inner()
				.expect("Cascade count does not match the shadow views. The most likely cause is that make_cascade_frames was called with another cascade count.")
			})
			.collect();
		let views = ShadowViews {
			#[cfg(debug_assertions)]
			probes: self.shadow_probes(sink),
			cascades: cascades
				.iter()
				.map(|frames| {
					std::array::from_fn(|cascade| ShaderViewData {
						far: frames[cascade].slice_far,
						..ShaderViewData::from(frames[cascade].view)
					})
				})
				.collect(),
			cones: shadows
				.cones
				.iter()
				.map(|cone| {
					let scale = ies_scales[cone.index].0;
					make_cone_shadow_view(cone.light, cone.transform, SHADOW_DEFAULT_EXPOSURE_SCALE, scale).into()
				})
				.collect(),
			points: shadows
				.points
				.iter()
				.map(|point| {
					let scale = ies_scales[point.index].0;
					std::array::from_fn(|face| {
						make_point_shadow_view(point.light, point.transform, face, SHADOW_DEFAULT_EXPOSURE_SCALE, scale).into()
					})
				})
				.collect(),
		};
		(cascades, views)
	}

	/// Writes the first sink's camera to view 0, which frame-wide work follows, each sink's camera to its own view, and
	/// every shadow view: the view each map was drawn from, so a map that doesn't draw this frame is sampled as it was
	/// drawn, or this frame's view for a map that holds nothing yet. Writes nothing without a sink.
	///
	/// With receivers fitting, cascades get this frame's CPU fit instead; the cascade fit pass then puts in each
	/// cascade's drawn view, see [`super::render_pass::CascadeFitPass`]. Without it, a cascade that holds nothing gets a
	/// view no receiver falls in.
	fn write_views(
		&self,
		frame: &mut ghi::implementation::Frame,
		sinks: &[Sink],
		current: &ShadowViews,
		states: &ShadowMapStates,
	) {
		if sinks.is_empty() {
			return;
		}
		// Scene geometry rasterizes, and materials rebuild their pixels, through each sink's jittered view; see
		// `layout::CAMERA_VIEW_OFFSET`.
		let views = frame.map(self.scene.views_buffer);
		let sink_views = &mut views[CAMERA_VIEW_OFFSET..];
		for (view, sink) in sink_views.iter_mut().zip(sinks) {
			*view = ShaderViewData::from(sink.jittered_view());
		}
		// The shadow views a frame doesn't place below hold the first sink's camera.
		let first = sink_views[0];
		views[..CAMERA_VIEW_OFFSET].fill(first);
		let gpu_fit = self.settings.cascade_fitting == CascadeFitting::Receivers;
		for (slot, cascades) in current.cascades.iter().enumerate() {
			for (cascade, current) in cascades.iter().enumerate() {
				views[sun_cascade_view(slot) + cascade] = match states.cascade_view(slot, cascade) {
					_ if gpu_fit => *current,
					Some(drawn) => drawn_cascade_view(&drawn, current.far),
					None => undrawn_cascade_view(current),
				};
			}
		}
		for (position, current) in current.cones.iter().enumerate() {
			views[CONE_SHADOW_VIEW_OFFSET + position] = states.cone_view(position).unwrap_or(*current);
		}
		for (position, faces) in current.points.iter().enumerate() {
			for (face, current) in faces.iter().enumerate() {
				views[POINT_SHADOW_VIEW_OFFSET + position * POINT_SHADOW_FACE_COUNT + face] =
					states.point_face_view(position, face).unwrap_or(*current);
			}
		}
	}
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
