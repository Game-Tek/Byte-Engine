//! Loader-thread residency for all visibility resources behind a shared registry and lane pool.
//! The renderer uses only [`VisibilityLoaderClient`], keeping keys, worker state, and shader compilation internal.

#![expect(
	clippy::disallowed_types,
	reason = "Not given one owner yet; see \"Give the remaining shared state one owner\" in todo.md"
)]

mod environment;
use std::sync::{Arc, Mutex};

pub(crate) use environment::{EnvironmentMaps, load_environment_maps};
use ghi::submission::frame::Frame as _;
use resource_management::Reference;
use resource_management::asset::handler::implementations::shaders::bema::WORLD_DOMAIN;
use resource_management::asset::impostor::IMPOSTOR_DOMAIN;
use resource_management::formats::bemx;
use resource_management::resource::resource_manager::ResourceManager;
use resource_management::resources::{
	geometry::lightmap::{Lightmap as ResourceLightmap, LightmapInstance},
	geometry::mesh::Mesh,
	geometry::terrain::Terrain,
	image::{Image as ResourceImage, ImagePhotometry},
	shading::material::{AssembledShader, ValueModel, Variant as ResourceVariant},
};
use resource_management::types::AlphaMode;
use smallvec::SmallVec;
use utils::Extent;
use utils::hash::{HashMap, HashSet};

use super::geometry::lod::ResidentLods;
use super::geometry::{
	GENERATED_MESH_MATERIAL, GeometryBuffers, GeometryHandles, GeometryRanges, LodLoad, MeshData, PreparedLevels, PreparedMesh,
	PrimitiveBlock, RetiredRanges,
};
use super::layout::set_layouts;
use super::layout::shader_data::MATERIAL_EVALUATION_PUSH_CONSTANT_SIZE;
use super::layout::{MAX_BINDLESS_TEXTURES, MAX_IES_PROFILES, MAX_INSTANCE_MESHLETS, MAX_MATERIALS};
use super::materials::features::{
	COVERAGE_SHADERS, DISPLACEMENT_SHADER, IMPOSTOR_SHADERS, LIGHTING_COMPACT_SHADER, LIGHTING_LOCAL_SHADER, LIGHTING_SHADER,
	MaterialEvaluationMode, UberVariant, VIRTUAL_SHADOW_COVERAGE_SHADER,
};
use super::materials::shader_generator::{
	coverage_arm_key, decal_arm_key, displacement_arm_key, evaluation_specializations, hit_specializations, impostor_arm_key,
	uber_arm_key,
};
use crate::core::EntityHandle;
use crate::rendering::SetLayout;
use crate::rendering::pipelines::pipeline_compilation::{
	HitGroupShader, SpecializedComputePipelineRequest, specialization_entry,
};
use crate::rendering::resources::loading::UploadStagingArena;
use crate::rendering::resources::loading::{
	Event as LoaderEvent, ImageDescription, ImageUpload, LoadError, LoadPipeline, Loader, LoaderClient, LoaderLane, Priority,
};
use crate::rendering::resources::resource_loading::load_texture;
use crate::rendering::resources::resource_loading::texture::{TextureUploadLayout, load_image_streams};
use crate::rendering::scene::renderable::mesh::{MeshKey, MeshSource};
use crate::rendering::{PipelineManagerClient, PipelineRef, PipelineState};
use crate::rendering::{Query, Resource};

/// Number of prefiltered specular roughness levels stored by a baked environment.
pub(crate) const IBL_SPECULAR_LEVEL_COUNT: usize =
	resource_management::resources::image::IBL_PREFILTERED_SPECULAR_MIP_COUNT as usize;

const VISIBILITY_LANE_COUNT: usize = 12;
/// Background-eligible lanes out of [`VISIBILITY_LANE_COUNT`], reserving 2 lanes for required draw resources.
const VISIBILITY_BACKGROUND_LANE_COUNT: usize = 10;
/// Max side in texels for initial coarse texture mips before streaming full chains; see [`coarse_first_level`].
const COARSE_TEXTURE_EXTENT: u32 = 128;
const VISIBILITY_RESULT_CAPACITY: usize = 64;

/// The `VisibilityLoadKey` enum names every logical resource in the visibility pipeline's shared registry.
#[derive(Debug, Clone, PartialEq, Eq, Hash)]
pub(crate) enum VisibilityLoadKey {
	Resource(Arc<str>),
	Query(Query),
	Mesh(MeshKey),
	/// The block of a resource mesh's finer detail levels. It reloads whenever its finest level changes.
	MeshLevels(MeshKey),
	Material(String),
	Texture(String),
	/// The full mip chain of a texture that loaded its coarse mips first.
	TextureDetail(String),
	IesProfile(String),
	Environment(String),
	Lightmap(String),
	/// A terrain's node tree, without any node mesh.
	Terrain(Arc<str>),
	/// One of the uber material evaluation shaders.
	UberShader(UberVariant),
	/// Both coverage shaders and the masked raster pipelines they are the fragments of.
	CoverageShaders,
	/// The displacement shader and its pipeline.
	DisplacementShader,
	/// The deferred lighting shader and its pipeline.
	LightingShader,
	/// The report that the resource of a slot failed.
	Failed(FailedSlot),
}

/// The `FailedSlot` enum names the shader-table slot of a material or texture that can't be drawn.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub(crate) enum FailedSlot {
	Material(u32),
	/// A slot of [`TextureArray::Material`].
	Texture(u32),
}

impl std::fmt::Display for VisibilityLoadKey {
	fn fmt(&self, formatter: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
		match self {
			Self::Resource(id) => write!(formatter, "resource {id}"),
			Self::Query(query) => write!(formatter, "query {query:?}"),
			Self::Mesh(key) => write!(formatter, "mesh {key}"),
			Self::Material(id) => write!(formatter, "material {id}"),
			Self::Texture(id) => write!(formatter, "texture {id}"),
			Self::TextureDetail(id) => write!(formatter, "full mip chain of texture {id}"),
			Self::IesProfile(id) => write!(formatter, "IES profile {id}"),
			Self::Environment(id) => write!(formatter, "environment {id}"),
			Self::Lightmap(id) => write!(formatter, "lightmap {id}"),
			Self::Terrain(id) => write!(formatter, "terrain {id}"),
			Self::MeshLevels(key) => write!(formatter, "finer detail levels of mesh {key:?}"),
			Self::UberShader(variant) => write!(formatter, "uber shader {}", variant.shader()),
			Self::CoverageShaders => write!(formatter, "coverage shaders {COVERAGE_SHADERS:?}"),
			Self::DisplacementShader => write!(formatter, "displacement shader {DISPLACEMENT_SHADER}"),
			Self::LightingShader => write!(formatter, "lighting shader {LIGHTING_SHADER}"),
			Self::Failed(slot) => write!(formatter, "failed slot {slot:?}"),
		}
	}
}

/// The `VisibilityLoadRequest` enum carries owned work for every visibility resource family.
pub(crate) enum VisibilityLoadRequest {
	/// A resource of unknown class, routed to its family once its class is read.
	Resource(Arc<str>),
	/// Every resource that matches a query, each routed by the query's class.
	Query(Query),
	/// A mesh with each primitive's coarsest detail level.
	Mesh(MeshSource),
	/// Ascending primitive list replacing each primitive's finer LOD block up to its finest listed level.
	MeshLevels {
		source: MeshSource,
		primitives: Vec<LodLoad>,
	},
	Material(String),
	/// A texture, which loads only its coarse mips first when it has larger ones; see [`coarse_first_level`].
	Texture(String),
	/// The full mip chain of a texture whose coarse mips loaded first. It replaces the coarse image in the same slot.
	TextureDetail(String),
	/// A light's calibrated IES intensity profile, which loads with its full mip chain.
	IesProfile(String),
	Environment(String),
	/// A baked lightmap and its image.
	Lightmap(String),
	/// A terrain's node tree. Its node meshes load as meshes of their own.
	Terrain(Arc<str>),
	/// Uber material shader; reloads in dev builds rebake from all stored materials when an arm is missing.
	UberShader {
		variant: UberVariant,
	},
	/// Masked coverage shaders and raster pipelines; rebakes on reload like [`Self::UberShader`].
	CoverageShaders,
	/// Vertex displacement shader and compute pipeline; rebakes on reload like [`Self::UberShader`].
	DisplacementShader,
	/// Deferred lighting raster shader/pipeline (material-independent, never rebaked).
	LightingShader,
	/// Reports the slot of a material or texture whose load failed. The lane whose load fails requests it, since only
	/// the lanes know the slots.
	Failed(FailedSlot),
}

/// Masked and impostor raster pipelines (`PipelineRef` in loader, `ghi::PipelineHandle` in renderer).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) struct CoveragePipelines<P> {
	/// The visibility pass's masked pipelines, one-sided then double-sided.
	pub(crate) visibility: [P; 2],
	/// The directional shadow pass's masked pipelines, one-sided then double-sided.
	pub(crate) directional: [P; 2],
	/// The local shadow pass's masked pipelines, one-sided then double-sided.
	pub(crate) local: [P; 2],
	/// The virtual shadow map page draw's masked pipelines, one-sided then double-sided, present when VSM is enabled.
	pub(crate) virtual_shadow: Option<[P; 2]>,
	/// Impostor visibility, directional, and local shadow pipelines (always single-sided).
	pub(crate) impostor: [P; 3],
}

impl<P: Copy> CoveragePipelines<P> {
	/// Returns the pipelines with `f` applied to each, or `None` as soon as `f` returns `None` for one.
	fn try_map<Q>(self, mut f: impl FnMut(P) -> Option<Q>) -> Option<CoveragePipelines<Q>> {
		let mut pair = |[one_sided, double_sided]: [P; 2]| Some([f(one_sided)?, f(double_sided)?]);
		Some(CoveragePipelines {
			visibility: pair(self.visibility)?,
			directional: pair(self.directional)?,
			local: pair(self.local)?,
			virtual_shadow: match self.virtual_shadow {
				Some(pipelines) => Some(pair(pipelines)?),
				None => None,
			},
			impostor: [f(self.impostor[0])?, f(self.impostor[1])?, f(self.impostor[2])?],
		})
	}
}

/// Vertex-displacement metadata extracted by [`describe_material`] for per-instance deformation and bounds growth.
#[derive(Clone, Copy, Debug, PartialEq)]
pub(crate) struct MaterialDisplacement {
	/// The material's key in the displacement shader; see [`displacement_arm_key`].
	pub(crate) arm: u32,
	/// The longest offset, in meters, the material moves a vertex by, which grows its instances' bounds.
	pub(crate) bound: f32,
}

/// How a material is evaluated (`PipelineRef` in loader, `ghi::PipelineHandle` in renderer).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum MaterialEvaluator<P> {
	/// The material's own specialized evaluation pipeline.
	Pipeline(P),
	/// The material's arm key in the uber shader of its phase; see [`super::materials::shader_generator::uber_arm_key`].
	/// In the modes that assemble their evaluation shaders, a decal material's is its
	/// [`decal_arm_key`](super::materials::shader_generator::decal_arm_key) in the opaque ones.
	Arm(u32),
	/// A decal material's [`decal_arm_key`](super::materials::shader_generator::decal_arm_key) in the modes that bake a
	/// shader per material: each opaque one embeds the arm, and no stored list names the arms a shader holds.
	Embedded(u32),
}

/// Loaded material table data; published via [`VisibilityLoaderEvent::MaterialReady`] once its pipeline compiles (or immediately for uber arms).
#[derive(Clone)]
pub(crate) struct ResidentMaterial {
	pub(crate) id: String,
	pub(crate) index: u32,
	pub(crate) evaluation: MaterialEvaluator<PipelineRef>,
	pub(crate) alpha_mode: AlphaMode,
	pub(crate) double_sided: bool,
	/// Coverage or impostor arm key; see [`MaterialDescription::coverage_arm`].
	pub(crate) coverage_arm: Option<u32>,
	/// Whether the material is an `Impostor` domain material, whose instances draw in the impostor layer.
	pub(crate) impostor: bool,
	/// Whether the material is a `Decal` domain material, which decals draw with and no mesh does.
	pub(crate) decal: bool,
	/// How the material moves its vertices, when its graph displaces them.
	pub(crate) displacement: Option<MaterialDisplacement>,
	pub(crate) texture_slots: Vec<Option<u32>>,
	/// The material's dynamic parameters with their default values, in the order its program reads them.
	pub(crate) parameters: Box<[DynamicParameter]>,
	/// The hit group rays that hit the material run, when its bake built a closest-hit shader.
	pub(crate) hit_group: Option<HitGroupShader>,
	/// Triggers the opaque backdrop copy during the transparent phase when true.
	pub(crate) reads_backdrop: bool,
	/// Whether the material's graph sets `subsurface_radius`.
	pub(crate) scatters: bool,
	/// The names of the vector fields the material's graph reads, in the order its table entry holds their slots.
	pub(crate) fields: Box<[String]>,
}

/// The `DynamicParameter` struct is one value parameter of a material that the application can change at runtime.
#[derive(Clone, Debug, PartialEq)]
pub(crate) struct DynamicParameter {
	pub(crate) name: String,
	/// The value the material starts with, which also fixes the parameter's type.
	pub(crate) default: bemx::Value,
}

/// Scene-set texture arrays, each with its own slot table and fixed sampler.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub(crate) enum TextureArray {
	/// Material textures, which repeat outside their bounds.
	Material,
	/// Lights' calibrated IES intensity profiles.
	IesProfile,
}

impl TextureArray {
	/// Returns the name of the array's binding in the scene set.
	pub(crate) fn binding(self) -> &'static str {
		match self {
			Self::Material => "textures",
			Self::IesProfile => "ies_profiles",
		}
	}

	/// Returns how many slots the array has.
	fn capacity(self) -> usize {
		match self {
			Self::Material => MAX_BINDLESS_TEXTURES,
			Self::IesProfile => MAX_IES_PROFILES,
		}
	}

	/// Returns what the array holds, as load errors name it.
	fn kind(self) -> &'static str {
		match self {
			Self::Material => "texture",
			Self::IesProfile => "IES profile",
		}
	}
}

/// The `ResidentTexture` struct carries one upload-complete texture into renderer-owned descriptors.
pub(crate) struct ResidentTexture {
	pub(crate) id: String,
	pub(crate) array: TextureArray,
	pub(crate) index: u32,
	pub(crate) image: ghi::BaseImageHandle,
	pub(crate) photometry: Option<ImagePhotometry>,
}

/// Upload-complete lightmap metadata and page images bound into slots assigned by [`super::lightmaps::Lightmaps::adopt`].
pub(crate) struct ResidentLightmap {
	pub(crate) id: String,
	/// The spawn index of the level entity that holds the `lightmap` kind.
	pub(crate) holder: u32,
	pub(crate) instances: Vec<LightmapInstance>,
	/// The images of the pages, in order.
	pub(crate) pages: Vec<ghi::ImageHandle>,
}

/// The `ResidentEnvironment` struct carries upload-complete image-based lighting handles.
#[derive(Clone, Copy)]
pub(crate) struct ResidentEnvironment {
	pub(crate) irradiance_image: ghi::BaseImageHandle,
	pub(crate) specular_image: ghi::BaseImageHandle,
	pub(crate) sampler: ghi::SamplerHandle,
	/// Upward-facing illuminance in map units, used by [`crate::rendering::Environment::with_illuminance`] to scale to target lux.
	pub(crate) upward_illuminance: f32,
	/// The physical scale factor applied to samples when no requested illuminance overrides it.
	pub(crate) intensity: f32,
}

/// The `VisibilityResident` enum keeps generic loader results private to the loader boundary.
pub(crate) enum VisibilityResident {
	/// A routed resource; its family request travels as the only dependency.
	Routed,
	/// The slot of a material or texture whose load failed.
	Failed(FailedSlot),
	/// A resident mesh and the key it was requested by.
	Mesh(MeshKey, MeshData),
	/// Finer primitive LOD blocks (each `None` when geometry buffers lacked room).
	MeshLevels {
		key: MeshKey,
		primitives: Vec<LodLoad>,
	},
	Material(ResidentMaterial),
	/// An upload-complete texture whose image the render thread still interns.
	Texture {
		id: String,
		array: TextureArray,
		index: u32,
		image: ghi::implementation::DetachedImage,
		/// The resource mip that is the image's base level: 0 for the full chain.
		first_level: u32,
		photometry: Option<ImagePhotometry>,
	},
	/// An upload-complete lightmap whose image the render thread still interns.
	Lightmap {
		id: String,
		holder: u32,
		instances: Vec<LightmapInstance>,
		pages: Vec<ghi::implementation::DetachedImage>,
	},
	/// A terrain's node tree.
	Terrain {
		id: Arc<str>,
		terrain: Terrain,
	},
	/// Upload-complete image-based lighting whose images the render thread still interns.
	Environment {
		id: String,
		irradiance_image: ghi::implementation::DetachedImage,
		specular_image: ghi::implementation::DetachedImage,
		upward_illuminance: f32,
	},
	/// An uber shader, whose pipeline (and optional compact deferred variant) may still be compiling, and the arm keys it holds.
	UberShader {
		variant: UberVariant,
		keys: Box<[u32]>,
		pipeline: PipelineRef,
		compact_pipeline: Option<PipelineRef>,
	},
	/// The coverage shaders' arm keys and the masked raster pipelines, which may still be compiling.
	CoverageShaders {
		keys: Box<[u32]>,
		pipelines: CoveragePipelines<PipelineRef>,
	},
	/// The displacement shader's arm keys and its pipeline, which may still be compiling.
	DisplacementShader {
		keys: Box<[u32]>,
		pipeline: PipelineRef,
	},
	/// The deferred lighting pipelines (primary, compact primary, local, compact local), which may still be compiling.
	LightingShader {
		pipeline: PipelineRef,
		compact_pipeline: PipelineRef,
		local_pipeline: PipelineRef,
		local_compact_pipeline: PipelineRef,
	},
}

/// Identifies one of the shared assembled shaders loaded by [`VisibilityLoaderClient`].
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum AssembledShaderKind {
	Uber(UberVariant),
	Coverage,
	Displacement,
	Lighting,
}

/// Compiled pipeline payload of a shared assembled shader published via [`VisibilityLoaderEvent::AssembledShaderReady`].
pub(crate) enum CompiledAssembledShader {
	/// An uber shader compiled. It holds the arms of `keys`, in ascending order.
	Uber {
		variant: UberVariant,
		keys: Box<[u32]>,
		pipeline: ghi::PipelineHandle,
		compact_pipeline: Option<ghi::PipelineHandle>,
	},
	/// Masked/impostor raster pipelines compiled with sorted arm `keys`.
	Coverage {
		keys: Box<[u32]>,
		pipelines: CoveragePipelines<ghi::PipelineHandle>,
	},
	/// The displacement shader compiled. It holds the arms of `keys`, in ascending order.
	Displacement {
		keys: Box<[u32]>,
		pipeline: ghi::PipelineHandle,
		/// The layout of the pass's own set; see [`set_layouts::DISPLACEMENT`].
		layout: SetLayout,
	},
	/// The deferred lighting shaders compiled.
	Lighting {
		pipeline: ghi::PipelineHandle,
		compact_pipeline: ghi::PipelineHandle,
		local_pipeline: ghi::PipelineHandle,
		local_compact_pipeline: ghi::PipelineHandle,
		/// The layout of the G-buffer's set, which both pipelines take; see [`set_layouts::GBUFFER`].
		gbuffer_layout: SetLayout,
	},
}

/// The `VisibilityLoaderEvent` enum is the renderer's complete view of visibility resource loading.
pub(crate) enum VisibilityLoaderEvent {
	/// A requested mesh was baked again, so what is resident, or still loading, is out of date.
	MeshRebaked {
		key: MeshKey,
	},
	/// `key`'s mesh is resident; read it with [`VisibilityLoaderClient::mesh`].
	MeshReady {
		key: MeshKey,
	},
	/// Finer LOD load finished (read via [`VisibilityLoaderClient::primitive_lods`]; `None` blocks lacked buffer room; return `primitives` for reuse).
	MeshLevelsLoaded {
		key: MeshKey,
		primitives: Vec<LodLoad>,
	},
	/// A mesh's finer levels failed to load for a reason more room won't fix.
	MeshLevelsUnavailable {
		key: MeshKey,
		error: LoadError,
	},
	/// A mesh failed to load, so the renderables waiting for it never become resident.
	MeshUnavailable {
		key: MeshKey,
		error: LoadError,
	},
	/// A material that can be drawn, with what evaluates it: its compiled pipeline or its uber shader arm.
	MaterialReady(ResidentMaterial, MaterialEvaluator<ghi::PipelineHandle>),
	/// A shared assembled shader compiled and is ready to adopt.
	AssembledShaderReady(CompiledAssembledShader),
	/// A shared assembled shader failed to load or compile.
	AssembledShaderUnavailable {
		kind: AssembledShaderKind,
		error: LoadError,
	},
	MaterialUnavailable {
		index: u32,
	},
	/// A material or texture failed, so nothing that needs it draws unless it loads again.
	SlotFailed(FailedSlot),
	TextureReady(ResidentTexture),
	LightmapReady(ResidentLightmap),
	/// A terrain's node tree, which the terrains that draw it select nodes from.
	TerrainReady {
		id: Arc<str>,
		terrain: Terrain,
	},
	EnvironmentReady {
		id: String,
		environment: ResidentEnvironment,
	},
	Unavailable {
		resource: String,
		error: LoadError,
	},
}

/// The `VisibilityLoader` struct owns all resource loading and GPU placement for the visibility pipeline.
pub(crate) struct VisibilityLoader {
	resource_manager: EntityHandle<ResourceManager>,
	/// Proof that rebaked variants reload, letting loads read stored variants without waiting on fresh bakes.
	material_refreshes: resource_management::resource::Refreshes,
	/// Requests each material's specialized material-evaluation pipeline.
	pipeline_manager: PipelineManagerClient,
	geometry: Mutex<GeometryBuffers>,
	/// Whether meshes keep flat triangle lists for ray tracing; see [`GeometryHandles::flat_triangle_indices`].
	flat_triangles: bool,
	/// Whether prepared meshes fill the meshlet vertex stream, which the geometry capacity decides.
	meshlet_vertices: bool,
	/// Whether a material without a closest-hit shader was reported while the pipeline traces rays.
	reported_missing_hit_shader: std::sync::atomic::AtomicBool,
	material_slots: Mutex<HashMap<String, u32>>,
	/// The slot of each resident texture, by texture ID, in each array of [`TextureArray`] order.
	texture_slots: [Mutex<HashMap<String, u32>>; 2],
	/// How the project evaluates materials, which decides what a material load requests.
	material_evaluation: MaterialEvaluationMode,
	/// Whether virtual shadow maps are enabled, which decides whether to load the masked virtual shadow coverage shader.
	virtual_shadows: bool,
}

/// The `VisibilityLoaderClient` struct hides the generic loading protocol from the visibility renderer.
pub(crate) struct VisibilityLoaderClient {
	client: LoaderClient<VisibilityLoader>,
	pipeline_manager: PipelineManagerClient,
	/// Resident meshes holding coarsest LODs, read via [`Self::mesh`].
	meshes: HashMap<MeshKey, MeshData>,
	/// Each resident resource mesh's source, which its detail levels load from.
	mesh_sources: HashMap<MeshKey, MeshSource>,
	/// The finer detail levels of primitives some instance wanted, by mesh and primitive index, in ranges of their own.
	refined: HashMap<(MeshKey, u32), PrimitiveBlock>,
	/// The free space of the geometry streams, which released meshes return to.
	geometry_ranges: Arc<Mutex<GeometryRanges>>,
	/// Released meshes' ranges that frames in flight may still read.
	retired_ranges: RetiredRanges,
	/// The first frame that has not started yet, which is the first that cannot draw a mesh released now.
	next_frame: u64,
	/// The image in each texture array slot, with the resource mip that is its base level.
	texture_images: HashMap<(TextureArray, u32), (ghi::ImageHandle, u32)>,
	/// Images finer ones replaced in their slots this frame, deleted once the slots name their replacements.
	replaced_images: Vec<ghi::ImageHandle>,
	environments: HashMap<String, ResidentEnvironment>,
	materials: HashMap<u32, MaterialPublication>,
	/// Each variant's latest uber shader, in the order of [`UberVariant::ALL`], until its pipeline(s) compile.
	uber_shaders: [CompilingShader<Box<[u32]>, (PipelineRef, Option<PipelineRef>)>; 4],
	/// The latest coverage shaders' keys and masked pipelines, until every pipeline compiles.
	coverage_shaders: CompilingShader<Box<[u32]>, CoveragePipelines<PipelineRef>>,
	/// The latest displacement shader, until its pipeline compiles.
	displacement_shader: CompilingShader<Box<[u32]>, PipelineRef>,
	/// The deferred lighting pipelines (full, compact, local full, local compact), until all compile.
	lighting_shader: CompilingShader<(), [PipelineRef; 4]>,
	/// Reports rebaked material variants, so their materials load again.
	resource_updates: resource_management::resource::ResourceUpdateListener,
	/// Variants rebaked mid-load so they reload once resident (avoiding stale stored data).
	rebaked_while_loading: HashSet<String>,
	/// Samples environment maps across their prefiltered roughness levels, and the one-level fallback environment.
	pub(super) environment_sampler: ghi::SamplerHandle,
}

/// The `MaterialPublication` struct tracks the last compilation state reported to the renderer.
struct MaterialPublication {
	material: ResidentMaterial,
	published: Option<PipelineState>,
}

/// Returns or assigns a stable shader-table slot for `id`, failing once `limit` slots exist.
pub(crate) fn assign_slot(slots: &mut HashMap<String, u32>, id: &str, limit: usize, kind: &str) -> Option<u32> {
	if let Some(index) = slots.get(id) {
		return Some(*index);
	}
	if slots.len() >= limit {
		log::error!(
			"Visibility {kind} limit exceeded. The most likely cause is that the scene created more {kind} variants than the visibility pipeline supports."
		);
		return None;
	}
	let index = slots.len() as u32;
	slots.insert(id.to_string(), index);
	Some(index)
}

/// The `TextureMips` enum chooses which mips one texture load uploads.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum TextureMips {
	/// The coarse mips alone when the image has larger ones, and its full chain later; see [`coarse_first_level`].
	CoarseFirst,
	/// Every mip at once.
	Full,
}

/// First mip level with max dimension <= [`COARSE_TEXTURE_EXTENT`], or `0` if already small or chain ends earlier.
pub(super) fn coarse_first_level(extent: [u32; 3], mip_count: u32) -> u32 {
	let largest = extent[0].max(extent[1]);
	(0..mip_count)
		.find(|&level| largest.checked_shr(level).unwrap_or(0) <= COARSE_TEXTURE_EXTENT)
		.unwrap_or(0)
}

/// Default repeating anisotropic (4x) material sampler to keep grazing angles sharp.
pub(crate) fn material_sampler() -> ghi::resources::sampler::Builder {
	ghi::resources::sampler::Builder::new()
		.addressing_mode(ghi::SamplerAddressingModes::Repeat)
		.anisotropy(4.0)
}

/// Returns whether an image can safely provide the normalized Type C IES intensity-map contract.
fn photometric_profile_metadata_is_valid(image: &ResourceImage, photometry: &ImagePhotometry) -> bool {
	image.format == resource_management::types::Formats::R16F
		&& image.gamma == resource_management::types::Gamma::Linear
		&& image.extent[2] == 0
		&& image.mip_count == 1
		&& photometry.intensity_scale_candela.is_finite()
		&& photometry.intensity_scale_candela > 0.0
}

impl VisibilityLoaderClient {
	/// Requests one resource, or every query match, and loads each as whichever family its stored class names.
	pub(crate) fn request_resource(&mut self, resource: Resource) {
		self.client.request(match resource {
			Resource::Id(id) => VisibilityLoadRequest::Resource(id),
			Resource::Query(query) => VisibilityLoadRequest::Query(query),
		});
	}

	/// Requests one mesh and returns its key. Read it with [`Self::mesh`], which returns it once it is resident.
	pub(crate) fn request_mesh(&mut self, source: MeshSource) -> MeshKey {
		let key = source.key();
		if !matches!(source, MeshSource::Generated(_)) {
			self.mesh_sources.entry(key).or_insert_with(|| source.clone());
		}
		self.client.request(VisibilityLoadRequest::Mesh(source));
		key
	}

	/// Returns where `key`'s mesh loads from, once something requested it and until it's released. A generated mesh
	/// has none.
	pub(crate) fn mesh_source(&self, key: MeshKey) -> Option<&MeshSource> {
		self.mesh_sources.get(&key)
	}

	/// Returns `key`'s mesh when it is resident.
	pub(crate) fn mesh(&self, key: MeshKey) -> Option<&MeshData> {
		self.meshes.get(&key)
	}

	/// Retires `key`'s mesh and finer LOD geometry once in-flight frames finish; caller must ensure no active renderables or LOD loads remain.
	pub(crate) fn release_mesh(&mut self, key: MeshKey) {
		let Some(mesh) = self.meshes.remove(&key) else {
			return;
		};
		// The next request names the source again, so a released mesh keeps nothing of it.
		self.mesh_sources.remove(&key);
		self.retired_ranges.retire(mesh.ranges.clone(), self.next_frame);
		for primitive in 0..mesh.primitives.len() as u32 {
			if let Some(block) = self.refined.remove(&(key, primitive)) {
				self.retired_ranges.retire(block.ranges, self.next_frame);
			}
		}
		self.client.forget(VisibilityLoadKey::Mesh(key));
	}

	/// Requests finer LODs for `primitives` of resident resource mesh `key` (arrives as [`VisibilityLoaderEvent::MeshLevelsLoaded`]); returns `false` if unavailable.
	pub(crate) fn request_mesh_levels(&mut self, key: MeshKey, mut primitives: Vec<LodLoad>) -> bool {
		let (Some(source), Some(mesh)) = (self.mesh_sources.get(&key), self.meshes.get(&key)) else {
			return false;
		};
		// The base block never moves while the mesh is resident, so the finer levels can link to its records.
		for levels in &mut primitives {
			if let Some(coarsest) = mesh
				.primitives
				.get(levels.primitive as usize)
				.and_then(|primitive| primitive.lods.levels().last())
			{
				levels.coarsest = coarsest.level;
			}
		}
		// A reload, because each load replaces the finer levels the previous one left resident.
		self.client.reload(VisibilityLoadRequest::MeshLevels {
			source: source.clone(),
			primitives,
		});
		true
	}

	/// Retires finer LODs of `(key, primitive)`, keeping coarsest; refresh instances from [`Self::primitive_lods`] before drawing.
	pub(crate) fn release_mesh_levels(&mut self, key: MeshKey, primitive: u32) {
		if let Some(block) = self.refined.remove(&(key, primitive)) {
			self.retired_ranges.retire(block.ranges, self.next_frame);
		}
	}

	/// Returns the detail level table of one primitive of a resident mesh, with every level it holds marked resident.
	pub(crate) fn primitive_lods(&self, key: MeshKey, primitive: usize) -> Option<ResidentLods> {
		let mut lods = self.meshes.get(&key)?.primitives.get(primitive)?.lods;
		if let Some(block) = self.refined.get(&(key, primitive as u32)) {
			lods.overlay(&block.lods);
		}
		Some(lods)
	}

	/// Requests the material variant `id` without a mesh that uses it, as a decal does. It arrives as
	/// [`VisibilityLoaderEvent::MaterialReady`].
	pub(crate) fn request_material(&mut self, id: String) {
		self.client.request(VisibilityLoadRequest::Material(id));
	}

	/// Requests a light's IES profile into [`TextureArray::IesProfile`] ([`VisibilityLoaderEvent::TextureReady`]).
	pub(crate) fn request_ies_profile(&mut self, id: String) {
		self.client.request(VisibilityLoadRequest::IesProfile(id));
	}

	/// Requests uber shader `variant` (arrives as [`VisibilityLoaderEvent::AssembledShaderReady`]).
	pub(crate) fn request_uber_shader(&mut self, variant: UberVariant) {
		self.client.request(VisibilityLoadRequest::UberShader { variant });
	}

	/// Requests coverage and impostor shaders (arrives as [`VisibilityLoaderEvent::AssembledShaderReady`]).
	pub(crate) fn request_coverage_shaders(&mut self) {
		self.client.request(VisibilityLoadRequest::CoverageShaders);
	}

	/// Rebakes coverage shaders from all stored materials when a new masked arm arrives (dev builds).
	#[cfg(debug_assertions)]
	pub(crate) fn rebake_coverage_shaders(&mut self) {
		self.client.reload(VisibilityLoadRequest::CoverageShaders);
	}

	/// Requests the displacement shader (arrives as [`VisibilityLoaderEvent::AssembledShaderReady`]).
	pub(crate) fn request_displacement_shader(&mut self) {
		self.client.request(VisibilityLoadRequest::DisplacementShader);
	}

	/// Requests the deferred lighting shaders (arrives as [`VisibilityLoaderEvent::AssembledShaderReady`]).
	pub(crate) fn request_lighting_shader(&mut self) {
		self.client.request(VisibilityLoadRequest::LightingShader);
	}

	/// Rebakes the displacement shader when a new displacing arm arrives (dev builds).
	#[cfg(debug_assertions)]
	pub(crate) fn rebake_displacement_shader(&mut self) {
		self.client.reload(VisibilityLoadRequest::DisplacementShader);
	}

	/// Rebakes uber shader `variant` when a new material arm arrives (dev builds).
	#[cfg(debug_assertions)]
	pub(crate) fn rebake_uber_shader(&mut self, variant: UberVariant) {
		self.client.reload(VisibilityLoadRequest::UberShader { variant });
	}

	/// Requests a terrain's node tree. It arrives as a [`VisibilityLoaderEvent::TerrainReady`].
	pub(crate) fn request_terrain(&mut self, id: Arc<str>) {
		self.client.request(VisibilityLoadRequest::Terrain(id));
	}

	/// Requests one baked lightmap and its pages. It arrives as a [`VisibilityLoaderEvent::LightmapReady`].
	pub(crate) fn request_lightmap(&mut self, id: String) {
		// A lightmap the world names again after it was replaced or removed gave its slots away, so it loads again.
		self.client.reload(VisibilityLoadRequest::Lightmap(id));
	}

	/// Requests one environment and reports whether it was already resident.
	pub(crate) fn request_environment(&mut self, id: String) -> Option<ResidentEnvironment> {
		let resident = self.environments.get(&id).copied();
		self.client.request(VisibilityLoadRequest::Environment(id));
		resident
	}

	/// Interns a loaded texture image if finer than the slot's current mip (`first_level`), queuing replaced images for [`Self::delete_replaced_images`].
	fn adopt_texture_image(
		&mut self,
		frame: &mut ghi::implementation::Frame,
		array: TextureArray,
		index: u32,
		first_level: u32,
		image: ghi::implementation::DetachedImage,
	) -> Option<ghi::ImageHandle> {
		if self
			.texture_images
			.get(&(array, index))
			.is_some_and(|&(_, resident_first_level)| resident_first_level < first_level)
		{
			return None;
		}
		let image = frame.intern_image(image);
		if let Some((replaced, _)) = self.texture_images.insert((array, index), (image, first_level)) {
			self.replaced_images.push(replaced);
		}
		Some(image)
	}

	/// Deletes replaced texture images after descriptor rewrites so no bound image is deleted while referenced.
	pub(crate) fn delete_replaced_images(&mut self, frame: &mut ghi::implementation::Frame) {
		for image in self.replaced_images.drain(..) {
			frame.delete_image(image);
		}
	}

	/// Reports whether any assembled shader or per-material pipeline is still waiting to finish publishing.
	pub(crate) fn has_pending_publications(&self) -> bool {
		self.uber_shaders.iter().any(|slot| slot.pending.is_some())
			|| self.coverage_shaders.pending.is_some()
			|| self.displacement_shader.pending.is_some()
			|| self.lighting_shader.pending.is_some()
			|| self.materials.values().any(|entry| {
				entry.published.is_none() && matches!(entry.material.evaluation, MaterialEvaluator::Pipeline(_))
			})
	}

	/// Polls loader/pipeline completions, interns images, reclaims completed geometry ranges, and appends to `events`.
	/// Returns whether any loader or shader completion was observed.
	pub(crate) fn update(&mut self, frame: &mut ghi::implementation::Frame, events: &mut Vec<VisibilityLoaderEvent>) -> bool {
		// `frame` started after the fence of the frame that last used its resources, so older frames finished.
		let frame_index = frame.key().frame_index();
		self.retired_ranges.give_back_completed(frame_index, &self.geometry_ranges);
		self.next_frame = frame_index + 1;
		let before_events = events.len();
		self.follow_rebakes(events);
		let mut polled_any = false;

		while let Some(event) = self.client.poll() {
			polled_any = true;
			events.push(match event {
				LoaderEvent::Ready { resident, .. } => match resident {
					VisibilityResident::Routed => continue,
					VisibilityResident::Failed(slot) => VisibilityLoaderEvent::SlotFailed(slot),
					VisibilityResident::Mesh(key, mesh) => {
						self.meshes.insert(key, mesh);
						VisibilityLoaderEvent::MeshReady { key }
					}
					VisibilityResident::MeshLevels { key, primitives } => {
						for levels in &primitives {
							// The new block holds every level its primitive draws from now on, so the old one retires.
							if let Some(block) = &levels.block
								&& let Some(previous) = self.refined.insert((key, levels.primitive), block.clone())
							{
								self.retired_ranges.retire(previous.ranges, self.next_frame);
							}
						}
						VisibilityLoaderEvent::MeshLevelsLoaded { key, primitives }
					}
					VisibilityResident::Material(material) => {
						// Uber materials have no per-material pipeline to wait on; keep listed so rebakes still reload them.
						let ready = match material.evaluation {
							MaterialEvaluator::Arm(key) => Some(MaterialEvaluator::Arm(key)),
							MaterialEvaluator::Embedded(key) => Some(MaterialEvaluator::Embedded(key)),
							MaterialEvaluator::Pipeline(_) => None,
						}
						.map(|evaluation| VisibilityLoaderEvent::MaterialReady(material.clone(), evaluation));
						if self.rebaked_while_loading.remove(&material.id) {
							self.client.reload(VisibilityLoadRequest::Material(material.id.clone()));
						}
						self.materials.insert(
							material.index,
							MaterialPublication {
								material,
								published: None,
							},
						);
						let Some(ready) = ready else {
							continue;
						};
						ready
					}
					VisibilityResident::UberShader {
						variant,
						keys,
						pipeline,
						compact_pipeline,
					} => {
						self.uber_shaders[variant.index()].pending = Some((keys, (pipeline, compact_pipeline)));
						continue;
					}
					VisibilityResident::CoverageShaders { keys, pipelines } => {
						self.coverage_shaders.pending = Some((keys, pipelines));
						continue;
					}
					VisibilityResident::DisplacementShader { keys, pipeline } => {
						self.displacement_shader.pending = Some((keys, pipeline));
						continue;
					}
					VisibilityResident::LightingShader {
						pipeline,
						compact_pipeline,
						local_pipeline,
						local_compact_pipeline,
					} => {
						self.lighting_shader.pending = Some(((), [pipeline, compact_pipeline, local_pipeline, local_compact_pipeline]));
						continue;
					}
					VisibilityResident::Texture {
						id,
						array,
						index,
						image,
						first_level,
						photometry,
					} => {
						let Some(image) = self.adopt_texture_image(frame, array, index, first_level, image) else {
							continue;
						};
						VisibilityLoaderEvent::TextureReady(ResidentTexture {
							id,
							array,
							index,
							image: image.into(),
							photometry,
						})
					}
					VisibilityResident::Lightmap {
						id,
						holder,
						instances,
						pages,
					} => VisibilityLoaderEvent::LightmapReady(ResidentLightmap {
						id,
						holder,
						instances,
						pages: pages.into_iter().map(|page| frame.intern_image(page)).collect(),
					}),
					VisibilityResident::Terrain { id, terrain } => VisibilityLoaderEvent::TerrainReady { id, terrain },
					VisibilityResident::Environment {
						id,
						irradiance_image,
						specular_image,
						upward_illuminance,
					} => {
						let resident = ResidentEnvironment {
							irradiance_image: frame.intern_image(irradiance_image).into(),
							specular_image: frame.intern_image(specular_image).into(),
							sampler: self.environment_sampler,
							upward_illuminance,
							intensity: 1.0,
						};
						self.environments.insert(id.clone(), resident);
						VisibilityLoaderEvent::EnvironmentReady {
							id,
							environment: resident,
						}
					}
				},
				LoaderEvent::Failed { key, error } => match key {
					VisibilityLoadKey::UberShader(variant) => VisibilityLoaderEvent::AssembledShaderUnavailable {
						kind: AssembledShaderKind::Uber(variant),
						error,
					},
					VisibilityLoadKey::CoverageShaders => VisibilityLoaderEvent::AssembledShaderUnavailable {
						kind: AssembledShaderKind::Coverage,
						error,
					},
					VisibilityLoadKey::DisplacementShader => VisibilityLoaderEvent::AssembledShaderUnavailable {
						kind: AssembledShaderKind::Displacement,
						error,
					},
					VisibilityLoadKey::LightingShader => VisibilityLoaderEvent::AssembledShaderUnavailable {
						kind: AssembledShaderKind::Lighting,
						error,
					},
					VisibilityLoadKey::MeshLevels(key) => VisibilityLoaderEvent::MeshLevelsUnavailable { key, error },
					VisibilityLoadKey::Mesh(key) => VisibilityLoaderEvent::MeshUnavailable { key, error },
					key => VisibilityLoaderEvent::Unavailable {
						resource: key.to_string(),
						error,
					},
				},
			});
		}

		// Poll all pending pipelines under one read lock, visiting each material once.
		let pipelines = self.pipeline_manager.compute_pipelines();
		for (variant, slot) in UberVariant::ALL.into_iter().zip(&mut self.uber_shaders) {
			if let Some(event) = poll_assembled_shader(
				&mut self.client,
				slot,
				AssembledShaderKind::Uber(variant),
				|pipeline| pipelines.state(pipeline),
				|keys, _, (pipeline, compact_pipeline)| CompiledAssembledShader::Uber {
					variant,
					keys,
					pipeline,
					compact_pipeline,
				},
				"Its pipeline failed to compile. The most likely cause is a material whose surface code the platform compiler rejects. Check the shader compilation errors logged above, fix that material, and bake again.",
			) {
				events.push(event);
			}
		}
		if let Some(event) = poll_assembled_shader(
			&mut self.client,
			&mut self.displacement_shader,
			AssembledShaderKind::Displacement,
			|pipeline| pipelines.state(pipeline),
			|keys, pipeline_ref, pipeline| {
				CompiledAssembledShader::Displacement {
				keys,
				pipeline,
				layout: pipelines
					.layout(pipeline_ref, set_layouts::DISPLACEMENT)
					.expect("Expected the displacement pipeline to take the `DisplacementVertices` layer. The most likely cause is that the shader the bake assembles no longer lists it in `main`."),
			}
			},
			"Its pipeline failed to compile. The most likely cause is a material whose displacement code the platform compiler rejects. Check the shader compilation errors logged above, fix that material, and bake again.",
		) {
			events.push(event);
		}
		if let Some(event) = poll_assembled_shader(
			&mut self.client,
			&mut self.lighting_shader,
			AssembledShaderKind::Lighting,
			|pipeline| pipelines.state(pipeline),
			|(), [primary, _, _, _], [pipeline, compact_pipeline, local_pipeline, local_compact_pipeline]| {
				CompiledAssembledShader::Lighting {
					pipeline,
					compact_pipeline,
					local_pipeline,
					local_compact_pipeline,
					gbuffer_layout: pipelines
						.layout(primary, set_layouts::GBUFFER)
						.expect("Expected the deferred lighting pipeline to take the `GBuffer` layer. The most likely cause is that the shader the bake assembles no longer lists it in `main`."),
				}
			},
			"Its pipeline failed to compile. The most likely cause is a lighting feature whose code the platform compiler rejects. Check the shader compilation errors logged above, fix that feature's lighting code, and bake again.",
		) {
			events.push(event);
		}
		if let Some(event) = poll_assembled_shader(
			&mut self.client,
			&mut self.coverage_shaders,
			AssembledShaderKind::Coverage,
			|pipeline| pipelines.state(pipeline),
			|keys, _, pipelines| CompiledAssembledShader::Coverage { keys, pipelines },
			"A masked raster pipeline failed to compile. The most likely cause is a masked material whose opacity code the platform compiler rejects. Check the shader compilation errors logged above, fix that material, and bake again.",
		) {
			events.push(event);
		}
		for publication in self.materials.values_mut() {
			let MaterialEvaluator::Pipeline(pipeline) = publication.material.evaluation else {
				continue;
			};
			let state = pipelines.state(pipeline);
			if publication.published == Some(state) {
				continue;
			}
			let was_ready = matches!(publication.published, Some(PipelineState::Ready(_)));
			publication.published = Some(state);
			match state {
				PipelineState::Pending if !was_ready => {}
				PipelineState::Ready(pipeline) => events.push(VisibilityLoaderEvent::MaterialReady(
					publication.material.clone(),
					MaterialEvaluator::Pipeline(pipeline),
				)),
				PipelineState::Pending | PipelineState::Failed => {
					let index = publication.material.index;
					events.push(VisibilityLoaderEvent::MaterialUnavailable { index });
					if state == PipelineState::Failed {
						events.push(VisibilityLoaderEvent::SlotFailed(FailedSlot::Material(index)));
					}
				}
			}
		}
		polled_any || events.len() > before_events
	}

	/// Reloads resident materials whose variants were rebaked, flags in-flight loads to reload once resident, and
	/// reports rebaked meshes, whose instances the caller must take away first.
	fn follow_rebakes(&mut self, events: &mut Vec<VisibilityLoaderEvent>) {
		while let Some(update) = self.resource_updates.read() {
			if update.class() == "Mesh" {
				let key = MeshSource::Resource(update.id().into()).key();
				if self.mesh_sources.contains_key(&key) {
					events.push(VisibilityLoaderEvent::MeshRebaked { key });
				}
				continue;
			}
			if update.class() != "Variant" {
				continue;
			}
			if self
				.materials
				.values()
				.any(|publication| publication.material.id == update.id())
			{
				self.client.reload(VisibilityLoadRequest::Material(update.id().to_string()));
			} else {
				self.rebaked_while_loading.insert(update.id().to_string());
			}
		}
	}
}

/// A fixed set of [`PipelineRef`]s that resolves together once every pipeline compiles or any fails.
trait PipelineGroup: Copy {
	type Ready;

	fn try_resolve(self, state: &mut impl FnMut(PipelineRef) -> PipelineState) -> Result<Option<Self::Ready>, ()>;
}

impl PipelineGroup for PipelineRef {
	type Ready = ghi::PipelineHandle;

	fn try_resolve(self, state: &mut impl FnMut(PipelineRef) -> PipelineState) -> Result<Option<Self::Ready>, ()> {
		match state(self) {
			PipelineState::Ready(handle) => Ok(Some(handle)),
			PipelineState::Pending => Ok(None),
			PipelineState::Failed => Err(()),
		}
	}
}

impl<const N: usize> PipelineGroup for [PipelineRef; N] {
	type Ready = [ghi::PipelineHandle; N];

	fn try_resolve(self, state: &mut impl FnMut(PipelineRef) -> PipelineState) -> Result<Option<Self::Ready>, ()> {
		let mut handles = [None; N];
		for (slot, pipeline) in handles.iter_mut().zip(self) {
			match state(pipeline) {
				PipelineState::Ready(handle) => *slot = Some(handle),
				PipelineState::Pending => return Ok(None),
				PipelineState::Failed => return Err(()),
			}
		}
		Ok(Some(handles.map(Option::unwrap)))
	}
}

impl<A: PipelineGroup, B: PipelineGroup> PipelineGroup for (A, Option<B>) {
	type Ready = (A::Ready, Option<B::Ready>);

	fn try_resolve(self, state: &mut impl FnMut(PipelineRef) -> PipelineState) -> Result<Option<Self::Ready>, ()> {
		let Some(primary) = self.0.try_resolve(state)? else {
			return Ok(None);
		};
		let secondary = match self.1 {
			Some(secondary) => match secondary.try_resolve(state)? {
				Some(handle) => Some(handle),
				None => return Ok(None),
			},
			None => None,
		};
		Ok(Some((primary, secondary)))
	}
}

impl PipelineGroup for CoveragePipelines<PipelineRef> {
	type Ready = CoveragePipelines<ghi::PipelineHandle>;

	fn try_resolve(self, state: &mut impl FnMut(PipelineRef) -> PipelineState) -> Result<Option<Self::Ready>, ()> {
		let mut failed = false;
		let ready = self.try_map(|pipeline| match state(pipeline) {
			PipelineState::Ready(handle) => Some(handle),
			PipelineState::Pending => None,
			PipelineState::Failed => {
				failed = true;
				None
			}
		});
		if failed { Err(()) } else { Ok(ready) }
	}
}

/// The `CompilingShader` struct holds the latest loaded assembled shader until its pipelines compile, and remembers the
/// pipelines that failed last, to tell a shader that was replaced meanwhile from one that can't compile.
struct CompilingShader<M, P> {
	/// The shader's keys and pipelines, while they compile.
	pending: Option<(M, P)>,
	/// The pipelines that failed, once the shader was loaded again because of it.
	failed: Option<P>,
}

impl<M, P> Default for CompilingShader<M, P> {
	fn default() -> Self {
		Self {
			pending: None,
			failed: None,
		}
	}
}

/// Polls one compiling assembled shader and consumes it once all its pipelines resolve or any fails.
///
/// A bake stores an assembled shader's code under an ID of its content and removes the code it replaces. So when a new
/// material bakes the shader again right after it loaded, its pipelines find no code. A failure therefore loads the
/// shader again, and is reported once the same pipelines fail twice.
fn poll_assembled_shader<M, P: PipelineGroup + PartialEq>(
	client: &mut LoaderClient<VisibilityLoader>,
	shader: &mut CompilingShader<M, P>,
	kind: AssembledShaderKind,
	mut state: impl FnMut(PipelineRef) -> PipelineState,
	ready: impl FnOnce(M, P, P::Ready) -> CompiledAssembledShader,
	error_message: &str,
) -> Option<VisibilityLoaderEvent> {
	let &(_, pipelines) = shader.pending.as_ref()?;
	match pipelines.try_resolve(&mut state) {
		Ok(None) => None,
		Ok(Some(resolved)) => {
			let (meta, pipelines) = shader.pending.take()?;
			shader.failed = None;
			Some(VisibilityLoaderEvent::AssembledShaderReady(ready(meta, pipelines, resolved)))
		}
		Err(()) => {
			shader.pending = None;
			if shader.failed.replace(pipelines) != Some(pipelines) {
				client.reload(match kind {
					AssembledShaderKind::Uber(variant) => VisibilityLoadRequest::UberShader { variant },
					AssembledShaderKind::Coverage => VisibilityLoadRequest::CoverageShaders,
					AssembledShaderKind::Displacement => VisibilityLoadRequest::DisplacementShader,
					AssembledShaderKind::Lighting => VisibilityLoadRequest::LightingShader,
				});
				return None;
			}
			Some(VisibilityLoaderEvent::AssembledShaderUnavailable {
				kind,
				error: LoadError(error_message.to_string()),
			})
		}
	}
}

/// Spawns the visibility loader client and lane pool, importing `geometry` streams for worker uploads.
pub(crate) fn spawn(
	loader: &mut Loader,
	render: &mut ghi::implementation::Context,
	resource_manager: EntityHandle<ResourceManager>,
	geometry: &GeometryHandles,
	pipeline_manager: PipelineManagerClient,
	material_evaluation: MaterialEvaluationMode,
	virtual_shadows: bool,
) -> (VisibilityLoaderClient, Vec<LoaderLane<VisibilityLoader>>) {
	use ghi::context::ContextCreate as _;

	let resource_updates = resource_manager.resource_updates();
	let visibility_loader = VisibilityLoader {
		resource_manager,
		material_refreshes: resource_updates.refreshes(),
		pipeline_manager: pipeline_manager.clone(),
		geometry: Mutex::new(GeometryBuffers::import(geometry, render, loader)),
		flat_triangles: geometry.flat_triangle_indices.is_some(),
		meshlet_vertices: geometry.capacity.meshlet_vertices,
		reported_missing_hit_shader: std::sync::atomic::AtomicBool::new(false),
		material_slots: Mutex::new(HashMap::default()),
		texture_slots: std::array::from_fn(|_| Mutex::new(HashMap::default())),
		material_evaluation,
		virtual_shadows,
	};
	let (client, lanes) = loader.spawn(
		visibility_loader,
		VISIBILITY_LANE_COUNT,
		VISIBILITY_BACKGROUND_LANE_COUNT,
		VISIBILITY_RESULT_CAPACITY,
	);
	(
		VisibilityLoaderClient {
			client,
			pipeline_manager,
			meshes: HashMap::default(),
			mesh_sources: HashMap::default(),
			refined: HashMap::default(),
			geometry_ranges: geometry.ranges.clone(),
			retired_ranges: RetiredRanges::default(),
			next_frame: 0,
			texture_images: HashMap::default(),
			replaced_images: Vec::new(),
			environments: HashMap::default(),
			materials: HashMap::default(),
			uber_shaders: Default::default(),
			coverage_shaders: Default::default(),
			displacement_shader: Default::default(),
			lighting_shader: Default::default(),
			resource_updates,
			rebaked_while_loading: HashSet::default(),
			environment_sampler: render.build_sampler(material_sampler().max_lod((IBL_SPECULAR_LEVEL_COUNT - 1) as f32)),
		},
		lanes,
	)
}

impl VisibilityLoader {
	/// Reads the stored class of `id` and forwards it as the matching family request.
	async fn load_resource(&self, id: Arc<str>, lane: &LoaderLane<Self>) -> Result<VisibilityResident, LoadError> {
		let class = self.resource_manager.class(&id).await.map_err(|error| {
			LoadError(format!(
				"Visibility resource request failed for {id}. The most likely cause is that the resource id is missing or the asset database is not loaded. Request error: {error}"
			))
		})?;
		lane.request(if class == "Mesh" {
			VisibilityLoadRequest::Mesh(MeshSource::Resource(id))
		} else {
			self.route(id.to_string(), &class).await?
		});
		Ok(VisibilityResident::Routed)
	}

	/// Runs `query` and forwards every match as the request for the query's class.
	async fn load_query(&self, query: Query, lane: &LoaderLane<Self>) -> Result<VisibilityResident, LoadError> {
		if query.class == "Mesh" {
			return Err(LoadError(
				"Visibility cannot load mesh query results. The most likely cause is that mesh sources only accept static resource ids."
					.to_string(),
			));
		}
		let class = query.class.clone();
		let ids = self.resource_manager.query_ids(query).await.map_err(|error| {
			LoadError(format!(
				"Visibility query for {class} resources failed. The most likely cause is that the asset database is not loaded. Query error: {error:?}"
			))
		})?;
		for id in ids.items {
			// One unroutable match must not discard the rest of the query.
			match self.route(id, &class).await {
				Ok(request) => lane.request(request),
				Err(error) => log::warn!("{error}"),
			}
		}
		Ok(VisibilityResident::Routed)
	}

	/// Maps an owned resource ID of a known non-mesh class to its family request.
	async fn route(&self, id: String, class: &str) -> Result<VisibilityLoadRequest, LoadError> {
		match class {
			"Variant" => Ok(VisibilityLoadRequest::Material(id)),
			"Image" => {
				let image: Reference<ResourceImage> = self
					.resource_manager
					.request(&id)
					.await
					.map_err(|error| LoadError(format!("Visibility could not load image {id}. {error}")))?;
				if image.resource().ibl.is_some() {
					Ok(VisibilityLoadRequest::Environment(id))
				} else {
					Ok(VisibilityLoadRequest::Texture(id))
				}
			}
			_ => Err(LoadError(format!(
				"Visibility cannot load {id} of class {class}. The most likely cause is that the resource is not a mesh, material variant, or image."
			))),
		}
	}

	/// Requests one mesh's materials, then resolves, converts, places, and uploads its geometry.
	async fn load_mesh(&self, source: MeshSource, lane: &LoaderLane<Self>) -> Result<VisibilityResident, LoadError> {
		let key = source.key();
		// Assign stable slots and kick off material loads concurrently with mesh preparation.
		let mut slots = SmallVec::<[u32; 8]>::new();
		// The base mesh holds each primitive's coarsest level, so every instance can draw from the start.
		let prepared = prepare_mesh_source(
			&self.resource_manager,
			&source,
			lane.staging().clone(),
			self.flat_triangles,
			self.meshlet_vertices,
			PreparedLevels::Coarsest,
			|id| {
				lane.request(VisibilityLoadRequest::Material(id.to_string()));
				slots.push(self.material_slot(id)?);
				Ok(())
			},
		)
		.await?;
		let mesh = place_mesh(&self.geometry, prepared, &slots, lane).await?;
		Ok(VisibilityResident::Mesh(key, mesh))
	}

	/// Returns the material table slot of material `id`, assigning the next free one the first time.
	fn material_slot(&self, id: &str) -> Result<u32, LoadError> {
		let mut table = self.material_slots.lock().unwrap_or_else(|error| error.into_inner());
		assign_slot(&mut table, id, MAX_MATERIALS, "material").ok_or_else(|| {
			LoadError(
				"Visibility mesh material slots could not be assigned. The most likely cause is that the material table is full."
					.to_string(),
			)
		})
	}

	/// Returns the slot of texture `id` in `array`, assigning the next free one the first time.
	fn texture_slot(&self, id: &str, array: TextureArray) -> Option<u32> {
		let mut table = self.texture_slots[array as usize]
			.lock()
			.unwrap_or_else(|error| error.into_inner());
		assign_slot(&mut table, id, array.capacity(), array.kind())
	}

	/// Loads finer LODs for `primitives` of `source` (skipping flat triangles; primitives lacking buffer room return `None`).
	async fn load_mesh_levels(
		&self,
		source: MeshSource,
		primitives: Vec<LodLoad>,
		lane: &LoaderLane<Self>,
	) -> Result<VisibilityResident, LoadError> {
		let key = source.key();
		let id = match &source {
			MeshSource::Resource(id) => id.clone(),
			MeshSource::Generated(_) => {
				return Err(LoadError(
					"Visibility detail levels were requested for a generated mesh. The most likely cause is a residency request for a mesh that has one level."
						.to_string(),
				));
			}
		};
		let resource: Reference<Mesh> = self.resource_manager.request(&id).await.map_err(|_| {
			LoadError(format!(
				"Visibility mesh resource request failed for {id}. The most likely cause is that the mesh id is missing or the asset database is not loaded."
			))
		})?;
		// The list ascends, so its last primitive is the highest index.
		let primitive_count = resource.resource().primitives.len();
		if let Some(levels) = primitives
			.last()
			.filter(|levels| levels.primitive as usize >= primitive_count)
		{
			return Err(LoadError(format!(
				"Visibility detail levels were requested for primitive {} of {id}, which has {primitive_count} primitives. The most likely cause is a residency request for a mesh that was rebaked with fewer primitives.",
				levels.primitive
			)));
		}
		let prepared = PreparedMesh::resource(
			resource,
			lane.staging().clone(),
			false,
			self.meshlet_vertices,
			PreparedLevels::Finer(&primitives),
		)
		.await
		.ok_or_else(|| {
			LoadError(format!(
				"Visibility detail level conversion failed for {id}. The most likely cause is an unsupported or malformed vertex stream."
			))
		})?;
		self.place_mesh_levels(key, &id, prepared, primitives, lane).await
	}

	/// Allocates and uploads finer LOD ranges for `prepared` primitives.
	async fn place_mesh_levels(
		&self,
		key: MeshKey,
		id: &str,
		mut prepared: PreparedMesh,
		mut primitives: Vec<LodLoad>,
		lane: &LoaderLane<Self>,
	) -> Result<VisibilityResident, LoadError> {
		let copies = self
			.geometry
			.lock()
			.unwrap_or_else(|error| error.into_inner())
			.append_primitives(&mut prepared, &mut primitives)
			.map_err(|meshlets| {
				LoadError(format!(
					"Visibility detail level placement failed for {id}. The most likely cause is that a primitive level has {meshlets} meshlets, more than the {MAX_INSTANCE_MESHLETS} one instance can address; split the primitive."
				))
			})?;
		if !copies.is_empty() {
			lane.upload(prepared.staging, [], copies).await?;
		}
		Ok(VisibilityResident::MeshLevels { key, primitives })
	}

	/// Assigns every shader-table slot a material needs before publishing it to the render thread.
	fn assign_material_slots(&self, id: &str, texture_ids: &[Option<String>]) -> Option<(u32, Vec<Option<u32>>)> {
		let index = {
			let mut slots = self.material_slots.lock().unwrap_or_else(|error| error.into_inner());
			assign_slot(&mut slots, id, MAX_MATERIALS, "material")?
		};
		let texture_slots = {
			let mut slots = self.texture_slots[TextureArray::Material as usize]
				.lock()
				.unwrap_or_else(|error| error.into_inner());
			texture_ids
				.iter()
				.map(|texture| match texture {
					Some(texture) => assign_slot(&mut slots, texture, MAX_BINDLESS_TEXTURES, "texture").map(Some),
					None => Some(None),
				})
				.collect::<Option<Vec<_>>>()?
		};
		Some((index, texture_slots))
	}

	/// Loads and validates one material and requests its textures, which load while the material finishes.
	async fn load_material(&self, id: String, lane: &LoaderLane<Self>) -> Result<VisibilityResident, LoadError> {
		let mut reference: Reference<ResourceVariant> = self
			.resource_manager
			.requests(Some(self.material_refreshes))
			.request(&id)
			.await
			.map_err(|_| {
			LoadError(format!(
				"Visibility material variant request failed for {id}. The most likely cause is that the resource id is missing or the asset database is not loaded."
			))
		})?;
		let variant = reference.resource_mut();
		let MaterialDescription {
			alpha_mode,
			texture_ids,
			hit_group,
			parameters,
			double_sided,
			coverage_arm,
			impostor,
			decal,
			displacement,
		} = describe_material(&id, variant)?;
		let material = variant.material.resource();
		let reads_backdrop = material.program.reads_backdrop;
		let fields = material.program.fields.iter().cloned().collect();
		let scatters = material
			.program
			.graph()
			.is_ok_and(|graph| graph.surface().subsurface_radius.is_some());
		// Pipelines mode compiles opaque materials individually; all transparent and uber materials key into uber shaders.
		let blended = matches!(alpha_mode, AlphaMode::Blend);
		let evaluation = match self.material_evaluation {
			// A decal material has no shader of its own: the opaque evaluation shaders hold its arm.
			mode if decal => {
				let key = decal_arm_key(material.program.identity, variant.static_values().flatten().copied());
				if mode.assembles_materials() {
					MaterialEvaluator::Arm(key)
				} else {
					MaterialEvaluator::Embedded(key)
				}
			}
			MaterialEvaluationMode::Pipelines | MaterialEvaluationMode::PipelineTiles { .. } if !blended => {
				let Some(shader_id) = material
					.shader(resource_management::types::ShaderTypes::Compute)
					.map(|id| id.to_string())
				else {
					return Err(LoadError(format!(
						"Visibility material shader is missing for {id}. The most likely cause is that the material was baked with `render.material-evaluation` set to `uber`. Bake it again with `beld bake --force`."
					)));
				};
				MaterialEvaluator::Pipeline(self.pipeline_manager.request_specialized_compute_pipeline(
					SpecializedComputePipelineRequest::new(
						shader_id,
						evaluation_specialization_map(variant, self.material_evaluation.tile_threshold()),
						vec![ghi::resources::pipelines::PushConstantRange::new(
							0,
							MATERIAL_EVALUATION_PUSH_CONSTANT_SIZE,
						)],
					),
				))
			}
			_ => {
				// The bake keys the material by the stored variant's static values, which solving keeps.
				MaterialEvaluator::Arm(uber_arm_key(
					material.program.identity,
					variant.static_values().flatten().copied(),
					UberVariant::for_material(self.material_evaluation, blended, material.program.translucent),
				))
			}
		};
		// Rays never hit impostors or decals, so those materials bake no hit shader.
		if self.flat_triangles
			&& hit_group.is_none()
			&& !impostor
			&& !decal
			&& !self
				.reported_missing_hit_shader
				.swap(true, std::sync::atomic::Ordering::Relaxed)
		{
			log::warn!(
				"Material {id} has no closest-hit shader, so the rays surfel GI traces see it as a black occluder. The most likely cause is that its resources were baked before surfel GI was built in. Bake them again with `render.surfel-gi.enabled` set to `true` in `config.json`. See {}.",
				crate::online_docs_url("use/resources/bake#leave-render-features-out-of-the-bake")
			);
		}
		for texture in texture_ids.iter().flatten() {
			lane.request(VisibilityLoadRequest::Texture(texture.clone()));
		}
		let (index, texture_slots) = self.assign_material_slots(&id, &texture_ids).ok_or_else(|| {
			LoadError(format!(
				"Visibility material slots could not be assigned for {id}. The most likely cause is that the material or texture table is full."
			))
		})?;
		Ok(VisibilityResident::Material(ResidentMaterial {
			id,
			index,
			evaluation,
			alpha_mode,
			double_sided,
			coverage_arm,
			impostor,
			decal,
			displacement,
			texture_slots,
			parameters,
			hit_group,
			reads_backdrop,
			scatters,
			fields,
		}))
	}

	/// Loads one assembled shader resource, formatting a uniform failure message with `cause`.
	async fn load_assembled_shader(&self, id: &str, cause: &str) -> Result<Reference<AssembledShader>, LoadError> {
		self.resource_manager.request(id).await.map_err(|error| {
			LoadError(format!(
				"Visibility could not load {id}. The most likely cause is {cause} Request error: {error}"
			))
		})
	}

	/// Requests an unspecialized compute pipeline with a single push-constant block at offset 0.
	fn request_compute_shader(&self, shader: &str, push_constant_size: u32) -> PipelineRef {
		self.pipeline_manager
			.request_specialized_compute_pipeline(SpecializedComputePipelineRequest::new(
				shader.to_string(),
				Vec::new(),
				vec![ghi::resources::pipelines::PushConstantRange::new(0, push_constant_size)],
			))
	}

	/// Loads an uber shader and requests its pipeline (rebaking in dev builds if materials changed).
	async fn load_uber_shader(&self, variant: UberVariant) -> Result<VisibilityResident, LoadError> {
		let reference = self
			.load_assembled_shader(
				variant.shader(),
				"resources baked with `render.material-evaluation` set to `pipelines`. Bake them again with `beld bake`.",
			)
			.await?;
		let assembled = reference.resource();
		// Transparent and deferred opaque uber shaders run as raster fragments; compute uber shaders run as compute.
		let (pipeline, compact_pipeline) =
			if variant.transparent {
				let sun_only_reference = self
					.load_assembled_shader(
						variant
							.sun_only_shader()
							.expect("transparent uber variant has a sun-only shader"),
						"resources baked before sun-only transparent uber shaders were added. Bake them again with `beld bake`.",
					)
					.await?;
				(
					self.pipeline_manager
						.request_pipeline_with_shader(super::render_pass::TRANSPARENT_FORWARD_PIPELINE, &assembled.shader),
					Some(self.pipeline_manager.request_pipeline_with_shader(
						super::render_pass::TRANSPARENT_FORWARD_PIPELINE,
						&sun_only_reference.resource().shader,
					)),
				)
			} else if self.material_evaluation == MaterialEvaluationMode::Deferred {
				(
					self.pipeline_manager
						.request_pipeline_with_shader(super::render_pass::DEFERRED_SURFACE_PIPELINE, &assembled.shader),
					Some(self.pipeline_manager.request_pipeline_with_shader(
						super::render_pass::DEFERRED_SURFACE_COMPACT_PIPELINE,
						&assembled.shader,
					)),
				)
			} else {
				// The uber shaders push the same five u32s as a material's own pipeline; the evaluation index goes unread.
				(
					self.request_compute_shader(&assembled.shader, MATERIAL_EVALUATION_PUSH_CONSTANT_SIZE),
					None,
				)
			};
		Ok(VisibilityResident::UberShader {
			variant,
			keys: assembled.keys.as_slice().into(),
			pipeline,
			compact_pipeline,
		})
	}

	/// Loads the displacement shader and requests its compute pipeline (rebaking in dev builds like [`Self::load_uber_shader`]).
	async fn load_displacement_shader(&self) -> Result<VisibilityResident, LoadError> {
		let reference = self
			.load_assembled_shader(
				DISPLACEMENT_SHADER,
				"resources baked before materials could displace their vertices. Bake them again with `beld bake`.",
			)
			.await?;
		let assembled = reference.resource();
		// The frame's chunk count, which `DisplacementPass::record` pushes.
		let pipeline = self.request_compute_shader(&assembled.shader, std::mem::size_of::<u32>() as u32);
		Ok(VisibilityResident::DisplacementShader {
			keys: assembled.keys.as_slice().into(),
			pipeline,
		})
	}

	/// Loads primary and additive local deferred lighting shaders and requests their raster pipelines.
	async fn load_lighting_shader(&self) -> Result<VisibilityResident, LoadError> {
		let reference = self
			.load_assembled_shader(
				LIGHTING_SHADER,
				"resources baked with `render.material-evaluation` set to another mode. Bake them again with `render.material-evaluation` set to `deferred`.",
			)
			.await?;
		let compact_reference = self
			.load_assembled_shader(
				LIGHTING_COMPACT_SHADER,
				"resources baked before compact deferred lighting was added. Bake them again with `render.material-evaluation` set to `deferred`.",
			)
			.await?;
		let local_reference = self
			.load_assembled_shader(
				LIGHTING_LOCAL_SHADER,
				"resources baked before deferred local lights were split into their own shader. Bake them again with `render.material-evaluation` set to `deferred`.",
			)
			.await?;
		let pipeline = self
			.pipeline_manager
			.request_pipeline_with_shader(super::render_pass::DEFERRED_LIGHTING_PIPELINE, &reference.resource().shader);
		let compact_pipeline = self.pipeline_manager.request_pipeline_with_shader(
			super::render_pass::DEFERRED_LIGHTING_COMPACT_PIPELINE,
			&compact_reference.resource().shader,
		);
		let local_pipeline = self.pipeline_manager.request_pipeline_with_shader(
			super::render_pass::DEFERRED_LIGHTING_LOCAL_PIPELINE,
			&local_reference.resource().shader,
		);
		let local_compact_pipeline = self.pipeline_manager.request_pipeline_with_shader(
			super::render_pass::DEFERRED_LIGHTING_LOCAL_COMPACT_PIPELINE,
			&local_reference.resource().shader,
		);
		Ok(VisibilityResident::LightingShader {
			pipeline,
			compact_pipeline,
			local_pipeline,
			local_compact_pipeline,
		})
	}

	/// Loads coverage and impostor shaders and requests all masked/impostor raster pipelines (rebaking like [`Self::load_uber_shader`]).
	async fn load_coverage_shaders(&self) -> Result<VisibilityResident, LoadError> {
		let mut shaders = Vec::with_capacity(COVERAGE_SHADERS.len() + IMPOSTOR_SHADERS.len());
		for id in COVERAGE_SHADERS.into_iter().chain(IMPOSTOR_SHADERS) {
			let reference = self
				.load_assembled_shader(
					id,
					"resources baked before masked materials were tested in coverage shaders. Bake them again with `beld bake`.",
				)
				.await?;
			shaders.push(reference.resource().clone());
		}
		let [visibility, depth, impostor_visibility, impostor_depth] =
			<[AssembledShader; 4]>::try_from(shaders).expect("Two coverage and two impostor shaders were loaded.");
		let virtual_shadow = if self.virtual_shadows {
			let reference = self
				.load_assembled_shader(
					VIRTUAL_SHADOW_COVERAGE_SHADER,
					"resources baked before masked virtual shadow maps were tested in coverage shaders. Bake them again with `beld bake`.",
				)
				.await?;
			Some(reference.resource().clone())
		} else {
			None
		};
		// Only advertise arms present in every active raster and shadow shader; coverage/impostor keys are salted apart.
		let mut keys = [(&visibility, &depth), (&impostor_visibility, &impostor_depth)]
			.into_iter()
			.flat_map(|(raster, shadow)| {
				raster.keys.iter().copied().filter(|key| {
					shadow.keys.binary_search(key).is_ok()
						&& (std::ptr::eq(raster, &impostor_visibility)
							|| virtual_shadow
								.as_ref()
								.is_none_or(|vsm| vsm.keys.binary_search(key).is_ok()))
				})
			})
			.collect::<Box<[u32]>>();
		keys.sort_unstable();
		let request_one = |pipeline: &str, fragment: &str| {
			self.pipeline_manager
				.request_pipeline_with_shader(&format!("byte_engine/rendering/visibility/{pipeline}.pipeline"), fragment)
		};
		let request = |pipelines: [&str; 2], fragment: &str| pipelines.map(|pipeline| request_one(pipeline, fragment));
		Ok(VisibilityResident::CoverageShaders {
			keys,
			pipelines: CoveragePipelines {
				// Masked materials draw with their own mesh stages, which pass the alpha test its UV.
				visibility: request(["masked-visibility", "double-sided-masked-visibility"], &visibility.shader),
				directional: request(
					["masked-directional-shadow", "double-sided-masked-directional-shadow"],
					&depth.shader,
				),
				local: request(["masked-cone-shadow", "double-sided-masked-cone-shadow"], &depth.shader),
				virtual_shadow: virtual_shadow.as_ref().map(|shader| {
					request(
						["masked-virtual-shadow", "double-sided-masked-virtual-shadow"],
						&shader.shader,
					)
				}),
				// Impostors draw with mesh stages that pass the frame blend its instance, view, and proxy point.
				impostor: [
					("impostor-visibility", &impostor_visibility.shader),
					("impostor-directional-shadow", &impostor_depth.shader),
					("impostor-cone-shadow", &impostor_depth.shader),
				]
				.map(|(pipeline, fragment)| request_one(pipeline, fragment)),
			},
		})
	}

	/// Loads and uploads a texture into `array`; [`TextureMips::CoarseFirst`] loads from [`coarse_first_level`] then queues [`VisibilityLoadRequest::TextureDetail`].
	async fn load_texture(
		&self,
		id: String,
		array: TextureArray,
		mips: TextureMips,
		lane: &LoaderLane<Self>,
	) -> Result<VisibilityResident, LoadError> {
		let resource: Reference<ResourceImage> = self.resource_manager.request(&id).await.map_err(|error| {
			LoadError(format!(
				"Visibility texture resource request failed for {id}. The most likely cause is that the resource id is missing, its asset handler is not registered, or the asset database is not loaded. Request error: {error}"
			))
		})?;
		let texture = resource.resource();
		// Only an IES profile's calibration scales its light.
		let photometry = texture.photometry.clone().filter(|photometry| {
			array == TextureArray::IesProfile && photometric_profile_metadata_is_valid(texture, photometry)
		});
		let index = self.texture_slot(&id, array).ok_or_else(|| {
			let kind = array.kind();
			LoadError(format!(
				"Visibility {kind} limit exceeded. The most likely cause is that the scene referenced more than the {} {kind}s the visibility pipeline can hold at once.",
				array.capacity()
			))
		})?;

		let first_level = match mips {
			TextureMips::CoarseFirst => coarse_first_level(texture.extent, texture.mip_count),
			TextureMips::Full => 0,
		};

		let image = load_texture(resource, &id, first_level, lane)
			.await
			.map_err(|error| LoadError(format!("Visibility texture transfer failed for {id}. {error}")))?;
		if first_level != 0 {
			// Queue full chain after coarse upload so other pending coarse mips finish first.
			lane.request(VisibilityLoadRequest::TextureDetail(id.clone()));
		}

		Ok(VisibilityResident::Texture {
			id,
			array,
			index,
			image,
			first_level,
			photometry,
		})
	}

	/// Loads a baked lightmap, then each of its pages whole.
	async fn load_lightmap(&self, id: String, lane: &LoaderLane<Self>) -> Result<VisibilityResident, LoadError> {
		let docs = crate::online_docs_url("reference/assets#lightmaps");
		let lightmap: Reference<ResourceLightmap> = self.resource_manager.request(&id).await.map_err(|error| {
			LoadError(format!(
				"Visibility could not load lightmap {id}. The most likely cause is that the lightmap wasn't baked, or was baked without a GPU that traces rays. Bake it with `beld bake`, and check its log. See {docs}. Request error: {error}"
			))
		})?;
		let ResourceLightmap {
			holder,
			pages,
			instances,
		} = lightmap.into_resource();
		// Lightmap texels are lighting, and a page has no mips: it loads whole or not at all.
		let mut images = Vec::with_capacity(pages.len());
		for page in pages {
			let page_id = page.id().to_string();
			images.push(
				load_texture(page, &page_id, 0, lane)
					.await
					.map_err(|error| LoadError(format!("Visibility texture transfer failed for {page_id}. {error}")))?,
			);
		}
		Ok(VisibilityResident::Lightmap {
			id,
			holder,
			instances,
			pages: images,
		})
	}

	/// Loads a terrain's node tree (node meshes stream on demand per camera).
	async fn load_terrain(&self, id: Arc<str>) -> Result<VisibilityResident, LoadError> {
		let terrain: Reference<Terrain> = self.resource_manager.request(&id).await.map_err(|error| {
			LoadError(format!(
				"Visibility could not load terrain {id}. The most likely cause is that the `.terrain.bead` asset wasn't baked or failed to bake. Bake it with `beld bake`, and check its log. See {}. Request error: {error}",
				crate::online_docs_url("use/resources/terrain#bake-it")
			))
		})?;
		Ok(VisibilityResident::Terrain {
			id,
			terrain: terrain.into_resource(),
		})
	}

	/// Loads the diffuse and roughness-prefiltered IBL streams and transfers them as one batch.
	async fn load_environment(&self, id: String, lane: &LoaderLane<Self>) -> Result<VisibilityResident, LoadError> {
		let EnvironmentMaps {
			irradiance_image,
			specular_image,
			upward_illuminance,
		} = load_environment_maps(&self.resource_manager, &id, lane).await?;
		Ok(VisibilityResident::Environment {
			id,
			irradiance_image,
			specular_image,
			upward_illuminance,
		})
	}
}

/// Builds GHI specialization entries matching [`evaluation_specializations`] for `tile_threshold`.
fn evaluation_specialization_map(
	variant: &ResourceVariant,
	tile_threshold: u32,
) -> Vec<ghi::resources::pipelines::SpecializationMapEntry> {
	let values = variant.variable_values().collect::<Vec<_>>();
	evaluation_specializations(tile_threshold, &values)
		.iter()
		.map(specialization_entry)
		.collect()
}

/// Reads/generates and converts `source` into visibility geometry (invoking `material` per primitive first so loads overlap); finish with [`place_mesh`].
pub(crate) async fn prepare_mesh_source(
	resource_manager: &ResourceManager,
	source: &MeshSource,
	staging: Arc<UploadStagingArena>,
	flat_triangles: bool,
	meshlet_vertices: bool,
	levels: PreparedLevels<'_>,
	mut material: impl FnMut(&str) -> Result<(), LoadError>,
) -> Result<PreparedMesh, LoadError> {
	let prepared = match source {
		MeshSource::Resource(id) => {
			let resource: Reference<Mesh> = resource_manager.request(id).await.map_err(|_| {
				LoadError(format!(
					"Visibility mesh resource request failed for {id}. The most likely cause is that the mesh id is missing or the asset database is not loaded."
				))
			})?;
			let mesh = resource.resource();
			for primitive in &mesh.primitives {
				material(mesh.material(primitive).id().as_ref())?;
			}
			PreparedMesh::resource(resource, staging, flat_triangles, meshlet_vertices, levels).await
		}
		MeshSource::Generated(generator) => {
			material(generator.material().unwrap_or(GENERATED_MESH_MATERIAL))?;
			PreparedMesh::generated(generator.as_ref(), staging, flat_triangles, meshlet_vertices).await
		}
	};
	prepared.ok_or_else(|| {
		LoadError(
			"Visibility mesh conversion failed. The most likely cause is an unsupported or malformed vertex stream."
				.to_string(),
		)
	})
}

/// Appends `prepared` into `geometry` with material `slots` and uploads through `lane`.
pub(crate) async fn place_mesh<P: LoadPipeline>(
	geometry: &Mutex<GeometryBuffers>,
	mut prepared: PreparedMesh,
	slots: &[u32],
	lane: &LoaderLane<P>,
) -> Result<MeshData, LoadError> {
	let (mesh, copies) = geometry
		.lock()
		.unwrap_or_else(|error| error.into_inner())
		.append_mesh(&mut prepared, slots)
		.map_err(|full| {
			LoadError(match full {
				Some(element) => format!(
					"Visibility geometry placement failed. The most likely cause is that the {element} buffer has no free range for the mesh's coarsest detail levels; raise the capacity with the render.geometry startup parameters."
				),
				None => "Visibility geometry placement failed. The most likely cause is a primitive no instance can address; split the primitive.".to_string(),
			})
		})?;
	lane.upload(prepared.staging, [], copies).await?;
	Ok(mesh)
}

/// Evaluation-independent shading metadata extracted by [`describe_material`] (shared by visibility loader and lightmap bake).
pub(crate) struct MaterialDescription {
	pub(crate) alpha_mode: AlphaMode,
	/// The image each variable names, by variable, which take texture slots in the material record.
	pub(crate) texture_ids: Vec<Option<String>>,
	/// The closest-hit shader rays run on the material's surfaces, when the material baked one.
	pub(crate) hit_group: Option<HitGroupShader>,
	pub(crate) parameters: Box<[DynamicParameter]>,
	pub(crate) double_sided: bool,
	/// Masked [`coverage_arm_key`] or [`impostor_arm_key`].
	pub(crate) coverage_arm: Option<u32>,
	/// Whether the material is an `Impostor` domain material, whose instances draw in the impostor layer.
	pub(crate) impostor: bool,
	/// Whether the material is a `Decal` domain material, which decals draw with and no mesh does.
	pub(crate) decal: bool,
	/// How the material moves its vertices, when its graph displaces them.
	pub(crate) displacement: Option<MaterialDisplacement>,
}

/// Reads what a material variant tells the passes that shade it, or why the visibility pipeline can't draw it.
pub(crate) fn describe_material(id: &str, variant: &ResourceVariant) -> Result<MaterialDescription, LoadError> {
	let material = variant.material.resource();
	let impostor = material.domain == IMPOSTOR_DOMAIN;
	let decal = material.domain == crate::rendering::decal::DECAL_DOMAIN;
	if material.domain != WORLD_DOMAIN && !impostor && !decal {
		return Err(LoadError(format!(
			"Material {id} belongs to the '{}' domain, which the scene renderer doesn't draw. The most likely cause is a material written for another renderer, such as a `UI` material placed on a mesh. Use a material whose `domain` is `World`.",
			material.domain
		)));
	}
	let static_values = || variant.static_values().flatten().copied();
	let texture_ids = variant
		.variables
		.iter()
		.map(|parameter| match &parameter.value {
			ValueModel::Image(image) => Some(image.id().to_string()),
			_ => None,
		})
		.collect();
	let hit_group = material
		.shader(resource_management::types::ShaderTypes::ClosestHit)
		.map(|shader| HitGroupShader {
			shader_id: shader.to_string(),
			specialization: hit_specializations(&variant.variable_values().collect::<Vec<_>>())
				.iter()
				.map(specialization_entry)
				.collect(),
		});
	Ok(MaterialDescription {
		alpha_mode: variant.alpha_mode,
		texture_ids,
		hit_group,
		parameters: dynamic_parameters(&variant.variables),
		double_sided: variant.double_sided,
		// Key masked and impostor variants by static values matching their respective baked shaders.
		coverage_arm: match variant.alpha_mode {
			AlphaMode::Mask(_) if impostor => Some(impostor_arm_key(material.program.identity, static_values())),
			AlphaMode::Mask(_) => Some(coverage_arm_key(material.program.identity, static_values())),
			_ => None,
		},
		impostor,
		decal,
		// The bake keys a displacing material as it keys a masked one.
		displacement: material.program.displaces.then(|| MaterialDisplacement {
			arm: displacement_arm_key(material.program.identity, variant.static_values().flatten().copied()),
			bound: variant.displacement_bound,
		}),
	})
}

/// Returns a variant's dynamic parameters with the values it gives them, in declaration order.
fn dynamic_parameters(
	variables: &[resource_management::resources::shading::material::VariantVariableModel],
) -> Box<[DynamicParameter]> {
	variables
		.iter()
		.filter(|variable| variable.dynamic)
		.filter_map(|variable| {
			let default = match &variable.value {
				ValueModel::Scalar(value) => (*value).into(),
				ValueModel::Vector2(value) => (*value).into(),
				ValueModel::Vector3(value) => (*value).into(),
				ValueModel::Vector4(value) => (*value).into(),
				// The material handler never bakes a dynamic texture.
				ValueModel::Image(_) => return None,
			};
			Some(DynamicParameter {
				name: variable.name.clone(),
				default,
			})
		})
		.collect()
}

/// Computes upward illuminance by averaging the center texels of the +Y face (face 2, RGBA16F irradiance/π) times π.
fn upward_illuminance(diffuse_cube: &[u8], face_width: u32, face_height: u32) -> f32 {
	const BYTES_PER_TEXEL: usize = 8;
	const POSITIVE_Y_FACE: usize = 2;
	let (width, height) = (face_width as usize, face_height as usize);
	let face = &diffuse_cube[POSITIVE_Y_FACE * width * height * BYTES_PER_TEXEL..][..width * height * BYTES_PER_TEXEL];
	let channel = |texel: &[u8], index: usize| half::f16::from_le_bytes([texel[index * 2], texel[index * 2 + 1]]).to_f32();
	let center_rows = [(height - 1) / 2, height / 2];
	let center_columns = [(width - 1) / 2, width / 2];
	let mut luminance = 0.0;
	for y in center_rows {
		for x in center_columns {
			let texel = &face[(y * width + x) * BYTES_PER_TEXEL..][..BYTES_PER_TEXEL];
			luminance += utils::color::rec709_luminance(channel(texel, 0), channel(texel, 1), channel(texel, 2));
		}
	}
	std::f32::consts::PI * luminance / 4.0
}

impl LoadPipeline for VisibilityLoader {
	type Key = VisibilityLoadKey;
	type Request = VisibilityLoadRequest;
	type Resident = VisibilityResident;

	fn key(request: &Self::Request) -> Self::Key {
		match request {
			VisibilityLoadRequest::Resource(id) => VisibilityLoadKey::Resource(id.clone()),
			VisibilityLoadRequest::Query(query) => VisibilityLoadKey::Query(query.clone()),
			VisibilityLoadRequest::Mesh(source) => VisibilityLoadKey::Mesh(source.key()),
			VisibilityLoadRequest::MeshLevels { source, .. } => VisibilityLoadKey::MeshLevels(source.key()),
			VisibilityLoadRequest::Material(id) => VisibilityLoadKey::Material(id.clone()),
			VisibilityLoadRequest::Texture(id) => VisibilityLoadKey::Texture(id.clone()),
			VisibilityLoadRequest::TextureDetail(id) => VisibilityLoadKey::TextureDetail(id.clone()),
			VisibilityLoadRequest::IesProfile(id) => VisibilityLoadKey::IesProfile(id.clone()),
			VisibilityLoadRequest::Environment(id) => VisibilityLoadKey::Environment(id.clone()),
			VisibilityLoadRequest::Lightmap(id) => VisibilityLoadKey::Lightmap(id.clone()),
			VisibilityLoadRequest::Terrain(id) => VisibilityLoadKey::Terrain(id.clone()),
			VisibilityLoadRequest::UberShader { variant, .. } => VisibilityLoadKey::UberShader(*variant),
			VisibilityLoadRequest::CoverageShaders => VisibilityLoadKey::CoverageShaders,
			VisibilityLoadRequest::DisplacementShader => VisibilityLoadKey::DisplacementShader,
			VisibilityLoadRequest::LightingShader => VisibilityLoadKey::LightingShader,
			VisibilityLoadRequest::Failed(slot) => VisibilityLoadKey::Failed(*slot),
		}
	}

	/// Demotes refinements (finer LODs, full mip chains, lightmaps) to background so coarse drawables load first.
	fn priority(request: &Self::Request) -> Priority {
		match request {
			VisibilityLoadRequest::MeshLevels { .. }
			| VisibilityLoadRequest::TextureDetail(_)
			| VisibilityLoadRequest::Lightmap(_) => Priority::Background,
			VisibilityLoadRequest::Resource(_)
			| VisibilityLoadRequest::Query(_)
			| VisibilityLoadRequest::Mesh(_)
			| VisibilityLoadRequest::Material(_)
			| VisibilityLoadRequest::Texture(_)
			| VisibilityLoadRequest::IesProfile(_)
			| VisibilityLoadRequest::Environment(_)
			| VisibilityLoadRequest::Terrain(_)
			| VisibilityLoadRequest::UberShader { .. }
			| VisibilityLoadRequest::CoverageShaders
			| VisibilityLoadRequest::DisplacementShader
			| VisibilityLoadRequest::LightingShader
			| VisibilityLoadRequest::Failed(_) => Priority::Needed,
		}
	}

	/// Routes every visibility resource family through one request stream and one dependency registry.
	async fn load(&self, request: VisibilityLoadRequest, lane: &mut LoaderLane<Self>) -> Result<VisibilityResident, LoadError> {
		match request {
			VisibilityLoadRequest::Resource(id) => self.load_resource(id, lane).await,
			VisibilityLoadRequest::Query(query) => self.load_query(query, lane).await,
			VisibilityLoadRequest::Mesh(source) => self.load_mesh(source, lane).await,
			VisibilityLoadRequest::MeshLevels { source, primitives } => self.load_mesh_levels(source, primitives, lane).await,
			VisibilityLoadRequest::Material(id) => {
				let loaded = self.load_material(id.clone(), lane).await;
				if loaded.is_err()
					&& let Ok(slot) = self.material_slot(&id)
				{
					lane.request(VisibilityLoadRequest::Failed(FailedSlot::Material(slot)));
				}
				loaded
			}
			VisibilityLoadRequest::Texture(id) => {
				let loaded = self
					.load_texture(id.clone(), TextureArray::Material, TextureMips::CoarseFirst, lane)
					.await;
				if loaded.is_err()
					&& let Some(slot) = self.texture_slot(&id, TextureArray::Material)
				{
					lane.request(VisibilityLoadRequest::Failed(FailedSlot::Texture(slot)));
				}
				loaded
			}
			VisibilityLoadRequest::TextureDetail(id) => {
				self.load_texture(id, TextureArray::Material, TextureMips::Full, lane).await
			}
			VisibilityLoadRequest::IesProfile(id) => {
				self.load_texture(id, TextureArray::IesProfile, TextureMips::Full, lane).await
			}
			VisibilityLoadRequest::Environment(id) => self.load_environment(id, lane).await,
			VisibilityLoadRequest::Lightmap(id) => self.load_lightmap(id, lane).await,
			VisibilityLoadRequest::Terrain(id) => self.load_terrain(id).await,
			VisibilityLoadRequest::UberShader { variant } => self.load_uber_shader(variant).await,
			VisibilityLoadRequest::CoverageShaders => self.load_coverage_shaders().await,
			VisibilityLoadRequest::DisplacementShader => self.load_displacement_shader().await,
			VisibilityLoadRequest::LightingShader => self.load_lighting_shader().await,
			VisibilityLoadRequest::Failed(slot) => Ok(VisibilityResident::Failed(slot)),
		}
	}
}

#[cfg(test)]
mod tests {
	use resource_management::types::{Formats, Gamma};

	use super::*;

	fn valid_profile_image() -> ResourceImage {
		ResourceImage {
			format: Formats::R16F,
			gamma: Gamma::Linear,
			extent: [721, 361, 0],
			array_layers: 1,
			mip_count: 1,
			cpu_readable: false,
			ibl: None,
			photometry: None,
		}
	}

	#[test]
	fn slots_are_stable_and_bounded() {
		let mut slots = HashMap::default();
		assert_eq!(assign_slot(&mut slots, "a", 2, "test"), Some(0));
		assert_eq!(assign_slot(&mut slots, "b", 2, "test"), Some(1));
		assert_eq!(assign_slot(&mut slots, "a", 2, "test"), Some(0));
		assert_eq!(assign_slot(&mut slots, "c", 2, "test"), None);
	}

	#[test]
	fn coarse_mips_start_at_the_first_level_no_larger_than_the_coarse_extent() {
		// 4096 halves to 128 at level 5; the larger side decides for rectangles.
		assert_eq!(coarse_first_level([4096, 4096, 0], 13), 5);
		assert_eq!(coarse_first_level([300, 2048, 0], 12), 4);
		// Non-powers of two round down at each level, as their mips do: 1000 >> 3 = 125.
		assert_eq!(coarse_first_level([1000, 1000, 0], 10), 3);
		// Images already this small, and chains that stop before getting there, load whole.
		assert_eq!(coarse_first_level([128, 64, 0], 8), 0);
		assert_eq!(coarse_first_level([4096, 4096, 0], 1), 0);
		assert_eq!(coarse_first_level([4096, 4096, 0], 5), 0);
	}

	#[test]
	fn photometric_profile_metadata_requires_the_baked_ies_contract() {
		let photometry = ImagePhotometry {
			intensity_scale_candela: 180.0,
		};
		let valid = valid_profile_image();
		let mut srgb = valid_profile_image();
		srgb.gamma = Gamma::SRGB;
		let mut non_profile_format = valid_profile_image();
		non_profile_format.format = Formats::RGBA16F;
		let mut mipmapped = valid_profile_image();
		mipmapped.mip_count = 2;
		let mut volume = valid_profile_image();
		volume.extent[2] = 1;
		let invalid_scale = ImagePhotometry {
			intensity_scale_candela: 0.0,
		};

		assert!(photometric_profile_metadata_is_valid(&valid, &photometry));
		assert!(!photometric_profile_metadata_is_valid(&srgb, &photometry));
		assert!(!photometric_profile_metadata_is_valid(&non_profile_format, &photometry));
		assert!(!photometric_profile_metadata_is_valid(&mipmapped, &photometry));
		assert!(!photometric_profile_metadata_is_valid(&volume, &photometry));
		assert!(!photometric_profile_metadata_is_valid(&valid, &invalid_scale));
	}

	/// Verifies that the measurement reads the +Y face the IBL baker writes third, at the texels around its center.
	#[test]
	fn upward_illuminance_reads_the_center_of_the_positive_y_face() {
		const FACE_SIZE: u32 = 8;
		let mut cube = Vec::new();
		for face in 0..6 {
			for y in 0..FACE_SIZE {
				for x in 0..FACE_SIZE {
					// Irradiance over π of 2 faces straight up; every other texel holds a distinct decoy.
					let center = (3..=4).contains(&x) && (3..=4).contains(&y);
					let value = if face == 2 && center { 2.0 } else { 10.0 + face as f32 };
					for channel in [value, value, value, 1.0] {
						cube.extend_from_slice(&half::f16::from_f32(channel).to_le_bytes());
					}
				}
			}
		}

		let illuminance = upward_illuminance(&cube, FACE_SIZE, FACE_SIZE);
		assert!(
			(illuminance - 2.0 * std::f32::consts::PI).abs() < 1e-3,
			"upward illuminance = {illuminance}"
		);
	}
}
