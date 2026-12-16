//! The optional visibility features a project builds into its baked shaders.
//!
//! The project's `config.json` selects them once, and both BELD and the running application read the same values: BELD
//! generates shaders without the code of a left-out feature and skips its pipelines, and the application never creates
//! its pass. Build the set with [`VisibilityFeatures::from_parameters`], then pass it to
//! [`super::super::VisibilityShaderGenerator::new`], `crate::application::graphics::configure_default_baking`, and
//! [`super::super::VisibilityPipelineSettings::from_parameters`], which reads the same parameters.

use std::borrow::Cow;

use besl::parser::{Expressions, Node, Nodes};
use resource_management::parameters::Parameters;
use resource_management::shader::program::ProgramTransform;

use crate::rendering::debug::debug_views::DEBUG_VIEWS_ENABLED_PARAMETER;
use crate::rendering::shaders::common_shader_generator::common_shader_module;

/// The subtree of the parameters the features, and the rest of rendering, are read from.
pub const RENDER_PARAMETERS: &str = "render";
/// The blur and upscale pipelines every technique shares, named as `Pipelines::request` takes them.
pub(crate) const AMBIENT_OCCLUSION_PIPELINES: [&str; 2] = ["ambient-occlusion-blur-x", "ambient-occlusion-upscale"];

/// The trace pipeline, named as `Pipelines::request` takes it. Only contact shadows use it.
pub(crate) const CONTACT_SHADOW_PIPELINES: [&str; 1] = ["contact-shadows"];

/// The prepass and trace pipelines, named as `Pipelines::request` takes them.
pub(crate) const CORTAO_PIPELINES: [&str; 2] = ["cortao-prepass", "cortao"];

/// The evaluate pipeline, named as `Pipelines::request` takes it.
pub(crate) const GTAO_PIPELINES: [&str; 1] = ["gtao"];

/// The count, offset, and pixel-mapping pipelines, named as `Pipelines::request` takes them. Only the list modes of
/// material evaluation run them.
pub(crate) const MATERIAL_PREPASS_PIPELINES: [&str; 3] = ["material-count", "material-offset", "pixel-mapping"];

/// The raster pipelines of `deferred` material evaluation's render pass, named as their assets' stems, with the
/// decal-cluster pass whose masks only the deferred surface shaders read. Only [`MaterialEvaluationMode::Deferred`]
/// draws them. Their full-screen vertex shader, `deferred-vertex`, stays in every bake, because the depth copy,
/// subsurface scattering, and the transparent reflection composite draw with it too.
pub(crate) const DEFERRED_PIPELINES: [&str; 5] = [
	"decal-clusters",
	"deferred-surface",
	"deferred-lighting",
	"deferred-lighting-local",
	"deferred-background",
];

/// The probe GI compute pipelines, named as `Pipelines::request` takes them: the schedule, the trace, and the update,
/// in recording order, then each sink's resolve. The hit sort comes from `RayHits`, and the shade pass's ray tracing
/// pipeline from [`super::super::ray_tracing::HitShading`].
pub(crate) const PROBE_GI_PIPELINES: [&str; 6] = [
	"probe-schedule",
	"probe-select",
	"probe-gather",
	"probe-trace",
	"probe-update",
	"probe-resolve",
];

/// The hit sort's compute pipelines, named as `Pipelines::request` takes them, in recording order.
pub(crate) const RAY_HIT_PIPELINES: [&str; 2] = ["ray-hit-sort-scan", "ray-hit-sort-scatter"];

/// The trace and temporal pipelines, named as `Pipelines::request` takes them.
pub(crate) const SSGI_PIPELINES: [&str; 2] = ["ssgi-trace", "ssgi-temporal"];

/// The rate, fill, and hardware rate pipelines of variable rate shading, named as `Pipelines::request` takes them.
pub(crate) const SHADING_RATE_PIPELINES: [&str; 3] = ["shading-rate", "shading-rate-fill", "shading-rate-hardware"];

/// The spreading pipeline, named as `Pipelines::request` takes it.
pub(crate) const SUBSURFACE_PIPELINES: [&str; 1] = ["subsurface"];

/// The compute and raster pipelines and shaders only virtual shadow maps use, named as their assets' stems.
pub(crate) const VIRTUAL_SHADOW_PIPELINES: [&str; 12] = [
	"virtual-shadow-free",
	"virtual-shadow-invalidate",
	"virtual-shadow-mark",
	"virtual-shadow-find-free",
	"virtual-shadow-allocate",
	"virtual-shadow-clear",
	"virtual-shadow-hierarchy",
	"virtual-shadow-cells",
	"virtual-shadow",
	"double-sided-virtual-shadow",
	"virtual-shadow-mesh",
	"virtual-shadow-fragment",
];

/// The surfel GI compute pipelines, named as `Pipelines::request` takes them: the frame-wide grid stages, the trace,
/// the support check, the estimate update, and the allocation of the hits' spawns, in recording order, then each sink's
/// resolve, which also accumulates the pixels' history, allocation, and spatial pass. The hit sort comes from `RayHits`, and the shade pass's ray
/// tracing pipeline from [`super::super::ray_tracing::HitShading`].
pub(crate) const SURFEL_GI_PIPELINES: [&str; 12] = [
	"surfel-count",
	"surfel-scan-groups",
	"surfel-scan-partials",
	"surfel-scan-add",
	"surfel-scatter",
	"surfel-trace",
	"surfel-validate",
	"surfel-integrate",
	"surfel-allocate-hits",
	"surfel-resolve",
	"surfel-allocate",
	"surfel-spatial",
];

/// The stems, under `byte_engine/rendering/lightmaps/`, of the shaders only the lightmap bake uses, which a bake without
/// lightmaps leaves out.
const LIGHTMAP_BAKE_SHADERS: [&str; 2] = ["lightmap-trace", "lightmap-dilate"];

/// The startup parameter, inside [`RENDER_PARAMETERS`], that builds GTAO into the project, so
/// `ambient-occlusion.technique` can select it.
pub const GTAO_ENABLED_PARAMETER: &str = "gtao.enabled";
/// The startup parameter, inside [`RENDER_PARAMETERS`], that builds CORTAO into the project, so
/// `ambient-occlusion.technique` can select it.
pub const CORTAO_ENABLED_PARAMETER: &str = "cortao.enabled";
/// The startup parameter, inside [`RENDER_PARAMETERS`], that builds SSGI into the project, so `gi.technique` can
/// select it.
pub const SSGI_ENABLED_PARAMETER: &str = "ssgi.enabled";
/// The startup parameter, inside [`RENDER_PARAMETERS`], that builds surfel GI into the project, so `gi.technique` can
/// select it.
pub const SURFEL_GI_ENABLED_PARAMETER: &str = "surfel-gi.enabled";
/// The startup parameter, inside [`RENDER_PARAMETERS`], that builds probe GI into the project, so `gi.technique` can
/// select it.
pub const PROBE_GI_ENABLED_PARAMETER: &str = "probe-gi.enabled";
/// The startup parameter, inside [`RENDER_PARAMETERS`], that builds lightmaps into the project: lightmap UVs in mesh
/// bakes, closest-hit shaders for the lightmap bake, and lightmap reads in material evaluation, so `gi.technique` can
/// select `baked`.
pub const BAKED_GI_ENABLED_PARAMETER: &str = "baked-gi.enabled";
/// The startup parameter, inside [`RENDER_PARAMETERS`], that builds contact shadows into the project. Its runtime
/// value also turns them on and off.
pub const CONTACT_SHADOWS_ENABLED_PARAMETER: &str = "contact-shadows.enabled";
/// The startup parameter, inside [`RENDER_PARAMETERS`], that builds subsurface scattering into the project: the
/// diffuse split in material evaluation, its targets, and the pass that spreads the light.
pub const SUBSURFACE_ENABLED_PARAMETER: &str = "subsurface.enabled";
/// The startup parameter, inside [`RENDER_PARAMETERS`], that builds variable rate shading into the project: the rate
/// and fill pipelines, and the rate test in the material prepasses and evaluation shaders.
pub const SHADING_RATE_ENABLED_PARAMETER: &str = "shading-rate.enabled";
/// The startup parameter, inside [`RENDER_PARAMETERS`], that sets how many directional lights cast shadows, from 1
/// through 4. Above 1, the project builds the code for the suns after the first into the sun visibility shaders.
pub const DIRECTIONAL_LIGHTS_MAX_PARAMETER: &str = "lights.directional.max";
/// The startup parameter, inside [`RENDER_PARAMETERS`], that chooses how material evaluation runs: `pipelines`,
/// `pipeline-tiles`, `uber`, or `deferred`. See [`MaterialEvaluationMode`].
pub const MATERIAL_EVALUATION_PARAMETER: &str = "material-evaluation";
/// The startup parameter, inside [`RENDER_PARAMETERS`], that sets how many of a tile's 64 pixels a pipeline must cover
/// for its list to hold the tile under [`MaterialEvaluationMode::PipelineTiles`], from 1 through 64. The other modes
/// ignore it.
pub const MATERIAL_TILES_THRESHOLD_PARAMETER: &str = "material-tiles.threshold";
/// The tile threshold of [`MaterialEvaluationMode::PipelineTiles`] when [`MATERIAL_TILES_THRESHOLD_PARAMETER`] is
/// absent: a listed tile leaves at most half its threads to the pipeline's other pixels.
pub const DEFAULT_TILE_THRESHOLD: u8 = 32;
/// The tile threshold of pixel lists: one more than a tile's 64 pixels, so no tile is listed and every pixel is listed
/// on its own. See [`VisibilityFeatures::tile_threshold`].
pub(crate) const PIXEL_LISTS_THRESHOLD: u32 = 65;

/// The `MaterialEvaluationMode` enum chooses how the visibility pipeline shades the materials the visibility buffer
/// recorded. The bake and the runtime must agree on it, so it is part of [`VisibilityFeatures`].
///
/// Set it with [`MATERIAL_EVALUATION_PARAMETER`] in `config.json`, then rebake every material.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Hash)]
pub enum MaterialEvaluationMode {
	/// Each material program bakes its own evaluation shader. Three prepasses list each pipeline's pixels, and each
	/// pipeline shades its own list.
	#[default]
	Pipelines,
	/// The shaders and prepasses of [`Self::Pipelines`], but each pipeline's list holds the 8 x 8 tiles where the
	/// pipeline covers at least `threshold` of the 64 pixels, and its pixels of the other tiles one by one. Each
	/// pipeline shades its pixels of its tiles, and the threads of a tile with no pixel of the pipeline shade its other
	/// pixels instead of returning. The bake compiles the prepasses for this mode with `TILE_THRESHOLD_CONSTANT`, and
	/// the loader specializes the evaluation pipelines with it; see `VisibilityFeatures::tile_threshold`.
	PipelineTiles {
		/// How many of a tile's pixels the pipeline must cover for its list to hold the tile, from 1 through 64. At 1
		/// every tile that holds a pixel of the pipeline is listed, and no pixel is listed on its own.
		threshold: u8,
	},
	/// The bake joins every material variant into one shader per phase, which one pass of screen tiles runs without
	/// prepasses. See `VisibilityShaderGenerator::uber_program`.
	Uber,
	/// Like [`Self::Uber`], but the opaque phase's two shaders write a G-buffer in one render pass, and a lighting shader
	/// lights every pixel from it in the same pass, so neither shader holds the other's code. See
	/// `VisibilityShaderGenerator::lighting_program`.
	Deferred,
}

impl MaterialEvaluationMode {
	/// Reports whether the bake assembles the uber material evaluation shaders, so material resources keep their graph
	/// instead of an evaluation shader of their own.
	pub(crate) const fn assembles_materials(self) -> bool {
		matches!(self, Self::Uber | Self::Deferred)
	}

	/// Returns how many of a tile's 64 pixels an evaluation slot must cover for its material list to hold the tile: the
	/// threshold of [`Self::PipelineTiles`], or [`PIXEL_LISTS_THRESHOLD`], which no tile reaches, for the modes that
	/// list pixels or none. One rule then builds every kind of list.
	///
	/// The prepasses read it through [`VisibilityFeatures::tile_threshold_constant`], and the evaluation pipelines
	/// through the `tile_threshold` specialization constant that
	/// [`evaluation_specializations`](super::shader_generator::evaluation_specializations) sets.
	pub(crate) fn tile_threshold(self) -> u32 {
		match self {
			Self::PipelineTiles { threshold } => u32::from(threshold),
			Self::Pipelines | Self::Uber | Self::Deferred => PIXEL_LISTS_THRESHOLD,
		}
	}
}

/// The BESL constant that holds the material prepasses' tile threshold, [`VisibilityFeatures::tile_threshold`].
///
/// The bake declares it in the prepasses from [`VisibilityFeatures::tile_threshold_constant`], so each mode compiles
/// only its own path, with no branch left to run.
pub(crate) const TILE_THRESHOLD_CONSTANT: &str = "TILE_THRESHOLD";

impl std::str::FromStr for MaterialEvaluationMode {
	type Err = String;

	fn from_str(name: &str) -> Result<Self, Self::Err> {
		match name {
			"pipelines" => Ok(Self::Pipelines),
			"pipeline-tiles" => Ok(Self::PipelineTiles {
				threshold: DEFAULT_TILE_THRESHOLD,
			}),
			"uber" => Ok(Self::Uber),
			"deferred" => Ok(Self::Deferred),
			_ => Err(format!(
				"Parameter `{RENDER_PARAMETERS}.{MATERIAL_EVALUATION_PARAMETER}` is invalid. The most likely cause is that `{name}` is not `pipelines`, `pipeline-tiles`, `uber`, or `deferred`. Set it to one of the four in `config.json`."
			)),
		}
	}
}

/// The IDs of the uber material evaluation shaders, in the order of [`UberVariant::ALL`]. Every mode draws the
/// transparent ones forward; [`MaterialEvaluationMode::Uber`] and [`MaterialEvaluationMode::Deferred`] also use the
/// opaque ones, which in the latter are the surface shaders that write the G-buffer. They are resources with no asset
/// behind them: the bake assembles each from every material variant of its kind the store holds.
pub(crate) const UBER_MATERIAL_SHADERS: [&str; 4] = [
	ASSEMBLED_SHADERS[5],
	ASSEMBLED_SHADERS[6],
	ASSEMBLED_SHADERS[7],
	ASSEMBLED_SHADERS[8],
];

/// The `UberVariant` struct names one uber material evaluation shader: the phase it shades, and whether it holds the
/// translucent materials of that phase or the others.
///
/// Translucent materials light their surface from its far side too, which costs every pixel a shader shades, so they
/// get shaders of their own and no other material runs that code. Use it to index the per-shader state of the bake,
/// the loader, and the renderer with [`Self::index`].
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub(crate) struct UberVariant {
	/// The transparent phase's shader when set, the opaque phase's otherwise.
	pub transparent: bool,
	/// The shader of the phase's translucent materials when set, see
	/// [`resource_management::formats::bemx::Graph::is_translucent`].
	pub translucent: bool,
}

impl UberVariant {
	/// Every variant, in the order of [`UBER_MATERIAL_SHADERS`] and of [`Self::index`]: the transparent phase's, which
	/// every mode bakes, then the opaque phase's, each phase's translucent shader after its other one.
	pub(crate) const ALL: [Self; 4] = [
		Self::new(true, false),
		Self::new(true, true),
		Self::new(false, false),
		Self::new(false, true),
	];

	pub(crate) const fn new(transparent: bool, translucent: bool) -> Self {
		Self {
			transparent,
			translucent,
		}
	}

	/// Returns the variant that shades a material in `mode`, given whether it is blended (`transparent`) and
	/// `translucent`. In [`MaterialEvaluationMode::Deferred`], opaque surface shaders only write the G-buffer (no
	/// lighting), so all opaque materials share one surface draw (`Self::BACKGROUND`) regardless of translucency.
	pub(crate) const fn for_material(mode: MaterialEvaluationMode, transparent: bool, translucent: bool) -> Self {
		let split_translucent = transparent || !matches!(mode, MaterialEvaluationMode::Deferred);
		Self::new(transparent, translucent && split_translucent)
	}

	/// Returns the variant whose shader holds the arm `key` of a material of the transparent phase when `transparent`
	/// is set, of the opaque one otherwise. The key's lowest bit marks a translucent material; see
	/// [`super::shader_generator::uber_arm_key`].
	pub(crate) const fn of_arm(key: u32, transparent: bool) -> Self {
		Self::new(transparent, key & 1 != 0)
	}

	/// Returns whether a project in `mode` loads the variant's shader: every mode draws the transparent phase with its
	/// shaders, and only the modes that [assemble materials](MaterialEvaluationMode::assembles_materials) shade the
	/// opaque phase with them.
	pub(crate) const fn loads_in(self, mode: MaterialEvaluationMode) -> bool {
		self.transparent || mode.assembles_materials()
	}

	/// Returns the variant's position in [`Self::ALL`].
	pub(crate) const fn index(self) -> usize {
		2 * !self.transparent as usize + self.translucent as usize
	}

	/// The shader that writes the background: the opaque phase's shader of the materials that are not translucent.
	/// Material evaluation dispatches it every frame.
	pub(crate) const BACKGROUND: Self = Self::new(false, false);

	/// Returns the variant's evaluation slot in its phase's material list. A phase lists at most its two shaders, and
	/// an instance activates the slot of its material's, so a frame without translucent instances skips their shader.
	pub(crate) const fn evaluation_index(self) -> u32 {
		self.translucent as u32
	}

	/// Returns the variant's shader ID.
	pub(crate) const fn shader(self) -> &'static str {
		UBER_MATERIAL_SHADERS[self.index()]
	}
}

/// The IDs of the coverage shaders, the masked visibility pass's fragment then the masked shadow passes', which every
/// mode uses. The bake assembles each from every masked material variant the store holds, with one arm per distinct
/// `opacity` program.
pub(crate) const COVERAGE_SHADERS: [&str; 2] = [ASSEMBLED_SHADERS[0], ASSEMBLED_SHADERS[1]];

/// The IDs of the impostor raster shaders, the impostor layer's visibility fragment then its shadow passes', which
/// every mode uses. The bake assembles each from every `Impostor` domain material variant the store holds, with one arm
/// per distinct program and set of static values; see the impostors reference.
pub(crate) const IMPOSTOR_SHADERS: [&str; 2] = [ASSEMBLED_SHADERS[2], ASSEMBLED_SHADERS[3]];

/// The ID of the impostor bake shader, which only impostor bakes ask for. A model's bake assembles it from the model's
/// own opaque and masked material variants, with one arm per distinct program and set of static values; no bake
/// assembles it from the whole store.
pub(crate) const IMPOSTOR_BAKE_SHADER: &str = "byte_engine/rendering/visibility/impostor-bake.uber";

/// The ID of the displacement shader, which every mode uses. The bake assembles it from every material variant the store
/// holds whose graph displaces, with one arm per distinct `displacement` program.
pub(crate) const DISPLACEMENT_SHADER: &str = ASSEMBLED_SHADERS[4];

/// The ID of the deferred lighting shader, which only [`MaterialEvaluationMode::Deferred`] uses. The bake assembles it
/// with the uber shaders, though it holds no material's arm.
pub(crate) const LIGHTING_SHADER: &str = ASSEMBLED_SHADERS[9];

/// The ID of the deferred local-lights shader, drawn additively after [`LIGHTING_SHADER`] only when a frame has local
/// lights, keeping the local-light shadow filters out of the primary lighting shader's register footprint.
pub(crate) const LIGHTING_LOCAL_SHADER: &str = ASSEMBLED_SHADERS[10];

/// How many assembled shaders every mode bakes: the [`COVERAGE_SHADERS`], the [`IMPOSTOR_SHADERS`], the
/// [`DISPLACEMENT_SHADER`], and the transparent [`UBER_MATERIAL_SHADERS`].
const EVERY_MODE_SHADERS: usize = COVERAGE_SHADERS.len() + IMPOSTOR_SHADERS.len() + 3;

/// How many assembled shaders [`MaterialEvaluationMode::Uber`] bakes: those of every mode, then the opaque
/// [`UBER_MATERIAL_SHADERS`].
const UBER_MODE_SHADERS: usize = COVERAGE_SHADERS.len() + IMPOSTOR_SHADERS.len() + 1 + UBER_MATERIAL_SHADERS.len();

/// Every assembled shader: the [`COVERAGE_SHADERS`], the [`IMPOSTOR_SHADERS`], the [`DISPLACEMENT_SHADER`], and the transparent
/// [`UBER_MATERIAL_SHADERS`], which every mode bakes, then the opaque ones, then [`LIGHTING_SHADER`] and
/// [`LIGHTING_LOCAL_SHADER`].
const ASSEMBLED_SHADERS: [&str; 11] = [
	"byte_engine/rendering/visibility/masked-visibility-coverage.uber",
	"byte_engine/rendering/visibility/masked-depth-coverage.uber",
	"byte_engine/rendering/visibility/impostor-visibility.uber",
	"byte_engine/rendering/visibility/impostor-depth.uber",
	"byte_engine/rendering/visibility/displacement.uber",
	"byte_engine/rendering/visibility/material-evaluation-transparent.uber",
	"byte_engine/rendering/visibility/material-evaluation-transparent-translucent.uber",
	"byte_engine/rendering/visibility/material-evaluation-opaque.uber",
	"byte_engine/rendering/visibility/material-evaluation-opaque-translucent.uber",
	"byte_engine/rendering/visibility/material-lighting.uber",
	"byte_engine/rendering/visibility/material-lighting-local.uber",
];

/// The `VisibilityFeatures` struct records which optional visibility features a project builds into its shaders.
///
/// Use it to keep one decision in step across baking and rendering. A left-out feature adds no code to shaders and no
/// pipelines to the resource store, and the runtime cannot turn it on.
///
/// Shaders mark a feature's code with a statement that reads a member named after it, such as
/// `when push_constant.ssgi != 0 { ... }`, or for debug views any member starting with `debug_view_`, such as
/// `when parameters.debug_view_normals { ... }`. The shader generators drop those statements for a left-out feature,
/// so the bindings only they use are left out too.
/// Code that serves every source of indirect diffuse light, SSGI, surfel GI, probe GI, or lightmaps, reads
/// `indirect_diffuse` and stays while any of them is built in.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub struct VisibilityFeatures {
	/// Whether GTAO can evaluate the ambient occlusion that reaches material evaluation.
	pub gtao: bool,
	/// Whether CORTAO can evaluate the ambient occlusion that reaches material evaluation.
	pub cortao: bool,
	/// Whether screen-space global illumination reaches material evaluation.
	pub ssgi: bool,
	/// Whether ray-traced surfel global illumination reaches material evaluation, in place of SSGI on a device that
	/// traces rays.
	pub surfel_gi: bool,
	/// Whether ray-traced probe global illumination reaches material evaluation, in place of SSGI on a device that
	/// traces rays.
	pub probe_gi: bool,
	/// Whether lightmaps BELD bakes from levels reach material evaluation, and meshes bake the lightmap UVs they need.
	pub baked_gi: bool,
	/// Whether the contact-shadow trace runs after the sun visibility resolve and multiplies its rays into the result.
	pub contact_shadows: bool,
	/// Whether virtual shadow maps are built into the project's shaders and pipelines. When false (the default cascade
	/// technique), virtual shadow sampling, page marking/drawing, and `OCCLUSION_PAGES` task culling are stripped.
	pub virtual_shadows: bool,
	/// Whether subsurface materials spread their diffuse light beneath their surface, through material evaluation's
	/// subsurface outputs and the subsurface pass after it.
	pub subsurface: bool,
	/// Whether the opaque phase shades coarse blocks of pixels once where the difference wouldn't show, through the rate
	/// image the shading rate stage writes and the fill stage that copies each block's shaded pixel; see the variable
	/// rate shading reference.
	pub shading_rate: bool,
	/// How many directional lights cast shadows, from 1 through 4. With one, the sun visibility resolve and the
	/// contact-shadow trace hold no code for the suns after the first, which keeps the first sun's inputs out of
	/// registers once its own resolve is done with them. Shadow selection gives no more suns a shadow map.
	pub shadowed_suns: usize,
	/// Whether passes can show their debug views; see [`crate::rendering::DebugViews`].
	pub debug_views: bool,
	/// How material evaluation runs, which decides what material bakes store.
	pub material_evaluation: MaterialEvaluationMode,
}

impl VisibilityFeatures {
	/// Returns the fingerprint of the shader generators built with these features: the features themselves, the
	/// generators' code, and whether this is a debug build, which decides how shaders are generated and compiled.
	///
	/// [`VisibilityShaderGenerator`](super::super::VisibilityShaderGenerator) and
	/// [`CommonShaderGenerator`] report it as their
	/// identity, so the asset manager bakes a shader again when any of the three changes.
	pub(crate) fn generator_identity(&self) -> u64 {
		use std::hash::{Hash as _, Hasher as _};

		let mut hasher = utils::hash::FxHasher::with_seed(961961961961961);
		self.hash(&mut hasher);
		env!("BYTE_ENGINE_RENDERING_CODE_HASH").hash(&mut hasher);
		cfg!(debug_assertions).hash(&mut hasher);
		hasher.finish()
	}
}

impl Default for VisibilityFeatures {
	/// Every rendering feature but the ray-traced GI techniques, and debug views in debug builds only.
	fn default() -> Self {
		Self {
			gtao: true,
			// GTAO evaluates ambient occlusion unless a project picks CORTAO, so only those projects carry its shaders.
			cortao: false,
			ssgi: true,
			surfel_gi: false,
			probe_gi: false,
			baked_gi: false,
			contact_shadows: true,
			// Cascades are the default directional shadow technique; only projects selecting `virtual` build VSM code.
			virtual_shadows: false,
			// Its targets and pass cost every frame, so only projects that draw skin or wax build it in.
			subsurface: false,
			// The rate stage and the fill cost every frame, so projects opt in once they measure a gain.
			shading_rate: false,
			// Most scenes have one sun, and code for more costs every pixel of the sun visibility resolve.
			shadowed_suns: 1,
			debug_views: cfg!(debug_assertions),
			material_evaluation: MaterialEvaluationMode::default(),
		}
	}
}

impl VisibilityFeatures {
	/// Reads the feature set from the `render` subtree of the startup parameters, such as
	/// `app.parameters().scope("render")`, keeping every feature whose parameter is absent.
	///
	/// # Panics
	///
	/// Panics when a feature parameter is neither `true` nor `false`, the shadowed sun count is not 1 through 4, or
	/// the material evaluation mode is not `pipelines`, `uber`, or `deferred`.
	pub fn from_parameters(parameters: impl Parameters) -> Self {
		let defaults = Self::default();
		let built_in = |name: &str, default: bool| {
			parameters.get_parameter(name).map_or(default, |parameter| {
				parameter.as_bool().unwrap_or_else(|| {
					panic!(
						"Parameter `{RENDER_PARAMETERS}.{name}` is invalid. The most likely cause is that `{}` is neither `true` nor `false`.",
						parameter.value()
					)
				})
			})
		};
		Self {
			gtao: built_in(GTAO_ENABLED_PARAMETER, defaults.gtao),
			cortao: built_in(CORTAO_ENABLED_PARAMETER, defaults.cortao),
			ssgi: built_in(SSGI_ENABLED_PARAMETER, defaults.ssgi),
			surfel_gi: built_in(SURFEL_GI_ENABLED_PARAMETER, defaults.surfel_gi),
			probe_gi: built_in(PROBE_GI_ENABLED_PARAMETER, defaults.probe_gi),
			baked_gi: built_in(BAKED_GI_ENABLED_PARAMETER, defaults.baked_gi),
			contact_shadows: built_in(CONTACT_SHADOWS_ENABLED_PARAMETER, defaults.contact_shadows),
			virtual_shadows: parameters
				.get_parameter(super::super::DIRECTIONAL_SHADOW_TECHNIQUE_PARAMETER)
				.map_or(defaults.virtual_shadows, |parameter| {
					parameter
						.value()
						.parse::<super::super::DirectionalShadowTechnique>()
						.unwrap_or_else(|error| panic!("{error}"))
						== super::super::DirectionalShadowTechnique::Virtual
				}),
			subsurface: built_in(SUBSURFACE_ENABLED_PARAMETER, defaults.subsurface),
			shading_rate: built_in(SHADING_RATE_ENABLED_PARAMETER, defaults.shading_rate),
			shadowed_suns: parameters
				.get_parameter(DIRECTIONAL_LIGHTS_MAX_PARAMETER)
				.map_or(defaults.shadowed_suns, |parameter| {
					parameter
						.parse::<usize>()
						.ok()
						.filter(|suns| (1..=super::super::layout::MAX_DIRECTIONAL_SHADOW_COUNT).contains(suns))
						.unwrap_or_else(|| {
							panic!(
								"Parameter `{RENDER_PARAMETERS}.{DIRECTIONAL_LIGHTS_MAX_PARAMETER}` is invalid. The most likely cause is that `{}` is not a whole number from 1 through {}. Set it to how many directional lights cast shadows.",
								parameter.value(),
								super::super::layout::MAX_DIRECTIONAL_SHADOW_COUNT
							)
						})
				}),
			debug_views: built_in(DEBUG_VIEWS_ENABLED_PARAMETER, defaults.debug_views),
			material_evaluation: match parameters
				.get_parameter(MATERIAL_EVALUATION_PARAMETER)
				.map_or(defaults.material_evaluation, |parameter| {
					parameter.value().parse().unwrap_or_else(|error: String| panic!("{error}"))
				}) {
				MaterialEvaluationMode::PipelineTiles { .. } => MaterialEvaluationMode::PipelineTiles {
					threshold: parameters
						.get_parameter(MATERIAL_TILES_THRESHOLD_PARAMETER)
						.map_or(DEFAULT_TILE_THRESHOLD, |parameter| {
							parameter
								.parse::<u8>()
								.ok()
								.filter(|threshold| (1..=64).contains(threshold))
								.unwrap_or_else(|| {
									panic!(
										"Parameter `{RENDER_PARAMETERS}.{MATERIAL_TILES_THRESHOLD_PARAMETER}` is invalid. The most likely cause is that `{}` is not a whole number from 1 through 64. Set it to how many of a tile's 64 pixels a pipeline must cover for its list to hold the tile.",
										parameter.value()
									)
								})
						}),
				},
				mode => mode,
			},
		}
	}

	/// Returns whether a built-in technique traces rays, so materials need closest-hit shaders and the device needs ray
	/// tracing.
	pub fn traces_rays(&self) -> bool {
		self.surfel_gi || self.probe_gi
	}

	/// Returns whether materials need closest-hit shaders: a built-in technique traces rays at runtime, or the lightmap
	/// bake traces them in BELD.
	pub fn generates_hit_shaders(&self) -> bool {
		self.traces_rays() || self.baked_gi
	}

	/// Returns each feature's shader member name, or a prefix of member names when it ends in `_`, the directory under
	/// `byte_engine/rendering/` and the stems of the engine assets only it uses, and whether the project builds it in.
	/// Each stem names a pipeline and its shader, or a shader the engine assembles a pipeline from, which takes a row of
	/// its own.
	fn table(&self) -> [(&'static str, &'static str, &'static [&'static str], bool); 23] {
		use super::super::ray_tracing::{DEFAULT_HIT_SHADERS, PROBE_SHADING_SHADERS, SURFEL_SHADING_SHADERS};
		[
			("gtao", "visibility/", &GTAO_PIPELINES, self.gtao),
			("cortao", "visibility/", &CORTAO_PIPELINES, self.cortao),
			// Material evaluation reads ambient occlusion from the same images whichever technique wrote them, and the
			// techniques share their denoise.
			(
				"ambient_occlusion",
				"visibility/",
				&AMBIENT_OCCLUSION_PIPELINES,
				self.gtao || self.cortao,
			),
			("ssgi", "visibility/", &SSGI_PIPELINES, self.ssgi),
			// Only SSGI rays read the diffuse light opaque surfaces leave, so its writes and image go with SSGI.
			("diffuse_radiance_map", "visibility/", &[], self.ssgi),
			("surfel_gi", "visibility/", &SURFEL_GI_PIPELINES, self.surfel_gi),
			("surfel_gi", "visibility/", &SURFEL_SHADING_SHADERS, self.surfel_gi),
			("probe_gi", "visibility/", &PROBE_GI_PIPELINES, self.probe_gi),
			("probe_gi", "visibility/", &PROBE_SHADING_SHADERS, self.probe_gi),
			// Every ray tracing pipeline, the lightmap bake's included, runs the default closest hit for the materials whose
			// own hit group it lacks, and both runtime techniques sort their hits with the same pipelines.
			(
				"traces_rays",
				"visibility/",
				&DEFAULT_HIT_SHADERS,
				self.generates_hit_shaders(),
			),
			("traces_rays", "visibility/", &RAY_HIT_PIPELINES, self.traces_rays()),
			// Material evaluation reads indirect diffuse light from the same images whichever source wrote them.
			(
				"indirect_diffuse",
				"visibility/",
				&[],
				self.ssgi || self.surfel_gi || self.probe_gi || self.baked_gi,
			),
			// Material evaluation samples `lightmaps` only in its lightmap branch, and BELD bakes them with the lightmap
			// shaders.
			("lightmaps", "lightmaps/", &LIGHTMAP_BAKE_SHADERS, self.baked_gi),
			(
				"contact_shadows",
				"visibility/",
				&CONTACT_SHADOW_PIPELINES,
				self.contact_shadows,
			),
			// Virtual shadow sampling (`virtual_shadows` / `virtual_shadow`) and task page culling (`OCCLUSION_PAGES`).
			(
				"virtual_shadows",
				"visibility/",
				&VIRTUAL_SHADOW_PIPELINES,
				self.virtual_shadows,
			),
			("virtual_shadow", "visibility/", &[], self.virtual_shadows),
			("OCCLUSION_PAGES", "visibility/", &[], self.virtual_shadows),
			// Material evaluation's subsurface outputs and images all start with this prefix.
			("subsurface_", "visibility/", &SUBSURFACE_PIPELINES, self.subsurface),
			// The prepasses and evaluation shaders read the rate image through this member, and only its passes use the
			// pipelines.
			("shading_rate", "visibility/", &SHADING_RATE_PIPELINES, self.shading_rate),
			// The sun visibility resolve and the contact-shadow trace resolve the suns after the first in blocks that read
			// this member.
			("later_suns", "visibility/", &[], self.shadowed_suns > 1),
			("debug_view_", "debug-view/", &DEBUG_VIEW_PIPELINES, self.debug_views),
			// Only per-material evaluation shaders read the lists the prepasses write.
			(
				"pixel_mapping",
				"visibility/",
				&MATERIAL_PREPASS_PIPELINES,
				!self.material_evaluation.assembles_materials(),
			),
			// No shader reads a member of this name; the row only keeps the deferred render pass's assets out of other
			// modes' bakes.
			(
				"deferred_render_pass",
				"visibility/",
				&DEFERRED_PIPELINES,
				self.material_evaluation == MaterialEvaluationMode::Deferred,
			),
		]
	}

	/// Returns whether the engine asset `id` is only used by a left-out feature, so a bake can skip it.
	pub fn excludes(&self, id: &str) -> bool {
		// Each pipeline and its shader share a stem, such as `ssgi-trace.pipeline` and `ssgi-trace.besl`.
		let Some((path, extension)) = id
			.strip_prefix("byte_engine/rendering/")
			.and_then(|file| file.rsplit_once('.'))
		else {
			return false;
		};
		matches!(extension, "pipeline" | "besl")
			&& self.table().iter().any(|(_, directory, pipelines, built_in)| {
				!built_in && path.strip_prefix(directory).is_some_and(|stem| pipelines.contains(&stem))
			})
	}

	/// Returns the IDs of the resources a bake assembles from every material variant the store holds, which it must
	/// bake after every material, and every time, because a freshness check cannot see the set of materials change.
	pub fn assembled_resources(&self) -> &'static [&'static str] {
		match self.material_evaluation {
			MaterialEvaluationMode::Pipelines | MaterialEvaluationMode::PipelineTiles { .. } => {
				&ASSEMBLED_SHADERS[..EVERY_MODE_SHADERS]
			}
			MaterialEvaluationMode::Uber => &ASSEMBLED_SHADERS[..UBER_MODE_SHADERS],
			MaterialEvaluationMode::Deferred => &ASSEMBLED_SHADERS,
		}
	}

	/// Removes the code of every left-out feature from `statements`, so a shader carries none of it.
	pub(crate) fn remove_left_out_code(&self, statements: &mut Vec<Node<'_>>) {
		for (member, _, _, built_in) in self.table() {
			if !built_in {
				remove_statements_reading(statements, member);
			}
		}
		if !self.baked_gi {
			remove_statements_reading(statements, "lightmap_");
		}
	}

	/// Returns the [`MaterialEvaluationMode::tile_threshold`] of the project's mode.
	pub(crate) fn tile_threshold(&self) -> u32 {
		self.material_evaluation.tile_threshold()
	}

	/// Returns the declaration of [`TILE_THRESHOLD_CONSTANT`] for this project's mode. A bake adds it to the material
	/// prepasses, so the shader compiler folds the branches on it, and a prepass runs only its mode's code.
	pub(crate) fn tile_threshold_constant(&self) -> Node<'static> {
		Node::constant(
			TILE_THRESHOLD_CONSTANT,
			"u32",
			Node::literal_expression(self.tile_threshold().to_string()),
		)
	}
}

/// The engine assets only debug views use: the pass that tiles the shown views into the output.
const DEBUG_VIEW_PIPELINES: [&str; 1] = ["present"];

/// The `CommonShaderGenerator` struct prepares standalone shaders, such as the engine's render passes, for baking.
///
/// Install it on the standalone BESL handler. It gives every shader the common helper module and removes the code of
/// the visibility features the project leaves out; see [`VisibilityFeatures`]. It parses the common module once when it
/// is created, so repeated shader builds only clone the owned syntax tree.
#[derive(Clone)]
pub struct CommonShaderGenerator {
	module: [besl::parser::Node<'static>; 2],
	features: VisibilityFeatures,
}

impl CommonShaderGenerator {
	/// Creates the generator for a project whose `render` parameters, such as `app.parameters().scope("render")`,
	/// select the features it builds in; see [`VisibilityFeatures::from_parameters`].
	///
	/// Next, install it with [`AssetManager::set_program_transform`](resource_management::asset::manager::AssetManager::set_program_transform).
	pub fn new(parameters: impl Parameters) -> Self {
		Self::with_features(VisibilityFeatures::from_parameters(parameters))
	}

	/// Creates the generator for a project that builds in `features`.
	pub fn with_features(features: VisibilityFeatures) -> Self {
		Self {
			module: common_shader_module(),
			features,
		}
	}
}

impl ProgramTransform for CommonShaderGenerator {
	fn identity(&self) -> u64 {
		self.features.generator_identity()
	}

	fn transform<'a>(&self, mut root: besl::parser::Node<'a>) -> besl::parser::Node<'a> {
		// A feature's code sits in `main`; helpers it alone calls drop out because backends emit only what `main` reaches.
		if let Some(besl::parser::Nodes::Function { statements, .. }) = root.get_mut("main").map(|main| main.node_mut()) {
			self.features.remove_left_out_code(statements);
		}
		// Virtual shadow guards also live inside shared sun-shadow and fog helpers.
		if !self.features.virtual_shadows
			&& let Nodes::Scope { children, .. } = root.node_mut()
		{
			for child in children {
				if let Nodes::Function { statements, .. } = child.node_mut() {
					remove_statements_reading(statements, "virtual_shadows");
					remove_statements_reading(statements, "virtual_shadow");
				}
			}
		}
		root.add(self.module.to_vec());
		// The material prepasses compile for the project's tile threshold; a shader that never reads the constant drops
		// it, as it drops any declaration `main` doesn't reach.
		root.add(vec![self.features.tile_threshold_constant()]);

		root
	}
}

/// Removes every statement, at any depth, that reads the member `name`, or any member starting with `name` when it ends
/// in `_`: a conditional whose condition reads it, with its whole block, and any other statement that reads it, such as
/// a `let` or a `write`.
///
/// A removed `let` takes the statements after it that read its local with it, so a feature's code may keep a value
/// in a local, as in `let slot: u32 = parameters.debug_view_first_slot; when parameters.debug_view_normals { ... }`.
///
/// A conditional or loop that does not read it keeps its block, minus the statements inside that do. Backends emit
/// only what `main` reaches, so this also drops the bindings and helpers only the removed statements used.
pub(crate) fn remove_statements_reading<'a>(statements: &mut Vec<Node<'a>>, name: &'a str) {
	remove_statements_reading_any(statements, &mut vec![Cow::Borrowed(name)]);
}

/// Removes the statements that read any of `names`, adding the local of each removed `let` to `names` for the
/// statements after it. A nested block's removed locals go out of scope when the block ends.
fn remove_statements_reading_any<'a>(statements: &mut Vec<Node<'a>>, names: &mut Vec<Cow<'a, str>>) {
	let reads_any = |node: &mut Node<'a>, names: &[Cow<'a, str>]| {
		let mut reads = false;
		walk_expressions(node, &mut |expression| {
			// A name ending in `_` is a prefix, which a feature uses to mark code that reads any of several members.
			reads |= matches!(expression, Expressions::Member { name } if names.iter().any(|read| read == name || (read.ends_with('_') && name.starts_with(read.as_ref()))));
		});
		reads
	};
	// Runs `remove` on a nested block, then forgets the locals the block declared.
	let in_scope = |names: &mut Vec<Cow<'a, str>>, statements: &mut Vec<Node<'a>>| {
		let outer = names.len();
		remove_statements_reading_any(statements, names);
		names.truncate(outer);
	};

	statements.retain_mut(|statement| match statement.node_mut() {
		Nodes::ForLoop { statements, .. } => {
			in_scope(names, statements);
			true
		}
		Nodes::When { scrutinee, arms } => {
			// A branch on a removed value can't be decided, so it goes with the value, arms and all.
			if reads_any(scrutinee, names) {
				return false;
			}
			for arm in arms {
				in_scope(names, &mut arm.statements);
			}
			true
		}
		_ => {
			if !reads_any(statement, names) {
				return true;
			}
			// The statements after this one can't read a local it declared.
			walk_expressions(statement, &mut |expression| {
				if let Expressions::VariableDeclaration { name, .. } = expression {
					names.push(name.clone());
				}
			});
			false
		}
	});
}

/// Visits every expression under a function body, parents before children.
fn walk_expressions<'a>(node: &mut Node<'a>, visit: &mut impl FnMut(&mut Expressions<'a>)) {
	match node.node_mut() {
		Nodes::Function { statements, .. } => statements.iter_mut().for_each(|statement| walk_expressions(statement, visit)),
		Nodes::When { scrutinee, arms } => {
			walk_expressions(scrutinee, visit);
			arms.iter_mut()
				.flat_map(|arm| &mut arm.statements)
				.for_each(|statement| walk_expressions(statement, visit));
		}
		Nodes::ForLoop {
			initializer,
			condition,
			update,
			statements,
		} => {
			walk_expressions(initializer, visit);
			walk_expressions(condition, visit);
			walk_expressions(update, visit);
			statements.iter_mut().for_each(|statement| walk_expressions(statement, visit));
		}
		Nodes::Expression(expression) => {
			visit(expression);
			match expression {
				Expressions::Call { parameters, .. } | Expressions::Expression(parameters) => {
					parameters.iter_mut().for_each(|parameter| walk_expressions(parameter, visit));
				}
				Expressions::RecordLiteral { fields } => {
					fields.iter_mut().for_each(|field| walk_expressions(&mut field.value, visit))
				}
				Expressions::Accessor { left, right } | Expressions::Operator { left, right, .. } => {
					walk_expressions(left, visit);
					walk_expressions(right, visit);
				}
				Expressions::Unary { operand, .. } => walk_expressions(operand, visit),
				Expressions::Return { value: Some(value) } | Expressions::Yield { value } => walk_expressions(value, visit),
				Expressions::Macro { body, .. } => walk_expressions(body, visit),
				Expressions::Return { value: None }
				| Expressions::Member { .. }
				| Expressions::Literal { .. }
				| Expressions::VariableDeclaration { .. }
				| Expressions::Continue
				| Expressions::Break
				| Expressions::Bail => {}
				Expressions::Propagate { call } => walk_expressions(call, visit),
			}
		}
		_ => {}
	}
}

#[cfg(test)]
mod tests {
	use resource_management::parameters::Parameter;

	use super::*;

	#[test]
	fn each_parameter_leaves_out_its_feature_and_its_assets() {
		let cases = [
			(GTAO_ENABLED_PARAMETER, "gtao"),
			(SSGI_ENABLED_PARAMETER, "ssgi-temporal"),
			(SURFEL_GI_ENABLED_PARAMETER, "surfel-resolve"),
			(CONTACT_SHADOWS_ENABLED_PARAMETER, "contact-shadows"),
		];
		for (parameter, pipeline) in cases {
			// The first value of a name wins, so the case's own parameter turns its feature off, and surfel GI, which
			// is off by default, is on for the others.
			let features = VisibilityFeatures::from_parameters(
				&[
					Parameter::new(parameter, "false"),
					Parameter::new(SURFEL_GI_ENABLED_PARAMETER, "true"),
				][..],
			);

			for extension in ["pipeline", "besl"] {
				assert!(
					features.excludes(&format!("byte_engine/rendering/visibility/{pipeline}.{extension}")),
					"parameter: {parameter}"
				);
			}
			// Each feature leaves the others' assets alone.
			let excluded = cases
				.iter()
				.filter(|(_, pipeline)| features.excludes(&format!("byte_engine/rendering/visibility/{pipeline}.pipeline")));
			assert_eq!(excluded.count(), 1, "parameter: {parameter}");
		}
	}

	/// Verifies CORTAO is left out unless a project asks for it, and that the denoise both ambient occlusion techniques
	/// share stays while either is built in.
	#[test]
	fn ambient_occlusion_techniques_share_the_denoise_only_one_of_them_needs() {
		let asset = |stem: &str| format!("byte_engine/rendering/visibility/{stem}.pipeline");
		let features = |gtao: &str, cortao: &str| {
			VisibilityFeatures::from_parameters(
				&[
					Parameter::new(GTAO_ENABLED_PARAMETER, gtao),
					Parameter::new(CORTAO_ENABLED_PARAMETER, cortao),
				][..],
			)
		};

		let defaults = VisibilityFeatures::default();
		assert!(defaults.excludes(&asset("cortao")) && defaults.excludes(&asset("cortao-prepass")));
		assert!(!defaults.excludes(&asset("gtao")) && !defaults.excludes(&asset("ambient-occlusion-upscale")));

		let only_cortao = features("false", "true");
		assert!(only_cortao.excludes(&asset("gtao")));
		assert!(!only_cortao.excludes(&asset("cortao")) && !only_cortao.excludes(&asset("ambient-occlusion-blur-x")));

		let neither = features("false", "false");
		for stem in [
			"gtao",
			"cortao",
			"cortao-prepass",
			"ambient-occlusion-blur-x",
			"ambient-occlusion-upscale",
		] {
			assert!(neither.excludes(&asset(stem)), "{stem}");
		}
	}

	#[test]
	fn ray_traced_gi_parameters_leave_out_every_asset_of_their_technique() {
		// The compute passes have pipeline assets, and the shade pass's ray tracing shaders have only their shaders.
		for (parameter, prefix, pipeline) in [
			(SURFEL_GI_ENABLED_PARAMETER, "surfel-", "surfel-count.pipeline"),
			(PROBE_GI_ENABLED_PARAMETER, "probe-", "probe-update.pipeline"),
		] {
			let left_out = VisibilityFeatures::from_parameters(&[Parameter::new(parameter, "false")][..]);
			let built_in = VisibilityFeatures::from_parameters(&[Parameter::new(parameter, "true")][..]);
			let directory = concat!(env!("CARGO_MANIFEST_DIR"), "/assets/rendering/visibility");
			let assets: Vec<String> = std::fs::read_dir(directory)
				.expect("the visibility assets")
				.map(|entry| {
					entry
						.expect("a visibility asset")
						.file_name()
						.into_string()
						.expect("a UTF-8 file name")
				})
				.filter(|name| name.starts_with(prefix) && (name.ends_with(".besl") || name.ends_with(".pipeline")))
				.collect();

			assert!(assets.iter().any(|asset| asset == pipeline), "{assets:?}");
			assert!(
				assets.iter().any(|asset| *asset == format!("{prefix}shade.besl")),
				"{assets:?}"
			);
			for asset in &assets {
				let id = format!("byte_engine/rendering/visibility/{asset}");
				assert!(left_out.excludes(&id), "a bake without {parameter} should leave out {asset}");
				assert!(!built_in.excludes(&id), "a bake with {parameter} should keep {asset}");
			}
		}
	}

	#[test]
	fn the_default_hit_stays_while_either_technique_traces_rays() {
		let default_hit = "byte_engine/rendering/visibility/default-hit.besl";
		let features = |surfel_gi, probe_gi| VisibilityFeatures {
			surfel_gi,
			probe_gi,
			..VisibilityFeatures::default()
		};

		assert!(features(false, false).excludes(default_hit));
		assert!(!features(true, false).excludes(default_hit));
		assert!(!features(false, true).excludes(default_hit));
		// Each technique keeps only its own shade pass.
		assert!(features(false, true).excludes("byte_engine/rendering/visibility/surfel-shade.besl"));
		assert!(features(true, false).excludes("byte_engine/rendering/visibility/probe-shade.besl"));
	}

	#[test]
	fn debug_views_parameter_leaves_out_the_present_pass() {
		let left_out = VisibilityFeatures::from_parameters(&[Parameter::new(DEBUG_VIEWS_ENABLED_PARAMETER, "false")][..]);
		let built_in = VisibilityFeatures::from_parameters(&[Parameter::new(DEBUG_VIEWS_ENABLED_PARAMETER, "true")][..]);

		assert!(!left_out.debug_views);
		assert!(built_in.debug_views);
		for extension in ["pipeline", "besl"] {
			let id = format!("byte_engine/rendering/debug-view/present.{extension}");
			assert!(left_out.excludes(&id));
			assert!(!built_in.excludes(&id));
		}
		assert!(!left_out.excludes("byte_engine/rendering/visibility/gtao.pipeline"));
	}

	/// Verifies missing parameters keep the default features, which leave out surfel GI and subsurface scattering and
	/// shadow one sun, and that each parameter builds its feature in. Surfel GI takes the place of SSGI only at runtime,
	/// so building it in leaves SSGI and its assets in.
	#[test]
	fn parameters_build_in_what_the_defaults_leave_out() {
		let defaults = VisibilityFeatures::from_parameters(&[][..] as &[Parameter]);
		assert_eq!(defaults, VisibilityFeatures::default());
		assert_eq!(
			(defaults.surfel_gi, defaults.subsurface, defaults.shadowed_suns),
			(false, false, 1)
		);
		assert!(!defaults.excludes("byte_engine/rendering/visibility/gtao.pipeline"));
		assert!(defaults.excludes("byte_engine/rendering/visibility/subsurface.pipeline"));

		let built_in = VisibilityFeatures::from_parameters(
			&[
				Parameter::new(SURFEL_GI_ENABLED_PARAMETER, "true"),
				Parameter::new(SUBSURFACE_ENABLED_PARAMETER, "true"),
				Parameter::new(DIRECTIONAL_LIGHTS_MAX_PARAMETER, "3"),
			][..],
		);
		assert!(built_in.surfel_gi && built_in.ssgi && built_in.subsurface);
		assert_eq!(built_in.shadowed_suns, 3);
		for asset in ["ssgi-trace.pipeline", "subsurface.pipeline", "subsurface.besl"] {
			assert!(
				!built_in.excludes(&format!("byte_engine/rendering/visibility/{asset}")),
				"{asset}"
			);
		}
	}

	#[test]
	fn shared_assets_stay_when_every_feature_is_left_out() {
		let features = VisibilityFeatures {
			gtao: false,
			cortao: false,
			ssgi: false,
			surfel_gi: false,
			probe_gi: false,
			baked_gi: false,
			contact_shadows: false,
			virtual_shadows: false,
			subsurface: false,
			shading_rate: false,
			shadowed_suns: 1,
			debug_views: false,
			material_evaluation: MaterialEvaluationMode::Pipelines,
		};

		// The depth pyramid and the sun visibility resolve also serve passes that always run.
		for asset in ["depth-pyramid.besl", "sun-visibility.pipeline", "sun-visibility.besl"] {
			assert!(
				!features.excludes(&format!("byte_engine/rendering/visibility/{asset}")),
				"asset: {asset}"
			);
		}
	}

	#[test]
	fn material_evaluation_mode_keeps_its_own_assets() {
		let mode = |value| VisibilityFeatures::from_parameters(&[Parameter::new(MATERIAL_EVALUATION_PARAMETER, value)][..]);
		let (pipelines, pipeline_tiles, uber, deferred) =
			(mode("pipelines"), mode("pipeline-tiles"), mode("uber"), mode("deferred"));

		assert_eq!(pipelines.material_evaluation, MaterialEvaluationMode::Pipelines);
		assert_eq!(
			pipeline_tiles.material_evaluation,
			MaterialEvaluationMode::PipelineTiles {
				threshold: DEFAULT_TILE_THRESHOLD
			}
		);
		assert_eq!(uber.material_evaluation, MaterialEvaluationMode::Uber);
		assert_eq!(deferred.material_evaluation, MaterialEvaluationMode::Deferred);
		for asset in ["pixel-mapping.pipeline", "material-count.besl", "material-offset.pipeline"] {
			let id = format!("byte_engine/rendering/visibility/{asset}");
			assert!(!pipelines.excludes(&id), "asset: {asset}");
			assert!(!pipeline_tiles.excludes(&id), "asset: {asset}");
			assert!(uber.excludes(&id), "asset: {asset}");
			assert!(deferred.excludes(&id), "asset: {asset}");
		}
		for asset in [
			"deferred-surface.pipeline",
			"deferred-lighting.pipeline",
			"deferred-lighting-local.pipeline",
			"deferred-background.pipeline",
			"deferred-background.besl",
		] {
			let id = format!("byte_engine/rendering/visibility/{asset}");
			assert!(pipelines.excludes(&id), "asset: {asset}");
			assert!(uber.excludes(&id), "asset: {asset}");
			assert!(!deferred.excludes(&id), "asset: {asset}");
		}
		// Every mode draws the transparent phase forward with the transparent uber shaders.
		let shaders = |transparent: bool| -> Vec<&str> {
			UberVariant::ALL
				.iter()
				.filter(|variant| variant.transparent == transparent)
				.map(|variant| variant.shader())
				.collect()
		};
		let (transparent, opaque) = (shaders(true), shaders(false));
		let every_mode = [&COVERAGE_SHADERS[..], &IMPOSTOR_SHADERS[..], &[DISPLACEMENT_SHADER], &transparent[..]].concat();
		assert_eq!(pipelines.assembled_resources(), every_mode);
		assert_eq!(pipeline_tiles.assembled_resources(), every_mode);
		assert_eq!(uber.assembled_resources(), [&every_mode[..], &opaque[..]].concat());
		assert_eq!(
			deferred.assembled_resources(),
			[
				&every_mode[..],
				&opaque[..],
				&[LIGHTING_SHADER, LIGHTING_LOCAL_SHADER]
			]
			.concat()
		);
	}

	/// Verifies every mode bakes its own shaders, so switching modes rebakes the materials: the list modes compile
	/// their lists' kind in, through the tile threshold.
	#[test]
	fn each_mode_bakes_its_own_shaders() {
		let mode = |value| VisibilityFeatures::from_parameters(&[Parameter::new(MATERIAL_EVALUATION_PARAMETER, value)][..]);
		let identities = ["pipelines", "pipeline-tiles", "uber", "deferred"].map(|value| mode(value).generator_identity());

		for (index, identity) in identities.iter().enumerate() {
			assert!(
				!identities[index + 1..].contains(identity),
				"Mode {index} shares its identity."
			);
		}
	}

	/// Verifies the tile threshold reaches the pipeline tiles mode, bakes shaders of its own, and leaves the other modes
	/// alone, which list no tile.
	#[test]
	fn tile_threshold_is_part_of_the_pipeline_tiles_mode() {
		let features = |mode, threshold| {
			VisibilityFeatures::from_parameters(
				&[
					Parameter::new(MATERIAL_EVALUATION_PARAMETER, mode),
					Parameter::new(MATERIAL_TILES_THRESHOLD_PARAMETER, threshold),
				][..],
			)
		};

		assert_eq!(
			features("pipeline-tiles", "1").material_evaluation,
			MaterialEvaluationMode::PipelineTiles { threshold: 1 }
		);
		assert_ne!(
			features("pipeline-tiles", "1").generator_identity(),
			features("pipeline-tiles", "64").generator_identity()
		);
		assert_eq!(features("pipelines", "1"), features("pipelines", "64"));
		assert_eq!(features("pipeline-tiles", "64").tile_threshold(), 64);
		assert_eq!(features("pipelines", "1").tile_threshold(), PIXEL_LISTS_THRESHOLD);
		assert_eq!(features("uber", "1").tile_threshold(), PIXEL_LISTS_THRESHOLD);
		assert_eq!(features("deferred", "1").tile_threshold(), PIXEL_LISTS_THRESHOLD);
	}

	#[test]
	#[should_panic(expected = "is not a whole number from 1 through 64")]
	fn tile_threshold_rejects_values_past_a_tile() {
		VisibilityFeatures::from_parameters(
			&[
				Parameter::new(MATERIAL_EVALUATION_PARAMETER, "pipeline-tiles"),
				Parameter::new(MATERIAL_TILES_THRESHOLD_PARAMETER, "65"),
			][..],
		);
	}

	#[test]
	#[should_panic(expected = "is not `pipelines`, `pipeline-tiles`, `uber`, or `deferred`")]
	fn material_evaluation_mode_rejects_other_names() {
		VisibilityFeatures::from_parameters(&[Parameter::new(MATERIAL_EVALUATION_PARAMETER, "ubershader")][..]);
	}

	#[test]
	#[should_panic(expected = "lights.directional.max")]
	fn directional_lights_max_rejects_a_count_no_shader_holds() {
		VisibilityFeatures::from_parameters(&[Parameter::new(DIRECTIONAL_LIGHTS_MAX_PARAMETER, "5")][..]);
	}
}
