//! Startup-selected visibility shader features shared by BELD baking and runtime pass creation.
//! Parse via [`VisibilityFeatures::from_parameters`] and pass to [`super::super::VisibilityShaderGenerator::new`] and [`super::super::VisibilityPipelineSettings::from_parameters`].

use std::borrow::Cow;

use besl::parser::{Expressions, Node, Nodes};
use resource_management::parameters::Parameters;
use resource_management::shader::program::ProgramTransform;

use crate::rendering::debug::debug_views::DEBUG_VIEWS_ENABLED_PARAMETER;
use crate::rendering::shaders::common_shader_generator::common_shader_module;

/// The subtree of the parameters the features, and the rest of rendering, are read from.
pub const RENDER_PARAMETERS: &str = "render";
/// The blur and upscale pipelines every technique shares, named as `Pipelines::request` takes them.
pub(crate) const AMBIENT_OCCLUSION_PIPELINES: [&str; 1] = ["ambient-occlusion-blur-x"];

/// The trace pipeline, named as `Pipelines::request` takes it. Only contact shadows use it.
pub(crate) const CONTACT_SHADOW_PIPELINES: [&str; 1] = ["contact-shadows"];

/// The prepass and trace pipelines, named as `Pipelines::request` takes them.
pub(crate) const CORTAO_PIPELINES: [&str; 2] = ["cortao-prepass", "cortao"];

/// The evaluate pipeline, named as `Pipelines::request` takes it.
pub(crate) const GTAO_PIPELINES: [&str; 1] = ["gtao"];

/// Count, offset, and pixel-mapping prepasses used only by list-based evaluation modes.
pub(crate) const MATERIAL_PREPASS_PIPELINES: [&str; 3] = ["material-count", "material-offset", "pixel-mapping"];

/// The pass that lists each light cluster's decals, named as `Pipelines::request` takes it.
pub(crate) const DECAL_PIPELINES: [&str; 1] = ["decal-clusters"];

/// [`MaterialEvaluationMode::Deferred`] pipelines (`deferred-background` stays baked, because every mode reads the
/// visibility buffer set's layout from it).
pub(crate) const DEFERRED_PIPELINES: [&str; 3] = ["deferred-surface", "deferred-lighting", "deferred-lighting-local"];

/// Probe GI compute pipelines in recording order (ray shade comes from [`super::super::ray_tracing::HitShading`]).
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
pub(crate) const VIRTUAL_SHADOW_PIPELINES: [&str; 17] = [
	"virtual-shadow-free",
	"virtual-shadow-invalidate",
	"virtual-shadow-mark",
	"virtual-shadow-find-free",
	"virtual-shadow-allocate",
	"virtual-shadow-clear",
	"virtual-shadow-hierarchy",
	"virtual-shadow-prepare-dynamic",
	"virtual-shadow-cells",
	"virtual-shadow-work-count",
	"virtual-shadow",
	"double-sided-virtual-shadow",
	"virtual-shadow-mesh",
	"virtual-shadow-fragment",
	"masked-virtual-shadow",
	"double-sided-masked-virtual-shadow",
	"masked-virtual-shadow-mesh",
];

/// Surfel GI compute pipelines in recording order (ray shade comes from [`super::super::ray_tracing::HitShading`]).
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

/// Lightmap bake shader stems under `byte_engine/rendering/lightmaps/`, excluded when lightmaps are off.
const LIGHTMAP_BAKE_SHADERS: [&str; 2] = ["lightmap-trace", "lightmap-dilate"];

/// [`RENDER_PARAMETERS`] toggle building GTAO into shaders.
pub const GTAO_ENABLED_PARAMETER: &str = "gtao.enabled";
/// [`RENDER_PARAMETERS`] toggle building CORTAO into shaders.
pub const CORTAO_ENABLED_PARAMETER: &str = "cortao.enabled";
/// [`RENDER_PARAMETERS`] toggle building SSGI into shaders.
pub const SSGI_ENABLED_PARAMETER: &str = "ssgi.enabled";
/// [`RENDER_PARAMETERS`] toggle building surfel GI into shaders.
pub const SURFEL_GI_ENABLED_PARAMETER: &str = "surfel-gi.enabled";
/// [`RENDER_PARAMETERS`] toggle building probe GI into shaders.
pub const PROBE_GI_ENABLED_PARAMETER: &str = "probe-gi.enabled";
/// [`RENDER_PARAMETERS`] toggle building lightmap UVs, bake hit shaders, and evaluation reads.
pub const BAKED_GI_ENABLED_PARAMETER: &str = "baked-gi.enabled";
/// [`RENDER_PARAMETERS`] toggle building contact shadows into shaders (also controls runtime state).
pub const CONTACT_SHADOWS_ENABLED_PARAMETER: &str = "contact-shadows.enabled";
/// [`RENDER_PARAMETERS`] toggle building subsurface scattering targets, shader split, and spread pass.
pub const SUBSURFACE_ENABLED_PARAMETER: &str = "subsurface.enabled";
/// [`RENDER_PARAMETERS`] toggle building decals into the opaque evaluation shaders, and the decal-cluster pass.
pub const DECALS_ENABLED_PARAMETER: &str = "decals.enabled";
/// [`RENDER_PARAMETERS`] toggle building variable rate shading pipelines and shader tests.
pub const SHADING_RATE_ENABLED_PARAMETER: &str = "shading-rate.enabled";
/// [`RENDER_PARAMETERS`] shadowed sun count (1..=4); >1 keeps multi-sun resolve code in shaders.
pub const DIRECTIONAL_LIGHTS_MAX_PARAMETER: &str = "lights.directional.max";
/// [`RENDER_PARAMETERS`] material evaluation mode (`pipelines`, `pipeline-tiles`, `uber`, `deferred`); see [`MaterialEvaluationMode`].
pub const MATERIAL_EVALUATION_PARAMETER: &str = "material-evaluation";
/// [`RENDER_PARAMETERS`] min pixels per 8x8 tile (1..=64) to emit a tile entry under [`MaterialEvaluationMode::PipelineTiles`].
pub const MATERIAL_TILES_THRESHOLD_PARAMETER: &str = "material-tiles.threshold";
/// The [`RENDER_PARAMETERS`] that decide [`VisibilityFeatures::generates_hit_shaders`].
pub(crate) const HIT_SHADER_PARAMETERS: [&str; 3] = [
	SURFEL_GI_ENABLED_PARAMETER,
	PROBE_GI_ENABLED_PARAMETER,
	BAKED_GI_ENABLED_PARAMETER,
];
/// Default [`MATERIAL_TILES_THRESHOLD_PARAMETER`] for [`MaterialEvaluationMode::PipelineTiles`] (half a tile).
pub const DEFAULT_TILE_THRESHOLD: u8 = 32;
/// Sentinel threshold (`65 > 64`) disabling tile entries so every pixel lists individually; see [`VisibilityFeatures::tile_threshold`].
pub(crate) const PIXEL_LISTS_THRESHOLD: u32 = 65;

/// How visibility-buffer materials are shaded; part of [`VisibilityFeatures`] ([`MATERIAL_EVALUATION_PARAMETER`]) so bake and runtime match.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Hash)]
pub enum MaterialEvaluationMode {
	/// Per-material compute pipelines shading pixel lists built by three prepasses.
	#[default]
	Pipelines,
	/// Like [`Self::Pipelines`], but lists 8x8 tiles meeting `threshold` (1..=64) alongside remaining pixels; idle tile lanes steal pixels.
	PipelineTiles {
		/// Min pixels per tile (1..=64) to list as a tile (`1` lists every touched tile).
		threshold: u8,
	},
	/// All materials assembled into per-phase uber shaders without prepasses (`VisibilityShaderGenerator::uber_program`).
	Uber,
	/// Like [`Self::Uber`], but opaque surface shaders write a G-buffer lit in the same render pass (`VisibilityShaderGenerator::lighting_program`).
	Deferred,
}

impl MaterialEvaluationMode {
	/// Whether this mode assembles uber shaders instead of baking per-material evaluation shaders.
	pub(crate) const fn assembles_materials(self) -> bool {
		matches!(self, Self::Uber | Self::Deferred)
	}

	/// Tile-listing threshold (`threshold` for [`Self::PipelineTiles`], else [`PIXEL_LISTS_THRESHOLD`]), fed to [`VisibilityFeatures::tile_threshold_constant`] and [`evaluation_specializations`](super::shader_generator::evaluation_specializations).
	pub(crate) fn tile_threshold(self) -> u32 {
		match self {
			Self::PipelineTiles { threshold } => u32::from(threshold),
			Self::Pipelines | Self::Uber | Self::Deferred => PIXEL_LISTS_THRESHOLD,
		}
	}
}

/// BESL constant for [`VisibilityFeatures::tile_threshold`] injected by [`VisibilityFeatures::tile_threshold_constant`] so prepasses fold branches at compile time.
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

/// Assembled uber shader IDs in [`UberVariant::ALL`] order (transparents in every mode; opaques in [`MaterialEvaluationMode::Uber`]/[`MaterialEvaluationMode::Deferred`]).
pub(crate) const UBER_MATERIAL_SHADERS: [&str; 4] = [
	ASSEMBLED_SHADERS[5],
	ASSEMBLED_SHADERS[6],
	ASSEMBLED_SHADERS[9],
	ASSEMBLED_SHADERS[10],
];

/// Sun-only transparent uber shaders (omitting clustered local lights and point/cone shadow filters) bound on frames
/// without local lights to cut register pressure on blended surfaces such as water.
pub(crate) const TRANSPARENT_SUN_ONLY_SHADERS: [&str; 2] = [ASSEMBLED_SHADERS[7], ASSEMBLED_SHADERS[8]];

/// Identifies one uber shader (phase + translucency split so non-translucent pixels skip back-side lighting); index via [`Self::index`].
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub(crate) struct UberVariant {
	/// The transparent phase's shader when set, the opaque phase's otherwise.
	pub transparent: bool,
	/// Translucent variant ([`resource_management::formats::bemx::Graph::is_translucent`]).
	pub translucent: bool,
}

impl UberVariant {
	/// All variants in [`UBER_MATERIAL_SHADERS`] / [`Self::index`] order (transparent pair, then opaque pair).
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

	/// Selects the variant for a material in `mode` ([`MaterialEvaluationMode::Deferred`] merges opaque translucency into [`Self::BACKGROUND`]).
	pub(crate) const fn for_material(mode: MaterialEvaluationMode, transparent: bool, translucent: bool) -> Self {
		let split_translucent = transparent || !matches!(mode, MaterialEvaluationMode::Deferred);
		Self::new(transparent, translucent && split_translucent)
	}

	/// Variant owning arm `key` (LSB marks translucency; see [`super::shader_generator::uber_arm_key`]).
	pub(crate) const fn of_arm(key: u32, transparent: bool) -> Self {
		Self::new(transparent, key & 1 != 0)
	}

	/// Whether `mode` loads this shader (all modes load transparents; only [assembling modes](MaterialEvaluationMode::assembles_materials) load opaques).
	pub(crate) const fn loads_in(self, mode: MaterialEvaluationMode) -> bool {
		self.transparent || mode.assembles_materials()
	}

	/// Returns the variant's position in [`Self::ALL`].
	pub(crate) const fn index(self) -> usize {
		2 * !self.transparent as usize + self.translucent as usize
	}

	/// Non-translucent opaque shader that also clears background pixels every frame.
	pub(crate) const BACKGROUND: Self = Self::new(false, false);

	/// Phase evaluation slot (0 or 1) so frames without translucent instances skip that shader.
	pub(crate) const fn evaluation_index(self) -> u32 {
		self.translucent as u32
	}

	/// Returns the variant's shader ID.
	pub(crate) const fn shader(self) -> &'static str {
		UBER_MATERIAL_SHADERS[self.index()]
	}

	/// Returns the variant's sun-only shader ID (without local lights) for transparent variants, or `None` for opaques.
	pub(crate) const fn sun_only_shader(self) -> Option<&'static str> {
		if self.transparent {
			Some(TRANSPARENT_SUN_ONLY_SHADERS[self.translucent as usize])
		} else {
			None
		}
	}
}

/// Assembled masked coverage shaders (visibility, then depth) used by every mode.
pub(crate) const COVERAGE_SHADERS: [&str; 2] = [ASSEMBLED_SHADERS[0], ASSEMBLED_SHADERS[1]];

/// Assembled masked coverage shader for virtual shadow maps, baked only when [`VisibilityFeatures::virtual_shadows`] is enabled.
pub(crate) const VIRTUAL_SHADOW_COVERAGE_SHADER: &str =
	"byte_engine/rendering/visibility/masked-virtual-shadow-coverage.uber";

/// Assembled `Impostor` raster shaders (visibility, then depth) used by every mode.
pub(crate) const IMPOSTOR_SHADERS: [&str; 2] = [ASSEMBLED_SHADERS[2], ASSEMBLED_SHADERS[3]];

/// Per-model impostor bake shader assembled on demand (not part of the store-wide bake).
pub(crate) const IMPOSTOR_BAKE_SHADER: &str = "byte_engine/rendering/visibility/impostor-bake.uber";

/// The closest-hit shader of a proxy surface bake, assembled on demand from the materials of one proxy's sources (not
/// part of the store-wide bake).
pub(crate) const PROXY_TRANSFER_HIT_SHADER: &str = "byte_engine/rendering/proxies/proxy-transfer-hit.uber";

/// Assembled vertex-displacement shader used by every mode.
pub(crate) const DISPLACEMENT_SHADER: &str = ASSEMBLED_SHADERS[4];

/// Assembled deferred lighting shader ([`MaterialEvaluationMode::Deferred`] only; holds no material arms).
pub(crate) const LIGHTING_SHADER: &str = ASSEMBLED_SHADERS[11];

/// Additive deferred local-lights shader (kept separate from [`LIGHTING_SHADER`] to reduce register pressure).
pub(crate) const LIGHTING_LOCAL_SHADER: &str = ASSEMBLED_SHADERS[12];

/// Compact deferred lighting shader omitting `surface_indirect` for frames lit by Surfel GI, Probe GI, or GI off.
pub(crate) const LIGHTING_COMPACT_SHADER: &str = ASSEMBLED_SHADERS[13];

/// Count of assembled shaders baked in every mode ([`COVERAGE_SHADERS`], [`IMPOSTOR_SHADERS`], [`DISPLACEMENT_SHADER`], transparent [`UBER_MATERIAL_SHADERS`], and [`TRANSPARENT_SUN_ONLY_SHADERS`]).
const EVERY_MODE_SHADERS: usize = COVERAGE_SHADERS.len() + IMPOSTOR_SHADERS.len() + 3 + TRANSPARENT_SUN_ONLY_SHADERS.len();

/// Count of assembled shaders for [`MaterialEvaluationMode::Uber`] (adds opaque [`UBER_MATERIAL_SHADERS`]).
const UBER_MODE_SHADERS: usize =
	COVERAGE_SHADERS.len() + IMPOSTOR_SHADERS.len() + 1 + UBER_MATERIAL_SHADERS.len() + TRANSPARENT_SUN_ONLY_SHADERS.len();

/// All assembled shaders ordered so prefixes match [`EVERY_MODE_SHADERS`], [`UBER_MODE_SHADERS`], and deferred ([`LIGHTING_SHADER`], [`LIGHTING_LOCAL_SHADER`], [`LIGHTING_COMPACT_SHADER`]).
const ASSEMBLED_SHADERS: [&str; 14] = [
	"byte_engine/rendering/visibility/masked-visibility-coverage.uber",
	"byte_engine/rendering/visibility/masked-depth-coverage.uber",
	"byte_engine/rendering/visibility/impostor-visibility.uber",
	"byte_engine/rendering/visibility/impostor-depth.uber",
	"byte_engine/rendering/visibility/displacement.uber",
	"byte_engine/rendering/visibility/material-evaluation-transparent.uber",
	"byte_engine/rendering/visibility/material-evaluation-transparent-translucent.uber",
	"byte_engine/rendering/visibility/material-evaluation-transparent-sun-only.uber",
	"byte_engine/rendering/visibility/material-evaluation-transparent-translucent-sun-only.uber",
	"byte_engine/rendering/visibility/material-evaluation-opaque.uber",
	"byte_engine/rendering/visibility/material-evaluation-opaque-translucent.uber",
	"byte_engine/rendering/visibility/material-lighting.uber",
	"byte_engine/rendering/visibility/material-lighting-local.uber",
	"byte_engine/rendering/visibility/material-lighting-compact.uber",
];

/// Optional visibility features baked into shaders so bake and runtime agree; stripped features drop AST statements reading their member/prefix (e.g. `ssgi`, `debug_view_`, `indirect_diffuse`).
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub struct VisibilityFeatures {
	/// Whether GTAO can evaluate the ambient occlusion that reaches material evaluation.
	pub gtao: bool,
	/// Whether CORTAO can evaluate the ambient occlusion that reaches material evaluation.
	pub cortao: bool,
	/// Whether screen-space global illumination reaches material evaluation.
	pub ssgi: bool,
	/// Ray-traced surfel GI (replaces SSGI on ray-tracing devices).
	pub surfel_gi: bool,
	/// Ray-traced probe GI (replaces SSGI on ray-tracing devices).
	pub probe_gi: bool,
	/// Whether lightmaps BELD bakes from levels reach material evaluation, and meshes bake the lightmap UVs they need.
	pub baked_gi: bool,
	/// Whether the contact-shadow trace runs after the sun visibility resolve and multiplies its rays into the result.
	pub contact_shadows: bool,
	/// Virtual shadow maps; when false, VSM sampling, page passes, and `OCCLUSION_PAGES` culling are stripped.
	pub virtual_shadows: bool,
	/// Subsurface scattering outputs and diffuse spread pass.
	pub subsurface: bool,
	/// Decals: the block every opaque evaluation shader blends them with, and the decal-cluster pass.
	pub decals: bool,
	/// Variable rate shading rate/fill stages and shader tests.
	pub shading_rate: bool,
	/// Max shadowed suns (1..=4); 1 strips multi-sun resolve code to save registers.
	pub shadowed_suns: usize,
	/// Whether passes can show their debug views; see [`crate::rendering::DebugViews`].
	pub debug_views: bool,
	/// How material evaluation runs, which decides what material bakes store.
	pub material_evaluation: MaterialEvaluationMode,
}

/// Returns the bake fingerprint of the rendering code and the debug flag, which shape every shader the visibility
/// generators and [`CommonShaderGenerator`] build. The features aren't part of it: each bake records the parameters its
/// shader depends on.
pub(crate) fn generator_identity() -> u64 {
	use std::hash::{Hash as _, Hasher as _};

	let mut hasher = utils::hash::FxHasher::with_seed(961961961961961);
	env!("BYTE_ENGINE_RENDERING_CODE_HASH").hash(&mut hasher);
	cfg!(debug_assertions).hash(&mut hasher);
	hasher.finish()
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
			// A scene without decals pays one count read a pixel, so they stay in until a project leaves them out.
			decals: true,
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
	/// Parses `render` startup parameters, panicking on invalid booleans, sun counts (1..=4), or evaluation modes.
	/// Whether any built-in indirect diffuse source writes `surface_indirect` in the deferred G-buffer.
	#[must_use]
	pub const fn uses_gbuffer_indirect(&self) -> bool {
		self.ssgi || self.baked_gi
	}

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
			decals: built_in(DECALS_ENABLED_PARAMETER, defaults.decals),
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

	/// Whether any runtime GI technique traces rays.
	pub fn traces_rays(&self) -> bool {
		self.surfel_gi || self.probe_gi
	}

	/// Whether materials must bake closest-hit shaders (runtime ray-traced GI or lightmap bake).
	pub fn generates_hit_shaders(&self) -> bool {
		self.traces_rays() || self.baked_gi
	}

	/// Maps `(member_or_prefix, asset_dir, asset_stems, built_in)` for shader stripping and asset exclusion.
	fn table(&self) -> [(&'static str, &'static str, &'static [&'static str], bool); 25] {
		use super::super::ray_tracing::{DEFAULT_HIT_SHADERS, PROBE_SHADING_SHADERS, SURFEL_SHADING_SHADERS};
		[
			("gtao", "visibility/", &GTAO_PIPELINES, self.gtao),
			("cortao", "visibility/", &CORTAO_PIPELINES, self.cortao),
			// Shared by GTAO and CORTAO.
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
			// Default hit shader serves all RT pipelines (including lightmap bake); hit sort serves runtime RT GI.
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
			// Lightmap sampling in evaluation + BELD bake shaders.
			("lightmaps", "lightmaps/", &LIGHTMAP_BAKE_SHADERS, self.baked_gi),
			(
				"contact_shadows",
				"visibility/",
				&CONTACT_SHADOW_PIPELINES,
				self.contact_shadows,
			),
			// Virtual shadow sampling (`virtual_shadows` / `LIGHT_FLAG_VIRTUAL_SHADOW`) and task page culling (`OCCLUSION_PAGES`).
			(
				"virtual_shadows",
				"visibility/",
				&VIRTUAL_SHADOW_PIPELINES,
				self.virtual_shadows,
			),
			("LIGHT_FLAG_VIRTUAL_SHADOW", "visibility/", &[], self.virtual_shadows),
			("OCCLUSION_PAGES", "visibility/", &[], self.virtual_shadows),
			// Strips cascade resolve code from `sun-visibility` for single-sun VSM projects to avoid register spills.
			(
				"cascade_shadows",
				"visibility/",
				&[],
				!self.virtual_shadows || self.shadowed_suns > 1,
			),
			// Material evaluation's subsurface outputs and images all start with this prefix.
			("subsurface_", "visibility/", &SUBSURFACE_PIPELINES, self.subsurface),
			// The decal block's locals, and the table and masks it reads, all start with this prefix.
			("decal_", "visibility/", &DECAL_PIPELINES, self.decals),
			// Rate image member + VRS pipelines.
			("shading_rate", "visibility/", &SHADING_RATE_PIPELINES, self.shading_rate),
			// Guards multi-sun loops in sun visibility and contact shadows.
			("later_suns", "visibility/", &[], self.shadowed_suns > 1),
			("debug_view_", "debug-view/", &DEBUG_VIEW_PIPELINES, self.debug_views),
			// Only per-material evaluation shaders read the lists the prepasses write.
			(
				"pixel_mapping",
				"visibility/",
				&MATERIAL_PREPASS_PIPELINES,
				!self.material_evaluation.assembles_materials(),
			),
			// Asset-exclusion-only row for deferred pipelines.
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

	/// Assembled shader IDs baked after all materials every run (freshness cannot track material-set changes).
	pub fn assembled_resources(&self) -> Vec<&'static str> {
		let base = match self.material_evaluation {
			MaterialEvaluationMode::Pipelines | MaterialEvaluationMode::PipelineTiles { .. } => {
				&ASSEMBLED_SHADERS[..EVERY_MODE_SHADERS]
			}
			MaterialEvaluationMode::Uber => &ASSEMBLED_SHADERS[..UBER_MODE_SHADERS],
			MaterialEvaluationMode::Deferred => &ASSEMBLED_SHADERS[..],
		};
		let mut resources = Vec::with_capacity(base.len() + usize::from(self.virtual_shadows));
		resources.extend_from_slice(base);
		if self.virtual_shadows {
			resources.push(VIRTUAL_SHADOW_COVERAGE_SHADER);
		}
		resources
	}

	/// Removes the code of every left-out feature from `statements`, so a shader carries none of it, and calls `read`
	/// with the full name of each parameter that decided what the code keeps.
	///
	/// A feature whose code `statements` doesn't hold isn't reported, so changing it leaves the shader current. One
	/// whose code they do hold is reported whether it stays or goes.
	pub(crate) fn remove_left_out_code(&self, statements: &mut Vec<Node<'_>>, read: &mut dyn FnMut(&str)) {
		for (member, _, _, built_in) in self.table() {
			keep_statements_reading(statements, member, built_in, read);
		}
		keep_statements_reading(statements, "lightmap_", self.baked_gi, read);
	}

	/// Calls `read` with the parameters that decide [`Self::tile_threshold`]. Only `pipeline-tiles` reads the threshold.
	pub(crate) fn report_tile_threshold(&self, read: &mut dyn FnMut(&str)) {
		report(&[MATERIAL_EVALUATION_PARAMETER], read);
		if matches!(self.material_evaluation, MaterialEvaluationMode::PipelineTiles { .. }) {
			report(&[MATERIAL_TILES_THRESHOLD_PARAMETER], read);
		}
	}

	/// Returns the [`MaterialEvaluationMode::tile_threshold`] of the project's mode.
	pub(crate) fn tile_threshold(&self) -> u32 {
		self.material_evaluation.tile_threshold()
	}

	/// Declares [`TILE_THRESHOLD_CONSTANT`] so prepasses constant-fold their list mode.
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

/// Injects the common BESL module and strips left-out [`VisibilityFeatures`] from standalone engine shaders.
#[derive(Clone)]
pub struct CommonShaderGenerator {
	module: [besl::parser::Node<'static>; 2],
	features: VisibilityFeatures,
}

impl CommonShaderGenerator {
	/// Creates a transform from `render` parameters via [`VisibilityFeatures::from_parameters`] for [`AssetManager::set_program_transform`](resource_management::asset::manager::AssetManager::set_program_transform).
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
		generator_identity()
	}

	fn transform<'a>(&self, mut root: besl::parser::Node<'a>, read: &mut dyn FnMut(&str)) -> besl::parser::Node<'a> {
		// A feature's code sits in `main`; helpers it alone calls drop out because backends emit only what `main` reaches.
		if let Some(besl::parser::Nodes::Function { statements, .. }) = root.get_mut("main").map(|main| main.node_mut()) {
			self.features.remove_left_out_code(statements, read);
		}
		// Virtual shadow and cascade resolve guards also live inside shared sun-shadow and fog helpers.
		if let Nodes::Scope { children, .. } = root.node_mut() {
			let cascade_shadows = !self.features.virtual_shadows || self.features.shadowed_suns > 1;
			for child in children {
				if let Nodes::Function { statements, .. } = child.node_mut() {
					for member in ["virtual_shadows", "LIGHT_FLAG_VIRTUAL_SHADOW"] {
						keep_statements_reading(statements, member, self.features.virtual_shadows, read);
					}
					keep_statements_reading(statements, "cascade_shadows", cascade_shadows, read);
				}
			}
		}
		if reads_member(&mut root, TILE_THRESHOLD_CONSTANT) {
			self.features.report_tile_threshold(read);
		}
		root.add(self.module.to_vec());
		// Prepasses read this constant; shaders that don't drop it as unreachable.
		root.add(vec![self.features.tile_threshold_constant()]);

		root
	}
}

/// Calls `read` with the full name of each of `parameters`, which are names under [`RENDER_PARAMETERS`].
pub(crate) fn report(parameters: &[&str], read: &mut dyn FnMut(&str)) {
	for parameter in parameters {
		read(&format!("{RENDER_PARAMETERS}.{parameter}"));
	}
}

/// Returns the [`RENDER_PARAMETERS`] that decide whether the feature marked by `member` is built in.
fn feature_parameters(member: &str) -> &'static [&'static str] {
	match member {
		"gtao" => &[GTAO_ENABLED_PARAMETER],
		"cortao" => &[CORTAO_ENABLED_PARAMETER],
		"ambient_occlusion" => &[GTAO_ENABLED_PARAMETER, CORTAO_ENABLED_PARAMETER],
		"ssgi" | "diffuse_radiance_map" => &[SSGI_ENABLED_PARAMETER],
		"surfel_gi" => &[SURFEL_GI_ENABLED_PARAMETER],
		"probe_gi" => &[PROBE_GI_ENABLED_PARAMETER],
		"traces_rays" => &HIT_SHADER_PARAMETERS,
		"indirect_diffuse" => &[
			SSGI_ENABLED_PARAMETER,
			SURFEL_GI_ENABLED_PARAMETER,
			PROBE_GI_ENABLED_PARAMETER,
			BAKED_GI_ENABLED_PARAMETER,
		],
		"lightmaps" | "lightmap_" => &[BAKED_GI_ENABLED_PARAMETER],
		"contact_shadows" => &[CONTACT_SHADOWS_ENABLED_PARAMETER],
		"virtual_shadows" | "LIGHT_FLAG_VIRTUAL_SHADOW" | "OCCLUSION_PAGES" => {
			&[super::super::DIRECTIONAL_SHADOW_TECHNIQUE_PARAMETER]
		}
		"cascade_shadows" => &[
			super::super::DIRECTIONAL_SHADOW_TECHNIQUE_PARAMETER,
			DIRECTIONAL_LIGHTS_MAX_PARAMETER,
		],
		"subsurface_" => &[SUBSURFACE_ENABLED_PARAMETER],
		"decal_" => &[DECALS_ENABLED_PARAMETER],
		"shading_rate" => &[SHADING_RATE_ENABLED_PARAMETER],
		"later_suns" => &[DIRECTIONAL_LIGHTS_MAX_PARAMETER],
		"debug_view_" => &[DEBUG_VIEWS_ENABLED_PARAMETER],
		"pixel_mapping" | "deferred_render_pass" => &[MATERIAL_EVALUATION_PARAMETER],
		_ => unreachable!("The feature '{member}' names no parameters. Add the ones that decide it to `feature_parameters`."),
	}
}

/// Strips the `statements` reading `name` unless `keep` is set, and reports the parameters that decide `keep` when
/// there are any such statements.
fn keep_statements_reading<'a>(statements: &mut Vec<Node<'a>>, name: &'a str, keep: bool, read: &mut dyn FnMut(&str)) {
	if !statements.iter_mut().any(|statement| reads_member(statement, name)) {
		return;
	}
	report(feature_parameters(name), read);
	if !keep {
		remove_statements_reading(statements, name);
	}
}

/// Whether any expression under `node` reads `name`, as [`remove_statements_reading`] matches it.
fn reads_member(node: &mut Node<'_>, name: &str) -> bool {
	let mut reads = false;
	walk_expressions(node, &mut |expression| {
		reads |= matches!(expression, Expressions::Member { name: member } if matches_member(name, member));
	});
	reads
}

/// Whether `name` stands for `member`. A name ending in `_` is a prefix, which a feature uses to mark code that reads
/// any of several members.
fn matches_member(name: &str, member: &str) -> bool {
	name == member || (name.ends_with('_') && member.starts_with(name))
}

/// Recursively strips statements reading `name` (or prefix if ending in `_`) and any downstream uses of their `let`s, letting dead bindings/helpers drop out.
pub(crate) fn remove_statements_reading<'a>(statements: &mut Vec<Node<'a>>, name: &'a str) {
	remove_statements_reading_any(statements, &mut vec![Cow::Borrowed(name)]);
}

/// Strips statements reading `names`, propagating removed `let` bindings within their lexical scope.
fn remove_statements_reading_any<'a>(statements: &mut Vec<Node<'a>>, names: &mut Vec<Cow<'a, str>>) {
	let reads_any = |node: &mut Node<'a>, names: &[Cow<'a, str>]| {
		let mut reads = false;
		walk_expressions(node, &mut |expression| {
			reads |= matches!(expression, Expressions::Member { name } if names.iter().any(|read| matches_member(read, name)));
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

/// Visits every expression under a program, a module, or a function body, parents before children.
fn walk_expressions<'a>(node: &mut Node<'a>, visit: &mut impl FnMut(&mut Expressions<'a>)) {
	match node.node_mut() {
		Nodes::Scope { children: nodes, .. }
		| Nodes::Function { statements: nodes, .. }
		| Nodes::Implementation { statements: nodes, .. } => nodes.iter_mut().for_each(|node| walk_expressions(node, visit)),
		Nodes::Const { value, .. } => walk_expressions(value, visit),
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

/// Two values of every [`RENDER_PARAMETERS`] name that decides a feature, which tests switch between to check that each
/// program reports the parameters that change it.
#[cfg(test)]
pub(crate) const PARAMETER_VALUES: [(&str, [&str; 2]); 15] = [
	(DIRECTIONAL_LIGHTS_MAX_PARAMETER, ["1", "4"]),
	(super::super::DIRECTIONAL_SHADOW_TECHNIQUE_PARAMETER, ["cascades", "virtual"]),
	(MATERIAL_EVALUATION_PARAMETER, ["pipelines", "deferred"]),
	(MATERIAL_EVALUATION_PARAMETER, ["pipeline-tiles", "uber"]),
	(GTAO_ENABLED_PARAMETER, ["false", "true"]),
	(CORTAO_ENABLED_PARAMETER, ["false", "true"]),
	(SSGI_ENABLED_PARAMETER, ["false", "true"]),
	(SURFEL_GI_ENABLED_PARAMETER, ["false", "true"]),
	(PROBE_GI_ENABLED_PARAMETER, ["false", "true"]),
	(BAKED_GI_ENABLED_PARAMETER, ["false", "true"]),
	(CONTACT_SHADOWS_ENABLED_PARAMETER, ["false", "true"]),
	(SUBSURFACE_ENABLED_PARAMETER, ["false", "true"]),
	(DECALS_ENABLED_PARAMETER, ["false", "true"]),
	(SHADING_RATE_ENABLED_PARAMETER, ["false", "true"]),
	(DEBUG_VIEWS_ENABLED_PARAMETER, ["false", "true"]),
];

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
			// First parameter wins, disabling this feature while enabling non-default surfel GI for the rest.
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

	/// Verifies CORTAO is opt-in while shared AO denoise stays active if either AO technique is built in.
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
		assert!(!defaults.excludes(&asset("gtao")) && !defaults.excludes(&asset("ambient-occlusion-blur-x")));

		let only_cortao = features("false", "true");
		assert!(only_cortao.excludes(&asset("gtao")));
		assert!(!only_cortao.excludes(&asset("cortao")) && !only_cortao.excludes(&asset("ambient-occlusion-blur-x")));

		let neither = features("false", "false");
		for stem in ["gtao", "cortao", "cortao-prepass", "ambient-occlusion-blur-x"] {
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

	/// Verifies default feature flags and that enabling surfel GI leaves SSGI assets intact for fallback.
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
			decals: false,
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
		] {
			let id = format!("byte_engine/rendering/visibility/{asset}");
			assert!(pipelines.excludes(&id), "asset: {asset}");
			assert!(uber.excludes(&id), "asset: {asset}");
			assert!(!deferred.excludes(&id), "asset: {asset}");
		}
		// Every mode reads the visibility buffer set's layout from the background shader.
		for features in [pipelines, pipeline_tiles, uber, deferred] {
			assert!(!features.excludes("byte_engine/rendering/visibility/deferred-background.besl"));
		}
		// Every mode blends decals, so each keeps the decal-cluster pass until a project leaves decals out.
		for extension in ["pipeline", "besl"] {
			let id = format!("byte_engine/rendering/visibility/decal-clusters.{extension}");
			for features in [pipelines, pipeline_tiles, uber, deferred] {
				assert!(!features.excludes(&id));
				assert!(
					VisibilityFeatures {
						decals: false,
						..features
					}
					.excludes(&id)
				);
			}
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
		let every_mode = [
			&COVERAGE_SHADERS[..],
			&IMPOSTOR_SHADERS[..],
			&[DISPLACEMENT_SHADER],
			&transparent[..],
			&TRANSPARENT_SUN_ONLY_SHADERS[..],
		]
		.concat();
		assert_eq!(pipelines.assembled_resources(), every_mode);
		assert_eq!(pipeline_tiles.assembled_resources(), every_mode);
		assert_eq!(uber.assembled_resources(), [&every_mode[..], &opaque[..]].concat());
		assert_eq!(
			deferred.assembled_resources(),
			[
				&every_mode[..],
				&opaque[..],
				&[LIGHTING_SHADER, LIGHTING_LOCAL_SHADER, LIGHTING_COMPACT_SHADER]
			]
			.concat()
		);
	}

	/// Returns the parameters `features` reports while it adapts `source`, sorted, and the program it returns.
	fn adapt(features: VisibilityFeatures, source: &str) -> (std::collections::BTreeSet<String>, String) {
		let mut read = std::collections::BTreeSet::new();
		let root = crate::rendering::shaders::shader_vm_test::with_engine_modules(source);
		let program = CommonShaderGenerator::with_features(features).transform(root, &mut |name| {
			read.insert(name.to_string());
		});
		let mut program = besl::write(&program);
		// Every shader gets the constant, and one that doesn't read it compiles to the same code whatever its value.
		if !source.contains(TILE_THRESHOLD_CONSTANT) {
			program = program
				.lines()
				.filter(|line| !line.contains(TILE_THRESHOLD_CONSTANT))
				.collect::<Vec<_>>()
				.join("\n");
		}
		(read, program)
	}

	#[test]
	fn a_shader_reports_the_features_its_code_reads_whether_they_are_built_in_or_not() {
		let source = "main: fn () -> void { let a: f32 = push_constant.ssgi_map; let light_left_out: f32 = ssgi; }";
		for ssgi in [true, false] {
			let features = VisibilityFeatures {
				ssgi,
				..VisibilityFeatures::default()
			};
			let (read, program) = adapt(features, source);
			assert_eq!(read.into_iter().collect::<Vec<_>>(), ["render.ssgi.enabled"]);
			assert_eq!(program.contains("light_left_out"), ssgi);
		}
		assert!(adapt(VisibilityFeatures::default(), "main: fn () -> void {}").0.is_empty());
	}

	/// A bake records only the parameters a shader reports, so one that changes a shader without being reported would
	/// leave it outdated in the store.
	#[test]
	fn every_engine_shader_reports_each_parameter_that_changes_it() {
		fn shaders(directory: &std::path::Path, found: &mut Vec<std::path::PathBuf>) {
			for entry in std::fs::read_dir(directory).expect("the engine assets") {
				let path = entry.expect("an engine asset").path();
				if path.is_dir() {
					shaders(&path, found);
				} else if path.extension().is_some_and(|extension| extension == "besl") {
					found.push(path);
				}
			}
		}
		let mut paths = Vec::new();
		shaders(
			std::path::Path::new(concat!(env!("CARGO_MANIFEST_DIR"), "/assets/rendering")),
			&mut paths,
		);

		let mut changed = 0;
		for path in &paths {
			let source = std::fs::read_to_string(path).expect("a UTF-8 shader");
			// A module file declares no entry point, and the transform only ever sees it attached to a shader.
			if !source.contains("main: fn") {
				continue;
			}
			for (parameter, [before, after]) in &PARAMETER_VALUES {
				let adapt = |value| {
					adapt(
						VisibilityFeatures::from_parameters(&[Parameter::new(parameter, value)][..]),
						&source,
					)
				};
				let ((read, before), (_, after)) = (adapt(before), adapt(after));
				if before != after {
					changed += 1;
					assert!(
						read.contains(&format!("{RENDER_PARAMETERS}.{parameter}")),
						"{} changes with {parameter}, but reports only {read:?}",
						path.display()
					);
				}
			}
		}
		assert!(changed > 0, "some engine shader should depend on a feature");
	}

	/// Verifies `material-tiles.threshold` affects, and is reported by, only `pipeline-tiles` mode.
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
		let source = "main: fn () -> void { let a: u32 = TILE_THRESHOLD; }";
		assert!(
			adapt(features("pipeline-tiles", "1"), source)
				.0
				.contains("render.material-tiles.threshold")
		);
		assert_eq!(
			adapt(features("pipelines", "1"), source).0.into_iter().collect::<Vec<_>>(),
			["render.material-evaluation"]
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
