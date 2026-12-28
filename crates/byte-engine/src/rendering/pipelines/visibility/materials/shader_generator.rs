//! Compiles BEMX material graphs into visibility evaluation and ray-tracing closest-hit shaders.
//! [`visibility_shader_module`] provides shared BESL helpers; [`VisibilityShaderGenerator`] wraps [`material`] bodies with [`sources`] prefixes/suffixes.

mod ast;
mod material;
mod sources;
#[cfg(test)]
mod tests;

use besl::parser::{Node, TypeName, WhenArm, WhenPattern};
use resource_management::asset::impostor::IMPOSTOR_DOMAIN;
use resource_management::formats::bemx;
use resource_management::parameters::Parameters;
use resource_management::resource::storage_backend::Query;
use resource_management::resources::shading::material::{SpecializationConstant, SpecializationValue};
use resource_management::shader::generator::ShaderGenerationSettings;
use resource_management::shader::program::{
	AssembledArm, AssembledMaterial, MaterialParameter, ParameterKind, ProgramGenerator, ProgramModules,
};
use resource_management::types::{AlphaMode, ShaderTypes};
#[cfg(test)]
pub(in super::super) use sources::{
	INDIRECT_DIFFUSE_SOURCE_POSITION_SOURCE, SAMPLE_HALF_RES_AO_SOURCE, SAMPLE_SCREEN_SPACE_INDIRECT_DIFFUSE_SOURCE,
	SSGI_STORED_NORMAL_SOURCE, SSGI_SURFACE_WEIGHT_SOURCE, WEIGH_SCREEN_SPACE_INDIRECT_DIFFUSE_SOURCE,
};

pub(crate) use self::ast::MATERIAL_DEBUG_VIEW_NAMES;
use self::ast::*;
use self::sources::*;
use super::super::VisibilityFeatures;
use super::super::layout::{
	LIGHT_CLUSTER_COLUMNS, LIGHT_CLUSTER_MASK_WORD_COUNT, LIGHT_CLUSTER_ROWS, LIGHT_CLUSTER_SLICES,
	LOCAL_SHADOW_SIZE_CLASS_COUNT, MAX_BINDLESS_TEXTURES, MAX_IES_PROFILES, MAX_LIGHTMAPS, MAX_LIGHTS, MAX_MATERIAL_TEXTURES,
	MAX_MATERIALS, MAX_PIXEL_MAPPING_ENTRIES, MIN_LOCAL_SHADOW_MAP_RESOLUTION, TILE_THRESHOLD_SPECIALIZATION_ID,
	material_variable_specialization_id,
};
use super::features::{
	COVERAGE_SHADERS, DECALS_ENABLED_PARAMETER, DISPLACEMENT_SHADER, HIT_SHADER_PARAMETERS, IMPOSTOR_BAKE_SHADER,
	IMPOSTOR_SHADERS, LIGHTING_COMPACT_SHADER, LIGHTING_LOCAL_SHADER, LIGHTING_SHADER, MATERIAL_EVALUATION_PARAMETER,
	MaterialEvaluationMode, PROXY_TRANSFER_HIT_SHADER, UBER_MATERIAL_SHADERS, UberVariant,
	VIRTUAL_SHADOW_COVERAGE_SHADER, generator_identity, report,
};
use crate::rendering::decal::DECAL_DOMAIN;
use crate::rendering::shaders::common_shader_generator::common_shader_module;

// The layer modules spell out their array sizes; these guards catch limit changes.
const _: () = assert!(
	MAX_LIGHTS == 1024
		&& LIGHT_CLUSTER_MASK_WORD_COUNT == 98304
		&& MAX_MATERIALS == 1024
		&& MAX_MATERIAL_TEXTURES == 16
		&& MAX_BINDLESS_TEXTURES == 1024
		&& MAX_IES_PROFILES == 64
		&& MAX_LIGHTMAPS == 31
		&& MAX_PIXEL_MAPPING_ENTRIES == 8294400,
	"Update the array sizes in `scene.besl`, `visibility-buffer.besl`, `material-dispatch.besl`, and `material-evaluation.besl` when visibility limits change."
);
// Keep `material-evaluation.besl` size-class count and `sources` min resolution in sync.
const _: () = assert!(
	LOCAL_SHADOW_SIZE_CLASS_COUNT == 5 && MIN_LOCAL_SHADOW_MAP_RESOLUTION == 128,
	"Update the `cone_shadow_maps` and `point_shadow_maps` counts in `material-evaluation.besl` and the point shadow resolution in the material evaluation suffix when local shadow size classes change."
);
// The material evaluation suffix in `sources` and `light-clusters.besl` spell out the cluster grid.
const _: () = assert!(
	LIGHT_CLUSTER_COLUMNS == 16 && LIGHT_CLUSTER_ROWS == 8 && LIGHT_CLUSTER_SLICES == 24,
	"Update the light cluster grid in the material evaluation suffix and light-clusters.besl when it changes."
);

/// Descriptor-set layers for material evaluation, matching [`super::super::layout::set_layouts`].
const MATERIAL_EVALUATION_LAYERS: [(&str, &str); 4] = [
	("scene", "Scene"),
	("visibility_buffer", "VisibilityBuffer"),
	("material_evaluation", "MaterialEvaluation"),
	("directional_shadows", "DirectionalShadows"),
];

/// BESL modules imported by material-evaluation shaders (records, decals, velocity, VRS, and [`MATERIAL_EVALUATION_LAYERS`]).
const MATERIAL_EVALUATION_MODULES: [&str; 8] = [
	"::byte_engine::rendering::visibility::layouts::scene_records",
	"::byte_engine::rendering::visibility::layouts::scene",
	"::byte_engine::rendering::visibility::layouts::visibility_buffer",
	"::byte_engine::rendering::visibility::layouts::material_evaluation",
	"::byte_engine::rendering::visibility::layouts::directional_shadows",
	"::byte_engine::rendering::visibility::layouts::decals",
	"::byte_engine::rendering::visibility::layouts::velocity",
	"::byte_engine::rendering::visibility::layouts::shading_rate",
];

/// Impostor bake layers (scene + visibility buffer only; unlit).
const IMPOSTOR_BAKE_LAYERS: [(&str, &str); 2] = [MATERIAL_EVALUATION_LAYERS[0], MATERIAL_EVALUATION_LAYERS[1]];

/// Closest-hit shader layers, kept as a prefix of the surfel/probe shade pass sets.
pub(in super::super) const MATERIAL_HIT_LAYERS: [(&str, &str); 2] =
	[("scene", "Scene"), ("ray_traced_scene", "RayTracedScene")];

/// BESL modules imported by closest-hit shaders ([`MATERIAL_HIT_LAYERS`] + scene records).
pub(in super::super) const MATERIAL_HIT_MODULES: [&str; 3] = [
	"::byte_engine::rendering::visibility::layouts::scene_records",
	"::byte_engine::rendering::visibility::layouts::scene",
	"::byte_engine::rendering::visibility::layouts::ray_traced_scene",
];

/// The modules a proxy surface bake's closest-hit shader brings in: those of every closest-hit shader, and the module
/// that declares its payload.
const PROXY_TRANSFER_HIT_MODULES: [&str; 4] = [
	MATERIAL_HIT_MODULES[0],
	MATERIAL_HIT_MODULES[1],
	MATERIAL_HIT_MODULES[2],
	"::byte_engine::rendering::proxies::layouts::proxy_transfer",
];

/// The layer every coverage shader's `main` takes: the scene set, which the masked raster passes bind first.
const COVERAGE_LAYERS: [(&str, &str); 1] = [("scene", "Scene")];

/// The modules a coverage shader brings in: the scene records, and the module that declares [`COVERAGE_LAYERS`].
const COVERAGE_MODULES: [&str; 2] = [
	"::byte_engine::rendering::visibility::layouts::scene_records",
	"::byte_engine::rendering::visibility::layouts::scene",
];

/// Layers for the masked virtual shadow coverage shader (`Scene`, `Occlusion`, and `VirtualShadowPages`).
const VIRTUAL_SHADOW_COVERAGE_LAYERS: [(&str, &str); 3] = [
	("scene", "Scene"),
	("occlusion", "Occlusion"),
	("pages", "VirtualShadowPages"),
];

/// BESL modules imported by the masked virtual shadow coverage shader.
const VIRTUAL_SHADOW_COVERAGE_MODULES: [&str; 4] = [
	"::byte_engine::rendering::visibility::layouts::scene_records",
	"::byte_engine::rendering::visibility::layouts::scene",
	"::byte_engine::rendering::visibility::layouts::occlusion",
	"::byte_engine::rendering::visibility::layouts::virtual_shadows",
];

/// Displacement shader layers: scene set + output vertex streams.
const DISPLACEMENT_LAYERS: [(&str, &str); 2] = [("scene", "Scene"), ("vertices", "DisplacementVertices")];

/// BESL modules imported by the displacement shader ([`DISPLACEMENT_LAYERS`] + scene records).
const DISPLACEMENT_MODULES: [&str; 3] = [
	"::byte_engine::rendering::visibility::layouts::scene_records",
	"::byte_engine::rendering::visibility::layouts::scene",
	"::byte_engine::rendering::visibility::layouts::displacement",
];

/// Threads per displacement workgroup; matches `DISPLACEMENT_CHUNK_VERTICES` in `layouts/displacement.besl`.
pub(crate) const DISPLACEMENT_WORKGROUP: u32 = 64;

/// Deferred lighting layers: material evaluation sets followed by `GBuffer` so surface/lighting share bindings.
const LIGHTING_LAYERS: [(&str, &str); 5] = [
	MATERIAL_EVALUATION_LAYERS[0],
	MATERIAL_EVALUATION_LAYERS[1],
	MATERIAL_EVALUATION_LAYERS[2],
	MATERIAL_EVALUATION_LAYERS[3],
	("gbuffer", "GBuffer"),
];

/// BESL modules for deferred lighting (material evaluation + G-buffer).
const LIGHTING_MODULES: [&str; 8] = [
	MATERIAL_EVALUATION_MODULES[0],
	MATERIAL_EVALUATION_MODULES[1],
	MATERIAL_EVALUATION_MODULES[2],
	MATERIAL_EVALUATION_MODULES[3],
	MATERIAL_EVALUATION_MODULES[4],
	MATERIAL_EVALUATION_MODULES[5],
	MATERIAL_EVALUATION_MODULES[6],
	"::byte_engine::rendering::visibility::layouts::gbuffer",
];

/// Forward transparent shader layers: task/mesh scene + occlusion, evaluation/shadow sets, and transparent reflections.
const FORWARD_LAYERS: [(&str, &str); 5] = [
	MATERIAL_EVALUATION_LAYERS[0],
	("occlusion", "Occlusion"),
	MATERIAL_EVALUATION_LAYERS[2],
	MATERIAL_EVALUATION_LAYERS[3],
	("transparent_reflections", "TransparentReflections"),
];

/// The modules a transparent shader brings in: the modules that declare [`FORWARD_LAYERS`].
const FORWARD_MODULES: [&str; 8] = [
	MATERIAL_EVALUATION_MODULES[0],
	MATERIAL_EVALUATION_MODULES[1],
	"::byte_engine::rendering::visibility::layouts::occlusion",
	MATERIAL_EVALUATION_MODULES[3],
	MATERIAL_EVALUATION_MODULES[4],
	MATERIAL_EVALUATION_MODULES[5],
	MATERIAL_EVALUATION_MODULES[6],
	"::byte_engine::rendering::visibility::layouts::transparent_reflections",
];

/// Push-constant prefix shared with meshlet task/mesh stages (`forward-mesh.besl`); evaluation fields follow at [`MESHLET_DRAW_PUSH_CONSTANT_SIZE`].
pub(crate) const MESHLET_DRAW_PUSH_CONSTANT_MEMBERS: [(&str, &str); 10] = [
	("work_range", "u32"),
	("view_base", "u32"),
	("layer_base", "u32"),
	("view_count", "u32"),
	("occlusion_phase", "u32"),
	("minimum_caster_extent", "f32"),
	("shared_lanes", "u32"),
	("view_texels", "f32"),
	("viewport_width", "f32"),
	("viewport_height", "f32"),
];

/// The bytes of [`MESHLET_DRAW_PUSH_CONSTANT_MEMBERS`], where a transparent shader's material evaluation members start.
pub(in super::super) const MESHLET_DRAW_PUSH_CONSTANT_SIZE: u32 = MESHLET_DRAW_PUSH_CONSTANT_MEMBERS.len() as u32 * 4;

const MODULE_SETS: [&[&str]; 8] = [
	&MATERIAL_EVALUATION_MODULES,
	&LIGHTING_MODULES,
	&FORWARD_MODULES,
	&COVERAGE_MODULES,
	&VIRTUAL_SHADOW_COVERAGE_MODULES,
	&MATERIAL_HIT_MODULES,
	&DISPLACEMENT_MODULES,
	&PROXY_TRANSFER_HIT_MODULES,
];

/// Loads [`MODULE_SETS`] from the crate's assets for unit tests without a bake.
#[cfg(test)]
pub(in super::super) fn embedded_modules() -> ProgramModules {
	ProgramModules::load(&MODULE_SETS, crate::rendering::shaders::set_layout::engine_module)
		.expect("The visibility layer modules failed to load. The most likely cause is a layer module that is missing from `assets/rendering` or doesn't parse.")
}

/// Wraps `main` with `layers` parameters and attaches `modules` from `files`.
pub(in super::super) fn layered_program<'a>(
	mut main: Node<'a>,
	layers: &[(&'a str, &'a str)],
	modules: &[&'a str],
	files: &'a [besl::LoadedModule],
) -> Result<Node<'a>, String> {
	if let besl::parser::Nodes::Function { params, .. } = main.node_mut() {
		params.extend(layers.iter().map(|(name, r#type)| Node::parameter(name, *r#type)));
	}
	let mut children: Vec<Node<'a>> = modules.iter().map(|module| Node::r#use(module, true)).collect();
	children.push(main);
	let mut root = Node::root_with_children(children);
	besl::attach_modules(&mut root, files).map_err(|error| {
		format!(
			"Failed to attach the visibility layer modules to a generated shader ({error:?}). The most likely cause is a material parameter named like a declaration of the layer modules. Rename the parameter."
		)
	})?;
	Ok(root)
}

/// Compiles BEMX material graphs into visibility shaders pruned to [`VisibilityFeatures`].
#[derive(Clone)]
pub struct VisibilityShaderGenerator {
	// Parsed once at construction so each material build only clones it.
	common: [Node<'static>; 2],
	/// Evaluation shader scope (includes workgroup tile window in uber mode).
	scope: [Node<'static>; 2],
	/// The scope of the transparent shaders, whose push constant starts with the meshlet draw's members.
	forward_scope: [Node<'static>; 2],
	/// Fragment scope reading the visibility buffer without a tile window (impostor bake).
	surface_scope: [Node<'static>; 2],
	hit_scope: [Node<'static>; 2],
	features: VisibilityFeatures,
	/// The domain whose materials this generator bakes; see [`Self::impostors`] and [`Self::decals`].
	domain: MaterialDomain,
}

/// The `MaterialDomain` enum names the material domain a [`VisibilityShaderGenerator`] bakes, which decides what the
/// code in front of a material's graph reconstructs and which shaders hold the material.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
enum MaterialDomain {
	/// Surfaces of meshes.
	World,
	/// Impostor cards, whose graphs read the blended frames of an atlas.
	Impostor,
	/// Decals, whose graphs run inside the decal loop of every opaque evaluation shader and have no shader of their
	/// own.
	Decal,
}

impl VisibilityShaderGenerator {
	/// Creates a generator from `render` parameters via [`VisibilityFeatures::from_parameters`] for `configure_default_baking`.
	pub fn new(parameters: impl Parameters) -> Self {
		Self::with_features(VisibilityFeatures::from_parameters(parameters))
	}

	/// Creates a generator for `features` with parsed common and visibility BESL scopes.
	pub fn with_features(features: VisibilityFeatures) -> Self {
		Self {
			common: common_shader_module(),
			scope: visibility_shader_module(features.material_evaluation == MaterialEvaluationMode::Uber, false),
			forward_scope: visibility_shader_module(false, true),
			surface_scope: visibility_shader_module(false, false),
			hit_scope: material_hit_module(),
			features,
			domain: MaterialDomain::World,
		}
	}

	/// Clones this generator targeting the `Impostor` domain.
	pub fn impostors(&self) -> Self {
		Self {
			domain: MaterialDomain::Impostor,
			..self.clone()
		}
	}

	/// Clones this generator targeting the `Decal` domain, whose materials every opaque evaluation shader embeds.
	///
	/// Next, install it with `AssetManager::set_program_generator` under [`DECAL_DOMAIN`].
	pub fn decals(&self) -> Self {
		Self {
			domain: MaterialDomain::Decal,
			..self.clone()
		}
	}

	/// Returns the decal block of an opaque evaluation shader: the decal loop with one arm per decal material of
	/// `arms`, keyed by [`decal_arm_key`]. A decal whose material has no arm is skipped.
	fn decal_statements<'a>(arms: impl IntoIterator<Item = &'a AssembledArm<'a>>) -> Result<Vec<Node<'a>>, String> {
		let dispatch = arm_dispatch(
			Node::member_expression("decal_arm"),
			arms.into_iter().map(|arm| (arm, ())),
			|arm, ()| material::decal_body(arm.material.graph, arm.material.parameters),
			parse_besl_statements(DECAL_SKIP_SOURCE),
		)?;
		Ok(material_decal_statements(dispatch))
	}

	/// Builds an uber shader for `variant` keyed by [`uber_arm_key`] for [`ProgramGenerator::generate_assembled`]:
	/// opaque compute/deferred G-buffer ([`MaterialEvaluationMode::Uber`]/[`MaterialEvaluationMode::Deferred`]) or forward transparent fragment.
	pub(crate) fn uber_program<'a>(
		&self,
		variant: UberVariant,
		arms: &'a [AssembledArm<'a>],
		modules: &'a ProgramModules,
		read: &mut dyn FnMut(&str),
	) -> Result<Node<'a>, String> {
		self.uber_program_with_local_lights(variant, arms, modules, read, true)
	}

	fn uber_program_with_local_lights<'a>(
		&self,
		variant: UberVariant,
		arms: &'a [AssembledArm<'a>],
		modules: &'a ProgramModules,
		read: &mut dyn FnMut(&str),
		include_local_lights: bool,
	) -> Result<Node<'a>, String> {
		let transparent = variant.transparent;
		let deferred = self.features.material_evaluation == MaterialEvaluationMode::Deferred;
		// A deferred bake's opaque shaders are fragment surface shaders that write the G-buffer.
		let surface_shader = !transparent && deferred;
		// A decal material's arm goes in the decal loop, not in the dispatch over the pixel's own material.
		// Track each arm's dense index in the sorted `arms` slice so deferred surface shaders dispatch on `0..N-1`
		// (matching `PublishedArms::index_of`) and lower to a jump table instead of a sparse hash tree.
		let mut decal_arms = Vec::new();
		let mut material_arms = Vec::new();
		for (dense_index, arm) in arms.iter().enumerate() {
			if arm.material.domain == DECAL_DOMAIN {
				decal_arms.push(arm);
			} else {
				material_arms.push((dense_index, arm));
			}
		}
		let bodies = material_arms
			.iter()
			.copied()
			.map(|(dense_index, arm)| Ok((arm, (dense_index, evaluation_arm_body(arm.material)?))))
			.collect::<Result<Vec<_>, String>>()?;
		let features = MaterialReconstructionFeatures::union(bodies.iter().map(|(_, (_, (_, features)))| *features));
		let arm_patterns = || {
			material_arms
				.iter()
				.map(|(_, arm)| WhenPattern::Literal {
					value: arm.key,
					negative: false,
				})
				.collect::<Vec<_>>()
		};

		let literal = |value: bool| Node::literal_expression(if value { "true" } else { "false" });
		// Literal phase folds unused paths; only the non-translucent opaque shader clears background pixels.
		let mut statements = vec![
			Node::let_assignment("transparent", "bool", literal(transparent)),
			Node::let_assignment("clears_background", "bool", literal(!transparent && !variant.translucent)),
		];
		if !transparent && !surface_shader {
			// Opaque uber shaders split pixels by the arm key's LSB before reconstructing surface data.
			statements.push(Node::let_assignment(
				"translucent_arm_bit",
				"u32",
				Node::literal_expression(if variant.translucent { "1" } else { "0" }),
			));
		}
		// Transparent `main` adopts the forward fragment interface and prologue statements.
		let mut params = vec![Node::parameter("input", "StageInput")];
		if transparent {
			let mut forward = parse_besl_function(MATERIAL_FORWARD_FRAGMENT_SOURCE);
			let besl::parser::Nodes::Function {
				params: forward_params,
				statements: forward_statements,
				..
			} = forward.node_mut()
			else {
				unreachable!("The forward fragment source defines a function.");
			};
			params = std::mem::take(forward_params);
			statements.append(forward_statements);
		} else if surface_shader {
			statements.extend(parse_besl_statements(MATERIAL_EVALUATION_FRAGMENT_SOURCE));
		} else {
			statements.extend(material_evaluation_tile_statements());
		}
		if transparent {
			// Bail early if this fragment's arm belongs to the other transparent shader.
			let mut membership = Vec::new();
			if !material_arms.is_empty() {
				membership.push(WhenArm {
					patterns: arm_patterns(),
					statements: Vec::new(),
				});
			}
			membership.push(WhenArm {
				patterns: vec![WhenPattern::Wildcard],
				statements: parse_besl_statements(BAIL_SOURCE),
			});
			statements.push(Node::when(Node::member_expression("material_arm"), membership));
		}
		let prefix_has_position_derivative = !surface_shader || self.features.decals;
		if surface_shader {
			// Deferred surface shaders sink UV/derivative/TBN into only the arms that use them and omit
			// `position_derivative_x/y` from the shared prefix unless decals are enabled.
			statements.extend(deferred_surface_prefix_statements(prefix_has_position_derivative));
		} else {
			// Texture coordinates and the tangent frame are reconstructed once, before the arms, for every arm that reads them.
			statements.extend(material_surface_statements(features, transparent));
		}
		// Resolve blended sun shadow before arms to minimize live registers; omitted in deferred surface shaders.
		if !surface_shader {
			statements.extend(material_blended_sun_statements());
		}

		// Deferred surface shaders avoid bailing to preserve hardware Early-Z without helper-lane kills.
		let fallback = if transparent {
			parse_besl_statements(BAIL_SOURCE)
		} else if surface_shader {
			Vec::new()
		} else {
			vec![Node::return_void()]
		};
		let dispatch = if surface_shader {
			dense_arm_dispatch(
				Node::member_expression("material_arm"),
				bodies,
				|arm, (dense_index, (body, mut arm_features))| {
					if arm.material.domain == IMPOSTOR_DOMAIN {
						arm_features.reads_position_difference = true;
					}
					let mut arm_statements = deferred_arm_surface_statements(arm_features, prefix_has_position_derivative);
					arm_statements.extend(body);
					arm_statements.extend(material_normal_statements(arm_features));
					Ok((dense_index, arm_statements))
				},
				fallback,
			)?
		} else {
			arm_dispatch(
				Node::member_expression("material_arm"),
				bodies,
				|_, (_, (mut body, arm_features))| {
					body.extend(material_normal_statements(arm_features));
					Ok(body)
				},
				fallback,
			)?
		};
		statements.push(dispatch);
		// Decals change the material's outputs before the surface resolve reads the albedo, in every opaque shader: the
		// compute ones light the result, and the surface ones pack it into the G-buffer. A deferred surface shader with
		// decals disabled omits the loop altogether so `position_derivative_x/y` stays out of its shared prefix.
		if !transparent && (!surface_shader || self.features.decals) {
			statements.extend(Self::decal_statements(decal_arms)?);
		}
		statements.extend(material_surface_resolve_statements());
		if surface_shader {
			statements.extend(parse_besl_statements(MATERIAL_EVALUATION_GBUFFER_SOURCE));
			if self.features.uses_gbuffer_indirect() {
				statements.extend(parse_besl_statements(MATERIAL_EVALUATION_GBUFFER_INDIRECT_SOURCE));
			}
		} else {
			statements.extend(material_lighting_statements(transparent, transparent, include_local_lights));
		}
		// Strip left-out feature code; transparent forward shaders never use lightmaps (no triangle rebuild).
		let visibility_features = if transparent {
			VisibilityFeatures {
				baked_gi: false,
				..self.features
			}
		} else {
			self.features
		};
		visibility_features.remove_left_out_code(&mut statements, read);

		// Only the transparent shaders bail out, of the fragments whose arm the other one holds.
		let return_type = if transparent {
			TypeName::Bailing(Box::new(TypeName::Named("void")))
		} else {
			TypeName::Named("void")
		};
		let main = Node::function("main", params, return_type, statements);
		let (layers, module_paths, scope): (&[(&str, &str)], &[&str], _) = if transparent {
			(&FORWARD_LAYERS, &FORWARD_MODULES, &self.forward_scope)
		} else {
			(&MATERIAL_EVALUATION_LAYERS, &MATERIAL_EVALUATION_MODULES, &self.scope)
		};
		let mut root = layered_program(main, layers, module_paths, modules.get(module_paths))?;
		root.add(self.common.iter().chain(scope).cloned().collect());
		if surface_shader {
			root.add(deferred_gbuffer_outputs(self.features.uses_gbuffer_indirect()));
		} else if transparent {
			root.add(vec![lit_fragment_output(
				super::super::render_pass::TRANSPARENT_LIT_ATTACHMENT,
			)]);
		}

		Ok(root)
	}

	/// Builds the unlit impostor-bake fragment shader keyed by [`impostor_bake_arm_key`] for [`ProgramGenerator::generate_assembled`].
	pub(crate) fn impostor_bake_program<'a>(
		&self,
		arms: &'a [AssembledArm<'a>],
		modules: &'a ProgramModules,
		read: &mut dyn FnMut(&str),
	) -> Result<Node<'a>, String> {
		let bodies = arms
			.iter()
			.map(|arm| {
				Ok((
					arm,
					material::material_body(arm.material.graph, arm.material.parameters).map_err(|error| error.to_string())?,
				))
			})
			.collect::<Result<Vec<_>, String>>()?;
		let features = MaterialReconstructionFeatures::union(bodies.iter().map(|(_, (_, features))| *features));

		let mut statements = vec![Node::let_assignment("transparent", "bool", Node::literal_expression("false"))];
		statements.extend(parse_besl_statements(MATERIAL_EVALUATION_FRAGMENT_SOURCE));
		// The surface as material evaluation rebuilds it, without the motion it writes to the frame's velocity.
		statements.extend(parse_besl_statements(MATERIAL_EVALUATION_PREFIX_SOURCE));
		statements.extend(deferred_arm_surface_statements(features, false));
		statements.extend(parse_besl_statements(MATERIAL_EVALUATION_DEFAULTS_SOURCE));

		// The bake checks that the shader holds every material it draws, so no pixel reaches this arm.
		statements.push(arm_dispatch(
			Node::member_expression("material_arm"),
			bodies,
			|_, (mut body, features)| {
				body.extend(material_normal_statements(features));
				Ok(body)
			},
			parse_besl_statements(BAIL_SOURCE),
		)?);
		statements.extend(parse_besl_statements(IMPOSTOR_BAKE_OUTPUT_SOURCE));
		self.features.remove_left_out_code(&mut statements, read);

		let main = Node::function(
			"main",
			vec![Node::parameter("input", "StageInput")],
			TypeName::Bailing(Box::new(TypeName::Named("void"))),
			statements,
		);
		// Import evaluation modules for shared helper types even though only two layers are bound.
		let mut root = layered_program(
			main,
			&IMPOSTOR_BAKE_LAYERS,
			&MATERIAL_EVALUATION_MODULES,
			modules.get(&MATERIAL_EVALUATION_MODULES),
		)?;
		root.add(self.common.iter().chain(&self.surface_scope).cloned().collect());
		root.add(
			["impostor_albedo", "impostor_normal", "impostor_surface"]
				.into_iter()
				.zip(0u8..)
				.map(|(name, location)| Node::output(name, "vec4f", location))
				.collect(),
		);
		Ok(root)
	}

	/// Builds the closest-hit shader of a proxy surface bake, keyed by [`proxy_transfer_arm_key`], for
	/// [`ProgramGenerator::generate_assembled`].
	///
	/// One shader serves every hit record of the bake: it rebuilds the hit point as every material's own closest-hit
	/// shader does, runs the arm of the hit's material, and reports the whole surface in a `ProxyTransferSurface`
	/// payload, where a material's own shader reports only what a path of diffuse light reads.
	pub(crate) fn proxy_transfer_program<'a>(
		&self,
		arms: &'a [AssembledArm<'a>],
		modules: &'a ProgramModules,
	) -> Result<Node<'a>, String> {
		let bodies = arms
			.iter()
			.map(|arm| {
				Ok((
					arm,
					material::material_transfer_body(arm.material.graph, arm.material.parameters)
						.map_err(|error| error.to_string())?,
				))
			})
			.collect::<Result<Vec<_>, String>>()?;
		let features = MaterialReconstructionFeatures::union(bodies.iter().map(|(_, (_, features))| *features));

		let mut statements = proxy_transfer_prefix_statements(features);
		// The bake checks that the shader holds every material it traces, so no hit reaches the last arm, which the
		// ray passes.
		statements.push(arm_dispatch(
			Node::member_expression("material_arm"),
			bodies,
			|_, (mut body, features)| {
				body.extend(proxy_transfer_normal_statements(features));
				Ok(body)
			},
			vec![Node::member_assignment(
				"albedo",
				Node::call(
					"vec4f16",
					["0.0", "0.0", "0.0", "-1.0"].map(Node::literal_expression).to_vec(),
				),
			)],
		)?);
		statements.extend(proxy_transfer_suffix_statements());

		let main = Node::function(
			"main",
			vec![
				Node::parameter("input", "StageInput"),
				Node::parameter("payload", "ProxyTransferSurface"),
			],
			"ProxyTransferSurface",
			statements,
		);
		let mut root = layered_program(
			main,
			&MATERIAL_HIT_LAYERS,
			&PROXY_TRANSFER_HIT_MODULES,
			modules.get(&PROXY_TRANSFER_HIT_MODULES),
		)?;
		root.add(self.hit_scope.to_vec());
		Ok(root)
	}

	/// Builds the deferred lighting fragment shader ([`MaterialEvaluationMode::Deferred`]) reading the G-buffer into shared lighting statements via [`ProgramGenerator::generate_assembled`].
	pub(crate) fn lighting_program<'a>(
		&self,
		modules: &'a ProgramModules,
		read: &mut dyn FnMut(&str),
	) -> Result<Node<'a>, String> {
		self.lighting_program_with_features(self.features, self.features.uses_gbuffer_indirect(), modules, read)
	}

	/// Builds the compact deferred lighting fragment shader with SSGI and lightmaps stripped so `surface_indirect`
	/// (attachment 7) is never read, allowing Surfel GI, Probe GI, and GI-off frames to drop attachment 7.
	pub(crate) fn lighting_compact_program<'a>(
		&self,
		modules: &'a ProgramModules,
		read: &mut dyn FnMut(&str),
	) -> Result<Node<'a>, String> {
		self.lighting_program_with_features(
			VisibilityFeatures {
				ssgi: false,
				baked_gi: false,
				..self.features
			},
			false,
			modules,
			read,
		)
	}

	fn lighting_program_with_features<'a>(
		&self,
		features: VisibilityFeatures,
		include_indirect: bool,
		modules: &'a ProgramModules,
		read: &mut dyn FnMut(&str),
	) -> Result<Node<'a>, String> {
		let mut statements = vec![Node::let_assignment("transparent", "bool", Node::literal_expression("false"))];
		statements.extend(parse_besl_statements(MATERIAL_LIGHTING_PREFIX_SOURCE));
		statements.extend(material_lighting_statements(true, false, false));
		features.remove_left_out_code(&mut statements, read);
		if !include_indirect {
			super::features::remove_statements_reading(&mut statements, "surface_indirect");
		}

		let main = Node::function("main", vec![Node::parameter("input", "StageInput")], "void", statements);
		let mut root = layered_program(main, &LIGHTING_LAYERS, &LIGHTING_MODULES, modules.get(&LIGHTING_MODULES))?;
		root.add(self.common.iter().chain(&self.scope).cloned().collect());
		root.add(vec![lit_fragment_output(
			super::super::render_pass::DEFERRED_LIT_ATTACHMENT as u8,
		)]);
		Ok(root)
	}

	/// Builds the additive deferred local-lights shader running before [`Self::lighting_program`] to keep local shadow filters out of primary lighting registers.
	pub(crate) fn lighting_local_program<'a>(
		&self,
		modules: &'a ProgramModules,
		read: &mut dyn FnMut(&str),
	) -> Result<Node<'a>, String> {
		let mut statements = vec![Node::let_assignment("transparent", "bool", Node::literal_expression("false"))];
		statements.extend(parse_besl_statements(MATERIAL_LIGHTING_LOCAL_PREFIX_SOURCE));
		statements.extend(parse_besl_statements(MATERIAL_EVALUATION_LOCAL_LIGHTS_SOURCE));
		statements.extend(parse_besl_statements(MATERIAL_LIGHTING_LOCAL_OUTPUT_SOURCE));
		self.features.remove_left_out_code(&mut statements, read);

		let main = Node::function(
			"main",
			vec![Node::parameter("input", "StageInput")],
			TypeName::Bailing(Box::new(TypeName::Named("void"))),
			statements,
		);
		let mut root = layered_program(main, &LIGHTING_LAYERS, &LIGHTING_MODULES, modules.get(&LIGHTING_MODULES))?;
		root.add(self.common.iter().chain(&self.scope).cloned().collect());
		root.add(vec![
			lit_fragment_output(super::super::render_pass::DEFERRED_LIT_ATTACHMENT as u8),
			Node::output(
				"local_diffuse_output",
				"vec4f",
				super::super::render_pass::DEFERRED_LOCAL_DIFFUSE_ATTACHMENT as u8,
			),
		]);
		Ok(root)
	}

	/// Builds the masked alpha-test fragment shader for `pass` via [`ProgramGenerator::generate_assembled`].
	pub(crate) fn coverage_program<'a>(
		&self,
		pass: CoveragePass,
		arms: &'a [AssembledArm<'a>],
		modules: &'a ProgramModules,
	) -> Result<Node<'a>, String> {
		let (source, arms_position, layers, module_names): (_, _, &[(&str, &str)], &[&str]) = match pass {
			CoveragePass::Visibility => (
				COVERAGE_VISIBILITY_SOURCE,
				COVERAGE_ARMS_POSITION,
				&COVERAGE_LAYERS,
				&COVERAGE_MODULES,
			),
			CoveragePass::Depth => (
				COVERAGE_DEPTH_SOURCE,
				COVERAGE_ARMS_POSITION,
				&COVERAGE_LAYERS,
				&COVERAGE_MODULES,
			),
			CoveragePass::VirtualShadow => (
				COVERAGE_VIRTUAL_SHADOW_SOURCE,
				COVERAGE_VIRTUAL_SHADOW_ARMS_POSITION,
				&VIRTUAL_SHADOW_COVERAGE_LAYERS,
				&VIRTUAL_SHADOW_COVERAGE_MODULES,
			),
		};
		let mut main = parse_besl_function(source);

		// The runtime draws a masked material only once every coverage shader holds its arm, so no fragment reaches the wildcard.
		let dispatch = arm_dispatch(
			Node::member_expression("coverage_arm"),
			arms.iter().map(|arm| (arm, ())),
			|arm, ()| material::coverage_body(arm.material.graph, arm.material.parameters).map_err(|error| error.to_string()),
			Vec::new(),
		)?;
		splice_main_dispatch(&mut main, arms_position, dispatch);

		let mut root = layered_program(main, layers, module_names, modules.get(module_names))?;
		root.add(self.common.to_vec());
		let sample_source = match pass {
			CoveragePass::VirtualShadow => COVERAGE_VIRTUAL_SHADOW_SAMPLE_SOURCE,
			CoveragePass::Visibility | CoveragePass::Depth => COVERAGE_SAMPLE_SOURCE,
		};
		root.add(vec![parse_besl_function(sample_source)]);
		Ok(root)
	}

	/// Builds the `Impostor` raster fragment shader (frame blend + alpha test + depth) for `pass` via [`ProgramGenerator::generate_assembled`].
	pub(crate) fn impostor_raster_program<'a>(
		&self,
		pass: CoveragePass,
		arms: &'a [AssembledArm<'a>],
		modules: &'a ProgramModules,
	) -> Result<Node<'a>, String> {
		let mut main = match pass {
			CoveragePass::Visibility => parse_besl_function(IMPOSTOR_VISIBILITY_SOURCE),
			CoveragePass::Depth | CoveragePass::VirtualShadow => parse_besl_function(IMPOSTOR_DEPTH_SOURCE),
		};

		// Runtime waits until both impostor shaders publish an arm, so the wildcard is unreachable.
		let dispatch = arm_dispatch(
			Node::member_expression("impostor_arm"),
			arms.iter().map(|arm| (arm, ())),
			|arm, ()| {
				let mut statements = material::impostor_prologue(arm.material.parameters, true)?;
				statements.extend(
					material::impostor_coverage_body(arm.material.graph, arm.material.parameters)
						.map_err(|error| error.to_string())?,
				);
				Ok(statements)
			},
			Vec::new(),
		)?;
		splice_main_dispatch(&mut main, IMPOSTOR_ARMS_POSITION, dispatch);

		let mut root = layered_program(main, &COVERAGE_LAYERS, &COVERAGE_MODULES, modules.get(&COVERAGE_MODULES))?;
		root.add(self.common.to_vec());
		root.add(impostor_helpers());
		Ok(root)
	}

	/// Builds the vertex-displacement compute shader ([`DISPLACEMENT_WORKGROUP`]) consuming [`super::super::geometry::displacement::DisplacementDispatch`] chunks via [`ProgramGenerator::generate_assembled`].
	pub(crate) fn displacement_program<'a>(
		&self,
		arms: &'a [AssembledArm<'a>],
		modules: &'a ProgramModules,
	) -> Result<Node<'a>, String> {
		let mut main = parse_besl_function(DISPLACEMENT_SOURCE);

		// Runtime waits until the shader publishes an arm; wildcard would keep rest positions.
		let dispatch = arm_dispatch(
			Node::accessor(
				Node::member_expression("dispatch"),
				Node::member_expression("displacement_arm"),
			),
			arms.iter().map(|arm| (arm, ())),
			|arm, ()| {
				material::displacement_body(arm.material.graph, arm.material.parameters).map_err(|error| error.to_string())
			},
			Vec::new(),
		)?;
		splice_main_dispatch(&mut main, DISPLACEMENT_ARMS_POSITION, dispatch);
		let mut root = layered_program(
			main,
			&DISPLACEMENT_LAYERS,
			&DISPLACEMENT_MODULES,
			modules.get(&DISPLACEMENT_MODULES),
		)?;
		// `DisplacementPass::record` pushes the frame's chunk count.
		let push_constant = Node::push_constant(vec![Node::member("chunk_count", "u32")]);
		let mut children = vec![push_constant];
		children.extend([DECODE_OCTAHEDRAL_NORMAL_SOURCE, OBJECT_OFFSET_SOURCE].map(parse_besl_function));
		root.add(self.common.to_vec());
		root.add(vec![
			Node::scope("VisibilityDisplacement", children),
			Node::r#use("VisibilityDisplacement", true),
		]);
		Ok(root)
	}
}

/// The `CoveragePass` enum names the masked raster passes a coverage shader is the fragment of.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum CoveragePass {
	/// The masked visibility pass, whose fragment writes the visibility ID of the triangle it keeps.
	Visibility,
	/// The masked shadow passes, whose fragment writes only depth.
	Depth,
	/// The masked virtual shadow map page draw, whose fragment writes depth into the physical page pool.
	VirtualShadow,
}

/// The workgroup of uber material evaluation shaders: one 8 x 8-pixel tile of the sink.
pub(crate) const UBER_WORKGROUP: utils::Extent = utils::Extent::square(8);

/// The `AssembledShader` enum names what one assembled shader the visibility renderer bakes is for.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum AssembledShader {
	/// One of the uber material evaluation shaders; see [`UBER_MATERIAL_SHADERS`].
	Evaluation(UberVariant),
	/// A sun-only transparent uber shader omitting clustered local lights; see [`super::features::TRANSPARENT_SUN_ONLY_SHADERS`].
	EvaluationSunOnly(UberVariant),
	/// The deferred lighting shader; see [`LIGHTING_SHADER`].
	Lighting,
	/// The compact deferred lighting shader (without `surface_indirect`); see [`LIGHTING_COMPACT_SHADER`].
	LightingCompact,
	/// The additive deferred local-lights shader; see [`LIGHTING_LOCAL_SHADER`].
	LightingLocal,
	/// The coverage shader of a masked raster pass; see [`COVERAGE_SHADERS`].
	Coverage(CoveragePass),
	/// The displacement shader; see [`DISPLACEMENT_SHADER`].
	Displacement,
	/// The impostor raster shader of a pass of the impostor layer; see [`IMPOSTOR_SHADERS`].
	Impostor(CoveragePass),
	/// The surface shader of impostor bakes; see [`IMPOSTOR_BAKE_SHADER`].
	ImpostorBake,
	/// The closest-hit shader of proxy surface bakes; see [`PROXY_TRANSFER_HIT_SHADER`].
	ProxyTransfer,
}

impl AssembledShader {
	/// Returns what the assembled shader `id` is for, or the error to report when the renderer names no such shader.
	fn of(id: &str) -> Result<Self, String> {
		if let Some(variant) = UberVariant::ALL.into_iter().find(|variant| variant.shader() == id) {
			return Ok(Self::Evaluation(variant));
		}
		if let Some(variant) = UberVariant::ALL
			.into_iter()
			.find(|variant| variant.sun_only_shader() == Some(id))
		{
			return Ok(Self::EvaluationSunOnly(variant));
		}
		if id == DISPLACEMENT_SHADER {
			return Ok(Self::Displacement);
		}
		if id == IMPOSTOR_BAKE_SHADER {
			return Ok(Self::ImpostorBake);
		}
		if id == PROXY_TRANSFER_HIT_SHADER {
			return Ok(Self::ProxyTransfer);
		}
		if id == LIGHTING_SHADER {
			return Ok(Self::Lighting);
		}
		if id == LIGHTING_COMPACT_SHADER {
			return Ok(Self::LightingCompact);
		}
		if id == LIGHTING_LOCAL_SHADER {
			return Ok(Self::LightingLocal);
		}
		match IMPOSTOR_SHADERS.iter().position(|shader| *shader == id) {
			Some(0) => return Ok(Self::Impostor(CoveragePass::Visibility)),
			Some(_) => return Ok(Self::Impostor(CoveragePass::Depth)),
			None => {}
		}
		if id == VIRTUAL_SHADOW_COVERAGE_SHADER {
			return Ok(Self::Coverage(CoveragePass::VirtualShadow));
		}
		match COVERAGE_SHADERS.iter().position(|shader| *shader == id) {
			Some(0) => Ok(Self::Coverage(CoveragePass::Visibility)),
			Some(_) => Ok(Self::Coverage(CoveragePass::Depth)),
			None => Err(format!(
				"'{id}' names no assembled shader of the visibility renderer. The most likely cause is a bake request for a `.uber` resource the visibility renderer does not use. Bake {UBER_MATERIAL_SHADERS:?}, {COVERAGE_SHADERS:?}, {IMPOSTOR_SHADERS:?}, or {DISPLACEMENT_SHADER} instead."
			)),
		}
	}
}

/// Specialization constants for material evaluation ([`VisibilityFeatures::tile_threshold`] at [`TILE_THRESHOLD_SPECIALIZATION_ID`] + [`hit_specializations`]), shared by loader and [`ProgramGenerator::specializations`].
pub(crate) fn evaluation_specializations(
	tile_threshold: u32,
	variable_values: &[Option<&[f32]>],
) -> Vec<SpecializationConstant> {
	std::iter::once(SpecializationConstant {
		id: TILE_THRESHOLD_SPECIALIZATION_ID,
		value: SpecializationValue::U32(tile_threshold),
	})
	.chain(hit_specializations(variable_values))
	.collect()
}

/// Specialization constants for static values from [`resource_management::resources::shading::material::Variant::variable_values`] (used by closest-hit and [`evaluation_specializations`]; textures and dynamics stay unspecialized).
pub(crate) fn hit_specializations(variable_values: &[Option<&[f32]>]) -> Vec<SpecializationConstant> {
	(0u32..)
		.zip(variable_values)
		.filter_map(|(index, value)| {
			Some(SpecializationConstant {
				id: material_variable_specialization_id(index),
				value: SpecializationValue::from_components((*value)?)?,
			})
		})
		.collect()
}

/// Hashes `(identity, static_values, phase)` into an arm key (`< u32::MAX`) whose LSB marks `variant.translucent` so opaque uber shaders filter pixels before surface rebuild.
pub(crate) fn uber_arm_key(identity: u64, static_values: impl IntoIterator<Item = f32>, variant: UberVariant) -> u32 {
	let key = arm_key(identity, static_values, u8::from(variant.transparent));
	if variant.translucent {
		// `arm_key` returns at most `u32::MAX - 1`, whose lowest bit is clear, so only that key would become `u32::MAX`.
		(key | 1).min(u32::MAX - 2)
	} else {
		key & !1
	}
}

/// Generates salted arm-key wrappers around [`arm_key`]; salts 0 and 1 belong to [`uber_arm_key`].
macro_rules! salted_arm_key {
	($($(#[$meta:meta])* $vis:vis fn $name:ident => $salt:expr;)+) => {
		$(
			$(#[$meta])*
			$vis fn $name(identity: u64, static_values: impl IntoIterator<Item = f32>) -> u32 {
				arm_key(identity, static_values, $salt)
			}
		)+
	};
}

salted_arm_key! {
	/// Returns the coverage shader arm key of a masked material. Never `u32::MAX`.
	pub fn coverage_arm_key => 2;
	/// Returns the displacement shader arm key of a displacing material. Never `u32::MAX`.
	pub fn displacement_arm_key => 3;
	/// Returns the impostor bake shader arm key of an opaque or masked material. Never `u32::MAX`.
	pub(crate) fn impostor_bake_arm_key => 4;
	/// Stable FNV-1a key for a material's arm in the proxy transfer shader ([`PROXY_TRANSFER_HIT_SHADER`]).
	pub(crate) fn proxy_transfer_arm_key => 7;
	/// Returns the impostor raster shader arm key of an `Impostor` domain material. Never `u32::MAX`.
	pub fn impostor_arm_key => 5;
}

/// Returns the key of a `Decal` domain material's arm in the decal loop of every opaque evaluation shader. Never
/// `u32::MAX`.
///
/// Its lowest bit is clear, which is how [`UberVariant::of_arm`] names the opaque uber shader that isn't the
/// translucent one: the assembled modes look a decal's arm up in that shader's keys.
pub fn decal_arm_key(identity: u64, static_values: impl IntoIterator<Item = f32>) -> u32 {
	arm_key(identity, static_values, 6) & !1
}

/// Decimal string literals `"0"`..`"1023"` for dense `material_arm` dispatch patterns without allocating or using `static`.
const DENSE_ARM_LITERALS: [&str; 1024] = {
	macro_rules! ten {
		($p:literal) => {
			[
				concat!($p, "0"),
				concat!($p, "1"),
				concat!($p, "2"),
				concat!($p, "3"),
				concat!($p, "4"),
				concat!($p, "5"),
				concat!($p, "6"),
				concat!($p, "7"),
				concat!($p, "8"),
				concat!($p, "9"),
			]
		};
	}
	const HUNDREDS: [[&str; 10]; 100] = [
		["0", "1", "2", "3", "4", "5", "6", "7", "8", "9"],
		ten!("1"),
		ten!("2"),
		ten!("3"),
		ten!("4"),
		ten!("5"),
		ten!("6"),
		ten!("7"),
		ten!("8"),
		ten!("9"),
		ten!("10"),
		ten!("11"),
		ten!("12"),
		ten!("13"),
		ten!("14"),
		ten!("15"),
		ten!("16"),
		ten!("17"),
		ten!("18"),
		ten!("19"),
		ten!("20"),
		ten!("21"),
		ten!("22"),
		ten!("23"),
		ten!("24"),
		ten!("25"),
		ten!("26"),
		ten!("27"),
		ten!("28"),
		ten!("29"),
		ten!("30"),
		ten!("31"),
		ten!("32"),
		ten!("33"),
		ten!("34"),
		ten!("35"),
		ten!("36"),
		ten!("37"),
		ten!("38"),
		ten!("39"),
		ten!("40"),
		ten!("41"),
		ten!("42"),
		ten!("43"),
		ten!("44"),
		ten!("45"),
		ten!("46"),
		ten!("47"),
		ten!("48"),
		ten!("49"),
		ten!("50"),
		ten!("51"),
		ten!("52"),
		ten!("53"),
		ten!("54"),
		ten!("55"),
		ten!("56"),
		ten!("57"),
		ten!("58"),
		ten!("59"),
		ten!("60"),
		ten!("61"),
		ten!("62"),
		ten!("63"),
		ten!("64"),
		ten!("65"),
		ten!("66"),
		ten!("67"),
		ten!("68"),
		ten!("69"),
		ten!("70"),
		ten!("71"),
		ten!("72"),
		ten!("73"),
		ten!("74"),
		ten!("75"),
		ten!("76"),
		ten!("77"),
		ten!("78"),
		ten!("79"),
		ten!("80"),
		ten!("81"),
		ten!("82"),
		ten!("83"),
		ten!("84"),
		ten!("85"),
		ten!("86"),
		ten!("87"),
		ten!("88"),
		ten!("89"),
		ten!("90"),
		ten!("91"),
		ten!("92"),
		ten!("93"),
		ten!("94"),
		ten!("95"),
		ten!("96"),
		ten!("97"),
		ten!("98"),
		ten!("99"),
	];
	let mut table = [""; 1024];
	let mut i = 0;
	while i < 1000 {
		table[i] = HUNDREDS[i / 10][i % 10];
		i += 1;
	}
	const TAIL: [&str; 24] = [
		"1000", "1001", "1002", "1003", "1004", "1005", "1006", "1007", "1008", "1009", "1010", "1011", "1012", "1013", "1014",
		"1015", "1016", "1017", "1018", "1019", "1020", "1021", "1022", "1023",
	];
	let mut j = 0;
	while j < 24 {
		table[1000 + j] = TAIL[j];
		j += 1;
	}
	table
};

/// Builds a `when` dispatch over `items` keyed by dense `0..N-1` indices so the backend lowers it to a jump table.
fn dense_arm_dispatch<'a, T>(
	subject: Node<'a>,
	items: impl IntoIterator<Item = (&'a AssembledArm<'a>, T)>,
	mut body: impl FnMut(&'a AssembledArm<'a>, T) -> Result<(usize, Vec<Node<'a>>), String>,
	fallback: Vec<Node<'a>>,
) -> Result<Node<'a>, String> {
	let iter = items.into_iter();
	let mut material_arms = Vec::with_capacity(iter.size_hint().0 + 1);
	for (arm, item) in iter {
		let (dense_index, arm_body) = body(arm, item)?;
		let value = DENSE_ARM_LITERALS
			.get(dense_index)
			.copied()
			.ok_or_else(|| format!("Dense material arm index {dense_index} exceeds {}.", DENSE_ARM_LITERALS.len()))?;
		let mut statements = static_value_declarations(arm)?;
		statements.extend(arm_body);
		material_arms.push(WhenArm {
			patterns: vec![WhenPattern::Literal { value, negative: false }],
			statements,
		});
	}
	material_arms.push(WhenArm {
		patterns: vec![WhenPattern::Wildcard],
		statements: fallback,
	});
	Ok(Node::when(subject, material_arms))
}

/// Builds a `when` dispatch over `items` with static value declarations per arm and a trailing wildcard `fallback`.
fn arm_dispatch<'a, T>(
	subject: Node<'a>,
	items: impl IntoIterator<Item = (&'a AssembledArm<'a>, T)>,
	mut body: impl FnMut(&'a AssembledArm<'a>, T) -> Result<Vec<Node<'a>>, String>,
	fallback: Vec<Node<'a>>,
) -> Result<Node<'a>, String> {
	let iter = items.into_iter();
	let mut material_arms = Vec::with_capacity(iter.size_hint().0 + 1);
	for (arm, item) in iter {
		let mut statements = static_value_declarations(arm)?;
		statements.extend(body(arm, item)?);
		material_arms.push(WhenArm {
			patterns: vec![WhenPattern::Literal {
				value: arm.key,
				negative: false,
			}],
			statements,
		});
	}
	material_arms.push(WhenArm {
		patterns: vec![WhenPattern::Wildcard],
		statements: fallback,
	});
	Ok(Node::when(subject, material_arms))
}

/// Renames a parsed template function to `main` and inserts `dispatch` at `position`.
fn splice_main_dispatch<'a>(main: &mut Node<'a>, position: usize, dispatch: Node<'a>) {
	let besl::parser::Nodes::Function { name, statements, .. } = main.node_mut() else {
		unreachable!("Assembled shader templates define functions.");
	};
	*name = "main";
	statements.insert(position, dispatch);
}

/// Stable FNV-1a arm key `< u32::MAX` salted per assembled shader.
fn arm_key(identity: u64, static_values: impl IntoIterator<Item = f32>, salt: u8) -> u32 {
	use resource_management::shader::besl::evaluation::{FNV1A_OFFSET_BASIS, fnv1a};

	// FNV-1a gives the same key on every platform and in every build.
	let hash = static_values
		.into_iter()
		.fold(fnv1a(FNV1A_OFFSET_BASIS, &identity.to_le_bytes()), |hash, value| {
			fnv1a(hash, &value.to_bits().to_le_bytes())
		});
	let hash = fnv1a(hash, &[salt]);
	let key = (hash ^ (hash >> 32)) as u32;
	key.min(u32::MAX - 1)
}

/// Returns the `let` statements that give an uber arm's static parameters the values of its materials.
fn static_value_declarations<'a>(arm: &AssembledArm<'a>) -> Result<Vec<Node<'a>>, String> {
	let mismatch = || {
		format!(
			"Uber arm {} has {} static values for its program's static parameters. The most likely cause is a material variant baked against another version of its material. Bake the materials again with `beld bake --force`.",
			arm.key,
			arm.material.static_values.len()
		)
	};
	let mut values = arm.material.static_values.iter();
	let mut declarations = Vec::new();
	for parameter in arm.material.parameters {
		let ParameterKind::Value(r#type) = parameter.kind else {
			continue;
		};
		let components = values.next().ok_or_else(mismatch)?;
		if components.len() != r#type.width() {
			return Err(mismatch());
		}
		// A literal folds a value that isn't finite to zero, where a specialization constant would keep it.
		if let Some(value) = components.iter().find(|value| !value.is_finite()) {
			return Err(format!(
				"A material's static value is {value}. The most likely cause is a variable value divided by zero. Give the variable a finite value."
			));
		}
		let value = bemx::besl::construct(components.iter().map(|value| bemx::besl::literal(*value)).collect());
		declarations.push(Node::let_assignment(
			parameter.name.clone(),
			bemx::besl::type_name(r#type),
			value,
		));
	}
	if values.next().is_some() {
		return Err(mismatch());
	}
	Ok(declarations)
}

/// Emits a material's evaluation body (with frame-blend prologue for `Impostor` domain) and its required surface features.
fn evaluation_arm_body<'a>(
	material: &AssembledMaterial<'a>,
) -> Result<(Vec<Node<'a>>, MaterialReconstructionFeatures), String> {
	if material.domain == IMPOSTOR_DOMAIN {
		impostor_evaluation_body(material.graph, material.parameters)
	} else {
		material::material_body(material.graph, material.parameters).map_err(|error| error.to_string())
	}
}

/// Emits an `Impostor` material's frame-blend prologue and body (needs no mesh vertex reconstruction).
fn impostor_evaluation_body<'a>(
	graph: &'a bemx::Graph,
	parameters: &'a [MaterialParameter],
) -> Result<(Vec<Node<'a>>, MaterialReconstructionFeatures), String> {
	let mut statements = material::impostor_prologue(parameters, false)?;
	statements.extend(material::impostor_material_body(graph, parameters)?);
	Ok((statements, MaterialReconstructionFeatures::default()))
}

impl ProgramGenerator for VisibilityShaderGenerator {
	fn identity(&self) -> u64 {
		// The domain decides what `generate` writes, so the two generators of one project differ.
		generator_identity() ^ self.domain as u64
	}

	fn module_sets(&self) -> &[&[&str]] {
		&MODULE_SETS
	}

	fn generate<'a>(
		&self,
		graph: &'a bemx::Graph,
		parameters: &'a [MaterialParameter],
		embedded: &'a [AssembledArm<'a>],
		modules: &'a ProgramModules,
		read: &mut dyn FnMut(&str),
	) -> Result<Option<(Node<'a>, ShaderGenerationSettings)>, String> {
		// A decal material has no shader of its own: the bake keeps its program for the shaders that embed it, and
		// lowering its body here reports a graph a decal can't run when the material is baked.
		if self.domain == MaterialDomain::Decal {
			material::decal_body(graph, parameters)?;
			return Ok(None);
		}
		report(&[MATERIAL_EVALUATION_PARAMETER], read);
		// The uber mode bakes no shader per material; the bake keeps the material's program for the uber shaders.
		if self.features.material_evaluation.assembles_materials() {
			return Ok(None);
		}
		// [`Self::embedded_domains`] embeds the decal materials only when decals are built in.
		report(&[DECALS_ENABLED_PARAMETER], read);
		let (body, features) = if self.domain == MaterialDomain::Impostor {
			impostor_evaluation_body(graph, parameters)?
		} else {
			material::material_body(graph, parameters).map_err(|error| error.to_string())?
		};

		// Per-material pipelines only shade opaque surfaces; literal `transparent = false` strips blended paths.
		let mut statements = vec![Node::let_assignment("transparent", "bool", Node::literal_expression("false"))];
		statements.extend(material_evaluation_prefix_statements(features));
		statements.extend(material_blended_sun_statements());
		statements.extend(body);
		statements.extend(material_evaluation_suffix_statements(
			features,
			Self::decal_statements(embedded)?,
		));
		// Strip left-out feature code across body and defaults.
		self.features.remove_left_out_code(&mut statements, read);

		let mut main = Node::main_function(statements);
		if let besl::parser::Nodes::Function { params, .. } = main.node_mut() {
			// The reconstruction prefix reads compute builtins through the structural entry input.
			params.push(Node::parameter("input", "StageInput"));
		}

		// The layers `main` takes declare the descriptor sets, and their modules the records the sets hold.
		let mut root = layered_program(
			main,
			&MATERIAL_EVALUATION_LAYERS,
			&MATERIAL_EVALUATION_MODULES,
			modules.get(&MATERIAL_EVALUATION_MODULES),
		)?;

		// Specialize `tile_threshold` and static parameters; dynamics/textures bind via buffers/slots.
		let mut declarations = vec![Node::specialization(
			"tile_threshold",
			"u32",
			TILE_THRESHOLD_SPECIALIZATION_ID,
		)];
		declarations.extend(static_parameter_specializations(parameters));
		root.add(declarations);
		root.add(self.common.iter().chain(&self.scope).cloned().collect());

		// 128-thread compute dispatch over the slot's tile/pixel list (`MATERIAL_EVALUATION_LIST_SOURCE`).
		Ok(Some((root, ShaderGenerationSettings::compute(utils::Extent::line(128)))))
	}

	/// Every opaque per-material shader holds the code of every decal material, unless the bake leaves decals out or
	/// assembles its evaluation shaders, which take the decal materials as arms instead.
	fn embedded_domains(&self) -> &[&str] {
		let embeds = self.features.decals
			&& !self.features.material_evaluation.assembles_materials()
			&& self.domain != MaterialDomain::Decal;
		if embeds { &[DECAL_DOMAIN] } else { &[] }
	}

	fn embedded_key(&self, material: &AssembledMaterial<'_>) -> Result<Option<u32>, String> {
		Ok(Some(decal_arm_key(
			material.identity,
			material.static_values.iter().flatten().copied(),
		)))
	}

	/// Claims [`VisibilityFeatures::assembled_resources`] matching this generator's domain.
	fn assembles(&self, id: &str) -> bool {
		let named = self.features.assembled_resources().contains(&id);
		let opaque_evaluation = UberVariant::ALL
			.into_iter()
			.any(|variant| !variant.transparent && variant.shader() == id);
		match self.domain {
			MaterialDomain::Impostor => named && (opaque_evaluation || IMPOSTOR_SHADERS.contains(&id)),
			// The opaque evaluation shaders blend decals, so they hold the decal materials' arms.
			MaterialDomain::Decal => named && opaque_evaluation && self.features.decals,
			// Only impostor and proxy surface bakes ask for their shaders, so no bake assembles either unasked.
			MaterialDomain::World => {
				(named && !IMPOSTOR_SHADERS.contains(&id)) || id == IMPOSTOR_BAKE_SHADER || id == PROXY_TRANSFER_HIT_SHADER
			}
		}
	}

	/// Returns compute `evaluation_specializations` and closest-hit `hit_specializations`.
	fn specializations(
		&self,
		variable_values: &[Option<&[f32]>],
		read: &mut dyn FnMut(&str),
	) -> Vec<(ShaderTypes, Vec<SpecializationConstant>)> {
		self.features.report_tile_threshold(read);
		vec![
			(
				ShaderTypes::Compute,
				evaluation_specializations(self.features.tile_threshold(), variable_values),
			),
			(ShaderTypes::ClosestHit, hit_specializations(variable_values)),
		]
	}

	/// Filters assembled-shader queries by alpha mode (blended for transparent uber, masked for coverage/impostor).
	fn assembled_query(&self, id: &str, query: Query) -> Result<Query, String> {
		let alpha_mode = match AssembledShader::of(id)? {
			AssembledShader::Evaluation(variant) if variant.transparent => AlphaMode::Blend,
			AssembledShader::EvaluationSunOnly(_) => AlphaMode::Blend,
			AssembledShader::Evaluation(_) => return Ok(query),
			// The lighting shader holds no arm, so any query serves; it keys no material.
			AssembledShader::Lighting | AssembledShader::LightingCompact | AssembledShader::LightingLocal => return Ok(query),
			// The query value leaves out the cutoff, so any cutoff names every masked variant. Every impostor is masked.
			AssembledShader::Coverage(_) | AssembledShader::Impostor(_) => AlphaMode::Mask(0.0),
			// A material of any alpha mode can displace; the key leaves out the ones that don't.
			AssembledShader::Displacement => return Ok(query),
			// Opaque and masked materials alike; the key leaves out blended ones.
			AssembledShader::ImpostorBake => return Ok(query),
			// Rays stop at materials of every alpha mode.
			AssembledShader::ProxyTransfer => return Ok(query),
		};
		Ok(query.eq("alpha_mode", alpha_mode.query_value()))
	}

	/// Assigns a material's arm key for assembled shader `id`, or `None` if it does not belong.
	fn assembled_key(&self, id: &str, material: &AssembledMaterial<'_>) -> Result<Option<u32>, String> {
		let shader = AssembledShader::of(id)?;
		let static_values = material.static_values.iter().flatten().copied();
		Ok(match shader {
			// Every opaque evaluation shader blends every decal material.
			AssembledShader::Evaluation(variant) if material.domain == DECAL_DOMAIN => {
				(!variant.transparent).then(|| decal_arm_key(material.identity, static_values))
			}
			// Each shader evaluates the materials assigned to its variant; deferred opaque materials share one draw.
			AssembledShader::Evaluation(variant) | AssembledShader::EvaluationSunOnly(variant) => {
				let target = UberVariant::for_material(
					self.features.material_evaluation,
					matches!(material.alpha_mode, AlphaMode::Blend),
					material.graph.is_translucent(),
				);
				(variant == target).then(|| uber_arm_key(material.identity, static_values, variant))
			}
			// An impostor's coverage comes from its frames, which only the impostor raster shaders blend.
			AssembledShader::Coverage(_) => (matches!(material.alpha_mode, AlphaMode::Mask(_))
				&& material.domain != IMPOSTOR_DOMAIN)
				.then(|| coverage_arm_key(material.identity, static_values)),
			AssembledShader::Impostor(_) => {
				(material.domain == IMPOSTOR_DOMAIN).then(|| impostor_arm_key(material.identity, static_values))
			}
			AssembledShader::Displacement => material
				.graph
				.displaces()
				.then(|| displacement_arm_key(material.identity, static_values)),
			AssembledShader::ImpostorBake => (!matches!(material.alpha_mode, AlphaMode::Blend)
				&& material.domain != IMPOSTOR_DOMAIN)
				.then(|| impostor_bake_arm_key(material.identity, static_values)),
			// A proxy stands for meshes, and for the proxies of the cells below it, never for an impostor.
			AssembledShader::ProxyTransfer => {
				(material.domain != IMPOSTOR_DOMAIN).then(|| proxy_transfer_arm_key(material.identity, static_values))
			}
			AssembledShader::Lighting | AssembledShader::LightingCompact | AssembledShader::LightingLocal => None,
		})
	}

	/// Generates the assembled BESL program and stage settings for `id`.
	fn generate_assembled<'a>(
		&self,
		id: &str,
		arms: &'a [AssembledArm<'a>],
		modules: &'a ProgramModules,
		read: &mut dyn FnMut(&str),
	) -> Result<(Node<'a>, ShaderGenerationSettings), String> {
		let shader = AssembledShader::of(id)?;
		// The mode picks the stage and the scope of these shaders, and the materials [`Self::assembled_key`] gives them.
		if matches!(
			shader,
			AssembledShader::Evaluation(_)
				| AssembledShader::EvaluationSunOnly(_)
				| AssembledShader::Lighting
				| AssembledShader::LightingCompact
				| AssembledShader::LightingLocal
		) {
			report(&[MATERIAL_EVALUATION_PARAMETER], read);
		}
		// [`Self::assembles`] adds the decal materials to the opaque shaders only when decals are built in.
		if matches!(shader, AssembledShader::Evaluation(variant) if !variant.transparent) {
			report(&[DECALS_ENABLED_PARAMETER], read);
		}
		Ok(match shader {
			AssembledShader::Evaluation(variant) => {
				let name = format!(
					"{}{}_uber_material_evaluation",
					if variant.transparent { "transparent" } else { "opaque" },
					if variant.translucent { "_translucent" } else { "" }
				);
				// Transparent fragments write storage images, so early tests prevent occluded fragments from writing.
				let settings = if variant.transparent {
					ShaderGenerationSettings::fragment_with_early_tests()
				} else if self.features.material_evaluation == MaterialEvaluationMode::Deferred {
					ShaderGenerationSettings::screen()
				} else {
					ShaderGenerationSettings::compute(UBER_WORKGROUP)
				};
				(self.uber_program(variant, arms, modules, read)?, settings.name(name))
			}
			AssembledShader::EvaluationSunOnly(variant) => {
				let name = format!(
					"transparent{}_sun_only_uber_material_evaluation",
					if variant.translucent { "_translucent" } else { "" }
				);
				(
					self.uber_program_with_local_lights(variant, arms, modules, read, false)?,
					ShaderGenerationSettings::fragment_with_early_tests().name(name),
				)
			}
			AssembledShader::Lighting => (
				self.lighting_program(modules, read)?,
				ShaderGenerationSettings::screen().name("deferred_material_lighting".to_string()),
			),
			AssembledShader::LightingCompact => (
				self.lighting_compact_program(modules, read)?,
				ShaderGenerationSettings::screen().name("deferred_material_lighting_compact".to_string()),
			),
			AssembledShader::LightingLocal => (
				self.lighting_local_program(modules, read)?,
				ShaderGenerationSettings::screen().name("deferred_material_lighting_local".to_string()),
			),
			AssembledShader::Coverage(pass) => {
				let name = match pass {
					CoveragePass::Visibility => "masked_visibility_coverage",
					CoveragePass::Depth => "masked_depth_coverage",
					CoveragePass::VirtualShadow => "masked_virtual_shadow_coverage",
				};
				(
					self.coverage_program(pass, arms, modules)?,
					ShaderGenerationSettings::fragment().name(name.to_string()),
				)
			}
			AssembledShader::Impostor(pass) => {
				let name = match pass {
					CoveragePass::Visibility => "impostor_visibility",
					CoveragePass::Depth | CoveragePass::VirtualShadow => "impostor_depth",
				};
				(
					self.impostor_raster_program(pass, arms, modules)?,
					ShaderGenerationSettings::fragment().name(name.to_string()),
				)
			}
			AssembledShader::ImpostorBake => (
				self.impostor_bake_program(arms, modules, read)?,
				ShaderGenerationSettings::screen().name("impostor_bake".to_string()),
			),
			AssembledShader::ProxyTransfer => (
				self.proxy_transfer_program(arms, modules)?,
				ShaderGenerationSettings::closest_hit().name("proxy_transfer_hit".to_string()),
			),
			AssembledShader::Displacement => (
				self.displacement_program(arms, modules)?,
				ShaderGenerationSettings::compute(utils::Extent::line(DISPLACEMENT_WORKGROUP)).name("displacement".to_string()),
			),
		})
	}

	/// Builds a ray-tracing closest-hit shader populating `HitSurface` (sharing static parameter specialization IDs with evaluation).
	fn generate_hit<'a>(
		&self,
		graph: &'a bemx::Graph,
		parameters: &'a [MaterialParameter],
		modules: &'a ProgramModules,
		read: &mut dyn FnMut(&str),
	) -> Result<Option<Node<'a>>, String> {
		// Rays hit only the mesh's own primitives: never its impostor, and never the decals on it.
		if self.domain != MaterialDomain::World {
			return Ok(None);
		}
		report(&HIT_SHADER_PARAMETERS, read);
		if !self.features.generates_hit_shaders() {
			return Ok(None);
		}
		let (body, features) = material::material_hit_body(graph, parameters).map_err(|error| error.to_string())?;

		let mut statements = material_hit_prefix_statements(features);
		statements.extend(body);
		statements.extend(material_hit_suffix_statements());
		let main = Node::function(
			"main",
			vec![
				Node::parameter("input", "StageInput"),
				Node::parameter("payload", "HitSurface"),
			],
			"HitSurface",
			statements,
		);

		let mut root = layered_program(
			main,
			&MATERIAL_HIT_LAYERS,
			&MATERIAL_HIT_MODULES,
			modules.get(&MATERIAL_HIT_MODULES),
		)?;
		root.add(static_parameter_specializations(parameters).collect());
		root.add(self.hit_scope.to_vec());

		Ok(Some(root))
	}
}

/// Declares static value specialization constants shared by evaluation and closest-hit shaders.
fn static_parameter_specializations(parameters: &[MaterialParameter]) -> impl Iterator<Item = Node<'_>> {
	(0u32..)
		.zip(parameters)
		.filter_map(|(index, parameter)| match parameter.kind {
			ParameterKind::Value(r#type) => Some(Node::specialization(
				&parameter.name,
				bemx::besl::type_name(r#type),
				material_variable_specialization_id(index),
			)),
			_ => None,
		})
}

/// Explicit-gradient array texture sampling intrinsic shared by evaluation and closest-hit shaders.
fn sample_texture_intrinsic<'a>() -> Node<'a> {
	Node::intrinsic_with_parameters(
		"sample_texture_2d_array_grad",
		vec![
			Node::parameter("texture_array", "Texture2D"),
			Node::parameter("texture_index", "u32"),
			Node::parameter("uv", "vec2f"),
			Node::parameter("uv_derivative_x", "vec2f"),
			Node::parameter("uv_derivative_y", "vec2f"),
		],
		Node::sentence(vec![Node::member_expression("texture_array")]),
		"vec4f",
	)
}

/// `ImpostorSurface` struct and frame-blend helpers shared by impostor raster and evaluation shaders.
fn impostor_helpers<'a>() -> Vec<Node<'a>> {
	let surface = Node::r#struct(
		"ImpostorSurface",
		IMPOSTOR_SURFACE_MEMBERS
			.iter()
			.map(|&(name, r#type)| Node::member(name, r#type))
			.collect(),
	);
	std::iter::once(surface)
		.chain(IMPOSTOR_HELPER_SOURCES.into_iter().map(parse_besl_function))
		.collect()
}

/// `VisibilityHit` helper scope and `use` for closest-hit shaders.
fn material_hit_module<'a>() -> [Node<'a>; 2] {
	let mut children = vec![sample_texture_intrinsic()];
	children.extend(
		[
			U16_TO_U32_SOURCE,
			DECODE_F16_VEC2_SOURCE,
			DECODE_OCTAHEDRAL_NORMAL_SOURCE,
			MATERIAL_TEXTURE_LEVEL_SOURCE,
			MARCH_HEIGHT_FIELD_SOURCE,
		]
		.map(parse_besl_function),
	);
	[Node::scope("VisibilityHit", children), Node::r#use("VisibilityHit", true)]
}

/// `Visibility` helper scope for [`VisibilityShaderGenerator`] ([`MATERIAL_EVALUATION_LAYERS`]); `tile` adds the uber workgroup window and `forward` prefixes [`MESHLET_DRAW_PUSH_CONSTANT_MEMBERS`].
pub(in super::super) fn visibility_shader_module<'a>(tile: bool, forward: bool) -> [Node<'a>; 2] {
	let structs = vec![
		Node::r#struct(
			"TriangleInterpolation",
			vec![
				Node::member("origin", "vec2f"),
				Node::member("inverse_w", "vec3f"),
				Node::member("raw_ddx", "vec3f"),
				Node::member("raw_ddy", "vec3f"),
			],
		),
		// Mirrors `MaterialEvaluationPushConstant` (prefixed by meshlet draw constants for forward transparents).
		Node::push_constant(
			MESHLET_DRAW_PUSH_CONSTANT_MEMBERS
				.iter()
				.filter(|_| forward)
				.map(|&(name, r#type)| Node::member(name, r#type))
				.chain([
					Node::member("evaluation_index", "u32"),
					Node::member("ambient_occlusion", "u32"),
					Node::member("ssgi", "u32"),
					Node::member("indirect_diffuse", "u32"),
					Node::member("camera_view", "u32"),
					Node::member("debug_view_first_slot", "u32"),
				])
				.chain(MATERIAL_DEBUG_VIEW_MEMBERS.iter().map(|member| Node::member(member, "bool")))
				.chain(std::iter::once(Node::member("subsurface_active", "bool")))
				.collect(),
		),
	];

	// Texture operations that differ by API stay typed intrinsics; every other helper is authored once in BESL.
	let sample_texture = sample_texture_intrinsic();
	// Helpers are listed in dependency order: each one only calls helpers declared above it.
	let helpers = [
		MATERIAL_TEXTURE_LEVEL_SOURCE,
		MARCH_HEIGHT_FIELD_SOURCE,
		SAMPLE_MATERIAL_ISOTROPIC_SOURCE,
		U16_TO_U32_SOURCE,
		DECODE_F16_VEC2_SOURCE,
		DECODE_OCTAHEDRAL_NORMAL_SOURCE,
		CONE_ATTENUATION_SOURCE,
		COMPUTE_VERTEX_INDICES_SOURCE,
		COMPUTE_TRIANGLE_INTERPOLATION_SOURCE,
		FACING_NORMAL_SOURCE,
		ENVIRONMENT_BRDF_SOURCE,
		DIFFUSE_TRANSMISSION_SOURCE,
		AVERAGE_SPECULAR_ALBEDO_SOURCE,
		HORIZON_OCCLUSION_SOURCE,
		FAST_ACOS_SOURCE,
		CONE_SPECULAR_OCCLUSION_SOURCE,
		LAGARDE_SPECULAR_OCCLUSION_SOURCE,
		TRACED_LIGHT_OCCLUSION_SOURCE,
		BURLEY_DISTANCE_SOURCE,
		BURLEY_TRANSMITTANCE_SOURCE,
		TROWBRIDGE_REITZ_SOURCE,
		DIRECT_SPECULAR_SOURCE,
		IES_PROFILE_UV_SOURCE,
		IES_PROFILE_SAMPLE_SOURCE,
		SHADOW_RECEIVER_PLANE_SOURCE,
		SHADOW_POISSON_ROTATION_SOURCE,
		SHADOW_ROTATION_SOURCE,
		CONE_SHADOW_TENT_TEXEL_SOURCE,
		CONE_SHADOW_TENT_SOURCE,
		CONE_SHADOW_SOURCE,
		BLENDED_SUN_SHADOW_SOURCE,
		POINT_SHADOW_RECEIVER_DEPTH_SOURCE,
		POINT_SHADOW_OCCLUSION_SOURCE,
		POINT_SHADOW_RECEIVER_VECTOR_SOURCE,
		POINT_SHADOW_RECEIVER_PLANE_NORMAL_SOURCE,
		POINT_SHADOW_TEXEL_DIRECTION_SOURCE,
		POINT_SHADOW_TAP_SOURCE,
		POINT_SHADOW_FACE_NORMAL_SOURCE,
		POINT_SHADOW_FACE_TAP_SOURCE,
		POINT_SHADOW_POISSON_OFFSET_SOURCE,
		POINT_SHADOW_SOURCE,
		ENVIRONMENT_IRRADIANCE_SOURCE,
		ENVIRONMENT_SPECULAR_SOURCE,
		BACKDROP_POSITION_SOURCE,
		GBUFFER_ENCODE_OCTAHEDRAL_SOURCE,
		GBUFFER_PACK_NORMAL_SOURCE,
		GBUFFER_UNPACK_NORMAL_SOURCE,
		GBUFFER_UNPACK_SHARE_SOURCE,
		GBUFFER_PACK_SHARED_EXPONENT_SOURCE,
		GBUFFER_UNPACK_SHARED_EXPONENT_SOURCE,
		GBUFFER_POSITION_DERIVATIVE_SOURCE,
		LIGHT_CLUSTER_OF_PIXEL_SOURCE,
		DECAL_BOX_POSITION_SOURCE,
		DECAL_ANGLE_FADE_SOURCE,
	];

	let mut children = structs;
	children.extend(impostor_helpers());
	children.extend(screen_space_reflection_scope());
	children.extend(screen_space_indirect_diffuse_scope(tile));
	children.push(sample_texture);
	children.extend(helpers.into_iter().map(parse_besl_function));
	[Node::scope("Visibility", children), Node::r#use("Visibility", true)]
}

/// Declares half-res indirect-diffuse upsampling helpers from [`sources`] (`tile` adds the 6x6 workgroup cache).
fn screen_space_indirect_diffuse_scope(tile: bool) -> Vec<Node<'static>> {
	// The tile's 6 x 6 window of history texels, at the precision the taps read them.
	let window = std::num::NonZeroUsize::new(36);
	let window = tile.then(|| {
		[
			Node::workgroup("tile_indirect_depths", "f32", window),
			Node::workgroup("tile_indirect_normals", "vec2f", window),
			Node::workgroup("tile_indirect_lights", "vec4f", window),
		]
	});
	// Helpers follow the bindings they read, in dependency order.
	let mut helpers = vec![
		SSGI_STORED_NORMAL_SOURCE,
		SSGI_SURFACE_WEIGHT_SOURCE,
		INDIRECT_DIFFUSE_SOURCE_POSITION_SOURCE,
		WEIGH_SCREEN_SPACE_INDIRECT_DIFFUSE_SOURCE,
	];
	if tile {
		helpers.extend([INDIRECT_DIFFUSE_WINDOW_ORIGIN_SOURCE, SAMPLE_TILE_INDIRECT_DIFFUSE_SOURCE]);
	} else {
		helpers.push(SAMPLE_SCREEN_SPACE_INDIRECT_DIFFUSE_SOURCE);
	}
	helpers.push(SAMPLE_HALF_RES_AO_SOURCE);
	window
		.into_iter()
		.flatten()
		.chain(helpers.into_iter().map(parse_besl_function))
		.collect()
}

/// Declares screen-space reflection ray-march helpers from [`sources`] reading `depth_pyramid` and previous-frame history.
fn screen_space_reflection_scope() -> Vec<Node<'static>> {
	// Helpers follow the bindings they read, in dependency order.
	[
		REFLECTION_CELL_EXIT_SOURCE,
		REFLECTION_WORLD_FRACTION_SOURCE,
		REFLECTION_HISTORY_DEPTH_ERROR_SOURCE,
		REFLECTION_HISTORY_RADIANCE_SOURCE,
		TRACE_SCREEN_SPACE_REFLECTION_SOURCE,
	]
	.map(parse_besl_function)
	.into()
}
