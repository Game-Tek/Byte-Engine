//! Turns BEMX material graphs into visibility material-evaluation compute shaders, and into the closest-hit shaders
//! that report a material's surface to surfel GI's rays.
//!
//! [`visibility_shader_module`] declares the buffers, images, structs, and BESL helper functions every visibility
//! shader can reference. [`VisibilityShaderGenerator`] writes the statements that compute a graph's surface, see
//! [`material`], and wraps them with the pixel reconstruction prefix and the lighting suffix from [`sources`], or with
//! the hit reconstruction prefix and the payload suffix.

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
	INDIRECT_DIFFUSE_SOURCE_POSITION_SOURCE, SAMPLE_SCREEN_SPACE_INDIRECT_DIFFUSE_SOURCE, SSGI_STORED_NORMAL_SOURCE,
	SSGI_SURFACE_WEIGHT_SOURCE, WEIGH_SCREEN_SPACE_INDIRECT_DIFFUSE_SOURCE,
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
	COVERAGE_SHADERS, DISPLACEMENT_SHADER, IMPOSTOR_BAKE_SHADER, IMPOSTOR_SHADERS, LIGHTING_LOCAL_SHADER, LIGHTING_SHADER,
	MaterialEvaluationMode, UBER_MATERIAL_SHADERS, UberVariant,
};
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
// `material-evaluation.besl` spells out the size-class count and the material evaluation suffix in `sources` the
// smallest class's resolution.
const _: () = assert!(
	LOCAL_SHADOW_SIZE_CLASS_COUNT == 5 && MIN_LOCAL_SHADOW_MAP_RESOLUTION == 128,
	"Update the `cone_shadow_maps` and `point_shadow_maps` counts in `material-evaluation.besl` and the point shadow resolution in the material evaluation suffix when local shadow size classes change."
);
// The material evaluation suffix in `sources` and `light-clusters.besl` spell out the cluster grid.
const _: () = assert!(
	LIGHT_CLUSTER_COLUMNS == 16 && LIGHT_CLUSTER_ROWS == 8 && LIGHT_CLUSTER_SLICES == 24,
	"Update the light cluster grid in the material evaluation suffix and light-clusters.besl when it changes."
);

/// The layers every material-evaluation shader's `main` takes, in set order, as parameter name and layer type: the
/// scene, visibility buffer, and material evaluation sets, and the sun's cascades, which blended surfaces filter.
///
/// The render pass creates those sets from the same layers, see [`super::super::layout::set_layouts`], so a generated shader and the
/// sets it is bound with cannot disagree.
const MATERIAL_EVALUATION_LAYERS: [(&str, &str); 4] = [
	("scene", "Scene"),
	("visibility_buffer", "VisibilityBuffer"),
	("material_evaluation", "MaterialEvaluation"),
	("directional_shadows", "DirectionalShadows"),
];

/// The modules a material-evaluation shader brings in: the scene records, the decal records the deferred surface
/// shaders read, the motion functions every writer of `Velocity` shares, the anchor rule of variable rate shading,
/// and the modules that declare [`MATERIAL_EVALUATION_LAYERS`].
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

/// The layers the impostor bake shader's `main` takes: the scene and the visibility buffer it reads its surfaces from.
/// It lights nothing, so it takes none of material evaluation's other sets.
const IMPOSTOR_BAKE_LAYERS: [(&str, &str); 2] = [MATERIAL_EVALUATION_LAYERS[0], MATERIAL_EVALUATION_LAYERS[1]];

/// The layers every material closest-hit shader's `main` takes: the scene and ray-traced scene sets, which the surfel
/// shade pass takes first so its hit shaders' sets are a prefix of its own.
pub(in super::super) const MATERIAL_HIT_LAYERS: [(&str, &str); 2] =
	[("scene", "Scene"), ("ray_traced_scene", "RayTracedScene")];

/// The modules a material closest-hit shader brings in: the scene records, and the modules that declare
/// [`MATERIAL_HIT_LAYERS`].
pub(in super::super) const MATERIAL_HIT_MODULES: [&str; 3] = [
	"::byte_engine::rendering::visibility::layouts::scene_records",
	"::byte_engine::rendering::visibility::layouts::scene",
	"::byte_engine::rendering::visibility::layouts::ray_traced_scene",
];

/// The layer every coverage shader's `main` takes: the scene set, which the masked raster passes bind first.
const COVERAGE_LAYERS: [(&str, &str); 1] = [("scene", "Scene")];

/// The modules a coverage shader brings in: the scene records, and the module that declares [`COVERAGE_LAYERS`].
const COVERAGE_MODULES: [&str; 2] = [
	"::byte_engine::rendering::visibility::layouts::scene_records",
	"::byte_engine::rendering::visibility::layouts::scene",
];

/// The layers the displacement shader's `main` takes: the scene set, which holds the instance, its material, and its
/// textures, then the vertex streams it writes.
const DISPLACEMENT_LAYERS: [(&str, &str); 2] = [("scene", "Scene"), ("vertices", "DisplacementVertices")];

/// The modules the displacement shader brings in: the scene records, and the modules that declare
/// [`DISPLACEMENT_LAYERS`].
const DISPLACEMENT_MODULES: [&str; 3] = [
	"::byte_engine::rendering::visibility::layouts::scene_records",
	"::byte_engine::rendering::visibility::layouts::scene",
	"::byte_engine::rendering::visibility::layouts::displacement",
];

/// The threads of a displacement shader workgroup, one vertex each. Matches `DISPLACEMENT_CHUNK_VERTICES` in
/// `layouts/displacement.besl`.
pub(crate) const DISPLACEMENT_WORKGROUP: u32 = 64;

/// The module sets the generator's programs bring in, which a bake reads from the project's assets; see
/// [`ProgramGenerator::module_sets`].
/// The layers the deferred lighting shader's `main` takes: material evaluation's, then the G-buffer it reads, so its
/// first sets are those the surface shaders take and the pass binds them once.
const LIGHTING_LAYERS: [(&str, &str); 5] = [
	MATERIAL_EVALUATION_LAYERS[0],
	MATERIAL_EVALUATION_LAYERS[1],
	MATERIAL_EVALUATION_LAYERS[2],
	MATERIAL_EVALUATION_LAYERS[3],
	("gbuffer", "GBuffer"),
];

/// The modules the deferred lighting shader brings in: material evaluation's, and the module that declares the
/// G-buffer layer.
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

/// The layers a transparent shader takes, which the transparent phase draws forward after `meshlet-task.besl` and
/// `forward-mesh.besl`: the scene and occlusion sets the task stage binds first, material evaluation's sets, and the
/// half-resolution transparent reflection images the shader exports each block's reflection ray to. It reads no
/// visibility buffer: the rasterizer gives it its surface.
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

/// The members the meshlet task and mesh stages read from the push constant, in order, which a transparent shader's
/// push constant starts with because a raster pipeline's stages share one; see `forward-mesh.besl`. Material
/// evaluation's members follow, at [`MESHLET_DRAW_PUSH_CONSTANT_SIZE`].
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

const MODULE_SETS: [&[&str]; 6] = [
	&MATERIAL_EVALUATION_MODULES,
	&LIGHTING_MODULES,
	&FORWARD_MODULES,
	&COVERAGE_MODULES,
	&MATERIAL_HIT_MODULES,
	&DISPLACEMENT_MODULES,
];

/// Loads the generator's module sets from the modules embedded for the runtime, for tests that generate programs
/// without a bake to read the files.
#[cfg(test)]
pub(in super::super) fn embedded_modules() -> ProgramModules {
	use crate::rendering::shaders::set_layout::{ENGINE_MODULES, module_source};

	ProgramModules::load(&MODULE_SETS, |file| module_source(ENGINE_MODULES, file))
		.expect("The visibility layer modules failed to load. The most likely cause is a layer module that is missing from `ENGINE_MODULES` or doesn't parse.")
}

/// Returns a program whose `main` takes `layers` after its own parameters, and which brings in `modules`, whose loaded
/// files are `files`.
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

/// The `VisibilityShaderGenerator` struct turns BEMX material graphs into visibility material-evaluation shaders.
///
/// Install it on the material, FBX, and glTF asset handlers so every baked material targets this pipeline. Build it
/// with the project's [`VisibilityFeatures`] so material shaders carry no code for a left-out feature.
#[derive(Clone)]
pub struct VisibilityShaderGenerator {
	// Parsed once at construction so each material build only clones it.
	common: [Node<'static>; 2],
	/// The scope of the evaluation shaders the project's material evaluation mode builds. An uber shader's also
	/// declares the tile's workgroup window and reads indirect diffuse light from it.
	scope: [Node<'static>; 2],
	/// The scope of the transparent shaders, whose push constant starts with the meshlet draw's members.
	forward_scope: [Node<'static>; 2],
	/// The scope of fragment programs that read the visibility buffer without a tile window, in every mode: the impostor
	/// bake shader's.
	surface_scope: [Node<'static>; 2],
	hit_scope: [Node<'static>; 2],
	features: VisibilityFeatures,
	/// Whether the generator bakes `Impostor` domain materials rather than `World` ones. Both draw in the visibility
	/// renderer; see [`Self::impostors`].
	impostors: bool,
}

impl VisibilityShaderGenerator {
	/// Creates a generator for a project whose `render` parameters, such as `app.parameters().scope("render")`,
	/// select the features it builds in; see [`VisibilityFeatures::from_parameters`].
	///
	/// Next, pass it to `crate::application::graphics::configure_default_baking`.
	pub fn new(parameters: impl Parameters) -> Self {
		Self::with_features(VisibilityFeatures::from_parameters(parameters))
	}

	/// Creates a generator for a project that builds in `features`. It declares read and write access to every
	/// material dispatch buffer.
	pub fn with_features(features: VisibilityFeatures) -> Self {
		Self {
			common: common_shader_module(),
			scope: visibility_shader_module(features.material_evaluation == MaterialEvaluationMode::Uber, false),
			forward_scope: visibility_shader_module(false, true),
			surface_scope: visibility_shader_module(false, false),
			hit_scope: material_hit_module(),
			features,
			impostors: false,
		}
	}

	/// Returns the generator of the same project's `Impostor` domain materials, which the impostors reference
	/// specifies. Install it beside this one, as `crate::application::graphics::configure_default_baking` does, so
	/// impostor materials bake and join the assembled shaders that hold them.
	pub fn impostors(&self) -> Self {
		Self {
			impostors: true,
			..self.clone()
		}
	}

	/// Builds the uber material evaluation shader of `variant`: for the opaque phase, one compute program that shades
	/// every pixel of the variant's phase whose material has one of `arms`, in 8 x 8-pixel tiles; for the transparent
	/// phase, one fragment program that shades the blended surfaces the transparent phase draws forward.
	///
	/// A phase's translucent materials have a shader apart from its other materials, so only their pixels run the code
	/// that lights a surface from its far side. Pass each shader the arms [`uber_arm_key`] keys for its variant.
	///
	/// Each thread reconstructs its pixel's surface once, runs the arm of its material's key, and lights the result
	/// with the same suffix as a per-material shader. A material's static values are literals in its arm, so the arm
	/// computes what that material's specialized pipeline computes. The opaque phase's tiles share the indirect
	/// diffuse history texels they read through workgroup memory.
	///
	/// A transparent shader takes its surface from the rasterizer instead, see [`MATERIAL_FORWARD_PREFIX_SOURCE`], and
	/// every mode bakes it. Its fragments blend into `Lit` and export each 2 x 2 block's reflection ray for the
	/// transparent reflection trace.
	///
	/// Build the opaque shaders on a generator for [`MaterialEvaluationMode::Uber`], whose scope declares the tile
	/// window, or [`MaterialEvaluationMode::Deferred`]. The bake compiles each shader for its stage through
	/// [`ProgramGenerator::generate_assembled`].
	pub(crate) fn uber_program<'a>(
		&self,
		variant: UberVariant,
		arms: &'a [AssembledArm<'a>],
		modules: &'a ProgramModules,
	) -> Result<Node<'a>, String> {
		let transparent = variant.transparent;
		let deferred = self.features.material_evaluation == MaterialEvaluationMode::Deferred;
		// A deferred bake's opaque shaders are fragment surface shaders that write the G-buffer.
		let surface_shader = !transparent && deferred;
		let bodies = arms
			.iter()
			.map(|arm| {
				let (body, features) = evaluation_arm_body(arm.material)?;
				Ok((arm, body, features))
			})
			.collect::<Result<Vec<_>, String>>()?;
		let features = MaterialReconstructionFeatures::union(bodies.iter().map(|(_, _, features)| *features));
		let arm_patterns = || {
			arms.iter()
				.map(|arm| WhenPattern::Literal {
					value: arm.key,
					negative: false,
				})
				.collect::<Vec<_>>()
		};

		let literal = |value: bool| Node::literal_expression(if value { "true" } else { "false" });
		// The phase is a literal, so each phase's shader compiles only its own path of the shared sources. Of the opaque
		// phase's two shaders, the one every frame runs writes the background, so no pixel is written twice.
		let mut statements = vec![
			Node::let_assignment("transparent", "bool", literal(transparent)),
			Node::let_assignment("clears_background", "bool", literal(!transparent && !variant.translucent)),
		];
		if !transparent && !surface_shader {
			// In uber mode, both opaque shaders run over the same pixels, and the lowest bit of a pixel's arm key says
			// which one shades it, so the other returns before it rebuilds the surface.
			statements.push(Node::let_assignment(
				"translucent_arm_bit",
				"u32",
				Node::literal_expression(if variant.translucent { "1" } else { "0" }),
			));
		}
		// A transparent shader's `main` takes the forward fragment function's parameters, the interface its mesh stage
		// writes, and starts with its statements.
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
			// Both transparent shaders draw every blended instance, so a fragment whose material has its arm in the
			// other one leaves before it reconstructs its surface.
			let mut membership = Vec::new();
			if !arms.is_empty() {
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
		// Texture coordinates and the tangent frame are reconstructed once, before the arms, for every arm that reads them.
		statements.extend(material_surface_statements(features, transparent));
		// Before the arms, so the shadow filter competes with no material's outputs. The opaque phase's literal
		// `transparent` drops the resolve and keeps only the declaration the suffix names.
		statements.extend(material_blended_sun_statements());

		let mut material_arms = Vec::with_capacity(bodies.len() + 1);
		for (arm, body, features) in bodies {
			let mut arm_statements = static_value_declarations(arm)?;
			arm_statements.extend(body);
			arm_statements.extend(material_normal_statements(features));
			material_arms.push(WhenArm {
				patterns: vec![WhenPattern::Literal {
					value: arm.key,
					negative: false,
				}],
				statements: arm_statements,
			});
		}
		// The runtime draws a material only once the published shader holds its arm, so no pixel reaches this one.
		// Deferred opaque surface shaders never bail out, so hardware Early-Z stays active without helper-lane kill.
		material_arms.push(WhenArm {
			patterns: vec![WhenPattern::Wildcard],
			statements: if transparent {
				parse_besl_statements(BAIL_SOURCE)
			} else if surface_shader {
				Vec::new()
			} else {
				vec![Node::return_void()]
			},
		});
		statements.push(Node::when(Node::member_expression("material_arm"), material_arms));
		// Decals change the material's outputs before the surface resolve reads the albedo and the G-buffer packs them.
		if surface_shader {
			statements.extend(parse_besl_statements(MATERIAL_EVALUATION_DECALS_SOURCE));
		}
		statements.extend(material_surface_resolve_statements(self.features));
		if surface_shader {
			statements.extend(parse_besl_statements(MATERIAL_EVALUATION_GBUFFER_SOURCE));
		} else {
			statements.extend(material_lighting_statements(self.features, transparent, transparent, true));
		}
		// The arms and the outputs' defaults name the outputs of features too, such as `subsurface_radius`, so the code
		// of a left-out feature goes from the whole program. No lightmap lights a blended surface, and the lightmap
		// reads need the triangle the forward shader doesn't rebuild, so it leaves baked GI out.
		let visibility_features = if transparent {
			VisibilityFeatures {
				baked_gi: false,
				..self.features
			}
		} else {
			self.features
		};
		visibility_features.remove_left_out_code(&mut statements);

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
			root.add(deferred_gbuffer_outputs());
		} else if transparent {
			root.add(vec![lit_fragment_output(
				super::super::render_pass::TRANSPARENT_LIT_ATTACHMENT,
			)]);
		}

		Ok(root)
	}

	/// Builds the impostor bake shader: one fragment program that writes, at every pixel of an impostor frame's
	/// visibility buffer, the surface its material's arm computes, unlit, as the impostors reference's bake specifies.
	///
	/// It reconstructs the pixel's surface as material evaluation does, runs the arm of the material's
	/// [`impostor_bake_arm_key`], and writes base color, the shading normal, and roughness, metalness, and occlusion to
	/// its three color attachments. Compile it as a fragment shader; the bake does so through
	/// [`ProgramGenerator::generate_assembled`].
	pub(crate) fn impostor_bake_program<'a>(
		&self,
		arms: &'a [AssembledArm<'a>],
		modules: &'a ProgramModules,
	) -> Result<Node<'a>, String> {
		let bodies = arms
			.iter()
			.map(|arm| {
				let (body, features) =
					material::material_body(arm.material.graph, arm.material.parameters).map_err(|error| error.to_string())?;
				Ok((arm, body, features))
			})
			.collect::<Result<Vec<_>, String>>()?;
		let features = MaterialReconstructionFeatures::union(bodies.iter().map(|(_, _, features)| *features));

		let mut statements = vec![Node::let_assignment("transparent", "bool", Node::literal_expression("false"))];
		statements.extend(parse_besl_statements(MATERIAL_EVALUATION_FRAGMENT_SOURCE));
		// The surface as material evaluation rebuilds it, without the motion it writes to the frame's velocity.
		statements.extend(parse_besl_statements(MATERIAL_EVALUATION_PREFIX_SOURCE));
		if features.needs_uv() {
			statements.extend(parse_besl_statements(MATERIAL_EVALUATION_UV_SOURCE));
		}
		if features.needs_tangent_frame() {
			statements.extend(parse_besl_statements(MATERIAL_EVALUATION_TANGENT_SOURCE));
		}
		statements.extend(parse_besl_statements(MATERIAL_EVALUATION_DEFAULTS_SOURCE));

		let mut material_arms = Vec::with_capacity(bodies.len() + 1);
		for (arm, body, features) in bodies {
			let mut arm_statements = static_value_declarations(arm)?;
			arm_statements.extend(body);
			arm_statements.extend(material_normal_statements(features));
			material_arms.push(WhenArm {
				patterns: vec![WhenPattern::Literal {
					value: arm.key,
					negative: false,
				}],
				statements: arm_statements,
			});
		}
		// The bake checks that the shader holds every material it draws, so no pixel reaches this arm.
		material_arms.push(WhenArm {
			patterns: vec![WhenPattern::Wildcard],
			statements: parse_besl_statements(BAIL_SOURCE),
		});
		statements.push(Node::when(Node::member_expression("material_arm"), material_arms));
		statements.extend(parse_besl_statements(IMPOSTOR_BAKE_OUTPUT_SOURCE));
		self.features.remove_left_out_code(&mut statements);

		let main = Node::function(
			"main",
			vec![Node::parameter("input", "StageInput")],
			TypeName::Bailing(Box::new(TypeName::Named("void"))),
			statements,
		);
		// Material evaluation's modules, since the shared helpers name their types, though the shader binds only its two
		// layers.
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

	/// Builds the deferred lighting shader: one fragment program that lights every pixel of the sink from the G-buffer
	/// the opaque phase's surface shaders wrote earlier in its render pass, see [`MaterialEvaluationMode::Deferred`].
	///
	/// It reads the G-buffer into the values a monolithic shader's material body and surface resolve leave, under the
	/// same names, then runs the same lighting statements, so both modes light a surface alike. It holds no material's
	/// code, which keeps its register peak its own. Compile it as a fragment shader; the bake does so through
	/// [`ProgramGenerator::generate_assembled`].
	pub(crate) fn lighting_program<'a>(&self, modules: &'a ProgramModules) -> Result<Node<'a>, String> {
		let mut statements = vec![Node::let_assignment("transparent", "bool", Node::literal_expression("false"))];
		statements.extend(parse_besl_statements(MATERIAL_LIGHTING_PREFIX_SOURCE));
		statements.extend(material_lighting_statements(self.features, true, false, false));
		self.features.remove_left_out_code(&mut statements);

		let main = Node::function("main", vec![Node::parameter("input", "StageInput")], "void", statements);
		let mut root = layered_program(main, &LIGHTING_LAYERS, &LIGHTING_MODULES, modules.get(&LIGHTING_MODULES))?;
		root.add(self.common.iter().chain(&self.scope).cloned().collect());
		root.add(vec![lit_fragment_output(
			super::super::render_pass::GBUFFER_ATTACHMENTS as u8,
		)]);
		Ok(root)
	}

	/// Builds the deferred local-lights shader: evaluates clustered point and cone lights (and their shadow filters)
	/// from the same on-tile G-buffer before [`Self::lighting_program`], discarding empty clusters and writing local
	/// specular to `Lit` and local diffuse to the transient `local_diffuse` attachment.
	pub(crate) fn lighting_local_program<'a>(&self, modules: &'a ProgramModules) -> Result<Node<'a>, String> {
		let mut statements = vec![Node::let_assignment("transparent", "bool", Node::literal_expression("false"))];
		statements.extend(parse_besl_statements(MATERIAL_LIGHTING_LOCAL_PREFIX_SOURCE));
		statements.extend(parse_besl_statements(MATERIAL_EVALUATION_LOCAL_LIGHTS_SOURCE));
		statements.extend(parse_besl_statements(MATERIAL_LIGHTING_LOCAL_OUTPUT_SOURCE));
		self.features.remove_left_out_code(&mut statements);

		let main = Node::function(
			"main",
			vec![Node::parameter("input", "StageInput")],
			TypeName::Bailing(Box::new(TypeName::Named("void"))),
			statements,
		);
		let mut root = layered_program(main, &LIGHTING_LAYERS, &LIGHTING_MODULES, modules.get(&LIGHTING_MODULES))?;
		root.add(self.common.iter().chain(&self.scope).cloned().collect());
		root.add(vec![
			lit_fragment_output(super::super::render_pass::GBUFFER_ATTACHMENTS as u8),
			Node::output(
				"local_diffuse_output",
				"vec4f",
				(super::super::render_pass::GBUFFER_ATTACHMENTS + 1) as u8,
			),
		]);
		Ok(root)
	}

	/// Builds the coverage shader of `pass`: one fragment program that leaves out each fragment of a masked material whose
	/// `opacity` falls below the material's cutoff, with one arm per material of `arms`.
	///
	/// The arms compute only `opacity`, from the material's static values, its dynamic values, its textures, and the vertex
	/// UV, and a fragment whose material has no arm keeps an `opacity` of 1. Compile it as a fragment shader; the bake does
	/// so through [`ProgramGenerator::generate_assembled`].
	pub(crate) fn coverage_program<'a>(
		&self,
		pass: CoveragePass,
		arms: &'a [AssembledArm<'a>],
		modules: &'a ProgramModules,
	) -> Result<Node<'a>, String> {
		let mut main = match pass {
			CoveragePass::Visibility => parse_besl_function(COVERAGE_VISIBILITY_SOURCE),
			CoveragePass::Depth => parse_besl_function(COVERAGE_DEPTH_SOURCE),
		};

		let mut material_arms = Vec::with_capacity(arms.len() + 1);
		for arm in arms {
			let mut statements = static_value_declarations(arm)?;
			statements.extend(
				material::coverage_body(arm.material.graph, arm.material.parameters).map_err(|error| error.to_string())?,
			);
			material_arms.push(WhenArm {
				patterns: vec![WhenPattern::Literal {
					value: arm.key,
					negative: false,
				}],
				statements,
			});
		}
		// The runtime draws a masked material only once both coverage shaders hold its arm, so no fragment reaches this one.
		material_arms.push(WhenArm {
			patterns: vec![WhenPattern::Wildcard],
			statements: Vec::new(),
		});

		let besl::parser::Nodes::Function { name, statements, .. } = main.node_mut() else {
			unreachable!("The coverage sources define functions.");
		};
		*name = "main";
		statements.insert(
			COVERAGE_ARMS_POSITION,
			Node::when(Node::member_expression("coverage_arm"), material_arms),
		);

		let mut root = layered_program(main, &COVERAGE_LAYERS, &COVERAGE_MODULES, modules.get(&COVERAGE_MODULES))?;
		root.add(self.common.to_vec());
		root.add(vec![parse_besl_function(COVERAGE_SAMPLE_SOURCE)]);
		Ok(root)
	}

	/// Builds the impostor raster shader of `pass`: one fragment program of the impostor layer that blends each
	/// `Impostor` material's frames, leaves out the fragments whose `opacity` falls below the material's cutoff, and
	/// writes the depth of the blended surface, with one arm per material of `arms`.
	///
	/// Each arm runs the raster frame blend prologue, then computes `opacity` from what it blended, the material's
	/// values, and the time. Compile it as a fragment shader; the bake does so through
	/// [`ProgramGenerator::generate_assembled`].
	pub(crate) fn impostor_raster_program<'a>(
		&self,
		pass: CoveragePass,
		arms: &'a [AssembledArm<'a>],
		modules: &'a ProgramModules,
	) -> Result<Node<'a>, String> {
		let mut main = match pass {
			CoveragePass::Visibility => parse_besl_function(IMPOSTOR_VISIBILITY_SOURCE),
			CoveragePass::Depth => parse_besl_function(IMPOSTOR_DEPTH_SOURCE),
		};

		let mut material_arms = Vec::with_capacity(arms.len() + 1);
		for arm in arms {
			let mut statements = static_value_declarations(arm)?;
			statements.extend(material::impostor_prologue(arm.material.parameters, true)?);
			statements.extend(
				material::impostor_coverage_body(arm.material.graph, arm.material.parameters)
					.map_err(|error| error.to_string())?,
			);
			material_arms.push(WhenArm {
				patterns: vec![WhenPattern::Literal {
					value: arm.key,
					negative: false,
				}],
				statements,
			});
		}
		// The runtime draws an impostor only once both impostor raster shaders hold its material's arm, so no fragment
		// reaches this one.
		material_arms.push(WhenArm {
			patterns: vec![WhenPattern::Wildcard],
			statements: Vec::new(),
		});

		let besl::parser::Nodes::Function { name, statements, .. } = main.node_mut() else {
			unreachable!("The impostor raster sources define functions.");
		};
		*name = "main";
		statements.insert(
			IMPOSTOR_ARMS_POSITION,
			Node::when(Node::member_expression("impostor_arm"), material_arms),
		);

		let mut root = layered_program(main, &COVERAGE_LAYERS, &COVERAGE_MODULES, modules.get(&COVERAGE_MODULES))?;
		root.add(self.common.to_vec());
		root.add(impostor_helpers());
		Ok(root)
	}

	/// Builds the displacement shader: one compute program that moves each vertex of a displaced instance by its
	/// material's `displacement`, with one arm per material of `arms`.
	///
	/// The arms compute only `displacement`, from the material's static values, its dynamic values, its textures, and
	/// the vertex's rest position, normal, and UV. The render pass dispatches it once per frame for every displaced
	/// instance, each a [`super::super::geometry::displacement::DisplacementDispatch`] it reads through the chunk table.
	/// Compile it with [`DISPLACEMENT_WORKGROUP`]; the bake does so through [`ProgramGenerator::generate_assembled`].
	pub(crate) fn displacement_program<'a>(
		&self,
		arms: &'a [AssembledArm<'a>],
		modules: &'a ProgramModules,
	) -> Result<Node<'a>, String> {
		let mut main = parse_besl_function(DISPLACEMENT_SOURCE);

		let mut material_arms = Vec::with_capacity(arms.len() + 1);
		for arm in arms {
			let mut statements = static_value_declarations(arm)?;
			statements.extend(
				material::displacement_body(arm.material.graph, arm.material.parameters).map_err(|error| error.to_string())?,
			);
			material_arms.push(WhenArm {
				patterns: vec![WhenPattern::Literal {
					value: arm.key,
					negative: false,
				}],
				statements,
			});
		}
		// The runtime moves an instance only once the published shader holds its material's arm, so no vertex reaches
		// this one; it would keep the rest position.
		material_arms.push(WhenArm {
			patterns: vec![WhenPattern::Wildcard],
			statements: Vec::new(),
		});

		let besl::parser::Nodes::Function { name, statements, .. } = main.node_mut() else {
			unreachable!("The displacement source defines a function.");
		};
		*name = "main";
		statements.insert(
			DISPLACEMENT_ARMS_POSITION,
			Node::when(
				Node::accessor(
					Node::member_expression("dispatch"),
					Node::member_expression("displacement_arm"),
				),
				material_arms,
			),
		);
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
}

/// The workgroup of uber material evaluation shaders: one 8 x 8-pixel tile of the sink.
pub(crate) const UBER_WORKGROUP: utils::Extent = utils::Extent::square(8);

/// The `AssembledShader` enum names what one assembled shader the visibility renderer bakes is for.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum AssembledShader {
	/// One of the uber material evaluation shaders; see [`UBER_MATERIAL_SHADERS`].
	Evaluation(UberVariant),
	/// The deferred lighting shader; see [`LIGHTING_SHADER`].
	Lighting,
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
}

impl AssembledShader {
	/// Returns what the assembled shader `id` is for, or the error to report when the renderer names no such shader.
	fn of(id: &str) -> Result<Self, String> {
		if let Some(variant) = UberVariant::ALL.into_iter().find(|variant| variant.shader() == id) {
			return Ok(Self::Evaluation(variant));
		}
		if id == DISPLACEMENT_SHADER {
			return Ok(Self::Displacement);
		}
		if id == IMPOSTOR_BAKE_SHADER {
			return Ok(Self::ImpostorBake);
		}
		if id == LIGHTING_SHADER {
			return Ok(Self::Lighting);
		}
		if id == LIGHTING_LOCAL_SHADER {
			return Ok(Self::LightingLocal);
		}
		match IMPOSTOR_SHADERS.iter().position(|shader| *shader == id) {
			Some(0) => return Ok(Self::Impostor(CoveragePass::Visibility)),
			Some(_) => return Ok(Self::Impostor(CoveragePass::Depth)),
			None => {}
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

/// Returns the specialization constants of a material variant's evaluation shader: the project's
/// [`VisibilityFeatures::tile_threshold`], at
/// [`TILE_THRESHOLD_SPECIALIZATION_ID`], and the [`hit_specializations`].
///
/// The loader specializes evaluation pipelines with these constants, and a DX12 bake compiles a variant for each set
/// through [`ProgramGenerator::specializations`], so both read them here.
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

/// Returns the specialization constants of a material variant's closest-hit shader: each static value, at the ID of
/// its variable. Evaluation shaders take them too; see [`evaluation_specializations`].
///
/// `variable_values` holds each variable's components when the value is static, or `None` for a dynamic value or an
/// image, as [`resource_management::resources::shading::material::Variant::variable_values`] gives them. Images bind
/// through texture slots and dynamic values through the parameter buffer, so neither splits pipelines.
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

/// Returns the uber shader arm key of a material: the hash of its program's `identity`, the components of its static
/// values, and its phase, with the lowest bit set for a translucent material and clear for any other.
///
/// Materials with equal keys run the same code, so they share an arm. The bake writes the key into the uber shader
/// of `variant`, and the runtime into the material's entry of the evaluation table, so both must call this function.
/// The opaque phase's two shaders tell their pixels apart by the lowest bit alone, before they rebuild a surface.
/// The key is never `u32::MAX`, which marks a material no evaluation shades.
pub(crate) fn uber_arm_key(identity: u64, static_values: impl IntoIterator<Item = f32>, variant: UberVariant) -> u32 {
	let key = arm_key(identity, static_values, u8::from(variant.transparent));
	if variant.translucent {
		// `arm_key` returns at most `u32::MAX - 1`, whose lowest bit is clear, so only that key would become `u32::MAX`.
		(key | 1).min(u32::MAX - 2)
	} else {
		key & !1
	}
}

/// Returns the coverage shader arm key of a masked material: the hash of its program's `identity` and the components
/// of its static values. Both coverage shaders key a material alike.
///
/// The bake writes the key into the coverage shaders, and the runtime into the material's table entry, so both must
/// call this function. The key is never `u32::MAX`.
pub fn coverage_arm_key(identity: u64, static_values: impl IntoIterator<Item = f32>) -> u32 {
	// The salt keeps coverage keys apart from both phases' evaluation keys, which use 0 and 1.
	arm_key(identity, static_values, 2)
}

/// Returns the displacement shader arm key of a displacing material: the hash of its program's `identity` and the
/// components of its static values.
///
/// The bake writes the key into the displacement shader, and the runtime into each of the material's displacement
/// dispatches, so both must call this function. The key is never `u32::MAX`.
pub fn displacement_arm_key(identity: u64, static_values: impl IntoIterator<Item = f32>) -> u32 {
	// The salt keeps displacement keys apart from the evaluation keys, which use 0 and 1, and the coverage keys, 2.
	arm_key(identity, static_values, 3)
}

/// Returns the impostor bake shader arm key of an opaque or masked material: the hash of its program's `identity` and
/// the components of its static values.
///
/// The bake writes the key into [`IMPOSTOR_BAKE_SHADER`], and the impostor bake into the material's entry of its
/// evaluation table, so both must call this function. The key is never `u32::MAX`.
pub(crate) fn impostor_bake_arm_key(identity: u64, static_values: impl IntoIterator<Item = f32>) -> u32 {
	// The salt keeps these keys apart from the evaluation keys, 0 and 1, the coverage keys, 2, and the displacement
	// keys, 3.
	arm_key(identity, static_values, 4)
}

/// Returns the impostor raster shader arm key of an `Impostor` domain material: the hash of its program's `identity`
/// and the components of its static values. Both impostor raster shaders key a material alike.
///
/// The bake writes the key into the [`IMPOSTOR_SHADERS`], and the runtime into the material's table entry, in the
/// field masked materials keep their coverage key in, so both must call this function. The key is never `u32::MAX`.
pub fn impostor_arm_key(identity: u64, static_values: impl IntoIterator<Item = f32>) -> u32 {
	// The salt keeps these keys apart from the evaluation keys, 0 and 1, the coverage keys, 2, the displacement keys,
	// 3, and the impostor bake keys, 4.
	arm_key(identity, static_values, 5)
}

/// Hashes a program's `identity`, its static values, and `salt`, which tells the assembled shaders apart, into an arm
/// key below `u32::MAX`.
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

/// Returns the statements of `material`'s arm in an evaluation shader, after its static values, and what they read:
/// the material's body, which an `Impostor` material's frame blend prologue starts.
fn evaluation_arm_body<'a>(
	material: &AssembledMaterial<'a>,
) -> Result<(Vec<Node<'a>>, MaterialReconstructionFeatures), String> {
	if material.domain == IMPOSTOR_DOMAIN {
		impostor_evaluation_body(material.graph, material.parameters)
	} else {
		material::material_body(material.graph, material.parameters).map_err(|error| error.to_string())
	}
}

/// Returns an `Impostor` material's evaluation statements: the frame blend prologue, then the body that turns the
/// blended values into the surface. It reads none of the attributes the prefix can reconstruct for a mesh.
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
		self.features.generator_identity() ^ u64::from(self.impostors)
	}

	fn module_sets(&self) -> &[&[&str]] {
		&MODULE_SETS
	}

	fn generate<'a>(
		&self,
		graph: &'a bemx::Graph,
		parameters: &'a [MaterialParameter],
		modules: &'a ProgramModules,
	) -> Result<Option<(Node<'a>, ShaderGenerationSettings)>, String> {
		// The uber mode bakes no shader per material; the bake keeps the material's program for the uber shaders.
		if self.features.material_evaluation.assembles_materials() {
			return Ok(None);
		}
		let (body, features) = if self.impostors {
			impostor_evaluation_body(graph, parameters)?
		} else {
			material::material_body(graph, parameters).map_err(|error| error.to_string())?
		};

		// A material's own pipeline shades the opaque phase only; the transparent phase draws its uber shaders forward.
		// The literal phase compiles the blended paths of the shared sources away.
		let mut statements = vec![Node::let_assignment("transparent", "bool", Node::literal_expression("false"))];
		statements.extend(material_evaluation_prefix_statements(features));
		statements.extend(material_blended_sun_statements());
		statements.extend(body);
		statements.extend(material_evaluation_suffix_statements(features, self.features));
		// The body and the outputs' defaults name the outputs of features too, such as `subsurface_radius`, so the code
		// of a left-out feature goes from the whole program.
		self.features.remove_left_out_code(&mut statements);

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

		// Static value parameters are specialization constants, dynamic ones are read from `material_parameters`, and texture parameters reach
		// the program as slots of `material.textures`. The list source branches on the project's tile threshold, which
		// folds to one kind of list's path.
		let mut declarations = vec![Node::specialization(
			"tile_threshold",
			"u32",
			TILE_THRESHOLD_SPECIALIZATION_ID,
		)];
		declarations.extend(static_parameter_specializations(parameters));
		root.add(declarations);
		root.add(self.common.iter().chain(&self.scope).cloned().collect());

		// Each material evaluates in a compute dispatch over its slot's list, one 128-thread workgroup per two tiles or
		// 128 pixels; see `MATERIAL_EVALUATION_LIST_SOURCE`.
		Ok(Some((root, ShaderGenerationSettings::compute(utils::Extent::line(128)))))
	}

	/// Claims the assembled shaders [`VisibilityFeatures::assembled_resources`] names that hold materials of the
	/// generator's domain: for `World`, all but the `IMPOSTOR_SHADERS`, and the impostor bake shader; for `Impostor`,
	/// the opaque uber evaluation shaders and the `IMPOSTOR_SHADERS`.
	fn assembles(&self, id: &str) -> bool {
		let named = self.features.assembled_resources().contains(&id);
		if self.impostors {
			let opaque_evaluation = UberVariant::ALL
				.into_iter()
				.any(|variant| !variant.transparent && variant.shader() == id);
			named && (opaque_evaluation || IMPOSTOR_SHADERS.contains(&id))
		} else {
			// Only impostor bakes ask for the impostor bake shader, so no bake assembles it unasked.
			(named && !IMPOSTOR_SHADERS.contains(&id)) || id == IMPOSTOR_BAKE_SHADER
		}
	}

	/// Returns the `evaluation_specializations` for material evaluation, and the `hit_specializations` for the
	/// closest-hit shader.
	fn specializations(&self, variable_values: &[Option<&[f32]>]) -> Vec<(ShaderTypes, Vec<SpecializationConstant>)> {
		vec![
			(
				ShaderTypes::Compute,
				evaluation_specializations(self.features.tile_threshold(), variable_values),
			),
			(ShaderTypes::ClosestHit, hit_specializations(variable_values)),
		]
	}

	/// Asks the transparent uber shaders for blended variants and the coverage shaders for masked ones. The opaque uber
	/// shaders evaluate opaque and masked variants alike, so they take every variant of the domain.
	fn assembled_query(&self, id: &str, query: Query) -> Result<Query, String> {
		let alpha_mode = match AssembledShader::of(id)? {
			AssembledShader::Evaluation(variant) if variant.transparent => AlphaMode::Blend,
			AssembledShader::Evaluation(_) => return Ok(query),
			// The lighting shader holds no arm, so any query serves; it keys no material.
			AssembledShader::Lighting | AssembledShader::LightingLocal => return Ok(query),
			// The query value leaves out the cutoff, so any cutoff names every masked variant. Every impostor is masked.
			AssembledShader::Coverage(_) | AssembledShader::Impostor(_) => AlphaMode::Mask(0.0),
			// A material of any alpha mode can displace; the key leaves out the ones that don't.
			AssembledShader::Displacement => return Ok(query),
			// Opaque and masked materials alike; the key leaves out blended ones.
			AssembledShader::ImpostorBake => return Ok(query),
		};
		Ok(query.eq("alpha_mode", alpha_mode.query_value()))
	}

	/// Keeps a material in the uber shader of its phase and kind, under the key `uber_arm_key` gives it, and a masked material in
	/// both coverage shaders, under the key `coverage_arm_key` gives it.
	fn assembled_key(&self, id: &str, material: &AssembledMaterial<'_>) -> Result<Option<u32>, String> {
		let shader = AssembledShader::of(id)?;
		let static_values = material.static_values.iter().flatten().copied();
		Ok(match shader {
			// Each shader evaluates the materials assigned to its variant; deferred opaque materials share one draw.
			AssembledShader::Evaluation(variant) => {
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
			AssembledShader::Lighting | AssembledShader::LightingLocal => None,
		})
	}

	/// Builds the uber material evaluation shader of the asset's phase, see `VisibilityShaderGenerator::uber_program`,
	/// or the coverage shader of the asset's pass, see `VisibilityShaderGenerator::coverage_program`.
	fn generate_assembled<'a>(
		&self,
		id: &str,
		arms: &'a [AssembledArm<'a>],
		modules: &'a ProgramModules,
	) -> Result<(Node<'a>, ShaderGenerationSettings), String> {
		Ok(match AssembledShader::of(id)? {
			AssembledShader::Evaluation(variant) => {
				let name = format!(
					"{}{}_uber_material_evaluation",
					if variant.transparent { "transparent" } else { "opaque" },
					if variant.translucent { "_translucent" } else { "" }
				);
				// The transparent phase draws its shaders forward, and a deferred bake draws its opaque surface shaders,
				// as fragments. A forward shader writes its reactive value and reflection inputs to storage images, so it
				// runs early fragment tests: otherwise those writes also land where the opaque scene hides the surface.
				let settings = if variant.transparent {
					ShaderGenerationSettings::fragment_with_early_tests()
				} else if self.features.material_evaluation == MaterialEvaluationMode::Deferred {
					ShaderGenerationSettings::fragment()
				} else {
					ShaderGenerationSettings::compute(UBER_WORKGROUP)
				};
				(self.uber_program(variant, arms, modules)?, settings.name(name))
			}
			AssembledShader::Lighting => (
				self.lighting_program(modules)?,
				ShaderGenerationSettings::fragment().name("deferred_material_lighting".to_string()),
			),
			AssembledShader::LightingLocal => (
				self.lighting_local_program(modules)?,
				ShaderGenerationSettings::fragment().name("deferred_material_lighting_local".to_string()),
			),
			AssembledShader::Coverage(pass) => {
				let name = match pass {
					CoveragePass::Visibility => "masked_visibility_coverage",
					CoveragePass::Depth => "masked_depth_coverage",
				};
				(
					self.coverage_program(pass, arms, modules)?,
					ShaderGenerationSettings::fragment().name(name.to_string()),
				)
			}
			AssembledShader::Impostor(pass) => {
				let name = match pass {
					CoveragePass::Visibility => "impostor_visibility",
					CoveragePass::Depth => "impostor_depth",
				};
				(
					self.impostor_raster_program(pass, arms, modules)?,
					ShaderGenerationSettings::fragment().name(name.to_string()),
				)
			}
			AssembledShader::ImpostorBake => (
				self.impostor_bake_program(arms, modules)?,
				ShaderGenerationSettings::fragment().name("impostor_bake".to_string()),
			),
			AssembledShader::Displacement => (
				self.displacement_program(arms, modules)?,
				ShaderGenerationSettings::compute(utils::Extent::line(DISPLACEMENT_WORKGROUP)).name("displacement".to_string()),
			),
		})
	}

	/// Builds the closest-hit shader that reports `graph`'s surface to the rays that hit it, when surfel GI or probe GI is
	/// built in.
	///
	/// Its `main` takes the hit as its stage input and the `HitSurface` payload, and returns the payload with the
	/// surface's diffuse albedo, emission, and normal. Static parameters are the same specialization constants as in
	/// material evaluation, so a material's hit group specializes the shader with its variant's values.
	fn generate_hit<'a>(
		&self,
		graph: &'a bemx::Graph,
		parameters: &'a [MaterialParameter],
		modules: &'a ProgramModules,
	) -> Result<Option<Node<'a>>, String> {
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

/// Returns the specialization constant of each static value parameter, at the ID of its variable, which material
/// evaluation and closest-hit shaders both declare so a variant specializes them with the same values.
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

/// Returns the intrinsic that samples a material texture with explicit derivatives, which both material evaluation and
/// closest-hit shaders read textures through.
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

/// Returns the `ImpostorSurface` struct and the frame blend's helpers, in dependency order, which both the impostor
/// raster shaders and material evaluation declare.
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

/// Builds the `VisibilityHit` module of the helpers a material's closest-hit shader calls, which read only the scene
/// sets, followed by the `use` that lets the shader call them by name.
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

/// Builds the `Visibility` module that gives material programs the helpers of the visibility lighting contract,
/// followed by the `use` that lets them call the helpers by name.
///
/// The helpers take the layers of [`MATERIAL_EVALUATION_LAYERS`] they read as parameters, and the records they read
/// come from those layers' modules, which [`VisibilityShaderGenerator`] attaches to every material's program. An uber shader's scope, `tile`, also declares the
/// tile's workgroup window of indirect diffuse texels and the helpers that read it. A transparent shader's scope,
/// `forward`, starts its push constant with [`MESHLET_DRAW_PUSH_CONSTANT_MEMBERS`].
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
		// `evaluation_index` selects the list this dispatch shades; every pixel reads its own material.
		// `ambient_occlusion` is nonzero when an ambient occlusion technique wrote its images this frame. `indirect_diffuse` names the source that wrote the indirect
		// diffuse images, as `IndirectDiffuseSource::push_constant` numbers it, or is zero when none did. `ssgi` is
		// nonzero when SSGI lit the frame, so its next frame's rays need this frame's diffuse light.
		// `camera_view` is the sink's camera in the scene's views, which every pixel is rebuilt and shaded from; see
		// `layout::CAMERA_VIEW_OFFSET`. `debug_view_first_slot` is the pool slot of the first shown debug view, and one `bool` per
		// `MATERIAL_DEBUG_VIEWS` entry says whether to write it. `MaterialEvaluationPushConstant` mirrors it. A forward
		// shader's push constant starts with the meshlet draw's, which its mesh stage reads.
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

/// Declares the screen-space indirect diffuse helpers from [`sources`].
///
/// Opaque material evaluation reconstructs each pixel's indirect diffuse light from the half-resolution indirect
/// diffuse history with them, so SSGI writes no full-resolution image. They read `indirect_diffuse_normals`,
/// `half_resolution_view`, `indirect_diffuse_history`, and `depth_pyramid` of the material evaluation set.
///
/// An uber shader's scope, `tile`, declares the tile's workgroup window of history texels instead, and a
/// `sample_screen_space_indirect_diffuse` that reads its taps from the window, so the lighting suffix is the same.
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
	window
		.into_iter()
		.flatten()
		.chain(helpers.into_iter().map(parse_besl_function))
		.collect()
}

/// Declares the screen-space reflection helpers from [`sources`].
///
/// Material evaluation traces its reflection rays with them through the mips of `depth_pyramid`, and reads the light
/// at their hits from the previous frame's lit image. They read `reflection_parameters`, `previous_lit`, and
/// `previous_depth` of the material evaluation set.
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
