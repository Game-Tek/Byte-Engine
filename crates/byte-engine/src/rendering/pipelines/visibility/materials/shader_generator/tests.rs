#![expect(
	clippy::disallowed_types,
	reason = "Not given one owner yet; see \"Give the remaining shared state one owner\" in todo.md"
)]
use besl::vm::{Place, Sampler, Texture, Value};
use resource_management::formats::bemx;
use resource_management::shader::program::{
	AssembledArm, AssembledMaterial, MaterialParameter, ParameterKind, ProgramGenerator,
};

use super::super::super::tests::{
	GTAO_DEPTH_NUMERATOR, GTAO_DEPTH_OFFSET, SSGI_CONTACT_WALL_Z, SSGI_WALL_NORMAL, gtao_fixture_device_depth,
	half_resolution_view_data, identity_work, instance_visibility, nearest_nonzero_depth, scalar_mip_pyramid,
	ssgi_contact_images, ssgi_floor_depth, ssgi_projection, ssgi_ray_at,
};
use super::*;
use crate::rendering::shaders::shader_vm_test::{column_major, compile, run_at, with_engine_modules, write_pod};

/// Reads a `.bemx` test graph.
fn graph(source: &str) -> bemx::Graph {
	bemx::json::parse(source).unwrap_or_else(|error| panic!("Invalid test graph: {error}"))
}

/// Declares a material parameter.
fn parameter(name: &str, kind: ParameterKind) -> MaterialParameter {
	MaterialParameter {
		name: name.to_string(),
		kind,
	}
}

/// A graph that reads every kind of input the material stage supplies: a value parameter, two textures, a normal map,
/// and the tangent frame through a world-space geometric node.
const TEXTURED_GRAPH: &str = r#"{
	nodes: [
		{ name: "albedo", node: "image", texture: "base_color", type: "vector3" },
		{ name: "tint", node: "parameter", parameter: "tint", type: "vector4" },
		{ name: "tint_rgb", node: "swizzle", in: "tint", channels: "rgb" },
		{ name: "tinted", node: "multiply", in1: "albedo", in2: "tint_rgb" },
		{ name: "encoded", node: "image", texture: "normal_map", type: "vector3" },
		{ name: "bumped", node: "normalmap", in: "encoded", scale: 0.5 },
		{ name: "tangent", node: "tangent" },
		{ name: "rim", node: "dotproduct", in1: "bumped", in2: "tangent" },
		{ name: "surface", node: "surface", base_color: "tinted", normal: "bumped", roughness: "rim", metalness: 0.25 },
	],
}"#;

/// A graph that samples every image at coordinates it computes: two normal maps at world-space coordinates from the
/// position, scrolled by the time and turned out of the world frame those coordinates follow, and a base colour tiled
/// from the mesh's own coordinates. It reads [`textured_parameters`].
const WORLD_MAPPED_GRAPH: &str = r#"{
	nodes: [
		{ name: "position", node: "position" },
		{ name: "ground", node: "swizzle", in: "position", channels: "xz" },
		{ name: "time", node: "time" },
		{ name: "drift", node: "multiply", in1: "time", in2: [0.03, 0.02] },
		{ name: "scaled", node: "multiply", in1: "ground", in2: 0.5 },
		{ name: "near", node: "add", in1: "scaled", in2: "drift" },
		{ name: "far", node: "multiply", in1: "ground", in2: [0.13, 0.11] },
		{ name: "near_texel", node: "image", texture: "normal_map", type: "vector3", texcoord: "near" },
		{ name: "far_texel", node: "image", texture: "normal_map", type: "vector3", texcoord: "far" },
		{ name: "near_normal", node: "normalmap", in: "near_texel", tangent: [1.0, 0.0, 0.0], bitangent: [0.0, 0.0, -1.0], normal: [0.0, 1.0, 0.0] },
		{ name: "far_normal", node: "normalmap", in: "far_texel", tangent: [1.0, 0.0, 0.0], bitangent: [0.0, 0.0, -1.0], normal: [0.0, 1.0, 0.0] },
		{ name: "both", node: "add", in1: "near_normal", in2: "far_normal" },
		{ name: "blended", node: "normalize", in: "both" },
		{ name: "uv", node: "texcoord" },
		{ name: "tiled", node: "multiply", in1: "uv", in2: 4.0 },
		{ name: "albedo", node: "image", texture: "base_color", type: "vector3", texcoord: "tiled" },
		{ name: "surface", node: "surface", base_color: "albedo", normal: "blended", roughness: 0.05 },
	],
}"#;

/// A graph whose images sample at the hit of a parallax march over tiled coordinates. It reads
/// [`textured_parameters`].
const RELIEF_GRAPH: &str = r#"{
	nodes: [
		{ name: "uv", node: "texcoord" },
		{ name: "tiled", node: "multiply", in1: "uv", in2: 4.0 },
		{ name: "relief", node: "parallax", texture: "base_color", texcoord: "tiled" },
		{ name: "albedo", node: "image", texture: "base_color", type: "vector3", texcoord: "relief" },
		{ name: "texel", node: "image", texture: "normal_map", type: "vector3", texcoord: "relief" },
		{ name: "bumped", node: "normalmap", in: "texel" },
		{ name: "surface", node: "surface", base_color: "albedo", normal: "bumped" },
	],
}"#;

/// A blended graph that reads the scene behind its surface the way water does: it bends the screen position by a normal
/// map, reads the backdrop's light and position there, dims the light by the distance it crosses, and writes it as
/// transmission. It reads [`textured_parameters`].
const BACKDROP_GRAPH: &str = r#"{
	nodes: [
		{ name: "position", node: "position" },
		{ name: "ground", node: "swizzle", in: "position", channels: "xz" },
		{ name: "texel", node: "image", texture: "normal_map", type: "vector3", texcoord: "ground" },
		{ name: "bumped", node: "normalmap", in: "texel" },
		{ name: "bend", node: "swizzle", in: "bumped", channels: "xz" },
		{ name: "offset", node: "multiply", in1: "bend", in2: 0.02 },
		{ name: "screen", node: "screenposition" },
		{ name: "refracted", node: "add", in1: "screen", in2: "offset" },
		{ name: "behind", node: "scenecolor", texcoord: "refracted" },
		{ name: "floor", node: "sceneposition", texcoord: "refracted" },
		{ name: "path", node: "subtract", in1: "floor", in2: "position" },
		{ name: "length", node: "magnitude", in: "path" },
		{ name: "absorbed", node: "multiply", in1: "length", in2: -0.4 },
		{ name: "kept", node: "exp", in: "absorbed" },
		{ name: "transmitted", node: "multiply", in1: "behind", in2: "kept" },
		{ name: "albedo", node: "image", texture: "base_color", type: "vector3" },
		{ name: "surface", node: "surface", base_color: "albedo", normal: "bumped", roughness: 0.05, transmission: "transmitted" },
	],
}"#;

/// A translucent graph, the way a leaf reads its translucency map: the share of light that crosses the surface is the
/// base colour, tinted toward green. It reads [`textured_parameters`].
const TRANSLUCENT_GRAPH: &str = r#"{
	nodes: [
		{ name: "albedo", node: "image", texture: "base_color", type: "vector3" },
		{ name: "crossed", node: "multiply", in1: "albedo", in2: [0.5, 0.9, 0.3] },
		{ name: "surface", node: "surface", base_color: "albedo", translucency: "crossed" },
	],
}"#;

/// A skin with a scattering radius per channel and a thickness light crosses, which scatters its diffuse light and
/// lights its far side through the thickness.
const SKIN_GRAPH: &str = r#"{
	nodes: [
		{ name: "albedo", node: "image", texture: "base_color", type: "vector3" },
		{ name: "surface", node: "surface", base_color: "albedo", subsurface_radius: [0.0037, 0.0014, 0.0007], thickness: 0.01 },
	],
}"#;

/// The parameters [`TEXTURED_GRAPH`] reads, in binding order.
fn textured_parameters() -> Vec<MaterialParameter> {
	vec![
		parameter("base_color", ParameterKind::Texture),
		parameter("tint", ParameterKind::Value(bemx::Type::Vector4)),
		parameter("normal_map", ParameterKind::Texture),
	]
}

/// A graph that reads dynamic parameters of every value width, one of them twice, beside a static one.
const DYNAMIC_GRAPH: &str = r#"{
	nodes: [
		{ name: "tint", node: "parameter", parameter: "tint", type: "vector4" },
		{ name: "tint_rgb", node: "swizzle", in: "tint", channels: "rgb" },
		{ name: "alpha", node: "extract", in: "tint", index: 3 },
		{ name: "glow", node: "parameter", parameter: "glow", type: "float" },
		{ name: "glow_color", node: "parameter", parameter: "glow_color", type: "vector3" },
		{ name: "emission", node: "multiply", in1: "glow_color", in2: "glow" },
		{ name: "roughness", node: "parameter", parameter: "roughness", type: "float" },
		{ name: "surface", node: "surface", base_color: "tint_rgb", opacity: "alpha", emission: "emission", roughness: "roughness" },
	],
}"#;

/// The parameters [`DYNAMIC_GRAPH`] reads, in binding order: the static roughness between dynamic ones.
fn dynamic_parameters() -> Vec<MaterialParameter> {
	vec![
		parameter("tint", ParameterKind::Dynamic(bemx::Type::Vector4)),
		parameter("roughness", ParameterKind::Value(bemx::Type::Float)),
		parameter("glow", ParameterKind::Dynamic(bemx::Type::Float)),
		parameter("glow_color", ParameterKind::Dynamic(bemx::Type::Vector3)),
	]
}

/// The access declaration used when baking material-evaluation shaders.
fn material_generator() -> VisibilityShaderGenerator {
	material_generator_with(VisibilityFeatures::default())
}

/// Builds the baking generator for a project that selected `features`.
fn material_generator_with(features: VisibilityFeatures) -> VisibilityShaderGenerator {
	VisibilityShaderGenerator::with_features(features)
}

/// The modules a VM test of the generator's helpers brings in: the records and layers material evaluation reads.
const HELPER_MODULES: &str = "use ::byte_engine::rendering::visibility::layouts::scene_records::*;\nuse ::byte_engine::rendering::visibility::layouts::scene::*;\nuse ::byte_engine::rendering::visibility::layouts::material_evaluation::*;\n";

/// Parses `source` as a `main` with the modules of [`HELPER_MODULES`], adds `nodes`, such as helper functions and
/// bindings, and compiles the result for the VM.
fn compile_with(source: &str, nodes: Vec<Node<'static>>) -> besl::vm::ExecutableProgram {
	compile_with_prologue(Vec::new(), source, nodes)
}

/// Like [`compile_with`], with `prologue` spliced in before the statements of `source`'s `main`, as the generator
/// splices its sources into a material shader's `main`.
fn compile_with_prologue(prologue: Vec<Node<'static>>, source: &str, nodes: Vec<Node<'static>>) -> besl::vm::ExecutableProgram {
	let builtins = besl::Builtins::new();
	let mut root = with_engine_modules(format!("{HELPER_MODULES}{source}").leak());
	let besl::parser::Nodes::Scope { children, .. } = root.node_mut() else {
		unreachable!("A parsed program is a scope.");
	};
	let main = children
		.iter_mut()
		.find_map(|child| match child.node_mut() {
			besl::parser::Nodes::Function {
				name: "main",
				statements,
				..
			} => Some(statements),
			_ => None,
		})
		.expect("The VM test declares `main`.");
	main.splice(0..0, prologue);
	root.add(nodes);
	compile(
		&besl::lex(&builtins, root)
			.expect("Failed to lex a VM test. The most likely cause is an unresolved portable helper operation."),
	)
}

fn results_binding(members: Vec<Node<'static>>, binding: u32) -> Node<'static> {
	Node::binding("results", Node::buffer(members), binding, false, true)
}

/// Declares one buffer member of type `r#type` per name, in the order given, which sets the buffer layout.
fn members(r#type: &'static str, names: &[&'static str]) -> Vec<Node<'static>> {
	names.iter().map(|name| Node::member(name, r#type)).collect()
}

fn read_f32(results: &besl::vm::Buffer, name: &str) -> f32 {
	results.read_as::<f32>(name).expect("VM result")
}

/// Runs `source` as `main` with the `helpers` functions it calls, `textures` bound by name, and a `results` buffer of
/// `members` at binding zero, and returns the results.
///
/// Helper tests use it to execute production BESL helper functions on fixed inputs.
fn run_helper_test(
	source: &str,
	textures: &mut [(&'static str, besl::parser::BindingResource<'static>, &mut Texture)],
	helpers: &[&'static str],
	members: Vec<Node<'static>>,
) -> besl::vm::Buffer {
	// A texture named like a member of the material evaluation layer is the layer's, where the helpers read it through
	// the layer. The test declares every other texture itself, numbered after the results.
	let layout = crate::rendering::shaders::set_layout::reflect(super::super::super::layout::set_layouts::MATERIAL_EVALUATION);
	let layer = layout.interface();
	let mut nodes = (1..)
		.zip(textures.iter().filter(|(name, ..)| layer.binding(name).is_none()))
		.map(|(binding, (name, resource, _))| Node::binding(name, resource.clone(), binding, true, false))
		.chain(helpers.iter().map(|source| parse_besl_function(source)))
		.collect::<Vec<_>>();
	nodes.push(results_binding(members, 0));
	let executable = compile_with(source, nodes);
	let mut results = executable.buffer("results");
	let mut descriptors = executable.bindings();
	for (name, _, texture) in textures.iter_mut() {
		descriptors.bind_texture(*name, texture);
	}
	descriptors.bind_buffer("results", &mut results);
	run_at(&executable, &mut descriptors, [0, 0]);
	results
}

/// Executes representative octahedral seams and axes through the optimized production decoder.
#[test]
fn octahedral_decoder_preserves_normal_directions_in_the_besl_vm() {
	let executable = compile_with(
		r#"
		main: fn () -> void {
			for (let index: u32 = 0; index < 5; index = index + 1) {
				results.values[index] = normalize(decode_octahedral_normal(inputs.values[index]));
			}
		}
		"#,
		vec![
			parse_besl_function(DECODE_OCTAHEDRAL_NORMAL_SOURCE),
			Node::binding(
				"inputs",
				Node::buffer(vec![Node::member_array("values", "vec2u16", 5)]),
				0,
				true,
				false,
			),
			results_binding(vec![Node::member_array("values", "vec3f", 5)], 1),
		],
	);
	let cases = [
		([32768, 32768], [0.0, 0.0, 1.0]),
		([65535, 32768], [1.0, 0.0, 0.0]),
		([0, 32768], [-1.0, 0.0, 0.0]),
		([32768, 65535], [0.0, 1.0, 0.0]),
		([65535, 65535], [0.0, 0.0, -1.0]),
	];
	let mut inputs = executable.buffer("inputs");
	let mut results = executable.buffer("results");
	for (index, (encoded, _)) in cases.iter().enumerate() {
		inputs.write(index, Value::Vec2U16(*encoded)).expect("octahedral input");
	}
	let mut descriptors = executable.bindings();
	descriptors.bind_buffer("inputs", &mut inputs);
	descriptors.bind_buffer("results", &mut results);
	run_at(&executable, &mut descriptors, [0, 0]);

	for (index, (encoded, expected)) in cases.iter().enumerate() {
		let Value::Vec3F(actual) = results.read(index).expect("decoded normal") else {
			panic!("Unexpected decoded-normal type.");
		};
		assert!(
			actual
				.iter()
				.zip(expected)
				.all(|(actual, expected)| (actual - expected).abs() <= 0.00005),
			"Unexpected decoded normal {actual:?} for {encoded:?}. The most likely cause is incorrect octahedral fold math."
		);
	}
}

mod decals;
mod deferred;
mod impostors;
mod materials;
mod reflections;
mod shadows;
mod surface_lighting;

use shadows::*;
