#![expect(
	clippy::disallowed_types,
	reason = "Not given one owner yet; see \"Give the remaining shared state one owner\" in todo.md"
)]
use besl::vm::{Place, Sampler, Texture, Value};
use resource_management::asset::handler::implementations::bema::{
	AssembledArm, AssembledMaterial, MaterialParameter, ParameterKind, ProgramGenerator,
};
use resource_management::bemx;

use super::super::tests::{
	GTAO_DEPTH_NUMERATOR, GTAO_DEPTH_OFFSET, SSGI_CONTACT_WALL_Z, SSGI_WALL_NORMAL, gtao_fixture_device_depth,
	ssgi_contact_images, ssgi_floor_depth, ssgi_projection, ssgi_ray_at,
};
use super::*;
use crate::rendering::shader_vm_test::{column_major, compile, run_at, with_engine_modules};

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
fn members(r#type: &str, names: &[&'static str]) -> Vec<Node<'static>> {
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
	let layout = super::super::set_layouts::layout(super::super::set_layouts::MATERIAL_EVALUATION);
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
				Node::buffer(vec![Node::member("values", "vec2u16[5]")]),
				0,
				true,
				false,
			),
			results_binding(vec![Node::member("values", "vec3f[5]")], 1),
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

/// Verifies the packed C0 tangent defines Type C horizontal angles without a world-axis singularity.
#[test]
fn ies_profile_uv_uses_the_uploaded_orientation_frame_in_the_besl_vm() {
	let executable = compile_with(
		r#"
		main: fn () -> void {
			for (let index: u32 = 0; index < 5; index = index + 1) {
				results.values[index] = ies_profile_uv(
					inputs.emission_directions[index],
					inputs.axes[index],
					inputs.c0_tangents[index]
				);
			}
		}
		"#,
		vec![
			parse_besl_function(DECODE_OCTAHEDRAL_NORMAL_SOURCE),
			parse_besl_function(IES_PROFILE_UV_SOURCE),
			Node::binding(
				"inputs",
				Node::buffer(vec![
					Node::member("emission_directions", "vec3f[5]"),
					Node::member("axes", "vec3f[5]"),
					Node::member("c0_tangents", "vec2u16[5]"),
				]),
				0,
				true,
				false,
			),
			results_binding(vec![Node::member("values", "vec2f[5]")], 1),
		],
	);
	let cases = [
		([1.0, 0.0, 0.0], [0.0, 0.0, 1.0], [65535, 32768], [0.0, 0.5]),
		([0.0, 1.0, 0.0], [0.0, 0.0, 1.0], [65535, 32768], [0.25, 0.5]),
		([0.0, 1.0, 0.0], [0.0, 0.0, 1.0], [32768, 65535], [0.0, 0.5]),
		([-1.0, 0.0, 0.0], [0.0, 0.0, 1.0], [32768, 65535], [0.25, 0.5]),
		([1.0, 0.0, 0.0], [0.0, 1.0, 0.0], [65535, 32768], [0.0, 0.5]),
	];
	let mut inputs = executable.buffer("inputs");
	let mut results = executable.buffer("results");
	for (index, (emission_direction, axis, c0_tangent, _)) in cases.iter().enumerate() {
		inputs
			.write(
				Place::from("emission_directions").at(index),
				Value::Vec3F(*emission_direction),
			)
			.expect("IES emission direction");
		inputs
			.write(Place::from("axes").at(index), Value::Vec3F(*axis))
			.expect("IES axis");
		inputs
			.write(Place::from("c0_tangents").at(index), Value::Vec2U16(*c0_tangent))
			.expect("IES C0 tangent");
	}
	let mut descriptors = executable.bindings();
	descriptors.bind_buffer("inputs", &mut inputs);
	descriptors.bind_buffer("results", &mut results);
	run_at(&executable, &mut descriptors, [0, 0]);

	for (index, (_, _, _, expected)) in cases.iter().enumerate() {
		let Value::Vec2F(actual) = results.read(index).expect("IES UV") else {
			panic!("Unexpected IES UV type.");
		};
		// C0 lies on the duplicated horizontal seam, so packed-vector rounding may wrap a value just below zero to one.
		let horizontal_delta = (actual[0] - expected[0]).abs();
		let horizontal_delta = horizontal_delta.min(1.0 - horizontal_delta);
		assert!(
			horizontal_delta <= 0.0001 && (actual[1] - expected[1]).abs() <= 0.0001,
			"Unexpected IES UV {actual:?}. The most likely cause is incorrect C0-frame coordinate mapping."
		);
	}
}

/// Dynamic parameters read the instance's parameter block, at their position among the material's dynamic parameters,
/// and never split pipelines through specialization constants.
#[test]
fn dynamic_parameters_read_the_instance_parameter_block() {
	let builtins = besl::Builtins::new();
	let modules = embedded_modules();
	let graph = graph(DYNAMIC_GRAPH);
	let parameters = dynamic_parameters();

	let shader = material_generator()
		.generate(&graph, &parameters, &modules)
		.expect("a graph reading dynamic parameters should generate")
		.expect("the pipelines mode builds an evaluation shader")
		.0;

	let besl::parser::Nodes::Scope { children, .. } = shader.node() else {
		panic!("Expected generated material root scope.");
	};
	for name in ["tint", "glow", "glow_color"] {
		assert!(
			children.iter().all(|child| child.name() != Some(name)),
			"Dynamic parameter `{name}` should not be a specialization constant."
		);
	}
	assert!(
		children.iter().any(|child| matches!(
			child.node(),
			besl::parser::Nodes::Specialization { name: "roughness", r#type: "f32", id, .. }
				if *id == material_variable_specialization_id(1)
		)),
		"Static parameter `roughness` should stay a specialization constant at its variable index."
	);

	let root = besl::lex(&builtins, shader).expect("generated dynamic-parameter program should link");
	let main = root.get_main().expect("generated program should contain main");
	assert!(
		resource_management::shader::besl::graph::dependency_order(&root, &main)
			.iter()
			.any(|node| root.name(*node) == Some("material_parameters")),
		"Material evaluation should read `material_parameters`."
	);
}

/// Verifies a graph that reads a parameter the material does not declare, or a dynamic one with another type, is
/// reported by the parameter's name.
#[test]
fn a_graph_reading_an_undeclared_or_mistyped_parameter_is_reported() {
	let modules = embedded_modules();
	let mut mistyped = dynamic_parameters();
	mistyped[2] = parameter("glow", ParameterKind::Dynamic(bemx::Type::Vector3));
	for (source, parameters, name) in [
		(
			TEXTURED_GRAPH,
			vec![parameter("base_color", ParameterKind::Texture)],
			"'tint'",
		),
		(DYNAMIC_GRAPH, mistyped, "'glow'"),
	] {
		let error = material_generator()
			.generate(&graph(source), &parameters, &modules)
			.expect_err("a graph reading a parameter the material does not declare that way should not generate");
		assert!(error.contains(name), "{error}");
	}
}

/// Verifies that a project without an ambient occlusion technique or SSGI bakes material shaders that never reach
/// those features' images.
#[test]
fn material_evaluation_without_a_feature_reaches_none_of_its_images() {
	let builtins = besl::Builtins::new();
	let modules = embedded_modules();
	let graph = graph(r#"{ nodes: [{ name: "surface", node: "surface", base_color: [1.0, 1.0, 1.0] }] }"#);
	let reaches = |features, binding: &str| {
		let shader = material_generator_with(features)
			.generate(&graph, &[], &modules)
			.expect("constant graph should generate")
			.expect("the pipelines mode builds an evaluation shader")
			.0;
		let root = besl::lex(&builtins, shader).expect("generated program should link");
		let main = root.get_main().expect("generated program should contain main");
		resource_management::shader::besl::graph::dependency_order(&root, &main)
			.iter()
			.any(|node| root.name(*node) == Some(binding))
	};
	let cases = [
		(
			VisibilityFeatures {
				gtao: false,
				..Default::default()
			},
			"ao",
		),
		(
			VisibilityFeatures {
				ssgi: false,
				..Default::default()
			},
			"indirect_diffuse_history",
		),
		(
			VisibilityFeatures {
				ssgi: false,
				..Default::default()
			},
			"diffuse_radiance_map",
		),
		(
			VisibilityFeatures {
				debug_views: false,
				..Default::default()
			},
			"debug_view_targets",
		),
		(
			VisibilityFeatures {
				subsurface: false,
				..Default::default()
			},
			"subsurface_diffuse",
		),
	];
	let every_feature = VisibilityFeatures {
		gtao: true,
		cortao: true,
		ssgi: true,
		surfel_gi: true,
		probe_gi: true,
		baked_gi: true,
		contact_shadows: true,
		subsurface: true,
		shadowed_suns: 4,
		debug_views: true,
		material_evaluation: Default::default(),
	};

	for (features, binding) in cases {
		assert!(
			reaches(every_feature, binding),
			"Material evaluation should reach `{binding}`."
		);
		assert!(
			!reaches(features, binding),
			"Material evaluation reached `{binding}` without its feature. The most likely cause is a read outside the material evaluation suffix block that reads the feature's push-constant member."
		);
	}

	// Surfel GI writes the images material evaluation reads indirect diffuse light from, but no surfel ray reads the
	// diffuse light material evaluation writes for SSGI's.
	let surfels_alone = VisibilityFeatures {
		ssgi: false,
		..every_feature
	};
	assert!(
		reaches(surfels_alone, "indirect_diffuse_history"),
		"Material evaluation should read indirect diffuse light while surfel GI is built in."
	);
	assert!(
		!reaches(surfels_alone, "diffuse_radiance_map"),
		"Material evaluation wrote diffuse radiance without SSGI. The most likely cause is a write that reads `indirect_diffuse` instead of `ssgi`."
	);
}

/// A skin material's shader writes the images the subsurface pass reads only when the project builds subsurface
/// scattering in, and its thickness keeps the far-side lighting a translucent material has.
#[test]
fn skin_material_writes_subsurface_images_only_when_built_in() {
	let builtins = besl::Builtins::new();
	let modules = embedded_modules();
	let skin = graph(SKIN_GRAPH);
	let parameters = textured_parameters();
	let reaches = |subsurface, binding: &str| {
		let shader = material_generator_with(VisibilityFeatures {
			subsurface,
			..Default::default()
		})
		.generate(&skin, &parameters, &modules)
		.expect("the skin graph should generate")
		.expect("the pipelines mode builds an evaluation shader")
		.0;
		let root = besl::lex(&builtins, shader).expect("generated program should link");
		let main = root.get_main().expect("generated program should contain main");
		resource_management::shader::besl::graph::dependency_order(&root, &main)
			.iter()
			.any(|node| root.name(*node) == Some(binding))
	};
	for binding in ["subsurface_diffuse", "subsurface_shape", "subsurface_albedo"] {
		assert!(reaches(true, binding), "a skin material should write `{binding}`");
		assert!(
			!reaches(false, binding),
			"`{binding}` was written without subsurface scattering"
		);
	}
	// The thickness weights the far side's light by the profile's transmittance.
	assert!(reaches(true, "burley_transmittance"));
}

/// Verifies the generated material evaluation program lowers to the running platform's shader language.
///
/// Linking only proves the BESL is well formed. The generated program reaches the GPU through a platform
/// backend, and defects that BESL accepts — an array local the backend must place in C position, or a local
/// that shadows a binding of the same name — surface only when the platform compiler runs.
#[cfg(any(target_os = "macos", target_os = "linux"))]
#[compio::test]
async fn material_evaluation_lowers_to_the_platform_shader_language() {
	let builtins = besl::Builtins::new();
	let modules = embedded_modules();
	use resource_management::shader::ShaderGenerationSettings;
	use resource_management::shader::besl::backends::platform::{PlatformShaderCompiler, PlatformToolchain};

	// The textured graph reaches every optional reconstruction: texture coordinates, the tangent frame, and samples.
	// The world-mapped graph samples at computed coordinates. The dynamic graph reads the parameter buffer at every
	// value width. Every kind of list is one specialization of the same shader, so one lowering covers them all.
	for (source, parameters, material_evaluation) in [
		(TEXTURED_GRAPH, textured_parameters(), MaterialEvaluationMode::Pipelines),
		(WORLD_MAPPED_GRAPH, textured_parameters(), MaterialEvaluationMode::Pipelines),
		(BACKDROP_GRAPH, textured_parameters(), MaterialEvaluationMode::Pipelines),
		(TRANSLUCENT_GRAPH, textured_parameters(), MaterialEvaluationMode::Pipelines),
		(SKIN_GRAPH, textured_parameters(), MaterialEvaluationMode::Pipelines),
		(DYNAMIC_GRAPH, dynamic_parameters(), MaterialEvaluationMode::Pipelines),
	] {
		let graph = graph(source);
		// Subsurface scattering is left out by default; build it in so its writes reach the platform compiler too.
		let shader = material_generator_with(VisibilityFeatures {
			subsurface: true,
			material_evaluation,
			..Default::default()
		})
		.generate(&graph, &parameters, &modules)
		.expect("test graph should generate")
		.expect("the pipelines mode builds an evaluation shader")
		.0;
		let mut root = besl::lex(&builtins, shader).expect("generated program should link");

		let settings = ShaderGenerationSettings::compute(utils::Extent::line(128)).name("material_evaluation".to_string());

		PlatformShaderCompiler::new()
			.generate(&PlatformToolchain::new(), &settings, &mut root)
			.await
			.expect("generated material evaluation program should compile for the platform shader language");
	}
}

/// Builds an uber generator's arms for the textured graph at two static tints, which declare the same static parameter
/// in two arms, the dynamic graph, and the translucent graph, and runs `check` on each variant's program.
fn with_uber_programs(check: impl Fn(UberVariant, Node<'_>)) {
	let modules = embedded_modules();
	let generator = material_generator_with(VisibilityFeatures {
		material_evaluation: MaterialEvaluationMode::Uber,
		subsurface: true,
		..Default::default()
	});
	let (textured, dynamic, translucent) = (graph(TEXTURED_GRAPH), graph(DYNAMIC_GRAPH), graph(TRANSLUCENT_GRAPH));
	let (textured_parameters, dynamic_parameters) = (textured_parameters(), dynamic_parameters());
	let tints = [vec![vec![1.0, 0.5, 0.25, 1.0]], vec![vec![-0.5, 0.0, 2.0, 0.5]]];
	let roughness = [vec![0.75]];
	let opaque = UberVariant::new(false, false);
	let keys = [
		uber_arm_key(1, tints[0].concat(), opaque).to_string(),
		uber_arm_key(1, tints[1].concat(), opaque).to_string(),
		uber_arm_key(2, roughness.concat(), opaque).to_string(),
		uber_arm_key(3, tints[0].concat(), UberVariant::new(false, true)).to_string(),
	];
	let material = |graph, parameters, static_values| AssembledMaterial {
		graph,
		parameters,
		identity: 0,
		static_values,
		alpha_mode: resource_management::types::AlphaMode::Opaque,
	};
	let materials = [
		material(&textured, &textured_parameters, &tints[0]),
		material(&textured, &textured_parameters, &tints[1]),
		material(&dynamic, &dynamic_parameters, &roughness),
		material(&translucent, &textured_parameters, &tints[0]),
	];
	let arms = [
		AssembledArm {
			key: &keys[0],
			material: &materials[0],
		},
		AssembledArm {
			key: &keys[1],
			material: &materials[1],
		},
		AssembledArm {
			key: &keys[2],
			material: &materials[2],
		},
		AssembledArm {
			key: &keys[3],
			material: &materials[3],
		},
	];
	for variant in UberVariant::ALL {
		// A variant's shader holds the arms of its kind: the translucent arm, or the others.
		let arms = if variant.translucent { &arms[3..] } else { &arms[..3] };
		// A fresh development store holds no material yet, so its first bake assembles shaders without arms.
		for arms in [arms, &[]] {
			check(
				variant,
				generator
					.uber_program(variant, arms, &modules)
					.expect("the test arms should generate an uber program"),
			);
		}
	}
}

/// Verifies an uber material evaluation program links for every variant, with arms that declare the same static
/// parameter.
#[test]
fn uber_material_evaluation_produces_valid_besl() {
	let builtins = besl::Builtins::new();
	with_uber_programs(|variant, program| {
		besl::lex(&builtins, program).unwrap_or_else(|error| panic!("the uber program should link ({variant:?}): {error:?}"));
	});
}

/// Verifies an uber material evaluation program lowers to the running platform's shader language and compiles there.
#[cfg(target_os = "macos")]
#[compio::test]
async fn uber_material_evaluation_lowers_to_the_platform_shader_language() {
	let builtins = besl::Builtins::new();
	use resource_management::shader::ShaderGenerationSettings;
	use resource_management::shader::besl::backends::platform::{PlatformShaderCompiler, PlatformToolchain};

	let programs = std::cell::RefCell::new(Vec::new());
	with_uber_programs(|variant, program| {
		programs
			.borrow_mut()
			.push((variant, besl::lex(&builtins, program).expect("the uber program should link")));
	});
	for (variant, mut root) in programs.into_inner() {
		let settings = ShaderGenerationSettings::compute(utils::Extent::square(8)).name("uber_material_evaluation".to_string());
		PlatformShaderCompiler::new()
			.generate(&PlatformToolchain::new(), &settings, &mut root)
			.await
			.unwrap_or_else(|error| {
				panic!("the uber program should compile for the platform shader language ({variant:?}): {error}")
			});
	}
}

/// A masked graph whose `opacity` multiplies a separate opacity texture by a static and a dynamic parameter, the way a
/// foliage material reads its `_Opacity` map.
const MASKED_GRAPH: &str = r#"{
	nodes: [
		{ name: "albedo", node: "image", texture: "base_color", type: "vector3" },
		{ name: "uv", node: "texcoord" },
		{ name: "tiled", node: "multiply", in1: "uv", in2: 2.0 },
		{ name: "time", node: "time" },
		{ name: "scrolled", node: "add", in1: "tiled", in2: "time" },
		{ name: "mask", node: "image", texture: "opacity", type: "float", texcoord: "scrolled" },
		{ name: "strength", node: "parameter", parameter: "strength", type: "float" },
		{ name: "fade", node: "parameter", parameter: "fade", type: "float" },
		{ name: "scaled", node: "multiply", in1: "mask", in2: "strength" },
		{ name: "faded", node: "multiply", in1: "scaled", in2: "fade" },
		{ name: "surface", node: "surface", base_color: "albedo", opacity: "faded" },
	],
}"#;

/// The parameters [`MASKED_GRAPH`] reads, in binding order.
fn masked_parameters() -> Vec<MaterialParameter> {
	vec![
		parameter("base_color", ParameterKind::Texture),
		parameter("opacity", ParameterKind::Texture),
		parameter("strength", ParameterKind::Value(bemx::Type::Float)),
		parameter("fade", ParameterKind::Dynamic(bemx::Type::Float)),
	]
}

/// Verifies both coverage shaders link with an arm that samples a separate opacity texture at tiled coordinates
/// scrolled by the time and reads static and dynamic parameters, beside an arm whose graph leaves `opacity` out, and
/// without arms.
#[test]
fn coverage_shaders_produce_valid_besl() {
	let builtins = besl::Builtins::new();
	let modules = embedded_modules();
	let generator = material_generator();
	let (masked, plain) = (graph(MASKED_GRAPH), graph(DYNAMIC_GRAPH));
	let (masked_parameters, plain_parameters) = (masked_parameters(), dynamic_parameters());
	let static_values = [vec![vec![0.5]], vec![vec![0.75]]];
	let keys = [
		coverage_arm_key(1, static_values[0].concat()).to_string(),
		coverage_arm_key(2, static_values[1].concat()).to_string(),
	];
	let material = |graph, parameters, static_values| AssembledMaterial {
		graph,
		parameters,
		identity: 0,
		static_values,
		alpha_mode: resource_management::types::AlphaMode::Mask(0.5),
	};
	let materials = [
		material(&masked, &masked_parameters, &static_values[0]),
		material(&plain, &plain_parameters, &static_values[1]),
	];
	let arms = [
		AssembledArm {
			key: &keys[0],
			material: &materials[0],
		},
		AssembledArm {
			key: &keys[1],
			material: &materials[1],
		},
	];
	for arms in [&arms[..], &[]] {
		for pass in [CoveragePass::Visibility, CoveragePass::Depth] {
			let program = generator
				.coverage_program(pass, arms, &modules)
				.expect("the test arms should generate a coverage program");
			besl::lex(&builtins, program)
				.unwrap_or_else(|error| panic!("the {pass:?} coverage program should link: {error:?}"));
		}
	}
}

/// Verifies the masked cutoff keeps exactly the fragments whose opacity reaches the cutoff at the fixed threshold, at
/// any opacity change across a pixel, and ramps over that change against a noise threshold.
#[test]
fn masked_coverage_ramps_over_one_pixel_around_the_cutoff_in_the_besl_vm() {
	let results = run_helper_test(
		r#"
		covered: fn (opacity: f32, cutoff: f32, opacity_width: f32, threshold: f32) -> f32 {
			if (masked_coverage(opacity, cutoff, opacity_width, threshold)) {
				return 1.0;
			}
			return 0.0;
		}

		main: fn () -> void {
			results.below = covered(0.49, 0.5, 0.2, 0.5);
			results.at = covered(0.5, 0.5, 0.2, 0.5);
			results.flat_below = covered(0.4999, 0.5, 0.0, 0.5);
			results.flat_at = covered(0.5, 0.5, 0.0, 0.5);
			// A quarter of the pixel's change above the cutoff puts the fragment at 0.75 on the ramp.
			results.ramp_low_noise = covered(0.55, 0.5, 0.2, 0.7);
			results.ramp_high_noise = covered(0.55, 0.5, 0.2, 0.8);
			// Past the ramp, any noise keeps or drops the fragment.
			results.above_ramp = covered(0.61, 0.5, 0.2, 1.0);
			results.below_ramp = covered(0.39, 0.5, 0.2, 0.0);
		}
		"#,
		&mut [],
		&[],
		members(
			"f32",
			&[
				"below",
				"at",
				"flat_below",
				"flat_at",
				"ramp_low_noise",
				"ramp_high_noise",
				"above_ramp",
				"below_ramp",
			],
		),
	);
	for (name, kept) in [
		("below", 0.0),
		("at", 1.0),
		("flat_below", 0.0),
		("flat_at", 1.0),
		("ramp_low_noise", 1.0),
		("ramp_high_noise", 0.0),
		("above_ramp", 1.0),
		("below_ramp", 0.0),
	] {
		assert_eq!(read_f32(&results, name), kept, "{name}");
	}
}

/// Verifies a masked material whose `opacity` reads what the masked passes lack fails to bake: the normal, because
/// they carry only the vertex UV, and the scene behind the surface, because they draw before it exists.
#[test]
fn coverage_shaders_reject_opacity_that_reads_unavailable_values() {
	let modules = embedded_modules();
	for (reads, expected) in [
		(r#"{ name: "read", node: "normal" }"#, "Normal"),
		(
			r#"{ name: "uv", node: "texcoord" }, { name: "read", node: "scenecolor", texcoord: "uv" }"#,
			"scene behind the surface",
		),
	] {
		let graph = graph(&format!(
			r#"{{ nodes: [
				{reads},
				{{ name: "first", node: "extract", in: "read", index: 0 }},
				{{ name: "surface", node: "surface", opacity: "first" }},
			] }}"#
		));
		let material = AssembledMaterial {
			graph: &graph,
			parameters: &[],
			identity: 0,
			static_values: &[],
			alpha_mode: resource_management::types::AlphaMode::Mask(0.5),
		};
		let arms = [AssembledArm {
			key: "1",
			material: &material,
		}];

		let Err(error) = material_generator().coverage_program(CoveragePass::Depth, &arms, &modules) else {
			panic!("a masked opacity that reads {reads} should fail to generate");
		};
		assert!(error.contains(expected), "{error}");
	}
}

/// Verifies `sceneposition` rebuilds the world position of the backdrop from its linear depth through the screen view
/// constants and the camera's inverse view, at the screen's middle and off it, and at a wide aspect ratio.
#[test]
fn backdrop_position_rebuilds_world_positions_in_the_besl_vm() {
	let executable = compile_with(
		r#"
		main: fn (input: StageInput, material_evaluation: MaterialEvaluation, scene: Scene) -> void {
			results.centre = backdrop_position(material_evaluation, scene.views.views[0].inverse_view, vec2f(0.5, 0.5));
			results.corner = backdrop_position(material_evaluation, scene.views.views[0].inverse_view, vec2f(0.75, 0.25));
		}
		"#,
		vec![
			parse_besl_function(BACKDROP_POSITION_SOURCE),
			results_binding(members("vec3f", &["centre", "corner"]), 0),
		],
	);
	// A vertical field of view of 90 degrees reaches one unit up per unit of depth, and an aspect ratio of two twice as
	// far across, so the projection's scales are 0.5 and 1. These are the constants `screen_view_data` builds from them
	// for a 4 by 2 pixel pyramid. The camera stands ten units along x.
	let mut screen_view = executable.buffer("half_resolution_view");
	screen_view.write("pixel_to_ray_mul", Value::Vec2F([1.0, -1.0])).unwrap();
	screen_view.write("pixel_to_ray_add", Value::Vec2F([-1.5, 0.5])).unwrap();
	screen_view.write("view_z_sign", Value::F32(1.0)).unwrap();
	let mut views = executable.buffer("views");
	views
		.write(
			Place::from(0).member("inverse_view"),
			Value::Mat4x3F([1.0, 0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0, 1.0, 10.0, 0.0, 0.0]),
		)
		.unwrap();
	let mut depth = Texture::from_texels(2, 2, &[[4.0, 0.0, 0.0, 1.0]; 4]);
	let mut results = executable.buffer("results");
	let mut descriptors = executable.bindings();
	descriptors.bind_buffer("views", &mut views);
	descriptors.bind_buffer("half_resolution_view", &mut screen_view);
	descriptors.bind_texture("backdrop_depth", &mut depth);
	descriptors.bind_buffer("results", &mut results);
	run_at(&executable, &mut descriptors, [0, 0]);

	for (name, expected) in [("centre", [10.0, 0.0, 4.0]), ("corner", [14.0, 2.0, 4.0])] {
		let Value::Vec3F(actual) = results.read(name).expect("backdrop position") else {
			panic!("Unexpected backdrop position type.");
		};
		assert!(
			actual
				.iter()
				.zip(expected)
				.all(|(actual, expected)| (actual - expected).abs() < 0.001),
			"Expected the {name} backdrop at {expected:?}, found {actual:?}. The most likely cause is a view ray built from the wrong field of view or screen axis."
		);
	}
}

/// Verifies only masked materials take arms in the coverage shaders, under the same key in both.
#[test]
fn coverage_shaders_keep_only_masked_materials() {
	use resource_management::{resource::storage_backend::QueryPredicate, types::AlphaMode};

	let generator = material_generator();
	let graph = graph(MASKED_GRAPH);
	let parameters = masked_parameters();
	let static_values = [vec![0.5]];
	let material = |alpha_mode| AssembledMaterial {
		graph: &graph,
		parameters: &parameters,
		identity: 3,
		static_values: &static_values,
		alpha_mode,
	};
	let key = |id, alpha_mode| {
		generator
			.assembled_key(id, &material(alpha_mode))
			.expect("a coverage shader ID")
	};

	for id in COVERAGE_SHADERS {
		assert_eq!(key(id, AlphaMode::Mask(0.25)), Some(coverage_arm_key(3, [0.5])));
		assert_eq!(key(id, AlphaMode::Opaque), None);
		assert_eq!(key(id, AlphaMode::Blend), None);
	}

	// The bake reads only the variants the query matches, so every alpha mode a shader keeps must pass its query, and a
	// coverage shader's query must leave opaque variants out of its inputs.
	let queried = |id: &str, alpha_mode: AlphaMode| {
		let query = generator
			.assembled_query(id, Query::new("Variant"))
			.expect("an assembled shader ID");
		let mode = Query::new("Variant").eq("alpha_mode", alpha_mode.query_value());
		query.predicates.iter().all(|predicate| match predicate {
			QueryPredicate::Eq { property, .. } => property != "alpha_mode" || mode.predicates.contains(predicate),
		})
	};
	for id in UBER_MATERIAL_SHADERS.into_iter().chain(COVERAGE_SHADERS) {
		for alpha_mode in [AlphaMode::Opaque, AlphaMode::Mask(0.25), AlphaMode::Blend] {
			if key(id, alpha_mode).is_some() {
				assert!(
					queried(id, alpha_mode),
					"{id} keeps {alpha_mode:?} variants its query leaves out"
				);
			}
		}
	}
	for id in COVERAGE_SHADERS {
		assert!(!queried(id, AlphaMode::Opaque), "{id} queries opaque variants");
	}
}

/// Builds the baking generator for a project that builds surfel GI in, which generates hit shaders.
fn hit_generator() -> VisibilityShaderGenerator {
	material_generator_with(VisibilityFeatures {
		surfel_gi: true,
		..Default::default()
	})
}

/// A project that leaves surfel GI out traces no rays, so its materials get no hit shaders.
#[test]
fn materials_get_hit_shaders_only_with_surfel_gi() {
	let modules = embedded_modules();
	let graph = graph(TEXTURED_GRAPH);
	let parameters = textured_parameters();
	let without = material_generator_with(VisibilityFeatures {
		surfel_gi: false,
		..Default::default()
	});

	assert!(
		without
			.generate_hit(&graph, &parameters, &modules)
			.expect("graph should generate")
			.is_none()
	);
	assert!(
		hit_generator()
			.generate_hit(&graph, &parameters, &modules)
			.expect("graph should generate")
			.is_some()
	);
}

/// Verifies a material's hit shader lowers to a closest hit in the running platform's shader language.
#[cfg(any(target_os = "macos", target_os = "linux"))]
#[compio::test]
async fn material_hit_shaders_lower_to_the_platform_shader_language() {
	let builtins = besl::Builtins::new();
	let modules = embedded_modules();
	use resource_management::shader::ShaderGenerationSettings;
	use resource_management::shader::besl::backends::platform::{PlatformShaderCompiler, PlatformToolchain};

	// Textures sampled through ray cones, at the mesh's coordinates and at computed ones, a tangent frame, static and
	// dynamic parameters, and emission.
	for (source, parameters) in [
		(TEXTURED_GRAPH, textured_parameters()),
		(WORLD_MAPPED_GRAPH, textured_parameters()),
		(BACKDROP_GRAPH, textured_parameters()),
		(DYNAMIC_GRAPH, dynamic_parameters()),
	] {
		let graph = graph(source);
		let shader = hit_generator()
			.generate_hit(&graph, &parameters, &modules)
			.expect("test graph should generate a hit shader")
			.expect("a project with surfel GI should build hit shaders");
		let mut root = besl::lex(&builtins, shader).expect("generated hit program should link");

		let settings = ShaderGenerationSettings::closest_hit().name("material_hit".to_string());

		PlatformShaderCompiler::new()
			.generate(&PlatformToolchain::new(), &settings, &mut root)
			.await
			.expect("generated hit program should compile for the platform shader language");
	}
}

/// Verifies cone PCF evaluates its receiver plane at each fetched shadow texel center.
#[test]
fn cone_shadow_receiver_plane_depth_gradient_executes_in_the_besl_vm() {
	let results = run_helper_test(
		r#"
		main: fn () -> void {
			let identity: mat4f = mat4f(
				vec4f(1.0, 0.0, 0.0, 0.0),
				vec4f(0.0, 1.0, 0.0, 0.0),
				vec4f(0.0, 0.0, 1.0, 0.0),
				vec4f(0.0, 0.0, 0.0, 1.0)
			);
			let surface_light_clip_position: vec4f = vec4f(0.1, 0.0 - 0.2, 0.5, 1.0);
			let surface_light_ndc_position: vec3f = vec3f(0.1, 0.0 - 0.2, 0.5);
			let receiver_plane_depth_gradient: vec2f = shadow_receiver_plane_depth_gradient(
				identity,
				surface_light_clip_position,
				surface_light_ndc_position,
				vec3f(0.2, 0.0, 0.3),
				vec3f(0.0, 0.0 - 0.4, 0.0 - 0.2)
			);
			results.gradient = receiver_plane_depth_gradient;
			results.corrected_depth = 0.5 + dot(
				receiver_plane_depth_gradient,
				vec2f(0.6, 0.8) - vec2f(0.55, 0.6)
			);
			results.degenerate = shadow_receiver_plane_depth_gradient(
				identity,
				surface_light_clip_position,
				surface_light_ndc_position,
				vec3f(0.0, 0.0, 0.0),
				vec3f(0.0, 0.0, 0.0)
			);
		}
		"#,
		&mut [],
		&[SHADOW_RECEIVER_PLANE_SOURCE],
		vec![
			Node::member("gradient", "vec2f"),
			Node::member("corrected_depth", "f32"),
			Node::member("degenerate", "vec2f"),
		],
	);

	let Value::Vec2F(gradient) = results.read("gradient").expect("receiver-plane gradient") else {
		panic!("Unexpected receiver-plane gradient type.");
	};
	assert!(
		(gradient[0] - 3.0).abs() <= 0.00001 && (gradient[1] + 1.0).abs() <= 0.00001,
		"Unexpected cone receiver-plane gradient: {gradient:?}. The most likely cause is incorrect projected-depth derivative math."
	);
	let corrected_depth = read_f32(&results, "corrected_depth");
	assert!(
		(corrected_depth - 0.45).abs() <= 0.00001,
		"Unexpected cone receiver depth at a shadow texel center: {corrected_depth}. The most likely cause is incorrect receiver-plane tap correction."
	);
	assert_eq!(
		results.read("degenerate").expect("degenerate receiver-plane gradient"),
		Value::Vec2F([0.0, 0.0]),
		"A degenerate shadow projection must retain the base depth bias."
	);
}

/// Verifies an orthographic sun projection preserves a receiver's depth slope under translation, rotation, and winding,
/// and caps the slope of a plane the light meets almost edge-on at a slope of 20.
#[test]
fn directional_shadow_receiver_gradient_preserves_orthographic_slopes_in_the_besl_vm() {
	let results = run_helper_test(
		r#"
		main: fn () -> void {
			let scaled: mat4f = mat4f(
				vec4f(2.0, 0.0, 0.0, 0.0),
				vec4f(0.0, 3.0, 0.0, 0.0),
				vec4f(0.0, 0.0, 0.5, 0.0),
				vec4f(10.0, -7.0, 0.3, 1.0)
			);
			let rotated: mat4f = mat4f(
				vec4f(0.0, -1.0, 0.25, 0.0),
				vec4f(1.0, 0.0, 0.5, 0.0),
				vec4f(0.0, 0.0, 0.125, 0.0),
				vec4f(-3.0, 4.0, 0.2, 1.0)
			);
			let dx: vec3f = vec3f(1.0, 0.0, 0.2);
			let dy: vec3f = vec3f(0.0, 1.0, -0.3);
			results.scaled = directional_shadow_receiver_gradient(scaled, dx, dy);
			results.rotated = directional_shadow_receiver_gradient(rotated, dx, dy);
			results.reversed = directional_shadow_receiver_gradient(rotated, dy, dx);
			results.degenerate = directional_shadow_receiver_gradient(rotated, dx, dx);
			results.thin = directional_shadow_receiver_gradient(scaled, dx, vec3f(1.0, 0.0000000001, 0.2));
			// The plane through dx and the light direction, z, is edge-on to the light, so its slope is unbounded. The
			// scaled cascade spans 0.5 stored depth and 2 normalized device units per meter, so a slope of 20 is
			// 40 * 0.5 / 2 = 10 per unit of uv.
			results.edge_on = directional_shadow_receiver_gradient(scaled, dx, vec3f(0.0, 0.0, 1.0));
		}
		"#,
		&mut [],
		&[directional_shadow_function("directional_shadow_receiver_gradient")],
		["scaled", "rotated", "reversed", "degenerate", "thin", "edge_on"]
			.map(|name| Node::member(name, "vec2f"))
			.to_vec(),
	);
	for (name, expected) in [
		("scaled", [0.1, 0.1]),
		("rotated", [0.925, 0.55]),
		("reversed", [0.925, 0.55]),
		("degenerate", [0.0, 0.0]),
		("thin", [0.1, 0.0]),
		("edge_on", [0.0, -10.0]),
	] {
		let Value::Vec2F(actual) = results.read(name).expect("directional receiver gradient") else {
			panic!(
				"Unexpected directional receiver gradient type. The fixture expects a two-component slope. Check the helper's result type."
			);
		};
		assert!(
			actual
				.into_iter()
				.zip(expected)
				.all(|(actual, expected)| (actual - expected).abs() < 0.00001),
			"Directional receiver {name} has slope {actual:?}, expected {expected:?}. The projection may have changed the receiver plane. Check the shadow UV and stored-depth derivatives."
		);
	}
}

/// Verifies the directional penumbra filter at its sharpest, a two-texel tent, turns a hard shadow-map edge into a smooth
/// ramp, keeps reverse-Z comparison, and compares a sloped receiver on its own plane so it does not shadow itself; and
/// that at its widest, a four-texel tent, a receiver on the edge stays half lit.
#[test]
fn directional_shadow_penumbra_ramps_across_an_edge_in_the_besl_vm() {
	// Texels from column four on hold a blocker at depth 0.9, closer to the light than a receiver at 0.8 under
	// reverse-Z. The others hold 0.2, farther than it.
	let mut shadow_map = column_shadow_map(8, |x| if x >= 4 { 0.9 } else { 0.2 });
	// A surface sloped toward the light along x stores its depth at each texel center.
	let mut sloped_map = column_shadow_map(8, |x| 0.5 + 0.01 * (x as f32 + 0.5));
	let results = run_helper_test(
		r#"
		main: fn () -> void {
			let flat: vec2f = vec2f(0.0, 0.0);
			let extent: vec2u = vec2u(8, 8);
			// Texels from column four on hold a blocker. A radius under two filters at two.
			results.clear = sample_directional_shadow_penumbra(shadow_map, vec2f(2.0, 4.0) / 8.0, 0.8, flat, u32(0), extent, 0.0);
			results.quarter_covered = sample_directional_shadow_penumbra(shadow_map, vec2f(3.5, 4.0) / 8.0, 0.8, flat, u32(0), extent, 2.0);
			results.on_edge = sample_directional_shadow_penumbra(shadow_map, vec2f(4.0, 4.0) / 8.0, 0.8, flat, u32(0), extent, 2.0);
			results.covered = sample_directional_shadow_penumbra(shadow_map, vec2f(6.0, 4.0) / 8.0, 0.8, flat, u32(0), extent, 2.0);
			results.wide_on_edge = sample_directional_shadow_penumbra(shadow_map, vec2f(4.0, 4.0) / 8.0, 0.8, flat, u32(0), extent, 4.0);
			// The receiver lies 0.0001 in front of the stored slope, which rises 0.01 per texel, 0.08 per unit of uv.
			results.sloped_receiver = sample_directional_shadow_penumbra(sloped_map, vec2f(3.2, 3.5) / 8.0, 0.5321, vec2f(0.08, 0.0), u32(0), extent, 2.0);
		}
		"#,
		&mut [
			("shadow_map", Node::combined_array_image_sampler(), &mut shadow_map),
			("sloped_map", Node::combined_array_image_sampler(), &mut sloped_map),
		],
		&[directional_shadow_function("sample_directional_shadow_penumbra")],
		members(
			"f32",
			&[
				"clear",
				"quarter_covered",
				"on_edge",
				"covered",
				"wide_on_edge",
				"sloped_receiver",
			],
		),
	);

	assert_f32_results(
		&results,
		&[
			("clear", 1.0),
			("quarter_covered", 0.75),
			("on_edge", 0.5),
			("covered", 0.0),
			("wide_on_edge", 0.5),
			("sloped_receiver", 1.0),
		],
		"The most likely cause is incorrect tent weights or texel addressing.",
	);
}

/// Verifies the cone tent filters with a two-texel tent: a hard shadow-map edge becomes a
/// smooth ramp, a sloped receiver compares on its own plane so it does not shadow itself, texels off the map are lit, and
/// so are texels where the receiver plane lies past the far plane.
#[test]
fn cone_shadow_tent_ramps_across_an_edge_in_the_besl_vm() {
	// Texels from column four on hold a blocker at depth 0.9, closer to the light than a receiver at 0.8 under reverse-Z.
	let mut shadow_map = column_shadow_map(8, |x| if x >= 4 { 0.9 } else { 0.2 });
	let mut sloped_map = column_shadow_map(8, |x| 0.5 + 0.01 * (x as f32 + 0.5));
	let mut blocked_map = column_shadow_map(8, |_| 0.9);
	let results = run_helper_test(
		r#"
		main: fn () -> void {
			let flat: vec2f = vec2f(0.0, 0.0);
			let extent: vec2u = vec2u(8, 8);
			results.clear = sample_cone_shadow_tent(shadow_map, vec2f(2.0, 4.0) / 8.0, 0.8, flat, u32(0), extent);
			results.quarter_covered = sample_cone_shadow_tent(shadow_map, vec2f(3.5, 4.0) / 8.0, 0.8, flat, u32(0), extent);
			results.on_edge = sample_cone_shadow_tent(shadow_map, vec2f(4.0, 4.0) / 8.0, 0.8, flat, u32(0), extent);
			results.covered = sample_cone_shadow_tent(shadow_map, vec2f(6.0, 4.0) / 8.0, 0.8, flat, u32(0), extent);
			// The receiver lies 0.0001 in front of the stored slope, which rises 0.01 per texel, 0.08 per unit of uv.
			results.sloped_receiver = sample_cone_shadow_tent(sloped_map, vec2f(3.2, 3.5) / 8.0, 0.5321, vec2f(0.08, 0.0), u32(0), extent);
			// One quarter of this footprint's weight falls past the map's right edge.
			results.past_border = sample_cone_shadow_tent(shadow_map, vec2f(7.5, 4.0) / 8.0, 0.8, flat, u32(0), extent);
			// The receiver plane falls 0.125 per texel to the right, so it passes the far plane, zero, between the two
			// middle columns of the footprint, whose right half then counts as lit.
			results.past_far_plane = sample_cone_shadow_tent(blocked_map, vec2f(4.0, 4.0) / 8.0, 0.01, vec2f(-1.0, 0.0), u32(0), extent);
		}
		"#,
		&mut [
			("shadow_map", Node::combined_array_image_sampler(), &mut shadow_map),
			("sloped_map", Node::combined_array_image_sampler(), &mut sloped_map),
			("blocked_map", Node::combined_array_image_sampler(), &mut blocked_map),
		],
		&[
			CONE_SHADOW_TENT_TEXEL_SOURCE,
			CONE_SHADOW_ROW_DEPTHS_SOURCE,
			CONE_SHADOW_TENT_SOURCE,
		],
		members(
			"f32",
			&[
				"clear",
				"quarter_covered",
				"on_edge",
				"covered",
				"sloped_receiver",
				"past_border",
				"past_far_plane",
			],
		),
	);

	assert_f32_results(
		&results,
		&[
			("clear", 1.0),
			("quarter_covered", 0.75),
			("on_edge", 0.5),
			("covered", 0.0),
			("sloped_receiver", 1.0),
			("past_border", 0.25),
			("past_far_plane", 0.5),
		],
		"The most likely cause is incorrect texel order, tent weights, or texel bounds.",
	);
}

/// Returns the source of the function `name` of the cascade filter, which the sun visibility resolve and blended
/// surfaces share, from its module.
fn directional_shadow_function(name: &str) -> &'static str {
	const MODULE: &str = include_str!(concat!(
		env!("CARGO_MANIFEST_DIR"),
		"/assets/rendering/visibility/layouts/directional_shadows.besl"
	));
	let start = MODULE
		.find(&format!("\n{name}: fn ("))
		.expect("The cascade filter's module declares no such function. The most likely cause is a renamed function.")
		+ 1;
	let end = MODULE[start..]
		.find("\n}\n")
		.expect("The function has no closing brace on a line of its own.")
		+ start
		+ 3;
	&MODULE[start..end]
}

/// Returns a square one-layer shadow map, `size` texels wide, whose texels in column `x` hold the stored depth
/// `depth(x)`.
fn column_shadow_map(size: u32, depth: impl Fn(u32) -> f32) -> Texture {
	let mut shadow_map = Texture::new_3d(size, size, 1).expect("shadow map fixture");
	for y in 0..size {
		for x in 0..size {
			shadow_map
				.write_3d([x, y, 0], [depth(x), 0.0, 0.0, 1.0])
				.expect("shadow map fixture");
		}
	}
	shadow_map
}

/// Asserts that each named `f32` result matches its expected value.
fn assert_f32_results(results: &besl::vm::Buffer, expected: &[(&str, f32)], likely_cause: &str) {
	for &(name, expected) in expected {
		let actual = read_f32(results, name);
		assert!(
			(actual - expected).abs() <= 0.00001,
			"Unexpected result for {name}: {actual}, expected {expected}. {likely_cause}"
		);
	}
}

/// Verifies the directional penumbra widens with its radius and stays sharp at contact: a receiver two texels from a
/// shadow edge is fully lit under the sharpest tent, partly shadowed under wider ones, and most under the widest, which a
/// larger radius doesn't pass. A receiver on the edge stays half lit at any radius.
#[test]
fn directional_shadow_penumbra_widens_with_its_radius_in_the_besl_vm() {
	// Texels from column 16 on hold a blocker in front of a receiver at 0.8.
	let mut shadow_map = column_shadow_map(32, |x| if x >= 16 { 0.9 } else { 0.2 });
	let results = run_helper_test(
		r#"
		main: fn () -> void {
			let flat: vec2f = vec2f(0.0, 0.0);
			let near_edge: vec2f = vec2f(14.0 / 32.0, 0.5);
			let extent: vec2u = vec2u(32, 32);
			results.contact = sample_directional_shadow_penumbra(shadow_map, near_edge, 0.8, flat, u32(0), extent, 0.0);
			results.between = sample_directional_shadow_penumbra(shadow_map, near_edge, 0.8, flat, u32(0), extent, 3.0);
			results.wide = sample_directional_shadow_penumbra(shadow_map, near_edge, 0.8, flat, u32(0), extent, 4.0);
			results.widest = sample_directional_shadow_penumbra(shadow_map, near_edge, 0.8, flat, u32(0), extent, 8.0);
			results.past_reach = sample_directional_shadow_penumbra(shadow_map, near_edge, 0.8, flat, u32(0), extent, 12.0);
			results.on_edge = sample_directional_shadow_penumbra(shadow_map, vec2f(0.5, 0.5), 0.8, flat, u32(0), extent, 3.0);
		}
		"#,
		&mut [("shadow_map", Node::combined_array_image_sampler(), &mut shadow_map)],
		&[directional_shadow_function("sample_directional_shadow_penumbra")],
		members("f32", &["contact", "between", "wide", "widest", "past_reach", "on_edge"]),
	);

	// Columns 10 through 17 lie under the radii of three and four, their centers 3.5 to -3.5 texels from the receiver,
	// and the blocked columns 16 and 17 lie 2.5 and 3.5 past it. A radius of three weighs the columns 0, 0.5, 1.5, 2.5,
	// 2.5, 1.5, 0.5, and 0, and a radius of four one more each. A radius of eight reads columns 6 through 21, weighing
	// them 0.5 to 7.5 and back, 64 in all, and the blocked columns 16 through 21 weigh 5.5 down to 0.5, 18 in all.
	assert_f32_results(
		&results,
		&[
			("contact", 1.0),
			("between", 1.0 - 0.5 / 9.0),
			("wide", 1.0 - 2.0 / 16.0),
			("widest", 1.0 - 18.0 / 64.0),
			("past_reach", 1.0 - 18.0 / 64.0),
			("on_edge", 0.5),
		],
		"The most likely cause is incorrect tent weights or their normalization.",
	);
}

/// Verifies the widest directional penumbra follows a shallow occluder edge instead of the map's staircase of it: along
/// a straight edge that climbs one texel every eight, which the map holds as steps eight texels long, the filtered
/// shadow stays within 0.04 of half lit. A tent that reads one texel in every four or sixteen strays by about 0.2, and
/// draws the edge as a staircase of soft blocks.
#[test]
fn directional_shadow_penumbra_follows_a_shallow_edge_in_the_besl_vm() {
	const SIZE: u32 = 32;
	// The edge's height at column center x is 12 + x / 8. A texel whose center lies below it holds a blocker.
	let edge = |x: f32| 12.0 + x / 8.0;
	let mut shadow_map = Texture::new_3d(SIZE, SIZE, 1).expect("shadow map fixture");
	for y in 0..SIZE {
		for x in 0..SIZE {
			let depth = if (y as f32 + 0.5) < edge(x as f32 + 0.5) { 0.9 } else { 0.2 };
			shadow_map
				.write_3d([x, y, 0], [depth, 0.0, 0.0, 1.0])
				.expect("shadow map fixture");
		}
	}
	let results = run_helper_test(
		r#"
		main: fn () -> void {
			let flat: vec2f = vec2f(0.0, 0.0);
			let extent: vec2u = vec2u(32, 32);
			let deviation: f32 = 0.0;
			// Receivers on the true edge, an eighth of a texel apart over twelve texels.
			for (let step: u32 = 0; step < 96; step = step + 1) {
				let x: f32 = 10.0 + f32(step) * 0.125;
				let receiver: vec2f = vec2f(x, 12.0 + x / 8.0) / 32.0;
				let lit: f32 = sample_directional_shadow_penumbra(shadow_map, receiver, 0.8, flat, u32(0), extent, 4.0);
				deviation = max(deviation, abs(lit - 0.5));
			}
			results.deviation = deviation;
		}
		"#,
		&mut [("shadow_map", Node::combined_array_image_sampler(), &mut shadow_map)],
		&[directional_shadow_function("sample_directional_shadow_penumbra")],
		members("f32", &["deviation"]),
	);

	let deviation = read_f32(&results, "deviation");
	assert!(
		deviation <= 0.04,
		"The penumbra strayed {deviation} from half lit along a straight edge. The most likely cause is a filter that skips texels under its tent."
	);
}

/// Verifies the directional cascade helpers:
///
/// - Cascade scales come from the cascade's orthographic projection: a projection whose normalized device x spans 20
///   meters and whose stored depth spans 100 meters gives 102.4 texels per meter on a 2048-texel map and 0.01 units of
///   stored depth per meter.
/// - Directional shadows pick the first cascade, from the receiver's own, in which a distance fits a texel limit: they
///   stay in the receiver's cascade when it fits, move to a coarser one when it does not, never go past the last allowed
///   cascade, and never go back to a finer one than the receiver's.
/// - A cascade holds a receiver only while the receiver is at least eight texels, the filter's reach, inside its square:
///   that 20-meter square holds receivers up to 9.92 meters from its center. The receiver must also lie inside the
///   cascade's depth range, from 100 meters toward the light to 0 meters.
#[test]
fn directional_shadow_cascades_scale_fit_and_hold_receivers_in_the_besl_vm() {
	// Declared after the helper it calls, which a declaration can only use once it is declared.
	const HOLDS: &str = "holds: fn (projection: mat4f, position: vec3f) -> u32 {
		if (directional_shadow_cascade_holds(projection, position, 2048.0)) {
			return 1;
		}
		return 0;
	}";
	let results = run_helper_test(
		r#"
		main: fn () -> void {
			let projection: mat4f = mat4f(
				vec4f(0.1, 0.0, 0.0, 0.0),
				vec4f(0.0, 0.1, 0.0, 0.0),
				vec4f(0.0, 0.0, 0.01, 0.0),
				vec4f(0.0, 0.0, 0.0, 1.0)
			);
			results.texels_per_meter = directional_shadow_texels_per_meter(projection, 2048.0);
			results.depth_per_meter = directional_shadow_depth_per_meter(projection);
			// Cascades span 500, 200, 70, and 15 texels per meter.
			let scales: vec4f = vec4f(500.0, 200.0, 70.0, 15.0);
			results.fits_own = directional_shadow_fitting_cascade(u32(0), u32(3), 0.01, scales, 8.0);
			results.moves_coarser = directional_shadow_fitting_cascade(u32(0), u32(3), 0.1, scales, 8.0);
			results.stops_at_last = directional_shadow_fitting_cascade(u32(0), u32(1), 0.1, scales, 8.0);
			results.keeps_receiver_cascade = directional_shadow_fitting_cascade(u32(2), u32(3), 0.001, scales, 8.0);
			results.inside = holds(projection, vec3f(9.9, 0.0 - 9.9, 3.0));
			results.past_x = holds(projection, vec3f(9.95, 0.0, 3.0));
			results.past_y = holds(projection, vec3f(0.0, 0.0 - 9.95, 3.0));
			results.past_far_side = holds(projection, vec3f(0.0, 0.0, 0.0 - 0.1));
			results.past_near_side = holds(projection, vec3f(0.0, 0.0, 100.1));
		}
		"#,
		&mut [],
		&[
			"directional_shadow_texels_per_meter",
			"directional_shadow_depth_per_meter",
			"directional_shadow_cascade_scale",
			"directional_shadow_fitting_cascade",
			"directional_shadow_cascade_holds",
		]
		.map(directional_shadow_function)
		.into_iter()
		.chain([HOLDS])
		.collect::<Vec<_>>(),
		members("f32", &["texels_per_meter", "depth_per_meter"])
			.into_iter()
			.chain(members(
				"u32",
				&[
					"fits_own",
					"moves_coarser",
					"stops_at_last",
					"keeps_receiver_cascade",
					"inside",
					"past_x",
					"past_y",
					"past_far_side",
					"past_near_side",
				],
			))
			.collect(),
	);
	let texels_per_meter = read_f32(&results, "texels_per_meter");
	let depth_per_meter = read_f32(&results, "depth_per_meter");
	assert!(
		(texels_per_meter - 102.4).abs() <= 0.001 && (depth_per_meter - 0.01).abs() <= 0.000001,
		"Unexpected cascade scales: {texels_per_meter} texels and {depth_per_meter} depth per meter. The most likely cause is reading a column instead of a row of the cascade projection."
	);
	for (name, expected) in [
		("fits_own", 0),
		// A tenth of a meter spans 50, 20, then 7 texels.
		("moves_coarser", 2),
		("stops_at_last", 1),
		("keeps_receiver_cascade", 2),
		("inside", 1),
		("past_x", 0),
		("past_y", 0),
		("past_far_side", 0),
		("past_near_side", 0),
	] {
		assert_eq!(
			results.read(name).expect("cascade result"),
			Value::U32(expected),
			"Unexpected cascade result for {name}. The most likely cause is comparing against the wrong cascade's scale, \
			 a margin other than eight texels, or a depth range left unchecked."
		);
	}
}

/// Verifies an evaluation pipeline is specialized for its phase, the project's tile threshold, and its static values,
/// each at its reserved ID, and a closest-hit shader for its static values alone, at the same IDs.
#[test]
fn evaluation_specializations_hold_the_phase_the_tile_threshold_and_the_static_values() {
	let values: [Option<&[f32]>; 3] = [Some(&[0.5]), None, Some(&[1.0, 2.0, 3.0])];
	let variables = [
		SpecializationConstant {
			id: material_variable_specialization_id(0),
			value: SpecializationValue::F32(0.5f32.to_bits()),
		},
		SpecializationConstant {
			id: material_variable_specialization_id(2),
			value: SpecializationValue::Vec3f([1.0f32, 2.0, 3.0].map(f32::to_bits)),
		},
	];

	assert_eq!(hit_specializations(&values), variables);
	assert_eq!(
		evaluation_specializations(AlphaMode::Blend, 64, &values),
		[
			SpecializationConstant {
				id: TRANSPARENT_SPECIALIZATION_ID,
				value: SpecializationValue::Bool(true),
			},
			SpecializationConstant {
				id: TILE_THRESHOLD_SPECIALIZATION_ID,
				value: SpecializationValue::U32(64),
			},
		]
		.into_iter()
		.chain(variables)
		.collect::<Vec<_>>()
	);
}

/// Declares the `tile_threshold` specialization constant the list source reads, as the generator declares it.
fn tile_threshold_specialization() -> Node<'static> {
	Node::specialization("tile_threshold", "u32", TILE_THRESHOLD_SPECIALIZATION_ID)
}

/// Compiles `program` for the VM with its list source specialized for tile threshold `threshold`.
fn compile_at_tile_threshold(program: &besl::Program, threshold: u32) -> besl::vm::ExecutableProgram {
	let mut specializations = besl::vm::SpecializationValues::new();
	specializations.set("tile_threshold", Value::U32(threshold));
	besl::vm::ExecutableProgram::compile_with_specializations(program, &specializations)
		.expect("The list source failed to compile for the BESL VM.")
}

/// Verifies the list source of a tile list shades each pixel of its slot exactly once, and no pixel of another slot, in
/// whichever order the workgroups run. At the default threshold a pixel comes through its tile or through the claim of
/// an idle thread: one another slot's pixel left idle, one past the last tile, or one of a workgroup after the tiles. At
/// 64, every pixel of a listed tile is the slot's, and the threads after the tiles' take the pixels in order.
#[test]
fn tile_list_threads_shade_each_pixel_of_their_slot_once_in_the_besl_vm() {
	// A 24 x 16 image of six tiles, three across. Mesh 0 is in slot 0, the slot the dispatch shades, and mesh 1 in slot 1.
	const WIDTH: u32 = 24;
	const HEIGHT: u32 = 16;
	let builtins = besl::Builtins::new();
	let modules = embedded_modules();
	let mut statements = Vec::new();
	let mut list = parse_besl_function(MATERIAL_EVALUATION_LIST_SOURCE);
	let besl::parser::Nodes::Function { statements: body, .. } = list.node_mut() else {
		unreachable!()
	};
	statements.append(body);
	let mut output = parse_besl_function(
		r#"result: fn () -> void {
			atomic_add(results.shaded[pixel_coordinates.y * 24 + pixel_coordinates.x], 1);
		}"#,
	);
	let besl::parser::Nodes::Function { statements: output, .. } = output.node_mut() else {
		unreachable!()
	};
	statements.append(output);
	let main = Node::function("main", vec![Node::parameter("input", "StageInput")], "void", statements);
	let mut root = layered_program(
		main,
		&MATERIAL_EVALUATION_LAYERS,
		&MATERIAL_EVALUATION_MODULES,
		modules.get(&MATERIAL_EVALUATION_MODULES),
	)
	.unwrap();
	root.add(
		common_shader_module()
			.into_iter()
			.chain(visibility_shader_module(false))
			.collect(),
	);
	// The counts are atomic, so the results buffer is read-write.
	root.add(vec![Node::binding("results", Node::buffer(vec![Node::member("shaded", "atomicu32[384]")]), 0, true, true)]);
	root.add(vec![tile_threshold_specialization()]);
	let mut program = besl::lex(&builtins, root).expect("tile list source links");
	let main = program.get_main().unwrap();
	besl::optimization::optimize(&mut program, &main);
	let default_threshold = u32::from(super::super::features::DEFAULT_TILE_THRESHOLD);
	let executables = [default_threshold, 64].map(|threshold| compile_at_tile_threshold(&program, threshold));

	// Whether slot 0 covers the first `count` pixels of its tile, along its rows.
	let first = |x: u32, y: u32, count: u32| x % 8 + y % 8 * 8 < count;
	// At the default threshold, slot 0 covers 40 pixels of tile (0, 0), which it lists as a tile that leaves 24 threads
	// idle; slot 1 covers the rest of that tile. The other 64 threads of the workgroup have no tile, so 88 threads claim.
	// Slot 0 also covers the first pixels of each other tile, which it lists one by one: 155 pixels, more than the
	// claiming threads, so a second workgroup claims the rest, then 15. Slot 1 covers the rest of tile (1, 0); no surface
	// covers the rest of the others.
	let partial = |tile_pixels: u32| {
		move |x: u32, y: u32| match (x / 8, y / 8) {
			(0, 0) => Some(u32::from(y >= 5)),
			_ if first(x, y, tile_pixels) => Some(0),
			(1, 0) => Some(1),
			_ => None,
		}
	};
	// At 64, slot 0 covers tiles (0, 0), (1, 0), and (0, 1) whole, which it lists; the last tile workgroup has no second
	// tile. It also covers the first pixels of the other three tiles: 90 pixels, more than that empty half, so a third
	// workgroup takes the rest, then 30. Slot 1 covers the rest of tile (2, 0).
	let whole = |tile_pixels: u32| {
		move |x: u32, y: u32| match (x / 8, y / 8) {
			(0, 0) | (1, 0) | (0, 1) => Some(0),
			_ if first(x, y, tile_pixels) => Some(0),
			(2, 0) => Some(1),
			_ => None,
		}
	};
	let cases: [(usize, Vec<[u32; 2]>, Box<dyn Fn(u32, u32) -> Option<u32>>, u32, bool); 6] = [
		(0, vec![[0, 0]], Box::new(partial(31)), 2, false),
		(0, vec![[0, 0]], Box::new(partial(31)), 2, true),
		(0, vec![[0, 0]], Box::new(partial(3)), 1, false),
		(1, vec![[0, 0], [1, 0], [0, 1]], Box::new(whole(30)), 3, false),
		(1, vec![[0, 0], [1, 0], [0, 1]], Box::new(whole(30)), 3, true),
		(1, vec![[0, 0], [1, 0], [0, 1]], Box::new(whole(10)), 2, false),
	];
	for (threshold_index, listed_tiles, slot_of, groups, reversed) in cases {
		let executable = &executables[threshold_index];
		let mut instances = Texture::new(WIDTH, HEIGHT).unwrap();
		let mut triangles = Texture::new(WIDTH, HEIGHT).unwrap();
		let mut listed_pixels = Vec::new();
		let mut idle_threads = 0;
		for y in 0..HEIGHT {
			for x in 0..WIDTH {
				let slot = slot_of(x, y);
				instances.write_u32([x, y], slot.unwrap_or(u32::MAX)).unwrap();
				triangles.write_u32([x, y], 0).unwrap();
				if listed_tiles.contains(&[x / 8, y / 8]) {
					idle_threads += u32::from(slot != Some(0));
				} else if slot == Some(0) {
					listed_pixels.push([x as u16 + 1, y as u16 + 1]);
				}
			}
		}
		let tiles = listed_tiles.len() as u32;
		let pixels = listed_pixels.len() as u32;
		// The dispatch `material-offset.besl` writes for these counts.
		let tile_groups = tiles.div_ceil(2);
		let spare_threads = idle_threads + tile_groups * 128 - tiles * 64;
		assert_eq!(
			tile_groups + pixels.saturating_sub(spare_threads).div_ceil(128),
			groups,
			"The fixture doesn't dispatch the workgroups the case names."
		);

		// Slot 0's list starts at entry 3: its tiles, then its other pixels.
		let mut counts = executable.buffer("material_count");
		let mut offsets = executable.buffer("material_offset");
		let mut mapping = executable.buffer("pixel_mapping");
		let mut claims = executable.buffer("material_claims");
		let mut meshes = executable.array_buffer("meshes", 2);
		let mut evaluations = executable.buffer("material_evaluations");
		for (member, value) in [("material_tiles", tiles), ("material_pixels", pixels), ("material_idle_threads", idle_threads)] {
			counts.write(Place::from(member).at(0), Value::U32(value)).unwrap();
		}
		offsets.write(0, Value::U32(3)).unwrap();
		for (entry, [x, y]) in listed_tiles.iter().enumerate() {
			mapping.write(3 + entry, Value::Vec2U16([*x as u16 + 1, *y as u16 + 1])).unwrap();
		}
		for (entry, pixel) in listed_pixels.iter().enumerate() {
			mapping.write(3 + tiles as usize + entry, Value::Vec2U16(*pixel)).unwrap();
		}
		for mesh in [0, 1] {
			meshes.write(Place::from(mesh).member("material"), Value::U32(mesh as u32)).unwrap();
			evaluations.write(mesh, Value::U32(mesh as u32)).unwrap();
		}
		let mut push_constant = executable.push_constant_buffer();
		let mut results = executable.buffer("results");

		let order: Vec<u32> = if reversed { (0..groups).rev().collect() } else { (0..groups).collect() };
		for group in order {
			let mut descriptors = executable.bindings();
			descriptors.bind_buffer("material_count", &mut counts);
			descriptors.bind_buffer("material_offset", &mut offsets);
			descriptors.bind_buffer("pixel_mapping", &mut mapping);
			descriptors.bind_buffer("material_claims", &mut claims);
			descriptors.bind_buffer("meshes", &mut meshes);
			descriptors.bind_buffer("material_evaluations", &mut evaluations);
			descriptors.bind_image("primitive_index", &mut triangles);
			descriptors.bind_image("instance_index", &mut instances);
			descriptors.bind_push_constant(&mut push_constant);
			descriptors.bind_buffer("results", &mut results);
			let lanes: [besl::vm::Lane; 128] = std::array::from_fn(|lane| besl::vm::Lane {
				thread_idx: lane as u32,
				thread_id: [group * 128 + lane as u32, 0],
				..besl::vm::Lane::default()
			});
			executable
				.run_workgroup(&mut descriptors, &crate::rendering::shader_vm_test::config(), &lanes)
				.expect("The tile list source failed in the BESL VM. The most likely cause is a subgroup collective that not every lane reaches.");
		}

		for y in 0..HEIGHT {
			for x in 0..WIDTH {
				let shaded = results
					.read_as::<u32>(Place::from("shaded").at((y * WIDTH + x) as usize))
					.unwrap();
				let expected = u32::from(slot_of(x, y) == Some(0));
				assert_eq!(
					shaded, expected,
					"Pixel ({x}, {y}) was shaded {shaded} times ({tiles} tiles, {pixels} pixels, reversed {reversed}). The most likely cause is a claim past the slot's pixels, or a dispatch with fewer idle threads than pixels."
				);
			}
		}
	}
}

/// Reconstructs a visible triangle whose smooth normals point sideways: reflection visibility must still use its plane.
#[test]
fn material_reflection_surface_normal_follows_the_triangle_in_the_besl_vm() {
	let builtins = besl::Builtins::new();
	let modules = embedded_modules();
	use crate::rendering::shader_vm_test::IDENTITY_MATRIX;
	let mut statements = material_evaluation_prefix_statements(MaterialReconstructionFeatures::default());
	for source in [
		MATERIAL_EVALUATION_DEFAULTS_SOURCE,
		MATERIAL_EVALUATION_GEOMETRY_NORMAL_SOURCE,
	] {
		let mut function = parse_besl_function(source);
		let besl::parser::Nodes::Function { statements: body, .. } = function.node_mut() else {
			unreachable!()
		};
		statements.append(body);
	}
	let mut output = parse_besl_function(
		r#"result: fn () -> void {
			results.surface = geometric_normal;
			results.shading = vec3f(normal);
			results.into_surface = dot(geometric_normal, vec3f(0.0, 0.0, 1.0));
		}"#,
	);
	let besl::parser::Nodes::Function { statements: output, .. } = output.node_mut() else {
		unreachable!()
	};
	statements.append(output);
	let main = Node::function("main", vec![Node::parameter("input", "StageInput")], "void", statements);
	let mut root = layered_program(
		main,
		&MATERIAL_EVALUATION_LAYERS,
		&MATERIAL_EVALUATION_MODULES,
		modules.get(&MATERIAL_EVALUATION_MODULES),
	)
	.unwrap();
	root.add(
		common_shader_module()
			.into_iter()
			.chain(visibility_shader_module(false))
			.collect(),
	);
	root.add(vec![
		results_binding(
			vec![
				Node::member("surface", "vec3f"),
				Node::member("shading", "vec3f"),
				Node::member("into_surface", "f32"),
			],
			0,
		),
	]);
	// The fixture's pixel comes from a pixel list.
	root.add(vec![tile_threshold_specialization()]);
	let mut program = besl::lex(&builtins, root).expect("material reconstruction links");
	let main = program.get_main().unwrap();
	besl::optimization::optimize(&mut program, &main);
	let executable = compile_at_tile_threshold(&program, super::super::features::PIXEL_LISTS_THRESHOLD);
	let names = [
		"views",
		"meshes",
		"vertex_positions",
		"vertex_normals",
		"vertex_indices",
		"primitive_indices",
		"meshlets",
		"material_count",
		"material_offset",
		"pixel_mapping",
		"mesh_levels",
		// Every material of the fixture is in slot 0, the slot the dispatch shades.
		"material_evaluations",
	];
	// The triangle supplies three entries in each runtime-sized vertex/index stream.
	let mut inputs: Vec<_> = names
		.iter()
		.enumerate()
		.map(|(index, name)| match index {
			2..=5 => executable.array_buffer(*name, 3),
			_ => executable.buffer(*name),
		})
		.collect();
	let affine_identity = Value::Mat4x3F([1.0, 0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0]);
	inputs[0]
		.write(Place::from(0).member("view_projection"), Value::Mat4F(IDENTITY_MATRIX))
		.unwrap();
	inputs[0]
		.write(Place::from(0).member("inverse_view"), affine_identity.clone())
		.unwrap();
	inputs[1].write(Place::from(0).member("model"), affine_identity).unwrap();
	for (index, position) in [[-1.0, -1.0, 2.0], [1.0, -1.0, 2.0], [0.0, 1.0, 2.0]].into_iter().enumerate() {
		inputs[2].write(index, Value::Vec3F(position)).unwrap();
		inputs[3].write(index, Value::Vec2U16([65535, 32768])).unwrap();
		inputs[4].write(index, Value::U16(index as u16)).unwrap();
	}
	inputs[7].write(Place::from("material_pixels").at(0), Value::U32(1)).unwrap();
	inputs[9].write(0, Value::Vec2U16([1, 1])).unwrap();
	let mut triangles = Texture::new(1, 1).unwrap();
	let mut instances = Texture::new(1, 1).unwrap();
	let mut push_constant = executable.push_constant_buffer();
	let mut results = executable.buffer("results");
	// Reversing the winding must not move the ray origin into a visible double-sided surface.
	let double_sided = super::super::shader_data::MESH_FLAG_DOUBLE_SIDED;
	for (flags, indices) in [(0, [0, 1, 2]), (double_sided, [0, 1, 2]), (double_sided, [0, 2, 1])] {
		inputs[1].write(Place::from(0).member("level"), Value::U32(flags)).unwrap();
		for (index, vertex) in indices.into_iter().enumerate() {
			inputs[5].write(index, Value::U8(vertex)).unwrap();
		}
		let mut descriptors = executable.bindings();
		for (name, input) in names.into_iter().zip(&mut inputs) {
			descriptors.bind_buffer(name, input);
		}
		descriptors.bind_image("primitive_index", &mut triangles);
		descriptors.bind_image("instance_index", &mut instances);
		descriptors.bind_push_constant(&mut push_constant);
		descriptors.bind_buffer("results", &mut results);
		run_at(&executable, &mut descriptors, [0, 0]);
		assert_eq!(results.read("surface").unwrap(), Value::Vec3F([0.0, 0.0, -1.0]));
		assert!(
			read_f32(&results, "into_surface") < 0.0,
			"A reflection into the triangle must be rejected."
		);
		let Value::Vec3F(shading) = results.read("shading").unwrap() else {
			panic!("Expected a shading normal.");
		};
		assert!(
			shading[0] > 0.99,
			"Reflection visibility must preserve the smooth shading normal."
		);
	}
}

/// Verifies the tangent frame is orthonormal around a smoothed normal and follows glTF's normal map convention: the
/// tangent toward increasing u, the bitangent toward decreasing v, also when the texture is mirrored.
#[test]
fn tangent_frame_is_orthonormal_and_points_the_bitangent_toward_decreasing_v_in_the_besl_vm() {
	// A surface in the z = 0 plane under a normal tilted toward +x, with v running down the screen, toward -y, as an
	// image's rows do. u runs along +x, or along -x when the texture is mirrored.
	const SETUP: &str = r#"
	setup: fn () -> void {
		let N: vec3f = normalize(vec3f(0.3, 0.0, 1.0));
		let position_derivative_x: vec3f = vec3f(1.0, 0.0, 0.0);
		let position_derivative_y: vec3f = vec3f(0.0, 0.0 - 1.0, 0.0);
		let uv_derivative_x: vec2f = vec2f(1.0, 0.0);
		let uv_derivative_y: vec2f = vec2f(0.0, 1.0);
	}
	"#;
	const MIRRORED_SETUP: &str = r#"
	setup: fn () -> void {
		let N: vec3f = normalize(vec3f(0.3, 0.0, 1.0));
		let position_derivative_x: vec3f = vec3f(1.0, 0.0, 0.0);
		let position_derivative_y: vec3f = vec3f(0.0, 0.0 - 1.0, 0.0);
		let uv_derivative_x: vec2f = vec2f(0.0 - 1.0, 0.0);
		let uv_derivative_y: vec2f = vec2f(0.0, 1.0);
	}
	"#;

	for (setup, u_direction) in [(SETUP, 1.0f32), (MIRRORED_SETUP, -1.0)] {
		let mut prologue = parse_besl_statements(setup);
		prologue.extend(parse_besl_statements(MATERIAL_EVALUATION_TANGENT_SOURCE));
		let executable = compile_with_prologue(
			prologue,
			r#"
			main: fn () -> void {
				results.tangent = vec3f(T);
				results.bitangent = vec3f(B);
			}
			"#,
			vec![results_binding(members("vec3f", &["tangent", "bitangent"]), 0)],
		);
		let mut results = executable.buffer("results");
		let mut descriptors = executable.bindings();
		descriptors.bind_buffer("results", &mut results);
		run_at(&executable, &mut descriptors, [0, 0]);

		// The tangent is u's direction projected off the normal, and the bitangent, the normal crossed with it, stays on
		// +y, up the image. T and B are half precision, so allow its rounding.
		let tilt = 1.09f32.sqrt();
		for (name, expected) in [
			("tangent", [u_direction / tilt, 0.0, -0.3 * u_direction / tilt]),
			("bitangent", [0.0, 1.0, 0.0]),
		] {
			let Value::Vec3F(actual) = results.read(name).expect("VM result") else {
				panic!("Unexpected {name} type.");
			};
			assert!(
				actual
					.iter()
					.zip(expected)
					.all(|(actual, expected)| (actual - expected).abs() <= 0.002),
				"Unexpected {name} {actual:?}, expected {expected:?}, for u along {u_direction} x. The most likely cause \
				 is a tangent not projected onto the normal's plane or a bitangent along increasing v."
			);
		}
	}
}

/// Verifies double-sided shading keeps front-facing normals and reverses back-facing ones for either winding, and that
/// a mirroring, non-uniformly scaled model keeps a slanted normal square to its surface and pointing out of it, as the
/// quarry's flipped rocks need to be lit like their unflipped copies.
#[test]
fn normals_face_the_camera_and_stay_outward_under_a_mirroring_scale_in_the_besl_vm() {
	let results = run_helper_test(
		r#"
		main: fn () -> void {
			let to_camera: vec3f = vec3f(0.0, 0.0, 1.0);
			let right: vec3f = vec3f(1.0, 0.0, 0.0);
			let up: vec3f = vec3f(0.0, 1.0, 0.0);
			results.front = facing_normal(vec3f(0.0, 0.0, 1.0), to_camera, right, up).z;
			results.back = facing_normal(vec3f(0.0, 0.0, 0.0 - 1.0), to_camera, right, up).z;
			results.back_mirrored = facing_normal(vec3f(0.0, 0.0, 0.0 - 1.0), to_camera, up, right).z;
			results.grazing_front = facing_normal(normalize(vec3f(1.0, 0.0, 0.2)), to_camera, right, up).z;
			// The surface spans (1, 1, 0) and z; its outward normal is (1, -1, 0). The model mirrors x and stretches it.
			let normal: vec3f = normalize(transform_normal(
				vec3f(0.0 - 3.0, 0.0, 0.0),
				vec3f(0.0, 2.0, 0.0),
				vec3f(0.0, 0.0, 2.0),
				normalize(vec3f(1.0, 0.0 - 1.0, 0.0))
			));
			results.x = normal.x;
			results.y = normal.y;
			results.z = normal.z;
		}
		"#,
		&mut [],
		&[FACING_NORMAL_SOURCE],
		members("f32", &["front", "back", "back_mirrored", "grazing_front", "x", "y", "z"]),
	);
	// The world surface spans (-3, 2, 0) and z, so its normal is (-2, -3, 0) or its opposite. The outward one agrees with
	// the model's image of the outward normal, (-3, -2, 0).
	let length = 13f32.sqrt();
	assert_f32_results(
		&results,
		&[
			("front", 1.0),
			("back", 1.0),
			("back_mirrored", 1.0),
			("grazing_front", 0.2 / (1.04f32).sqrt()),
			("x", -2.0 / length),
			("y", -3.0 / length),
			("z", 0.0),
		],
		"facing_normal does not orient normals by the camera side of the surface plane, or transform_normal does not \
		 turn normals by the model's inverse transpose",
	);
}

/// Verifies the coupled diffuse term keeps the two rules of the lighting design note: diffuse and specular together never
/// reflect more than arrives, and a rough surface keeps its diffuse light at a grazing view.
#[test]
fn coupled_diffuse_conserves_energy_and_lights_rough_surfaces_at_grazing_views_in_the_besl_vm() {
	let results = run_helper_test(
		r#"
		main: fn () -> void {
			// For each roughness and view cosine, the specular albedo toward the viewer plus the diffuse albedo of a white
			// surface over every light direction: (1 - E(μv)) / (1 - E_avg) times the cosine-weighted integral of
			// 1 - E(μl), taken with the midpoint rule.
			let worst_total: f32 = 0.0;
			for (let r: u32 = 0; r < 11; r = r + 1) {
				let roughness: f16 = f16(f32(r) / 10.0);
				let average: f32 = f32(average_specular_albedo(roughness));
				let integral: f32 = 0.0;
				for (let l: u32 = 0; l < 64; l = l + 1) {
					let cosine: f32 = (f32(l) + 0.5) / 64.0;
					integral = integral + 2.0 * cosine * f32(diffuse_transmission(f16(cosine), roughness)) / 64.0;
				}
				for (let v: u32 = 0; v < 9; v = v + 1) {
					let view: f16 = f16(f32(v) / 8.0);
					let leaves: f32 = f32(diffuse_transmission(view, roughness));
					worst_total = max(worst_total, (1.0 - leaves) + leaves * integral / (1.0 - average));
				}
			}
			results.worst_total = worst_total;
			results.rough_grazing = f32(diffuse_transmission(f16(0.0), f16(0.87)));
		}
		"#,
		&mut [],
		&[
			ENVIRONMENT_BRDF_SOURCE,
			DIFFUSE_TRANSMISSION_SOURCE,
			AVERAGE_SPECULAR_ALBEDO_SOURCE,
		],
		members("f32", &["worst_total", "rough_grazing"]),
	);
	let worst_total = read_f32(&results, "worst_total");
	// Half precision and the quadratic's fit leave about a percent of slack.
	assert!(
		worst_total <= 1.01,
		"Diffuse and specular together reflect {worst_total} of the arriving light. The most likely cause is an average \
		 specular albedo that no longer matches the environment BRDF fit."
	);
	let rough_grazing = read_f32(&results, "rough_grazing");
	assert!(
		rough_grazing > 0.9,
		"A rough surface seen edge-on keeps only {rough_grazing} of its diffuse light. The most likely cause is a \
		 diffuse weight that follows the Fresnel factor of the macroscopic normal instead of the specular lobe."
	);
}

/// Verifies the occlusion rules material evaluation applies to reflections and traced light:
///
/// - Horizon occlusion keeps a whole reflection above the geometric surface, fades one that dips below it by Russell's
///   squared fit, and keeps none 0.77 or more below the surface's plane.
/// - Cone-cone specular occlusion keeps a whole reflection the open directions hold, none of one they can't, and, for a
///   lobe wider than the open cone, the share of the lobe's solid angle the cone covers.
/// - Lagarde's specular occlusion keeps a whole reflection of an open surface, none of a closed one seen edge on, and
///   between them follows `clamp((N·V + v)^(2^(−16α − 1)) − 1 + v, 0, 1)`.
/// - GTAO darkens a traced source's light only by the occlusion it finds beyond the source's own: not at all where it
///   finds less or where no ray reached the environment, and by the ratio of the two where it finds more.
#[test]
fn reflection_and_traced_light_occlusion_in_the_besl_vm() {
	let results = run_helper_test(
		r#"
		main: fn () -> void {
			let up: vec3f = vec3f(0.0, 1.0, 0.0);
			let side: vec3f = vec3f(1.0, 0.0, 0.0);
			results.above = horizon_occlusion(normalize(vec3f(1.0, 1.0, 0.0)), up);
			results.along = horizon_occlusion(side, up);
			results.below = horizon_occlusion(normalize(vec3f(1.0, 0.0 - 0.3, 0.0)), up);
			results.under = horizon_occlusion(normalize(vec3f(0.5, 0.0 - 1.0, 0.0)), up);
			results.open = cone_specular_occlusion(up, normalize(vec3f(1.0, 1.0, 0.0)), 1.0, 0.3);
			results.closed = cone_specular_occlusion(up, up, 0.0, 0.3);
			results.smooth_inside = cone_specular_occlusion(up, up, 0.5, 0.1);
			results.smooth_outside = cone_specular_occlusion(up, side, 0.5, 0.1);
			results.rough_inside = cone_specular_occlusion(up, up, 0.5, 1.0);
			results.lagarde_open = lagarde_specular_occlusion(0.7, 1.0, 0.5);
			results.lagarde_closed = lagarde_specular_occlusion(0.0, 0.0, 0.5);
			results.lagarde_half = lagarde_specular_occlusion(0.5, 0.5, 0.25);
			results.same = traced_light_occlusion(0.5, 0.5);
			results.gtao_sees_less = traced_light_occlusion(0.8, 0.5);
			results.gtao_sees_more = traced_light_occlusion(0.4, 0.8);
			results.enclosed = traced_light_occlusion(0.6, 0.0);
		}
		"#,
		&mut [],
		&[
			HORIZON_OCCLUSION_SOURCE,
			FAST_ACOS_SOURCE,
			CONE_SPECULAR_OCCLUSION_SOURCE,
			LAGARDE_SPECULAR_OCCLUSION_SOURCE,
			TRACED_LIGHT_OCCLUSION_SOURCE,
		],
		members(
			"f32",
			&[
				"above",
				"along",
				"below",
				"under",
				"open",
				"closed",
				"smooth_inside",
				"smooth_outside",
				"rough_inside",
				"lagarde_open",
				"lagarde_closed",
				"lagarde_half",
				"same",
				"gtao_sees_less",
				"gtao_sees_more",
				"enclosed",
			],
		),
	);
	let below = 1.0 - 1.3 * 0.3 / (1.0f32 + 0.09).sqrt();
	// A visibility of one half opens a cone whose cosine is √0.5. A lobe of α = 1 has a cosine of 0.1 and holds that
	// whole cone, so it keeps the ratio of the two caps.
	let rough_inside = (1.0 - 0.5f32.sqrt()) / (1.0 - 0.1);
	// N·V + v = 1 at α = 0.25 raises one to 2^−5, which leaves the visibility itself.
	let lagarde_half = 0.5;
	for (name, expected) in [
		("above", 1.0),
		("along", 1.0),
		("below", below * below),
		("under", 0.0),
		("open", 1.0),
		("closed", 0.0),
		("smooth_inside", 1.0),
		("smooth_outside", 0.0),
		("rough_inside", rough_inside),
		("lagarde_open", 1.0),
		("lagarde_closed", 0.0),
		("lagarde_half", lagarde_half),
		("same", 1.0),
		("gtao_sees_less", 1.0),
		("gtao_sees_more", 0.5),
		("enclosed", 1.0),
	] {
		let value = read_f32(&results, name);
		assert!(
			(value - expected).abs() < 0.001,
			"The {name} case kept {value}, not {expected}. The most likely cause is an occlusion rule other than the one \
			 this test documents."
		);
	}
}

#[test]
fn trowbridge_reitz_peaks_finitely_and_integrates_to_one_in_the_besl_vm() {
	let results = run_helper_test(
		r#"
		main: fn () -> void {
			let normal: vec3f = vec3f(0.0, 0.0, 1.0);
			results.peak = trowbridge_reitz(normal, normal, 0.002025);
			// A half vector 0.001 radians off the normal, where (n·h)² rounds to one in single precision.
			results.near_peak = trowbridge_reitz(normal, normalize(vec3f(0.001, 0.0, 1.0)), 0.002025);
			// The integral of D(h) (n·h) over the hemisphere, by the midpoint rule over the polar angle.
			let integral: f32 = 0.0;
			let steps: u32 = 2048;
			let step: f32 = 1.57079632679 / f32(steps);
			for (let i: u32 = 0; i < steps; i = i + 1) {
				let theta: f32 = (f32(i) + 0.5) * step;
				let half_vector: vec3f = vec3f(sin(theta), 0.0, cos(theta));
				integral = integral + trowbridge_reitz(normal, half_vector, 0.25) * cos(theta) * sin(theta) * 6.28318530718 * step;
			}
			results.integral = integral;
		}
		"#,
		&mut [],
		&[TROWBRIDGE_REITZ_SOURCE],
		members("f32", &["peak", "near_peak", "integral"]),
	);
	let alpha = 0.002025f64;
	let peak = f64::from(read_f32(&results, "peak"));
	let expected_peak = 1.0 / (std::f64::consts::PI * alpha * alpha);
	assert!(
		(peak - expected_peak).abs() < expected_peak * 0.001,
		"The lobe peaks at {peak}, not {expected_peak}. The most likely cause is a distribution that cancels or \
		 overflows where the half vector meets the normal."
	);
	// The textbook form, in f64, at the same angle.
	let cosine = 1.0 / (1.0f64 + 0.001 * 0.001).sqrt();
	let base = cosine * cosine * (alpha * alpha - 1.0) + 1.0;
	let expected_near_peak = alpha * alpha / (std::f64::consts::PI * base * base);
	let near_peak = f64::from(read_f32(&results, "near_peak"));
	assert!(
		(near_peak - expected_near_peak).abs() < expected_near_peak * 0.001,
		"The lobe reads {near_peak} 0.001 radians off its peak, not {expected_near_peak}. The most likely cause is \
		 that 1 - (n·h)² is computed by subtraction, which cancels near the peak."
	);
	let integral = read_f32(&results, "integral");
	assert!(
		(integral - 1.0).abs() < 0.001,
		"The lobe's projected integral is {integral}, not 1. The most likely cause is a wrong normalization constant."
	);
}

/// Verifies the point-shadow helpers: a receiver's depth is the perspective depth of its dominant cube axis, offset taps
/// meet the receiver plane, the plane's orientation does not change as close-camera derivatives shrink, taps snap to the
/// center of the cube texel closest sampling picks at the largest and smallest size class, and receivers beyond the far
/// plane stay lit.
#[test]
fn point_shadow_helpers_follow_the_cube_face_and_receiver_plane_in_the_besl_vm() {
	let results = run_helper_test(
		r#"
		main: fn () -> void {
			results.center = point_shadow_receiver_depth(vec3f(0.0, 0.0 - 5.0, 0.0), 0.1, 100.0);
			results.off_axis = point_shadow_receiver_depth(vec3f(4.0, 0.0 - 5.0, 0.0), 0.1, 100.0);
			results.adjacent_face = point_shadow_receiver_depth(vec3f(6.0, 0.0 - 5.0, 0.0), 0.1, 100.0);
			let receiver: vec3f = point_shadow_receiver_vector(
				normalize(vec3f(1.0, 0.0 - 5.0, 0.0)),
				vec3f(0.0, 0.0 - 5.0, 0.0),
				vec3f(0.0, 1.0, 0.0)
			);
			results.receiver_x = receiver.x;
			results.receiver_y = receiver.y;
			results.large_plane = point_shadow_receiver_plane_normal(vec3f(1.0, 0.0, 0.0), vec3f(0.0, 1.0, 0.0)).z;
			results.small_plane = point_shadow_receiver_plane_normal(vec3f(0.0001, 0.0, 0.0), vec3f(0.0, 0.0001, 0.0)).z;
			let fine: vec3f = point_shadow_texel_direction(normalize(vec3f(1.0, 0.0 - 0.25, 0.1)), 1024.0);
			results.fine_y_over_x = fine.y / fine.x;
			results.fine_z_over_x = fine.z / fine.x;
			let coarse: vec3f = point_shadow_texel_direction(normalize(vec3f(1.0, 0.0 - 0.25, 0.1)), 128.0);
			results.coarse_y_over_x = coarse.y / coarse.x;
			results.coarse_z_over_x = coarse.z / coarse.x;
			results.blocker_beyond_far = point_shadow_occlusion(0.4, 0.0 - 0.01, 110.0, 0.1, 100.0);
			results.clear_beyond_far = point_shadow_occlusion(0.0, 0.0 - 0.01, 110.0, 0.1, 100.0);
			results.blocked_inside = point_shadow_occlusion(0.4, 0.2, 10.0, 0.1, 100.0);
			results.lit_inside = point_shadow_occlusion(0.1, 0.2, 10.0, 0.1, 100.0);
		}
		"#,
		&mut [],
		&[
			POINT_SHADOW_RECEIVER_DEPTH_SOURCE,
			POINT_SHADOW_RECEIVER_VECTOR_SOURCE,
			POINT_SHADOW_RECEIVER_PLANE_NORMAL_SOURCE,
			POINT_SHADOW_TEXEL_DIRECTION_SOURCE,
			POINT_SHADOW_OCCLUSION_SOURCE,
		],
		members(
			"f32",
			&[
				"center",
				"off_axis",
				"adjacent_face",
				"receiver_x",
				"receiver_y",
				"large_plane",
				"small_plane",
				"fine_y_over_x",
				"fine_z_over_x",
				"coarse_y_over_x",
				"coarse_z_over_x",
				"blocker_beyond_far",
				"clear_beyond_far",
				"blocked_inside",
				"lit_inside",
			],
		),
	);
	let center = read_f32(&results, "center");
	assert!((center - read_f32(&results, "off_axis")).abs() < 0.000001);
	assert!(read_f32(&results, "adjacent_face") < center);
	// The direction falls in texel (460, 640) of 1024 and texel (57, 80) of 128 on the +x face.
	assert_f32_results(
		&results,
		&[
			("receiver_x", 1.0),
			("receiver_y", -5.0),
			("large_plane", 1.0),
			("small_plane", 1.0),
			("fine_y_over_x", -0.25097656),
			("fine_z_over_x", 0.10058594),
			("coarse_y_over_x", -0.2578125),
			("coarse_z_over_x", 0.1015625),
			("blocker_beyond_far", 1.0),
			("clear_beyond_far", 1.0),
			("blocked_inside", 0.0),
			("lit_inside", 1.0),
		],
		"The most likely cause is a point-shadow helper that picks the wrong cube face, plane, or texel.",
	);
}

/// Verifies a point-shadow tap worked out in the receiver's cube-face coordinates decides exactly as the general tap,
/// which picks a face for every ray, at every size class: for receivers inside each of the six faces with tilted
/// receiver planes, for a degenerate receiver plane, and for a receiver beyond the far plane. The stored depth lies just in front of the
/// receivers, so the tilted planes leave some taps lit and some shadowed.
#[test]
fn point_shadow_face_taps_decide_like_general_taps_in_the_besl_vm() {
	// Every receiver but the last lies two meters from the light along its face axis. The VM samples cube maps as 3D
	// textures, so a constant map stores the same depth for every direction.
	let (near, far) = (0.1_f32, 20.0_f32);
	let center_depth = (near * far / 2.0 - near) / (far - near);
	let mut point_shadow_map = Texture::new_3d(2, 2, 2).expect("point shadow map fixture");
	for texel in (0..8).map(|index| [index & 1, (index >> 1) & 1, index >> 2]) {
		point_shadow_map
			.write_3d(texel, [center_depth + 1.0 / 65535.0, 0.0, 0.0, 1.0])
			.expect("point shadow map fixture");
	}
	let results = run_helper_test(
		r#"
		test_light_to_surface: fn (receiver: u32) -> vec3f {
			match receiver {
				1 => return vec3f(-2.0, -0.2, 0.5),
				2 => return vec3f(0.25, 2.0, -0.6),
				3 => return vec3f(-0.3, -2.0, 0.45),
				4 => return vec3f(0.5, -0.35, 2.0),
				5 => return vec3f(-0.45, 0.2, -2.0),
				6 => return vec3f(0.3, 2.0, 0.2),
				7 => return vec3f(0.2, -0.3, 25.0),
				_ => return vec3f(2.0, 0.3, -0.4),
			}
		}

		// Receiver six's derivatives span no plane, which `point_shadow_receiver_plane_normal` reports as zero.
		test_receiver_plane_normal: fn (receiver: u32) -> vec3f {
			match receiver {
				1 => return normalize(vec3f(0.85, 0.35, -0.3)),
				2 => return normalize(vec3f(0.3, -0.85, 0.4)),
				3 => return normalize(vec3f(-0.35, 0.85, 0.3)),
				4 => return normalize(vec3f(0.4, 0.3, -0.85)),
				5 => return normalize(vec3f(-0.3, -0.4, 0.85)),
				6 => return vec3f(0.0, 0.0, 0.0),
				7 => return normalize(vec3f(0.2, 0.2, -0.95)),
				_ => return normalize(vec3f(-0.8, 0.4, -0.3)),
			}
		}

		main: fn () -> void {
			let near: f32 = 0.1;
			let far: f32 = 20.0;
			let rotation: vec2f16 = vec2f16(0.8, 0.6);
			let mismatches: f32 = 0.0;
			let lit_inside_faces: f32 = 0.0;
			let lit_fallbacks: f32 = 0.0;
			for (let size_class: u32 = 0; size_class < 5; size_class = size_class + 1) {
				let resolution: f32 = f32(128 << size_class);
				for (let receiver: u32 = 0; receiver < 8; receiver = receiver + 1) {
					// The same inputs `sample_point_shadow` prepares for both kinds of tap.
					let light_to_surface: vec3f = test_light_to_surface(receiver);
					let receiver_plane_normal: vec3f = test_receiver_plane_normal(receiver);
					let center_direction: vec3f = light_to_surface / sqrt(dot(light_to_surface, light_to_surface));
					let reference: vec3f = vec3f(0.0, 1.0, 0.0);
					if (abs(center_direction.y) > 0.99) {
						reference = vec3f(0.0, 0.0, 1.0);
					}
					let tangent: vec3f = normalize(cross(reference, center_direction));
					let bitangent: vec3f = cross(center_direction, tangent);
					let face_normal: vec3f = point_shadow_face_normal(center_direction);
					let face_u: vec3f = vec3f(abs(face_normal.y) + face_normal.z, 0.0, -face_normal.x);
					let face_v: vec3f = vec3f(0.0, -abs(face_normal.x) - abs(face_normal.z), face_normal.y);
					let face_center: vec3f = vec3f(dot(center_direction, face_u), dot(center_direction, face_v), dot(center_direction, face_normal));
					let face_tangent: vec3f = vec3f(dot(tangent, face_u), dot(tangent, face_v), dot(tangent, face_normal));
					let face_bitangent: vec3f = vec3f(dot(bitangent, face_u), dot(bitangent, face_v), dot(bitangent, face_normal));
					let face_plane_normal: vec3f = vec3f(
						dot(receiver_plane_normal, face_u),
						dot(receiver_plane_normal, face_v),
						dot(receiver_plane_normal, face_normal)
					);
					let plane_distance: f32 = dot(receiver_plane_normal, light_to_surface);
					let inverse_center_face_distance: f32 = 1.0
						/ max(max(abs(light_to_surface.x), abs(light_to_surface.y)), abs(light_to_surface.z));
					for (let tap: u32 = 0; tap < 8; tap = tap + 1) {
						let general: f32 = sample_point_shadow_tap(point_shadow_map, resolution, 0, center_direction, tangent, bitangent, light_to_surface, receiver_plane_normal, near, far, point_shadow_poisson_offset(tap), rotation);
						let face: f32 = sample_point_shadow_face_tap(face_u, face_v, face_normal, face_center, face_tangent, face_bitangent, face_plane_normal, plane_distance, 1.0 / plane_distance, inverse_center_face_distance, near, far, point_shadow_map, resolution, 0, point_shadow_poisson_offset(tap), rotation);
						if (general != face) {
							mismatches = mismatches + 1.0;
						}
						if (receiver < 6) {
							lit_inside_faces = lit_inside_faces + general;
						} else {
							lit_fallbacks = lit_fallbacks + general;
						}
					}
				}
			}
			results.mismatches = mismatches;
			results.lit_inside_faces = lit_inside_faces;
			results.lit_fallbacks = lit_fallbacks;
		}
		"#,
		&mut [(
			"point_shadow_map",
			Node::combined_cube_array_image_sampler(),
			&mut point_shadow_map,
		)],
		&[
			POINT_SHADOW_RECEIVER_DEPTH_SOURCE,
			POINT_SHADOW_OCCLUSION_SOURCE,
			POINT_SHADOW_RECEIVER_VECTOR_SOURCE,
			POINT_SHADOW_TEXEL_DIRECTION_SOURCE,
			SHADOW_POISSON_ROTATION_SOURCE,
			POINT_SHADOW_TAP_SOURCE,
			POINT_SHADOW_FACE_NORMAL_SOURCE,
			POINT_SHADOW_FACE_TAP_SOURCE,
			POINT_SHADOW_POISSON_OFFSET_SOURCE,
		],
		members("f32", &["mismatches", "lit_inside_faces", "lit_fallbacks"]),
	);

	assert_eq!(
		read_f32(&results, "mismatches"),
		0.0,
		"A face-coordinate point-shadow tap decided differently from the general tap. The most likely cause is a face \
		 axis, receiver-plane, or depth-range difference between the two taps."
	);
	let lit_inside_faces = read_f32(&results, "lit_inside_faces");
	assert!(
		lit_inside_faces > 0.0 && lit_inside_faces < 5.0 * 48.0,
		"Expected the tilted receivers to leave some of their 48 taps per size class lit and some shadowed, got {lit_inside_faces} lit. \
		 The most likely cause is a fixture whose stored depth no longer lies between the taps' receiver depths."
	);
	// Every tap of the degenerate plane compares the receiver's own depth, which the two-step margin keeps in front of the
	// stored depth one step closer, and the far receiver is out of range, so all sixteen of their taps in every size
	// class are lit.
	assert_eq!(read_f32(&results, "lit_fallbacks"), 5.0 * 16.0);
}

/* Screen-space reflections */

const REFLECTION_EXTENT: u32 = 64;
const REFLECTION_FAR: f32 = 100.0;
const FLOOR_COLOR: [f32; 3] = [0.2, 0.2, 0.2];
const WALL_COLOR: [f32; 3] = [2.0, 1.0, 0.5];
const BAR_COLOR: [f32; 3] = [0.0, 5.0, 0.0];

/// The `ReflectionScene` struct describes a fixture seen by a camera at the origin looking down positive z, through
/// [`ssgi_projection`]: a floor one unit below the camera, an optional wall facing the camera, and an optional
/// horizontal bar floating in front.
#[derive(Clone, Copy)]
struct ReflectionScene {
	wall_z: Option<f32>,
	/// The bar sits at this depth and covers view rays whose `y / z` lies in `[-0.3, -0.2]`.
	bar_z: Option<f32>,
}

impl ReflectionScene {
	/// Returns the depth and color a view ray `(x / z, y / z)` sees, or zero depth for the sky.
	fn surface(self, ray: [f32; 2]) -> (f32, [f32; 3]) {
		let mut nearest = (f32::INFINITY, [0.0; 3]);
		if ray[1] < 0.0 {
			nearest = (-1.0 / ray[1], FLOOR_COLOR);
		}
		if let Some(wall_z) = self.wall_z
			&& wall_z < nearest.0
		{
			nearest = (wall_z, WALL_COLOR);
		}
		if let Some(bar_z) = self.bar_z
			&& (-0.3..=-0.2).contains(&ray[1])
			&& bar_z < nearest.0
		{
			nearest = (bar_z, BAR_COLOR);
		}
		if nearest.0 <= REFLECTION_FAR {
			nearest
		} else {
			(0.0, [0.0; 3])
		}
	}
}

/// Renders `scene` into the half-resolution min depth pyramid the rays walk: mip zero holds half-resolution linear
/// depth, and each of the four mips after it keeps the nearest nonzero depth of each 2x2 block, as the pyramid pass
/// reduces them.
fn reflection_depth_pyramid(scene: ReflectionScene) -> Texture {
	let half = REFLECTION_EXTENT / 2;
	let mut depth: Vec<f32> = (0..half * half)
		.map(|index| scene.surface(ssgi_ray_at(index % half, index / half, half)).0)
		.collect();
	let texels = |depth: &[f32]| depth.iter().map(|&z| [z, 0.0, 0.0, 1.0]).collect::<Vec<_>>();
	let mut pyramid = Texture::from_texels(half, half, &texels(&depth));
	let mut side = half;
	for _ in 1..5 {
		let nearest_nonzero = |a: f32, b: f32| {
			if a == 0.0 {
				b
			} else if b == 0.0 {
				a
			} else {
				a.min(b)
			}
		};
		side /= 2;
		depth = (0..side * side)
			.map(|index| {
				let [x, y] = [index % side * 2, index / side * 2];
				let at = |x: u32, y: u32| depth[(y * side * 2 + x) as usize];
				nearest_nonzero(
					nearest_nonzero(at(x, y), at(x + 1, y)),
					nearest_nonzero(at(x, y + 1), at(x + 1, y + 1)),
				)
			})
			.collect();
		pyramid.add_mip(Texture::from_texels(side, side, &texels(&depth)));
	}
	pyramid
}

/// Renders `scene` into the previous frame's full-resolution images: the lit image, light multiplied by `exposure`, and
/// reversed device depth, zero where nothing was drawn.
fn reflection_previous_frame(scene: ReflectionScene, exposure: f32) -> (Texture, Texture) {
	let extent = REFLECTION_EXTENT;
	let surfaces: Vec<(f32, [f32; 3])> = (0..extent * extent)
		.map(|index| scene.surface(ssgi_ray_at(index % extent, index / extent, extent)))
		.collect();
	let lit: Vec<[f32; 4]> = surfaces
		.iter()
		.map(|&(_, [r, g, b])| [r * exposure, g * exposure, b * exposure, 1.0])
		.collect();
	let depth: Vec<[f32; 4]> = surfaces
		.iter()
		.map(|&(z, _)| [gtao_fixture_device_depth(z), 0.0, 0.0, 1.0])
		.collect();
	(
		Texture::from_texels(extent, extent, &lit),
		Texture::from_texels(extent, extent, &depth),
	)
}

/// Returns the full-resolution floor pixel row in the center column whose floor point lies closest to `z`.
fn floor_row_at(z: f32) -> u32 {
	(REFLECTION_EXTENT / 2..REFLECTION_EXTENT)
		.min_by(|&a, &b| {
			let depth = |row| -1.0 / ssgi_ray_at(REFLECTION_EXTENT / 2, row, REFLECTION_EXTENT)[1];
			(depth(a) - z).abs().total_cmp(&(depth(b) - z).abs())
		})
		.expect("floor rows")
}

/// Traces the mirror reflection of the camera ray off the floor at full-resolution pixel `(column, row)`.
///
/// This frame draws `scene`, and the previous frame, from the same static camera, drew `previous_scene`. Returns
/// the helper's unexposed radiance in RGB and its confidence in alpha.
fn trace_floor_reflection(scene: ReflectionScene, previous_scene: Option<ReflectionScene>, column: u32, row: u32) -> [f32; 4] {
	const PREVIOUS_EXPOSURE: f32 = 2.0;
	let executable = compile_with(
		r#"
		main: fn (material_evaluation: MaterialEvaluation) -> void {
			results.reflection = trace_screen_space_reflection(
				material_evaluation,
				vec3f(inputs.position.x, inputs.position.y, inputs.position.z),
				vec3f(0.0, 1.0, 0.0),
				vec3f(inputs.direction.x, inputs.direction.y, inputs.direction.z),
				inputs.view_projection
			);
		}
		"#,
		{
			// The set's descriptors come first, as in the material shader, since helpers read them.
			let mut bindings = Vec::new();
			bindings.extend(screen_space_reflection_scope());
			bindings.push(Node::binding(
				"inputs",
				Node::buffer(vec![
					Node::member("view_projection", "mat4f"),
					Node::member("position", "vec4f"),
					Node::member("direction", "vec4f"),
				]),
				0,
				true,
				false,
			));
			bindings.push(results_binding(vec![Node::member("reflection", "vec4f")], 1));
			bindings
		},
	);

	// The camera sits at the origin, so world space is view space and the view-projection is the projection.
	let ray = ssgi_ray_at(column, row, REFLECTION_EXTENT);
	let z = -1.0 / ray[1];
	let position = [ray[0] * z, -1.0, z];
	let length = (position[0] * position[0] + 1.0 + z * z).sqrt();
	// The floor's normal points up, so the mirror direction flips the view ray's vertical component.
	let direction = [position[0] / length, 1.0 / length, z / length, 0.0];
	let mut inputs = executable.buffer("inputs");
	for (member, value) in [
		("view_projection", Value::Mat4F(column_major(ssgi_projection()))),
		("position", Value::Vec4F([position[0], position[1], position[2], 1.0])),
		("direction", Value::Vec4F(direction)),
	] {
		inputs.write(member, value).expect("reflection inputs");
	}
	let mut parameters = executable.buffer("reflection_parameters");
	for (member, value) in [
		("world_to_previous_clip", Value::Mat4F(column_major(ssgi_projection()))),
		("previous_exposure", Value::F32(PREVIOUS_EXPOSURE)),
		("history_valid", Value::U32(previous_scene.is_some() as u32)),
		("previous_depth_unproject_numerator", Value::F32(GTAO_DEPTH_NUMERATOR)),
		("previous_depth_unproject_denominator_offset", Value::F32(GTAO_DEPTH_OFFSET)),
	] {
		parameters.write(member, value).expect("reflection parameters");
	}
	// The fixture's pyramid starts at half of `REFLECTION_EXTENT` and halves exactly down to its last mip.
	for level in 0..5 {
		let scale = ((REFLECTION_EXTENT / 2) >> level) as f32;
		parameters
			.write(
				Place::from("pyramid_inverse_extents").at(level),
				Value::Vec4F([1.0 / scale, 1.0 / scale, 0.0, 0.0]),
			)
			.expect("reflection pyramid scales");
	}
	let mut depth_pyramid = reflection_depth_pyramid(scene);
	let (mut previous_lit, mut previous_depth) = reflection_previous_frame(previous_scene.unwrap_or(scene), PREVIOUS_EXPOSURE);
	let mut results = executable.buffer("results");
	let mut descriptors = executable.bindings();
	descriptors.bind_buffer("inputs", &mut inputs);
	descriptors.bind_buffer("reflection_parameters", &mut parameters);
	// The engine binds the pyramid with a point sampler, which reflection rays read the texel under them with.
	descriptors.bind_texture_with_sampler("depth_pyramid", &mut depth_pyramid, Sampler::nearest());
	descriptors.bind_texture("previous_lit", &mut previous_lit);
	descriptors.bind_texture("previous_depth", &mut previous_depth);
	descriptors.bind_buffer("results", &mut results);
	run_at(&executable, &mut descriptors, [0, 0]);
	results.read_as::<[f32; 4]>("reflection").expect("reflection result")
}

fn assert_reflects(reflection: [f32; 4], color: [f32; 3]) {
	for channel in 0..3 {
		assert!(
			(reflection[channel] - color[channel]).abs() < 0.0001,
			"Expected the reflection of {color:?}, found {reflection:?}."
		);
	}
	assert!(reflection[3] > 0.99, "Expected a confident reflection, found {reflection:?}.");
}

/// Verifies a floor in front of a wall reflects the wall's light from last frame, at the unexposed level, also when the
/// ray passes behind a thin object, and that rays miss where no visible geometry lies along them or where last frame's
/// light is unusable, so material evaluation keeps the environment.
#[test]
fn reflection_rays_return_the_light_of_the_surface_they_hit() {
	let wall = ReflectionScene {
		wall_z: Some(4.0),
		bar_z: None,
	};
	for z in [1.5, 2.0, 3.0] {
		let reflection = trace_floor_reflection(wall, Some(wall), REFLECTION_EXTENT / 2, floor_row_at(z));
		assert_reflects(reflection, WALL_COLOR);
	}

	// A ray that passes behind a bar keeps marching and reflects the wall, not the bar whose front face it passed.
	let barred = ReflectionScene {
		bar_z: Some(1.5),
		..wall
	};
	let row = floor_row_at(2.0);
	let column = REFLECTION_EXTENT / 2;
	assert_eq!(
		barred.surface(ssgi_ray_at(column, row, REFLECTION_EXTENT)).1,
		FLOOR_COLOR,
		"The bar must not hide the ray's origin."
	);
	assert_reflects(trace_floor_reflection(barred, Some(barred), column, row), WALL_COLOR);

	let open_floor = ReflectionScene {
		wall_z: None,
		bar_z: None,
	};
	for (name, scene, previous_scene) in [
		("open floor", open_floor, Some(open_floor)),
		("no history", wall, None),
		// The wall appeared this frame, so the previous frame holds no light for it.
		("disoccluded wall", wall, Some(open_floor)),
	] {
		let reflection = trace_floor_reflection(scene, previous_scene, column, row);
		assert_eq!(reflection[3], 0.0, "Expected the {name} ray to miss, found {reflection:?}.");
	}
}

/* Screen-space indirect diffuse */

/// The view-space normal of a wall that faces the camera, which looks down positive z.
const WALL_NORMAL: [f32; 3] = [0.0, 0.0, -1.0];

/// Reconstructs the indirect diffuse light of `pixel` of a `full_extent` square image from the half-resolution SSGI
/// images, `full_extent / 2` square: the linear depth, the stored normals, and the history. `position` and `normal`
/// are the pixel's view-space surface position and normal, as material evaluation passes them.
fn sample_indirect_diffuse(
	full_extent: u32,
	[low_depth, low_normals, history]: [&[[f32; 4]]; 3],
	pixel: [u32; 2],
	position: [f32; 3],
	normal: [f32; 3],
) -> [f32; 4] {
	let executable = compile_with(
		r#"
		main: fn (material_evaluation: MaterialEvaluation) -> void {
			results.indirect_diffuse = sample_screen_space_indirect_diffuse(
				material_evaluation,
				inputs.pixel,
				inputs.extent,
				vec3f(inputs.position.x, inputs.position.y, inputs.position.z),
				vec3f(inputs.normal.x, inputs.normal.y, inputs.normal.z),
				false
			);
		}
		"#,
		{
			let mut bindings = Vec::new();
			bindings.extend(screen_space_indirect_diffuse_scope(false));
			bindings.push(Node::binding(
				"inputs",
				Node::buffer(vec![
					Node::member("pixel", "vec2u"),
					Node::member("extent", "vec2u"),
					Node::member("position", "vec4f"),
					Node::member("normal", "vec4f"),
				]),
				0,
				true,
				false,
			));
			bindings.push(results_binding(vec![Node::member("indirect_diffuse", "vec4f")], 1));
			bindings
		},
	);

	let low_extent = full_extent / 2;
	let mut inputs = executable.buffer("inputs");
	for (member, value) in [
		("pixel", Value::Vec2U(pixel)),
		("extent", Value::Vec2U([full_extent, full_extent])),
		("position", Value::Vec4F([position[0], position[1], position[2], 1.0])),
		("normal", Value::Vec4F([normal[0], normal[1], normal[2], 0.0])),
	] {
		inputs.write(member, value).expect("indirect diffuse inputs");
	}
	// The camera constants of the half-resolution images, as `screen_view_data` builds them.
	let projection = ssgi_projection();
	let size = low_extent as f32;
	let mut view = executable.buffer("half_resolution_view");
	for (member, value) in [
		(
			"pixel_to_ray_mul",
			Value::Vec2F([2.0 / (size * projection[0]), -2.0 / (size * projection[5])]),
		),
		(
			"pixel_to_ray_add",
			Value::Vec2F([(1.0 / size - 1.0) / projection[0], (1.0 - 1.0 / size) / projection[5]]),
		),
	] {
		view.write(member, value).expect("SSGI view");
	}
	let mut depth = Texture::from_texels(low_extent, low_extent, low_depth);
	let mut normals = Texture::from_texels(low_extent, low_extent, low_normals);
	let mut history = Texture::from_texels(low_extent, low_extent, history);
	let mut results = executable.buffer("results");
	let mut descriptors = executable.bindings();
	descriptors.bind_buffer("inputs", &mut inputs);
	descriptors.bind_buffer("half_resolution_view", &mut view);
	descriptors.bind_texture("depth_pyramid", &mut depth);
	descriptors.bind_texture("indirect_diffuse_normals", &mut normals);
	descriptors.bind_texture("indirect_diffuse_history", &mut history);
	descriptors.bind_buffer("results", &mut results);
	run_at(&executable, &mut descriptors, [0, 0]);
	results
		.read_as::<[f32; 4]>("indirect_diffuse")
		.expect("indirect diffuse result")
}

/// Verifies that an uber shader's `sample_screen_space_indirect_diffuse`, which reads its tile's workgroup window,
/// gives every pixel the indirect diffuse light the per-material one reads from the SSGI images, at an even and an odd
/// extent, in tiles that cross the image's edge.
#[test]
fn tile_indirect_diffuse_reads_what_the_images_hold() {
	let tile = UBER_WORKGROUP.width();
	for full in [16u32, 21] {
		let low = full.div_ceil(2);
		let texels = (low * low) as usize;
		// Depth steps from a near to a far wall, normals alternate, and every texel holds its own light, so a tap read
		// from the wrong texel changes the result.
		let depth: Vec<[f32; 4]> = (0..texels)
			.map(|index| {
				[
					if index as u32 % low < low / 2 {
						2.0
					} else {
						6.0 + index as f32 * 0.01
					},
					0.0,
					0.0,
					1.0,
				]
			})
			.collect();
		let normals: Vec<[f32; 4]> = (0..texels)
			.map(|index| {
				if index % 3 == 0 {
					[0.0, 0.0, 0.0, 0.0]
				} else {
					[0.1, -0.2, 0.0, 0.0]
				}
			})
			.collect();
		let history: Vec<[f32; 4]> = (0..texels)
			.map(|index| [index as f32, (index % 7) as f32, 1.0, 0.25 + (index % 4) as f32 * 0.25])
			.collect();

		// Runs every tile of the image with the helpers of one scope, and returns each pixel's light.
		let light = |uber: bool| {
			// The window loads as the uber shader loads it: spliced into `main` ahead of the pixel's own work.
			let executable = compile_with_prologue(
				if uber {
					material_evaluation_tile_window_statements()
				} else {
					Vec::new()
				},
				&format!(
					r#"
					main: fn (input: StageInput, material_evaluation: MaterialEvaluation) -> void {{
						let pixel: vec2u = input.thread_id;
						let extent: vec2u = image_size(material_evaluation.lit_map);
						if (pixel.x < extent.x && pixel.y < extent.y) {{
							let position: vec3f = vec3f(f32(pixel.x) * 0.05 - 0.5, 0.25 - f32(pixel.y) * 0.05, 2.0 + f32(pixel.x % 3));
							let normal: vec3f = normalize(vec3f(0.1, 0.2, -1.0));
							results.indirect[pixel.y * {full} + pixel.x] = sample_screen_space_indirect_diffuse(material_evaluation, pixel, extent, position, normal, false);
						}}
					}}
					"#
				),
				{
					let mut nodes = Vec::new();
					nodes.push(Node::push_constant(vec![Node::member("indirect_diffuse", "u32")]));
					nodes.extend(screen_space_indirect_diffuse_scope(uber));
					nodes.push(results_binding(
						vec![Node::member("indirect", &format!("vec4f[{}]", full * full))],
						0,
					));
					nodes
				},
			);

			// Only the window fill reads the push constant, so the per-material helpers' program has none.
			let mut push_constant = uber.then(|| {
				let mut push_constant = executable.push_constant_buffer();
				push_constant
					.write("indirect_diffuse", Value::U32(1))
					.expect("indirect diffuse source");
				push_constant
			});
			let mut view = executable.buffer("half_resolution_view");
			view.write("pixel_to_ray_mul", Value::Vec2F([0.1, -0.1])).expect("SSGI view");
			view.write("pixel_to_ray_add", Value::Vec2F([-0.4, 0.4])).expect("SSGI view");
			let mut lit = crate::rendering::shader_vm_test::empty_image(full, full);
			let mut depth = Texture::from_texels(low, low, &depth);
			let mut normals = Texture::from_texels(low, low, &normals);
			let mut history = Texture::from_texels(low, low, &history);
			let mut results = executable.buffer("results");
			for position in crate::rendering::shader_vm_test::tiles(tile, [full, full]) {
				let lanes = crate::rendering::shader_vm_test::tile_lanes(position, tile);
				let config = crate::rendering::shader_vm_test::tile_config(position, tile, [full, full]);
				let mut descriptors = executable.bindings();
				if let Some(push_constant) = &mut push_constant {
					descriptors.bind_push_constant(push_constant);
				}
				descriptors.bind_buffer("half_resolution_view", &mut view);
				descriptors.bind_image("lit_map", &mut lit);
				descriptors.bind_texture("depth_pyramid", &mut depth);
				descriptors.bind_texture("indirect_diffuse_normals", &mut normals);
				descriptors.bind_texture("indirect_diffuse_history", &mut history);
				descriptors.bind_buffer("results", &mut results);
				executable
					.run_workgroup(&mut descriptors, &config, &lanes)
					.expect("The indirect diffuse helpers should run in the VM.");
			}
			(0..(full * full) as usize)
				.map(|index| match results.read(index) {
					Ok(Value::Vec4F(value)) => value,
					value => panic!("Unexpected indirect diffuse result: {value:?}."),
				})
				.collect::<Vec<_>>()
		};

		let (tiles, images) = (light(true), light(false));
		for (index, (tile, image)) in tiles.iter().zip(&images).enumerate() {
			assert_eq!(tile, image, "pixel {index} of a {full}-pixel image");
		}
	}
}

/// Returns the view-space position of full-resolution pixel `pixel` of an `extent` square image at depth `z`.
fn pixel_position(pixel: [u32; 2], extent: u32, z: f32) -> [f32; 3] {
	let ray = ssgi_ray_at(pixel[0], pixel[1], extent);
	[ray[0] * z, ray[1] * z, z]
}

fn assert_indirect_diffuse(actual: [f32; 4], expected: [f32; 4], tolerance: f32) {
	assert!(
		actual.iter().zip(expected).all(|(a, e)| (a - e).abs() <= tolerance),
		"Expected indirect diffuse {expected:?}, found {actual:?}."
	);
}

/// Verifies the upsample keeps indirect light on its own side of a depth edge between two walls facing the camera.
#[test]
fn indirect_diffuse_keeps_light_on_its_own_side_of_a_depth_edge() {
	const FULL: u32 = 16;
	const LOW: u32 = FULL / 2;
	let (near_z, far_z) = (2.0, 10.0);
	let depth: Vec<[f32; 4]> = (0..LOW * LOW)
		.map(|index| [if index % LOW < LOW / 2 { near_z } else { far_z }, 0.0, 0.0, 1.0])
		.collect();
	let history: Vec<[f32; 4]> = (0..LOW * LOW)
		.map(|index| {
			if index % LOW < LOW / 2 {
				[1.0, 0.0, 0.0, 1.0]
			} else {
				[0.0, 1.0, 0.0, 1.0]
			}
		})
		.collect();
	let normals = vec![SSGI_WALL_NORMAL; (LOW * LOW) as usize];
	let images = [depth.as_slice(), normals.as_slice(), history.as_slice()];

	let near_pixel = [FULL / 2 - 1, 4];
	let near = sample_indirect_diffuse(
		FULL,
		images,
		near_pixel,
		pixel_position(near_pixel, FULL, near_z),
		WALL_NORMAL,
	);
	let far_pixel = [FULL / 2, 4];
	let far = sample_indirect_diffuse(FULL, images, far_pixel, pixel_position(far_pixel, FULL, far_z), WALL_NORMAL);

	assert_indirect_diffuse(near, [1.0, 0.0, 0.0, 1.0], 0.0001);
	assert_indirect_diffuse(far, [0.0, 1.0, 0.0, 1.0], 0.0001);
}

/// Verifies the upsample keeps light off a surface that touches the pixel's surface at nearly the same depth, as a
/// floor meets the wall standing on it.
#[test]
fn indirect_diffuse_keeps_light_off_a_touching_surface() {
	const FULL: u32 = 32;
	let [depth, normals, history] = ssgi_contact_images(FULL / 2);
	let images = [depth.as_slice(), normals.as_slice(), history.as_slice()];
	let column = FULL / 2;
	let full_depth = |row| ssgi_floor_depth(ssgi_ray_at(column, row, FULL), Some(SSGI_CONTACT_WALL_Z));
	let floor_row = (0..FULL)
		.find(|&row| full_depth(row) != SSGI_CONTACT_WALL_Z)
		.expect("the wall stands on the floor");

	let wall_pixel = [column, floor_row - 1];
	let wall = sample_indirect_diffuse(
		FULL,
		images,
		wall_pixel,
		pixel_position(wall_pixel, FULL, SSGI_CONTACT_WALL_Z),
		WALL_NORMAL,
	);
	let floor_pixel = [column, floor_row];
	let floor = sample_indirect_diffuse(
		FULL,
		images,
		floor_pixel,
		pixel_position(floor_pixel, FULL, full_depth(floor_row)),
		[0.0, 1.0, 0.0],
	);

	assert!(
		wall[0] > 0.99,
		"Expected the wall next to the floor to keep its light, found {wall:?}."
	);
	assert!(
		floor[0] < 0.01,
		"Expected no wall light on the floor next to it, found {floor:?}."
	);
}

/// Verifies odd full extents keep a smooth radiance ramp centered on the full-resolution image.
#[test]
fn indirect_diffuse_centers_radiance_at_odd_extents() {
	for full in [9, 17, 33] {
		let low = full / 2;
		let z = 5.0;
		let depth = vec![[z, 0.0, 0.0, 1.0]; (low * low) as usize];
		let normals = vec![SSGI_WALL_NORMAL; (low * low) as usize];
		// The ramp rises through texel centers in steps of a power of two, which the 16-bit history image holds exactly,
		// and is symmetric about 0.5.
		let history: Vec<[f32; 4]> = (0..low * low)
			.map(|index| [((index % low) as f32 + 0.5) / low as f32, 0.0, 0.0, 0.5])
			.collect();
		let pixel = [full / 2, full / 2];

		let center = sample_indirect_diffuse(
			full,
			[&depth, &normals, &history],
			pixel,
			pixel_position(pixel, full, z),
			WALL_NORMAL,
		);

		assert_indirect_diffuse(center, [0.5, 0.0, 0.0, 0.5], 0.00001);
	}
}

/// A graph that sways its surface along world x by `amplitude * gust * sin(time + position.x) * height`, where `height`
/// is the vertex's object-space y, `Pobject.y`, so the plant's base stays still. It's scaled by a gust texture sampled
/// at its UV, and lifted along the normal by `lift`, as foliage is.
const SWAY_GRAPH: &str = r#"{
	nodes: [
		{ name: "position", node: "position" },
		{ name: "time", node: "time" },
		{ name: "x", node: "extract", in: "position", index: 0 },
		{ name: "object", node: "geompropvalue", geomprop: "Pobject", type: "vector3" },
		{ name: "height", node: "extract", in: "object", index: 1 },
		{ name: "phase", node: "add", in1: "time", in2: "x" },
		{ name: "wave", node: "sin", in: "phase" },
		{ name: "amplitude", node: "parameter", parameter: "amplitude", type: "float" },
		{ name: "gust", node: "parameter", parameter: "gust", type: "float" },
		{ name: "lift", node: "parameter", parameter: "lift", type: "float" },
		{ name: "uv", node: "texcoord" },
		{ name: "gust_texel", node: "image", texture: "gust_map", type: "float", texcoord: "uv" },
		{ name: "weighted", node: "multiply", in1: "wave", in2: "height" },
		{ name: "scaled", node: "multiply", in1: "weighted", in2: "amplitude" },
		{ name: "gusted", node: "multiply", in1: "scaled", in2: "gust" },
		{ name: "textured", node: "multiply", in1: "gusted", in2: "gust_texel" },
		{ name: "normal", node: "normal" },
		{ name: "lifted", node: "multiply", in1: "normal", in2: "lift" },
		{ name: "sway", node: "combine", in1: "textured", in2: 0.0, in3: 0.0 },
		{ name: "moved", node: "add", in1: "sway", in2: "lifted" },
		{ name: "surface", node: "surface", displacement: "moved" },
	],
}"#;

/// The parameters [`SWAY_GRAPH`] reads: a gust texture, a static amplitude, and a dynamic gust and lift.
fn sway_parameters() -> Vec<MaterialParameter> {
	vec![
		parameter("gust_map", ParameterKind::Texture),
		parameter("amplitude", ParameterKind::Value(bemx::Type::Float)),
		parameter("gust", ParameterKind::Dynamic(bemx::Type::Float)),
		parameter("lift", ParameterKind::Dynamic(bemx::Type::Float)),
	]
}

/// Builds a displacement program with one arm for the sway graph `source`, such as [`SWAY_GRAPH`], under `key`, whose
/// static amplitude is `amplitude`, and passes it to `check`.
fn with_displacement_program<R>(source: &str, key: &str, amplitude: f32, check: impl FnOnce(Node<'_>) -> R) -> R {
	let modules = embedded_modules();
	let graph = graph(source);
	let parameters = sway_parameters();
	let static_values = [vec![amplitude]];
	let material = AssembledMaterial {
		graph: &graph,
		parameters: &parameters,
		identity: 0,
		static_values: &static_values,
		alpha_mode: resource_management::types::AlphaMode::Opaque,
	};
	let arms = [AssembledArm {
		key,
		material: &material,
	}];
	let program = material_generator()
		.displacement_program(&arms, &modules)
		.expect("the sway graph should generate a displacement program");
	check(program)
}

/// Verifies the displacement shader links with an arm that reads every input a vertex carries, and without arms.
#[test]
fn displacement_shader_produces_valid_besl() {
	let builtins = besl::Builtins::new();
	with_displacement_program(SWAY_GRAPH, "7", 0.5, |program| {
		besl::lex(&builtins, program).expect("the displacement program should link");
	});
	let modules = embedded_modules();
	let program = material_generator()
		.displacement_program(&[], &modules)
		.expect("a displacement program without arms should generate");
	besl::lex(&builtins, program).expect("the displacement program without arms should link");
}

/// Verifies the displacement shader lowers to the running platform's shader language, where defects BESL accepts
/// surface.
#[cfg(any(target_os = "macos", target_os = "linux"))]
#[compio::test]
async fn displacement_shader_lowers_to_the_platform_shader_language() {
	use resource_management::shader::ShaderGenerationSettings;
	use resource_management::shader::besl::backends::platform::{PlatformShaderCompiler, PlatformToolchain};

	let builtins = besl::Builtins::new();
	let mut root = with_displacement_program(SWAY_GRAPH, "7", 0.5, |program| {
		besl::lex(&builtins, program).expect("the displacement program should link")
	});
	let settings =
		ShaderGenerationSettings::compute(utils::Extent::line(DISPLACEMENT_WORKGROUP)).name("displacement".to_string());
	PlatformShaderCompiler::new()
		.generate(&PlatformToolchain::new(), &settings, &mut root)
		.await
		.expect("the displacement program should compile for the platform shader language");
}

/// Verifies a material whose `displacement` reads what a vertex doesn't carry fails to bake, naming the input.
#[test]
fn displacement_shader_rejects_inputs_a_vertex_lacks() {
	let modules = embedded_modules();
	for (reads, expected) in [
		(r#"{ name: "read", node: "tangent" }"#, "Tangent"),
		(r#"{ name: "read", node: "viewdirection" }"#, "View"),
		(
			r#"{ name: "read", node: "geompropvalue", geomprop: "Pnone", type: "vector3" }"#,
			"Pnone",
		),
	] {
		let graph = graph(&format!(
			r#"{{ nodes: [
				{reads},
				{{ name: "surface", node: "surface", displacement: "read" }},
			] }}"#
		));
		let material = AssembledMaterial {
			graph: &graph,
			parameters: &[],
			identity: 0,
			static_values: &[],
			alpha_mode: resource_management::types::AlphaMode::Opaque,
		};
		let arms = [AssembledArm {
			key: "1",
			material: &material,
		}];
		let Err(error) = material_generator().displacement_program(&arms, &modules) else {
			panic!("a displacement that reads {reads} should fail to generate");
		};
		assert!(error.contains(expected), "{error}");
	}
}

/// Verifies a material whose surface reads `Pobject` outside `displacement` fails to bake, naming the property: only the
/// displacement stage supplies it.
#[test]
fn object_positions_are_read_only_by_displacement() {
	let modules = embedded_modules();
	let graph = graph(
		r#"{ nodes: [
			{ name: "object", node: "geompropvalue", geomprop: "Pobject", type: "vector3" },
			{ name: "surface", node: "surface", base_color: "object" },
		] }"#,
	);
	let Err(error) = material_generator().generate(&graph, &[], &modules) else {
		panic!("a base color that reads Pobject should fail to generate");
	};
	assert!(error.contains("Pobject"), "{error}");
}

/// Verifies only materials whose graph displaces take arms in the displacement shader, whatever their alpha mode, and
/// that its query reads variants of every alpha mode.
#[test]
fn displacement_shader_keeps_only_displacing_materials() {
	use resource_management::types::AlphaMode;

	let generator = material_generator();
	let (sway, plain) = (graph(SWAY_GRAPH), graph(DYNAMIC_GRAPH));
	let (sway_parameters, plain_parameters) = (sway_parameters(), dynamic_parameters());
	let static_values = [vec![0.5]];
	for alpha_mode in [AlphaMode::Opaque, AlphaMode::Mask(0.5), AlphaMode::Blend] {
		let key = |graph, parameters| {
			generator
				.assembled_key(
					DISPLACEMENT_SHADER,
					&AssembledMaterial {
						graph,
						parameters,
						identity: 4,
						static_values: &static_values,
						alpha_mode,
					},
				)
				.expect("the displacement shader ID")
		};
		assert_eq!(key(&sway, &sway_parameters), Some(displacement_arm_key(4, [0.5])));
		assert_eq!(key(&plain, &plain_parameters), None);
	}
	let query = generator
		.assembled_query(DISPLACEMENT_SHADER, Query::new("Variant"))
		.expect("the displacement shader ID");
	assert!(
		query.predicates.is_empty(),
		"the displacement shader must read variants of every alpha mode"
	);
}

/// Runs the displacement shader of the [`SWAY_GRAPH`] material, without its gust texture, on one vertex of an instance
/// placed twice its size at x = 10, and checks the moved object-space position, the previous position it keeps, and
/// the rest normal it copies into the instance's range.
///
/// The material sways along world x by `amplitude * gust * sin(time + x) * height`, with the object-space height, and
/// lifts along the world normal by `lift`, so the world offset turns back into object space through the model's scale
/// of two.
#[test]
fn displacement_moves_a_vertex_by_its_material_in_the_besl_vm() {
	let builtins = besl::Builtins::new();
	// The VM lays out no array inside a buffer struct, so it can't read the material table's texture slots. This graph
	// leaves the gust texture out; the link and platform compiler tests cover sampling.
	let untextured = SWAY_GRAPH
		.replace(
			r#"{ name: "gust_texel", node: "image", texture: "gust_map", type: "float", texcoord: "uv" },"#,
			"",
		)
		.replace(r#"in2: "gust_texel""#, "in2: 1.0");
	let executable = with_displacement_program(&untextured, "7", 0.5, |program| {
		compile(&besl::lex(&builtins, program).expect("the displacement program should link"))
	});

	const VERTICES: usize = 8;
	let (source, destination) = (1u32, 5u32);
	let rest = [1.0, 2.0, 0.0];
	let normal = super::super::geometry::encode_octahedral_unit_vector((0.0, 0.0, 1.0));
	let mut positions = executable.array_buffer("vertex_positions", VERTICES);
	positions.write(source as usize, Value::Vec3F(rest)).unwrap();
	// The position the last frame moved the vertex to, which the previous stream keeps.
	positions.write(destination as usize, Value::Vec3F([7.0, 8.0, 9.0])).unwrap();
	let mut normals = executable.array_buffer("vertex_normals", VERTICES);
	normals.write(source as usize, Value::Vec2U16(normal)).unwrap();
	let mut previous = executable.array_buffer("previous_vertex_positions", VERTICES);
	let mut uvs = executable.array_buffer("vertex_uvs", VERTICES);
	uvs.write(source as usize, Value::Vec2F16([half::f16::from_f32(0.5); 2]))
		.unwrap();

	// Twice the size, placed at x = 10, so the rest vertex is at 12, 4, 0 in the world.
	let mut meshes = executable.array_buffer("meshes", 1);
	meshes
		.write(
			Place::from(0).member("model"),
			Value::Mat4x3F([2.0, 0.0, 0.0, 0.0, 2.0, 0.0, 0.0, 0.0, 2.0, 10.0, 0.0, 0.0]),
		)
		.unwrap();
	// Material 0, whose dynamic parameters start at entry 3: the gust, then the lift.
	let block = 3u32;
	meshes
		.write(Place::from(0).member("material"), Value::U32(block << 16))
		.unwrap();
	let mut parameters = executable.array_buffer("material_parameters", 8);
	let (gust, lift) = (2.0, 0.25);
	parameters.write(block as usize, Value::Vec4F([gust, 0.0, 0.0, 0.0])).unwrap();
	parameters
		.write(block as usize + 1, Value::Vec4F([lift, 0.0, 0.0, 0.0]))
		.unwrap();
	let time = 0.5;
	let mut frame = executable.buffer("frame");
	frame.write("time", Value::F32(time)).unwrap();

	let mut push_constant = executable.push_constant_buffer();
	for (field, value) in [
		("source_vertex_base", source),
		("destination_vertex_base", destination),
		("vertex_count", 1),
		("instance_index", 0),
		("displacement_arm", 7),
		("previous", super::super::displacement::DisplacementPrevious::FromRange as u32),
	] {
		push_constant.write(field, Value::U32(value)).unwrap();
	}

	let mut descriptors = executable.bindings();
	descriptors.bind_buffer("vertex_positions", &mut positions);
	descriptors.bind_buffer("vertex_normals", &mut normals);
	descriptors.bind_buffer("previous_vertex_positions", &mut previous);
	descriptors.bind_buffer("vertex_uvs", &mut uvs);
	descriptors.bind_buffer("meshes", &mut meshes);
	descriptors.bind_buffer("material_parameters", &mut parameters);
	descriptors.bind_buffer("frame", &mut frame);
	descriptors.bind_push_constant(&mut push_constant);
	run_at(&executable, &mut descriptors, [0, 0]);

	let world = [12.0f32, 4.0, 0.0];
	// The height is the rest vertex's object-space y, not its world-space one.
	let sway = 0.5 * gust * (time + world[0]).sin() * rest[1];
	// The model scales every axis by two, so the object-space offset is half the world one.
	let expected = [rest[0] + sway / 2.0, rest[1], rest[2] + lift / 2.0];
	let read = |buffer: &besl::vm::Buffer, index: u32| match buffer.read(index as usize).unwrap() {
		Value::Vec3F(value) => value,
		other => panic!("Expected a position, found {other:?}."),
	};
	let moved = read(&positions, destination);
	for (axis, (actual, expected)) in moved.into_iter().zip(expected).enumerate() {
		assert!(
			(actual - expected).abs() < 0.001,
			"Axis {axis} of the moved vertex is {actual}, expected {expected}. The most likely cause is a world offset turned into object space with the wrong matrix."
		);
	}
	assert_eq!(read(&previous, destination), [7.0, 8.0, 9.0]);
	assert_eq!(normals.read(destination as usize).unwrap(), Value::Vec2U16(normal));
	assert_eq!(read(&positions, source), rest, "the rest vertex stays put");
}
