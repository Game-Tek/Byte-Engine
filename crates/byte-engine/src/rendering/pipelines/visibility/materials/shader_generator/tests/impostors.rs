//! Tests of the programs an `Impostor` domain material generates: its arms in the impostor raster shaders and in
//! material evaluation, and the graphs the domain rejects.

use resource_management::asset::impostor::IMPOSTOR_DOMAIN;

use super::*;

/// An `Impostor` domain graph that reads every geometric property the domain lists and tints the base color by a
/// dynamic parameter, as a project's own impostor material would.
const IMPOSTOR_GRAPH: &str = r#"{
	nodes: [
		{ name: "color", node: "geompropvalue", geomprop: "impostor_base_color", type: "vector3" },
		{ name: "normal", node: "geompropvalue", geomprop: "impostor_normal", type: "vector3" },
		{ name: "roughness", node: "geompropvalue", geomprop: "impostor_roughness", type: "float" },
		{ name: "metalness", node: "geompropvalue", geomprop: "impostor_metalness", type: "float" },
		{ name: "occlusion", node: "geompropvalue", geomprop: "impostor_occlusion", type: "float" },
		{ name: "coverage", node: "geompropvalue", geomprop: "impostor_coverage", type: "float" },
		{ name: "tint", node: "parameter", parameter: "tint", type: "vector3" },
		{ name: "tinted", node: "multiply", in1: "color", in2: "tint" },
		{ name: "surface", node: "surface", base_color: "tinted", normal: "normal", roughness: "roughness", metalness: "metalness", occlusion: "occlusion", opacity: "coverage" },
	],
}"#;

/// The variables an Impostor material declares, in binding order, and a dynamic tint.
fn impostor_parameters() -> Vec<MaterialParameter> {
	vec![
		parameter("albedo", ParameterKind::Texture),
		parameter("normal_depth", ParameterKind::Texture),
		parameter("surface", ParameterKind::Texture),
		parameter("frames", ParameterKind::Value(bemx::Type::Float)),
		parameter("projection", ParameterKind::Value(bemx::Type::Float)),
		parameter("tint", ParameterKind::Dynamic(bemx::Type::Vector3)),
	]
}

/// The static values of [`impostor_parameters`]: 16 frames, hemi-octahedral.
const IMPOSTOR_STATIC_VALUES: [&[f32]; 2] = [&[16.0], &[0.0]];

fn impostor_material<'a>(
	graph: &'a bemx::Graph,
	parameters: &'a [MaterialParameter],
	static_values: &'a [Vec<f32>],
) -> AssembledMaterial<'a> {
	AssembledMaterial {
		graph,
		parameters,
		identity: 7,
		static_values,
		alpha_mode: resource_management::types::AlphaMode::Mask(0.5),
		domain: IMPOSTOR_DOMAIN,
	}
}

/// Verifies an impostor material bakes no hit shader in a project that traces rays: rays hit the mesh's primitives instead.
#[test]
fn an_impostor_material_gets_no_hit_shader() {
	let (modules, graph, parameters) = (embedded_modules(), graph(IMPOSTOR_GRAPH), impostor_parameters());
	let hit = materials::hit_generator()
		.impostors()
		.generate_hit(&graph, &parameters, &modules, &mut |_| {})
		.expect("an impostor graph should bake while the project traces rays");
	assert!(hit.is_none());
}

/// Verifies both impostor raster shaders link with an impostor's arm, and without any.
#[test]
fn the_impostor_raster_programs_link() {
	let builtins = besl::Builtins::new();
	let modules = embedded_modules();
	let generator = material_generator().impostors();
	let graph = graph(IMPOSTOR_GRAPH);
	let parameters = impostor_parameters();
	let static_values = IMPOSTOR_STATIC_VALUES.map(<[f32]>::to_vec);
	let material = impostor_material(&graph, &parameters, &static_values);
	let key = impostor_arm_key(material.identity, static_values.concat()).to_string();
	let arms = [AssembledArm {
		key: &key,
		material: &material,
	}];
	for pass in [CoveragePass::Visibility, CoveragePass::Depth] {
		for arms in [&arms[..], &[]] {
			let program = generator
				.impostor_raster_program(pass, arms, &modules)
				.expect("the impostor arm should generate an impostor raster program");
			besl::lex(&builtins, program)
				.unwrap_or_else(|error| panic!("the impostor {pass:?} program should link: {error:?}"));
		}
	}
}

/// Verifies the opaque uber evaluation shaders link with an impostor's arm beside a mesh material's, in both modes
/// that assemble them.
#[test]
fn opaque_evaluation_links_with_an_impostor_arm() {
	let builtins = besl::Builtins::new();
	let modules = embedded_modules();
	let impostor_graph = graph(IMPOSTOR_GRAPH);
	let impostor_parameters = impostor_parameters();
	let impostor_values = IMPOSTOR_STATIC_VALUES.map(<[f32]>::to_vec);
	let mesh_graph = graph(DYNAMIC_GRAPH);
	let mesh_parameters = dynamic_parameters();
	let mesh_values = [vec![0.5]];
	let opaque = UberVariant::new(false, false);
	let materials = [
		impostor_material(&impostor_graph, &impostor_parameters, &impostor_values),
		AssembledMaterial {
			graph: &mesh_graph,
			parameters: &mesh_parameters,
			identity: 2,
			static_values: &mesh_values,
			alpha_mode: resource_management::types::AlphaMode::Opaque,
			domain: "World",
		},
	];
	let keys = materials
		.each_ref()
		.map(|material| uber_arm_key(material.identity, material.static_values.concat(), opaque).to_string());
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
	for mode in [MaterialEvaluationMode::Uber, MaterialEvaluationMode::Deferred] {
		let generator = material_generator_with(VisibilityFeatures {
			material_evaluation: mode,
			..VisibilityFeatures::default()
		});
		let program = generator
			.uber_program(opaque, &arms, &modules, &mut |_| {})
			.expect("the impostor and mesh arms should generate an uber program");
		besl::lex(&builtins, program).unwrap_or_else(|error| panic!("the {mode:?} uber program should link: {error:?}"));
	}
}

/// Verifies an Impostor material's own evaluation shader links, for the modes that bake one per material.
#[test]
fn an_impostor_material_evaluation_shader_links() {
	let builtins = besl::Builtins::new();
	let modules = embedded_modules();
	let generator = material_generator().impostors();
	let graph = graph(IMPOSTOR_GRAPH);
	let parameters = impostor_parameters();
	let (program, _) = generator
		.generate(&graph, &parameters, &[], &modules, &mut |_| {})
		.expect("the impostor graph should generate an evaluation program")
		.expect("the pipelines mode bakes a shader per material");
	besl::lex(&builtins, program).unwrap_or_else(|error| panic!("the impostor evaluation program should link: {error:?}"));
}

/// Verifies the Impostor domain rejects what the impostors reference leaves out of it: mesh geometry, images, the
/// outputs it doesn't bake, and a material without the variables its impostor binds.
#[test]
fn the_impostor_domain_rejects_what_it_leaves_out() {
	let modules = embedded_modules();
	let generator = material_generator().impostors();
	let rejected = [
		(
			r#"{ nodes: [{ name: "p", node: "position" }, { name: "surface", node: "surface", base_color: "p" }] }"#,
			impostor_parameters(),
		),
		(
			r#"{ nodes: [{ name: "c", node: "image", texture: "albedo", type: "vector3", texcoord: [0.5, 0.5] }, { name: "surface", node: "surface", base_color: "c" }] }"#,
			impostor_parameters(),
		),
		(
			r#"{ nodes: [{ name: "surface", node: "surface", displacement: [0.0, 1.0, 0.0] }] }"#,
			impostor_parameters(),
		),
		(IMPOSTOR_GRAPH, impostor_parameters()[..3].to_vec()),
	];
	for (source, parameters) in rejected {
		let graph = graph(source);
		assert!(
			generator.generate(&graph, &parameters, &[], &modules, &mut |_| {}).is_err(),
			"the Impostor domain should reject {source}"
		);
	}
}

/// Verifies the engine's default Impostor material, `byte_engine/rendering/impostor.bema`, generates linking raster and
/// evaluation programs with the variables it declares.
#[test]
fn the_default_impostor_material_links() {
	let builtins = besl::Builtins::new();
	let modules = embedded_modules();
	let generator = material_generator().impostors();
	let graph = graph(include_str!("../../../../../../../assets/rendering/impostor.bemx"));
	// The default material declares the impostor variables and nothing else.
	let parameters = impostor_parameters()[..5].to_vec();
	let static_values = IMPOSTOR_STATIC_VALUES.map(<[f32]>::to_vec);
	let material = impostor_material(&graph, &parameters, &static_values);
	let key = impostor_arm_key(material.identity, static_values.concat()).to_string();
	let arms = [AssembledArm {
		key: &key,
		material: &material,
	}];
	for pass in [CoveragePass::Visibility, CoveragePass::Depth] {
		let program = generator
			.impostor_raster_program(pass, &arms, &modules)
			.expect("the default impostor material should generate an impostor raster program");
		besl::lex(&builtins, program).unwrap_or_else(|error| panic!("its {pass:?} program should link: {error:?}"));
	}
	let (program, _) = generator
		.generate(&graph, &parameters, &[], &modules, &mut |_| {})
		.expect("the default impostor material should generate an evaluation program")
		.expect("the pipelines mode bakes a shader per material");
	besl::lex(&builtins, program).unwrap_or_else(|error| panic!("its evaluation program should link: {error:?}"));
}
