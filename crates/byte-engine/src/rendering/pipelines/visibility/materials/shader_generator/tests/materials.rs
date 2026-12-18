//! Tests of material evaluation, uber programs, coverage shaders, and hit shaders.

use super::*;

/// Verifies the packed C0 tangent defines Type C horizontal angles without a world-axis singularity.
#[test]
pub(super) fn ies_profile_uv_uses_the_uploaded_orientation_frame_in_the_besl_vm() {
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
pub(super) fn dynamic_parameters_read_the_instance_parameter_block() {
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
		resource_management::shader::graph::dependency_order(&root, &main)
			.iter()
			.any(|node| root.name(*node) == Some("material_parameters")),
		"Material evaluation should read `material_parameters`."
	);
}

/// Verifies a graph that reads a parameter the material does not declare, or a dynamic one with another type, is
/// reported by the parameter's name.
#[test]
pub(super) fn a_graph_reading_an_undeclared_or_mistyped_parameter_is_reported() {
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
pub(super) fn material_evaluation_without_a_feature_reaches_none_of_its_images() {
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
		resource_management::shader::graph::dependency_order(&root, &main)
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
		virtual_shadows: true,
		subsurface: true,
		shading_rate: true,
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
pub(super) fn skin_material_writes_subsurface_images_only_when_built_in() {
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
		resource_management::shader::graph::dependency_order(&root, &main)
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
pub(super) async fn material_evaluation_lowers_to_the_platform_shader_language() {
	let builtins = besl::Builtins::new();
	let modules = embedded_modules();
	use resource_management::shader::ShaderGenerationSettings;
	use resource_management::shader::besl::backends::platform::{PlatformShaderCompiler, PlatformToolchain};

	// The textured graph reaches every optional reconstruction: texture coordinates, the tangent frame, and samples.
	// The world-mapped graph samples at computed coordinates. The dynamic graph reads the parameter buffer at every
	// value width.
	for (source, parameters) in [
		(TEXTURED_GRAPH, textured_parameters()),
		(WORLD_MAPPED_GRAPH, textured_parameters()),
		(RELIEF_GRAPH, textured_parameters()),
		(BACKDROP_GRAPH, textured_parameters()),
		(TRANSLUCENT_GRAPH, textured_parameters()),
		(SKIN_GRAPH, textured_parameters()),
		(DYNAMIC_GRAPH, dynamic_parameters()),
	] {
		let graph = graph(source);
		// Subsurface scattering is left out by default; build it in so its writes reach the platform compiler too.
		let shader = material_generator_with(VisibilityFeatures {
			subsurface: true,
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
pub(super) fn with_uber_programs(check: impl Fn(UberVariant, Node<'_>)) {
	with_assembled_programs(
		VisibilityFeatures {
			material_evaluation: MaterialEvaluationMode::Uber,
			subsurface: true,
			..Default::default()
		},
		check,
	);
}

/// Builds the arms [`with_uber_programs`] describes for a generator built with `features`, whose mode assembles
/// materials, and runs `check` on each variant's program.
pub(super) fn with_assembled_programs(features: VisibilityFeatures, check: impl Fn(UberVariant, Node<'_>)) {
	let modules = embedded_modules();
	let generator = material_generator_with(features);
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
		domain: "World",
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
pub(super) fn uber_material_evaluation_produces_valid_besl() {
	let builtins = besl::Builtins::new();
	with_uber_programs(|variant, program| {
		besl::lex(&builtins, program).unwrap_or_else(|error| panic!("the uber program should link ({variant:?}): {error:?}"));
	});
}

/// Verifies an uber material evaluation program lowers to the running platform's shader language and compiles there.
#[cfg(target_os = "macos")]
#[compio::test]
pub(super) async fn uber_material_evaluation_lowers_to_the_platform_shader_language() {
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
		// The transparent phase draws its shaders forward, as fragments; the opaque phase dispatches its shaders.
		let settings = if variant.transparent {
			ShaderGenerationSettings::fragment()
		} else {
			ShaderGenerationSettings::compute(utils::Extent::square(8))
		}
		.name("uber_material_evaluation".to_string());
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
pub(super) const MASKED_GRAPH: &str = r#"{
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
pub(super) fn masked_parameters() -> Vec<MaterialParameter> {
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
pub(super) fn coverage_shaders_produce_valid_besl() {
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
		domain: "World",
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
pub(super) fn masked_coverage_ramps_over_one_pixel_around_the_cutoff_in_the_besl_vm() {
	let results = run_helper_test(
		r#"
		covered: fn (opacity: f32, cutoff: f32, opacity_width: f32, threshold: f32) -> f32 {
			when masked_coverage(opacity, cutoff, opacity_width, threshold) {
				true => {
					return 1.0;
				}
				false => {}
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
pub(super) fn coverage_shaders_reject_opacity_that_reads_unavailable_values() {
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
			domain: "World",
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

/// Verifies `sceneposition` rebuilds the world position of the backdrop from its reverse-Z depth through the screen
/// view constants and the camera's inverse view, at the screen's middle and off it, at a wide aspect ratio, and on the
/// sky, which lies on the far plane.
#[test]
pub(super) fn backdrop_position_rebuilds_world_positions_in_the_besl_vm() {
	let executable = compile_with(
		r#"
		main: fn (input: StageInput, material_evaluation: MaterialEvaluation, scene: Scene) -> void {
			results.centre = backdrop_position(material_evaluation, scene.views.views[0].inverse_view, vec2f(0.5, 0.5));
			results.corner = backdrop_position(material_evaluation, scene.views.views[0].inverse_view, vec2f(0.75, 0.25));
			results.sky = backdrop_position(material_evaluation, scene.views.views[0].inverse_view, vec2f(0.25, 0.75));
		}
		"#,
		vec![
			parse_besl_function(BACKDROP_POSITION_SOURCE),
			results_binding(members("vec3f", &["centre", "corner", "sky"]), 0),
		],
	);
	// A vertical field of view of 90 degrees reaches one unit up per unit of depth, and an aspect ratio of two twice as
	// far across, so the projection's scales are 0.5 and 1. These are the constants `screen_view_data` builds from them
	// for a 4 by 2 pixel pyramid. The camera stands ten units along x.
	let mut screen_view = executable.buffer("half_resolution_view");
	screen_view.write("pixel_to_ray_mul", Value::Vec2F([1.0, -1.0])).unwrap();
	screen_view.write("pixel_to_ray_add", Value::Vec2F([-1.5, 0.5])).unwrap();
	screen_view.write("view_z_sign", Value::F32(1.0)).unwrap();
	// Depth unprojects as 1 / (d + 1/128): the far plane lies 128 units away, and 4 units lie at d = 1/4 - 1/128.
	screen_view.write("depth_unproject_numerator", Value::F32(1.0)).unwrap();
	screen_view
		.write("depth_unproject_denominator_offset", Value::F32(1.0 / 128.0))
		.unwrap();
	let mut views = executable.buffer("views");
	views
		.write(
			Place::from(0).member("inverse_view"),
			Value::Mat4x3F([1.0, 0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0, 1.0, 10.0, 0.0, 0.0]),
		)
		.unwrap();
	// The bottom-left texel shows the sky, whose reverse-Z depth is 0.
	let surface = [0.25 - 1.0 / 128.0, 0.0, 0.0, 1.0];
	let mut depth = Texture::from_texels(2, 2, &[surface, surface, [0.0; 4], surface]);
	let mut results = executable.buffer("results");
	let mut descriptors = executable.bindings();
	descriptors.bind_buffer("views", &mut views);
	descriptors.bind_buffer("half_resolution_view", &mut screen_view);
	descriptors.bind_texture("backdrop_depth", &mut depth);
	descriptors.bind_buffer("results", &mut results);
	run_at(&executable, &mut descriptors, [0, 0]);

	for (name, expected) in [
		("centre", [10.0, 0.0, 4.0]),
		("corner", [14.0, 2.0, 4.0]),
		("sky", [-118.0, -64.0, 128.0]),
	] {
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
pub(super) fn coverage_shaders_keep_only_masked_materials() {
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
		domain: "World",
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
pub(super) fn hit_generator() -> VisibilityShaderGenerator {
	material_generator_with(VisibilityFeatures {
		surfel_gi: true,
		..Default::default()
	})
}

/// A project that leaves surfel GI out traces no rays, so its materials get no hit shaders.
#[test]
pub(super) fn materials_get_hit_shaders_only_with_surfel_gi() {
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
pub(super) async fn material_hit_shaders_lower_to_the_platform_shader_language() {
	let builtins = besl::Builtins::new();
	let modules = embedded_modules();
	use resource_management::shader::ShaderGenerationSettings;
	use resource_management::shader::besl::backends::platform::{PlatformShaderCompiler, PlatformToolchain};

	// Textures sampled through ray cones, at the mesh's coordinates and at computed ones, a tangent frame, static and
	// dynamic parameters, and emission.
	for (source, parameters) in [
		(TEXTURED_GRAPH, textured_parameters()),
		(WORLD_MAPPED_GRAPH, textured_parameters()),
		(RELIEF_GRAPH, textured_parameters()),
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

/// Verifies a march over a height texture ends where the reference specifies: flat relief at height one moves
/// nothing, relief at the bottom moves the whole reach, relief at one height is met at that depth, and a step is met
/// on the line between the two samples around it.
#[test]
pub(super) fn height_field_march_ends_where_the_ray_meets_the_relief() {
	let executable = compile_with(
		r#"
		main: fn (scene: Scene) -> void {
			let uv: vec2f = vec2f(0.5, 0.5);
			let still: vec2f = vec2f(0.0, 0.0);
			results.hit = march_height_field(scene, 0, uv, still, still, inputs.view, 0.1, 4.0, 4.0);
		}
		"#,
		vec![
			parse_besl_function(MATERIAL_TEXTURE_LEVEL_SOURCE),
			parse_besl_function(MARCH_HEIGHT_FIELD_SOURCE),
			Node::binding("inputs", Node::buffer(vec![Node::member("view", "vec3f")]), 0, true, false),
			results_binding(vec![Node::member("hit", "vec2f")], 1),
		],
	);
	// With the viewer at (0.6, 0, 0.8), the reach is 0.1 × 0.6 / 0.8 = 0.075 toward negative u; with the viewer along
	// the bitangent, which points toward negative v, it runs toward positive v.
	for (height, view, expected) in [
		(1.0, [0.6, 0.0, 0.8], [0.5, 0.5]),
		(0.0, [0.6, 0.0, 0.8], [0.425, 0.5]),
		(0.0, [0.0, 0.6, 0.8], [0.5, 0.575]),
		(0.0, [0.0, 0.0, 1.0], [0.5, 0.5]),
		// Steps at depths 0.25 and 0.5 leave the ray 0.125 above and 0.125 below the relief.
		(0.625, [0.6, 0.0, 0.8], [0.471875, 0.5]),
	] {
		let mut texture = Texture::new(1, 1).expect("A one-texel texture is valid.");
		texture.write([0, 0], [height, 0.0, 0.0, 1.0]).expect("The texel is inside.");
		let mut inputs = executable.buffer("inputs");
		let mut results = executable.buffer("results");
		inputs.write("view", Value::Vec3F(view)).expect("march view");
		let mut descriptors = executable.bindings();
		descriptors.bind_texture(("textures", 0), &mut texture);
		descriptors.bind_buffer("inputs", &mut inputs);
		descriptors.bind_buffer("results", &mut results);
		run_at(&executable, &mut descriptors, [0, 0]);
		let Value::Vec2F(hit) = results.read("hit").expect("march hit") else {
			panic!("Unexpected hit type.");
		};
		assert!(
			hit.iter()
				.zip(expected)
				.all(|(hit, expected)| (hit - expected).abs() < 0.0001),
			"height {height} seen from {view:?}: hit {hit:?}, expected {expected:?}"
		);
	}
}

/// Verifies a displacement and a masked opacity that depend on a parallax march are refused, since neither stage sees
/// the surface from the viewer.
#[test]
pub(super) fn passes_without_a_view_refuse_parallax() {
	for input in ["opacity", "displacement"] {
		let graph = graph(&format!(
			r#"{{ nodes: [
				{{ name: "relief", node: "parallax", texture: "base_color" }},
				{{ name: "opacity", node: "extract", in: "relief" }},
				{{ name: "displacement", node: "combine", in1: "relief", in2: 0.0 }},
				{{ name: "surface", node: "surface", {input}: "{input}" }},
			] }}"#
		));
		let parameters = textured_parameters();
		let lowered = if input == "opacity" {
			material::coverage_body(&graph, &parameters)
		} else {
			material::displacement_body(&graph, &parameters)
		};
		assert!(lowered.is_err(), "{input} lowered a parallax march");
	}
}

/// Verifies cone PCF evaluates its receiver plane at each fetched shadow texel center.
#[test]
pub(super) fn cone_shadow_receiver_plane_depth_gradient_executes_in_the_besl_vm() {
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

/// Verifies an evaluation pipeline is specialized for its phase, the project's tile threshold, and its static values,
/// each at its reserved ID, and a closest-hit shader for its static values alone, at the same IDs.
#[test]
pub(super) fn evaluation_specializations_hold_the_tile_threshold_and_the_static_values() {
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
		evaluation_specializations(64, &values),
		[SpecializationConstant {
			id: TILE_THRESHOLD_SPECIALIZATION_ID,
			value: SpecializationValue::U32(64),
		},]
		.into_iter()
		.chain(variables)
		.collect::<Vec<_>>()
	);
}

/// Declares the `tile_threshold` specialization constant the list source reads, as the generator declares it.
pub(super) fn tile_threshold_specialization() -> Node<'static> {
	Node::specialization("tile_threshold", "u32", TILE_THRESHOLD_SPECIALIZATION_ID)
}

/// Compiles `program` for the VM with its list source specialized for tile threshold `threshold`.
pub(super) fn compile_at_tile_threshold(program: &besl::Program, threshold: u32) -> besl::vm::ExecutableProgram {
	let mut specializations = besl::vm::SpecializationValues::new();
	specializations.set("tile_threshold", Value::U32(threshold));
	besl::vm::ExecutableProgram::compile_with_specializations(program, &specializations)
		.expect("The list source failed to compile for the BESL VM.")
}

/// Verifies the list source of a tile list shades each pixel of its slot exactly once, and no pixel of another slot, in
/// whichever order the workgroups run. At the default threshold a pixel comes through its tile or through the claim of
/// an idle thread: one another slot's pixel left idle, one past the last tile, or one of a workgroup after the tiles. At
/// 64, every pixel of a listed tile is the slot's, and the threads after the tiles' take the pixels in order. Under
/// variable rate shading, a pixel whose block's anchor shows its triangle is filled instead, so it is shaded zero times
/// and its thread in a listed tile stays idle, as the prepasses count it.
#[test]
pub(super) fn tile_list_threads_shade_each_pixel_of_their_slot_once_in_the_besl_vm() {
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
			.chain(visibility_shader_module(false, false))
			.collect(),
	);
	// The counts are atomic, so the results buffer is read-write.
	root.add(vec![Node::binding(
		"results",
		Node::buffer(vec![Node::member("shaded", "atomicu32[384]")]),
		0,
		true,
		true,
	)]);
	root.add(vec![tile_threshold_specialization()]);
	let mut program = besl::lex(&builtins, root).expect("tile list source links");
	let main = program.get_main().unwrap();
	besl::optimization::optimize(&mut program, &main);
	let default_threshold = u32::from(crate::rendering::pipelines::visibility::materials::features::DEFAULT_TILE_THRESHOLD);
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
	// Variable rate shading: slot 0 covers tile (0, 0) whole, which shades at rate 2 x 1 and so keeps 32 shaded pixels,
	// enough to list it with 32 idle threads. Tile (1, 0) shades at 2 x 2, so of slot 0's first three pixels there the
	// middle one is filled from its anchor; slot 1 covers the rest of that tile.
	let coarse = move |x: u32, y: u32| match (x / 8, y / 8) {
		(0, 0) => Some(0),
		_ if first(x, y, 3) => Some(0),
		(1, 0) => Some(1),
		_ => None,
	};
	// The rate texel of each tile: log2 of the rates in bits 0-3 and the anchor at the block's corner.
	let coarse_rates = |tile_x: u32, tile_y: u32| match (tile_x, tile_y) {
		(0, 0) => 1,
		(1, 0) => 5,
		_ => 0,
	};
	let full_rate = |_: u32, _: u32| 0;
	type SlotOf = Box<dyn Fn(u32, u32) -> Option<u32>>;
	type RateOf = Box<dyn Fn(u32, u32) -> u32>;
	let cases: [(usize, Vec<[u32; 2]>, SlotOf, RateOf, u32, bool); 8] = [
		(0, vec![[0, 0]], Box::new(partial(31)), Box::new(full_rate), 2, false),
		(0, vec![[0, 0]], Box::new(partial(31)), Box::new(full_rate), 2, true),
		(0, vec![[0, 0]], Box::new(partial(3)), Box::new(full_rate), 1, false),
		(
			1,
			vec![[0, 0], [1, 0], [0, 1]],
			Box::new(whole(30)),
			Box::new(full_rate),
			3,
			false,
		),
		(
			1,
			vec![[0, 0], [1, 0], [0, 1]],
			Box::new(whole(30)),
			Box::new(full_rate),
			3,
			true,
		),
		(
			1,
			vec![[0, 0], [1, 0], [0, 1]],
			Box::new(whole(10)),
			Box::new(full_rate),
			2,
			false,
		),
		(0, vec![[0, 0]], Box::new(coarse), Box::new(coarse_rates), 1, false),
		(0, vec![[0, 0]], Box::new(coarse), Box::new(coarse_rates), 1, true),
	];
	for (threshold_index, listed_tiles, slot_of, rate_of, groups, reversed) in cases {
		// Whether a pixel takes its block's anchor's shading: the anchor rule of the rendering reference, applied to the
		// fixture's slots, which each draw one triangle.
		let filled = |x: u32, y: u32| {
			let texel = rate_of(x / 8, y / 8);
			let (rate_x, rate_y) = (1 << (texel & 3), 1 << ((texel >> 2) & 3));
			let anchor = [
				x - x % rate_x + ((texel >> 4) & 3) % rate_x,
				y - y % rate_y + ((texel >> 6) & 3) % rate_y,
			];
			anchor != [x, y] && anchor[0] < WIDTH && anchor[1] < HEIGHT && slot_of(anchor[0], anchor[1]) == slot_of(x, y)
		};
		let mut rates = Texture::new(WIDTH / 8, HEIGHT / 8).unwrap();
		for tile_y in 0..HEIGHT / 8 {
			for tile_x in 0..WIDTH / 8 {
				rates.write_u32([tile_x, tile_y], rate_of(tile_x, tile_y)).unwrap();
			}
		}
		let executable = &executables[threshold_index];
		let mut visibility = Texture::new(WIDTH, HEIGHT).unwrap();
		let mut listed_pixels = Vec::new();
		let mut idle_threads = 0;
		for y in 0..HEIGHT {
			for x in 0..WIDTH {
				let slot = slot_of(x, y);
				// Mesh `slot` draws the pixel, as triangle zero of its meshlet zero.
				visibility
					.write_u32([x, y], instance_visibility(slot.unwrap_or(u32::MAX)))
					.unwrap();
				if listed_tiles.contains(&[x / 8, y / 8]) {
					idle_threads += u32::from(slot != Some(0) || filled(x, y));
				} else if slot == Some(0) && !filled(x, y) {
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
		let mut mesh_instances = executable.array_buffer("mesh_instances", 2);
		let mut work = identity_work(executable, 2);
		let mut evaluations = executable.buffer("material_evaluations");
		for (member, value) in [
			("material_tiles", tiles),
			("material_pixels", pixels),
			("material_idle_threads", idle_threads),
		] {
			counts.write(Place::from(member).at(0), Value::U32(value)).unwrap();
		}
		offsets.write(0, Value::U32(3)).unwrap();
		for (entry, [x, y]) in listed_tiles.iter().enumerate() {
			mapping
				.write(3 + entry, Value::Vec2U16([*x as u16 + 1, *y as u16 + 1]))
				.unwrap();
		}
		for (entry, pixel) in listed_pixels.iter().enumerate() {
			mapping.write(3 + tiles as usize + entry, Value::Vec2U16(*pixel)).unwrap();
		}
		for mesh in [0, 1] {
			mesh_instances
				.write(Place::from(mesh).member("material"), Value::U32(mesh as u32))
				.unwrap();
			evaluations.write(mesh, Value::U32(mesh as u32)).unwrap();
		}
		let mut push_constant = executable.push_constant_buffer();
		let mut results = executable.buffer("results");

		let order: Vec<u32> = if reversed {
			(0..groups).rev().collect()
		} else {
			(0..groups).collect()
		};
		for group in order {
			let mut descriptors = executable.bindings();
			descriptors.bind_buffer("material_count", &mut counts);
			descriptors.bind_buffer("material_offset", &mut offsets);
			descriptors.bind_buffer("pixel_mapping", &mut mapping);
			descriptors.bind_buffer("material_claims", &mut claims);
			descriptors.bind_buffer("mesh_instances", &mut mesh_instances);
			descriptors.bind_buffer("material_evaluations", &mut evaluations);
			descriptors.bind_buffer("mesh_dispatch_work", &mut work);
			descriptors.bind_image("visibility", &mut visibility);
			descriptors.bind_image("shading_rate", &mut rates);
			descriptors.bind_push_constant(&mut push_constant);
			descriptors.bind_buffer("results", &mut results);
			let lanes: [besl::vm::Lane; 128] = std::array::from_fn(|lane| besl::vm::Lane {
				thread_idx: lane as u32,
				thread_id: [group * 128 + lane as u32, 0],
				..besl::vm::Lane::default()
			});
			executable
				.run_workgroup(&mut descriptors, &crate::rendering::shaders::shader_vm_test::config(), &lanes)
				.expect(
					"The tile list source failed in the BESL VM. The most likely cause is a subgroup collective that not every lane reaches.",
				);
		}

		for y in 0..HEIGHT {
			for x in 0..WIDTH {
				let shaded = results
					.read_as::<u32>(Place::from("shaded").at((y * WIDTH + x) as usize))
					.unwrap();
				let expected = u32::from(slot_of(x, y) == Some(0) && !filled(x, y));
				assert_eq!(
					shaded, expected,
					"Pixel ({x}, {y}) was shaded {shaded} times ({tiles} tiles, {pixels} pixels, reversed {reversed}). The most likely cause is a claim past the slot's pixels, or a dispatch with fewer idle threads than pixels."
				);
			}
		}
	}
}

/// Verifies the impostor bake shader links with opaque and masked arms, and without any.
#[test]
pub(super) fn the_impostor_bake_program_links() {
	let builtins = besl::Builtins::new();
	let modules = embedded_modules();
	let generator = material_generator();
	let (masked, plain) = (graph(MASKED_GRAPH), graph(DYNAMIC_GRAPH));
	let (masked_parameters, plain_parameters) = (masked_parameters(), dynamic_parameters());
	let static_values = [vec![vec![0.5]], vec![vec![0.75]]];
	let keys = [
		super::super::impostor_bake_arm_key(1, static_values[0].concat()).to_string(),
		super::super::impostor_bake_arm_key(2, static_values[1].concat()).to_string(),
	];
	let material = |graph, parameters, static_values, alpha_mode| AssembledMaterial {
		graph,
		parameters,
		identity: 0,
		static_values,
		alpha_mode,
		domain: "World",
	};
	let materials = [
		material(
			&masked,
			&masked_parameters,
			&static_values[0],
			resource_management::types::AlphaMode::Mask(0.5),
		),
		material(
			&plain,
			&plain_parameters,
			&static_values[1],
			resource_management::types::AlphaMode::Opaque,
		),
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
		let program = generator
			.impostor_bake_program(arms, &modules)
			.expect("the test arms should generate an impostor bake program");
		besl::lex(&builtins, program).unwrap_or_else(|error| panic!("the impostor bake program should link: {error:?}"));
	}
}
