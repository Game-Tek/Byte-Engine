//! Tests of material evaluation, uber programs, coverage shaders, and hit shaders.

use super::*;

pub(super) fn program_reaches(root: &besl::Program, name: &str) -> bool {
	let main = root.get_main().expect("main");
	resource_management::shader::graph::dependency_order(root, &main)
		.iter()
		.any(|node| root.name(*node) == Some(name))
}

fn world_material<'a>(
	graph: &'a bemx::Graph,
	parameters: &'a [MaterialParameter],
	static_values: &'a [Vec<f32>],
	alpha_mode: resource_management::types::AlphaMode,
) -> AssembledMaterial<'a> {
	AssembledMaterial {
		graph,
		parameters,
		identity: 0,
		static_values,
		alpha_mode,
		domain: "World",
	}
}

/// Runs `check` with the arms of two decal materials: [`TEXTURED_GRAPH`], which samples images, reads a static
/// parameter, and sets a normal map, and [`DYNAMIC_GRAPH`], which reads dynamic parameters and sets `opacity` and
/// `emission`. Their parameters share names with the surface materials the tests embed them in.
pub(super) fn with_decal_arms<R>(check: impl FnOnce(&[AssembledArm<'_>]) -> R) -> R {
	let (textured, dynamic) = (graph(TEXTURED_GRAPH), graph(DYNAMIC_GRAPH));
	let (tp, dp) = (textured_parameters(), dynamic_parameters());
	let (tint, roughness) = ([vec![0.5, 0.5, 0.5, 1.0]], [vec![0.9]]);
	let keys = [
		decal_arm_key(7, tint.concat()).to_string(),
		decal_arm_key(8, roughness.concat()).to_string(),
	];
	let decal = |graph, parameters, static_values| AssembledMaterial {
		graph,
		parameters,
		identity: 0,
		static_values,
		alpha_mode: resource_management::types::AlphaMode::Opaque,
		domain: DECAL_DOMAIN,
	};
	let materials = [decal(&textured, &tp, &tint), decal(&dynamic, &dp, &roughness)];
	check(&[
		AssembledArm {
			key: &keys[0],
			material: &materials[0],
		},
		AssembledArm {
			key: &keys[1],
			material: &materials[1],
		},
	])
}

#[test]
pub(super) fn ies_profile_uv_uses_the_uploaded_orientation_frame_in_the_besl_vm() {
	let executable = compile_with(
		r#"
		main: fn () -> void {
			for (let index: u32 = 0; index < 5; index = index + 1) {
				results.values[index] = ies_profile_uv(inputs.emission_directions[index], inputs.axes[index], inputs.c0_tangents[index]);
			}
		}
		"#,
		vec![
			parse_besl_function(DECODE_OCTAHEDRAL_NORMAL_SOURCE),
			parse_besl_function(IES_PROFILE_UV_SOURCE),
			Node::binding(
				"inputs",
				Node::buffer(vec![
					Node::member_array("emission_directions", "vec3f", 5),
					Node::member_array("axes", "vec3f", 5),
					Node::member_array("c0_tangents", "vec2u16", 5),
				]),
				0,
				true,
				false,
			),
			results_binding(vec![Node::member_array("values", "vec2f", 5)], 1),
		],
	);
	let cases = [
		([1.0, 0.0, 0.0], [0.0, 0.0, 1.0], [65535, 32768], [0.0, 0.5]),
		([0.0, 1.0, 0.0], [0.0, 0.0, 1.0], [65535, 32768], [0.25, 0.5]),
		([0.0, 1.0, 0.0], [0.0, 0.0, 1.0], [32768, 65535], [0.0, 0.5]),
		([-1.0, 0.0, 0.0], [0.0, 0.0, 1.0], [32768, 65535], [0.25, 0.5]),
		([1.0, 0.0, 0.0], [0.0, 1.0, 0.0], [65535, 32768], [0.0, 0.5]),
	];
	let (mut inputs, mut results) = (executable.buffer("inputs"), executable.buffer("results"));
	for (i, (dir, axis, c0, _)) in cases.iter().enumerate() {
		inputs
			.write(Place::from("emission_directions").at(i), Value::Vec3F(*dir))
			.expect("dir");
		inputs.write(Place::from("axes").at(i), Value::Vec3F(*axis)).expect("axis");
		inputs
			.write(Place::from("c0_tangents").at(i), Value::Vec2U16(*c0))
			.expect("c0");
	}
	let mut descriptors = executable.bindings();
	descriptors.bind_buffer("inputs", &mut inputs);
	descriptors.bind_buffer("results", &mut results);
	run_at(&executable, &mut descriptors, [0, 0]);

	for (i, (_, _, _, expected)) in cases.iter().enumerate() {
		let Value::Vec2F(actual) = results.read(i).expect("IES UV") else {
			panic!("expected vec2f")
		};
		let dx = (actual[0] - expected[0]).abs();
		assert!(
			dx.min(1.0 - dx) <= 0.0001 && (actual[1] - expected[1]).abs() <= 0.0001,
			"IES UV {actual:?} != {expected:?}"
		);
	}
}

#[test]
pub(super) fn dynamic_parameters_read_the_instance_parameter_block() {
	let (builtins, modules, g, p) = (
		besl::Builtins::new(),
		embedded_modules(),
		graph(DYNAMIC_GRAPH),
		dynamic_parameters(),
	);
	let shader = material_generator()
		.generate(&g, &p, &[], &modules, &mut |_| {})
		.expect("generate")
		.expect("shader")
		.0;
	let besl::parser::Nodes::Scope { children, .. } = shader.node() else {
		panic!("expected scope")
	};
	for name in ["tint", "glow", "glow_color"] {
		assert!(
			children.iter().all(|c| c.name() != Some(name)),
			"dynamic `{name}` should not specialize"
		);
	}
	assert!(children.iter().any(|c| matches!(
		c.node(),
		besl::parser::Nodes::Specialization { name: "roughness", r#type: "f32", id, .. }
		if *id == material_variable_specialization_id(1)
	)));
	let root = besl::lex(&builtins, shader).expect("link");
	assert!(program_reaches(&root, "material_parameters"));
}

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
			.generate(&graph(source), &parameters, &[], &modules, &mut |_| {})
			.expect_err("should fail");
		assert!(error.contains(name), "{error}");
	}
}

#[test]
pub(super) fn material_evaluation_without_a_feature_reaches_none_of_its_images() {
	let (builtins, modules) = (besl::Builtins::new(), embedded_modules());
	let graph = graph(r#"{ nodes: [{ name: "surface", node: "surface", base_color: [1.0, 1.0, 1.0] }] }"#);
	let reaches = |features, binding: &str| {
		let shader = material_generator_with(features)
			.generate(&graph, &[], &[], &modules, &mut |_| {})
			.expect("gen")
			.expect("shader")
			.0;
		program_reaches(&besl::lex(&builtins, shader).expect("link"), binding)
	};
	let every = VisibilityFeatures {
		gtao: true,
		cortao: true,
		ssgi: true,
		surfel_gi: true,
		probe_gi: true,
		baked_gi: true,
		contact_shadows: true,
		virtual_shadows: true,
		subsurface: true,
		decals: true,
		shading_rate: true,
		shadowed_suns: 4,
		debug_views: true,
		material_evaluation: Default::default(),
	};
	for (features, binding) in [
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
		(
			VisibilityFeatures {
				decals: false,
				..Default::default()
			},
			"decal_table",
		),
		(
			VisibilityFeatures {
				decals: false,
				..Default::default()
			},
			"decal_cluster_masks",
		),
	] {
		assert!(reaches(every, binding), "should reach `{binding}`");
		assert!(!reaches(features, binding), "reached `{binding}` without its feature");
	}
	let surfels_alone = VisibilityFeatures { ssgi: false, ..every };
	assert!(reaches(surfels_alone, "indirect_diffuse_history"));
	assert!(!reaches(surfels_alone, "diffuse_radiance_map"));
}

#[test]
pub(super) fn skin_material_writes_subsurface_images_only_when_built_in() {
	let (builtins, modules, skin, params) = (
		besl::Builtins::new(),
		embedded_modules(),
		graph(SKIN_GRAPH),
		textured_parameters(),
	);
	let reaches = |subsurface, binding: &str| {
		let shader = material_generator_with(VisibilityFeatures {
			subsurface,
			..Default::default()
		})
		.generate(&skin, &params, &[], &modules, &mut |_| {})
		.expect("gen")
		.expect("shader")
		.0;
		program_reaches(&besl::lex(&builtins, shader).expect("link"), binding)
	};
	for binding in ["subsurface_diffuse", "subsurface_shape", "subsurface_albedo"] {
		assert!(reaches(true, binding), "skin should write `{binding}`");
		assert!(!reaches(false, binding), "`{binding}` written without subsurface");
	}
	assert!(reaches(true, "burley_transmittance"));
}

#[cfg(any(target_os = "macos", target_os = "linux"))]
#[compio::test]
pub(super) async fn material_evaluation_lowers_to_the_platform_shader_language() {
	use resource_management::shader::ShaderGenerationSettings;
	use resource_management::shader::besl::backends::platform::{PlatformShaderCompiler, PlatformToolchain};

	let (builtins, modules) = (besl::Builtins::new(), embedded_modules());
	let generator = material_generator_with(VisibilityFeatures {
		subsurface: true,
		..Default::default()
	});
	let settings = ShaderGenerationSettings::compute(utils::Extent::line(128)).name("material_evaluation".to_string());
	for (source, parameters) in [
		(TEXTURED_GRAPH, textured_parameters()),
		(WORLD_MAPPED_GRAPH, textured_parameters()),
		(RELIEF_GRAPH, textured_parameters()),
		(BACKDROP_GRAPH, textured_parameters()),
		(TRANSLUCENT_GRAPH, textured_parameters()),
		(SKIN_GRAPH, textured_parameters()),
		(DYNAMIC_GRAPH, dynamic_parameters()),
	] {
		let g = graph(source);
		// Once alone, and once with the decal materials every opaque shader of a project with decals embeds.
		for decals in [false, true] {
			let mut root = with_decal_arms(|arms| {
				let embedded = if decals { arms } else { &[] };
				let shader = generator
					.generate(&g, &parameters, embedded, &modules, &mut |_| {})
					.expect("gen")
					.expect("shader")
					.0;
				besl::lex(&builtins, shader).expect("link")
			});
			PlatformShaderCompiler::new()
				.generate(&PlatformToolchain::new(), &settings, &mut root)
				.await
				.expect("platform compile");
		}
	}
}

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

pub(super) fn with_assembled_programs(features: VisibilityFeatures, check: impl Fn(UberVariant, Node<'_>)) {
	use resource_management::types::AlphaMode::Opaque;

	let (modules, generator) = (embedded_modules(), material_generator_with(features));
	let (textured, dynamic, translucent) = (graph(TEXTURED_GRAPH), graph(DYNAMIC_GRAPH), graph(TRANSLUCENT_GRAPH));
	let (tp, dp) = (textured_parameters(), dynamic_parameters());
	let tints = [vec![vec![1.0, 0.5, 0.25, 1.0]], vec![vec![-0.5, 0.0, 2.0, 0.5]]];
	let roughness = [vec![0.75]];
	let opaque = UberVariant::new(false, false);
	let keys = [
		uber_arm_key(1, tints[0].concat(), opaque).to_string(),
		uber_arm_key(1, tints[1].concat(), opaque).to_string(),
		uber_arm_key(2, roughness.concat(), opaque).to_string(),
		uber_arm_key(3, tints[0].concat(), UberVariant::new(false, true)).to_string(),
	];
	let materials = [
		world_material(&textured, &tp, &tints[0], Opaque),
		world_material(&textured, &tp, &tints[1], Opaque),
		world_material(&dynamic, &dp, &roughness, Opaque),
		world_material(&translucent, &tp, &tints[0], Opaque),
	];
	let arms: [AssembledArm; 4] = std::array::from_fn(|i| AssembledArm {
		key: &keys[i],
		material: &materials[i],
	});
	with_decal_arms(|decals| {
		for variant in UberVariant::ALL {
			let variant_arms = if variant.translucent { &arms[3..] } else { &arms[..3] };
			// The bake hands every opaque shader the decal materials' arms beside its own, in one list.
			let with_decals = variant_arms
				.iter()
				.chain(decals.iter().filter(|_| !variant.transparent && features.decals))
				.map(|arm| AssembledArm {
					key: arm.key,
					material: arm.material,
				})
				.collect::<Vec<_>>();
			for arms in [variant_arms, &with_decals, &[]] {
				check(
					variant,
					generator
						.uber_program(variant, arms, &modules, &mut |_| {})
						.expect("uber program"),
				);
			}
		}
	});
}

#[test]
pub(super) fn uber_material_evaluation_produces_valid_besl() {
	let builtins = besl::Builtins::new();
	with_uber_programs(|variant, program| {
		besl::lex(&builtins, program).unwrap_or_else(|e| panic!("uber link ({variant:?}): {e:?}"));
	});
}

#[cfg(target_os = "macos")]
#[compio::test]
pub(super) async fn uber_material_evaluation_lowers_to_the_platform_shader_language() {
	use resource_management::shader::ShaderGenerationSettings;
	use resource_management::shader::besl::backends::platform::{PlatformShaderCompiler, PlatformToolchain};

	let builtins = besl::Builtins::new();
	let programs = std::cell::RefCell::new(Vec::new());
	with_uber_programs(|variant, program| {
		programs
			.borrow_mut()
			.push((variant, besl::lex(&builtins, program).expect("uber link")));
	});
	for (variant, mut root) in programs.into_inner() {
		let settings = if variant.transparent {
			ShaderGenerationSettings::fragment()
		} else {
			ShaderGenerationSettings::compute(utils::Extent::square(8))
		}
		.name("uber_material_evaluation".to_string());
		PlatformShaderCompiler::new()
			.generate(&PlatformToolchain::new(), &settings, &mut root)
			.await
			.unwrap_or_else(|e| panic!("uber platform compile ({variant:?}): {e}"));
	}
}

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

pub(super) fn masked_parameters() -> Vec<MaterialParameter> {
	vec![
		parameter("base_color", ParameterKind::Texture),
		parameter("opacity", ParameterKind::Texture),
		parameter("strength", ParameterKind::Value(bemx::Type::Float)),
		parameter("fade", ParameterKind::Dynamic(bemx::Type::Float)),
	]
}

#[test]
pub(super) fn coverage_shaders_produce_valid_besl() {
	use resource_management::types::AlphaMode::Mask;

	let (builtins, modules, generator) = (besl::Builtins::new(), embedded_modules(), material_generator());
	let (masked, plain) = (graph(MASKED_GRAPH), graph(DYNAMIC_GRAPH));
	let (mp, pp) = (masked_parameters(), dynamic_parameters());
	let sv = [vec![vec![0.5]], vec![vec![0.75]]];
	let keys = [
		coverage_arm_key(1, sv[0].concat()).to_string(),
		coverage_arm_key(2, sv[1].concat()).to_string(),
	];
	let mats = [
		world_material(&masked, &mp, &sv[0], Mask(0.5)),
		world_material(&plain, &pp, &sv[1], Mask(0.5)),
	];
	let arms: [AssembledArm; 2] = std::array::from_fn(|i| AssembledArm {
		key: &keys[i],
		material: &mats[i],
	});
	for arms in [&arms[..], &[]] {
		for pass in [
			CoveragePass::Visibility,
			CoveragePass::Depth,
			CoveragePass::VirtualShadow,
		] {
			let program = generator.coverage_program(pass, arms, &modules).expect("coverage program");
			besl::lex(&builtins, program).unwrap_or_else(|e| panic!("{pass:?} coverage link: {e:?}"));
		}
	}
}

#[test]
pub(super) fn masked_coverage_ramps_over_one_pixel_around_the_cutoff_in_the_besl_vm() {
	let names = [
		"below",
		"at",
		"flat_below",
		"flat_at",
		"ramp_low_noise",
		"ramp_high_noise",
		"above_ramp",
		"below_ramp",
	];
	let results = run_helper_test(
		r#"
		covered: fn (opacity: f32, cutoff: f32, opacity_width: f32, threshold: f32) -> f32 {
			when masked_coverage(opacity, cutoff, opacity_width, threshold) { true => { return 1.0; } false => {} }
			return 0.0;
		}
		main: fn () -> void {
			results.below = covered(0.49, 0.5, 0.2, 0.5);
			results.at = covered(0.5, 0.5, 0.2, 0.5);
			results.flat_below = covered(0.4999, 0.5, 0.0, 0.5);
			results.flat_at = covered(0.5, 0.5, 0.0, 0.5);
			results.ramp_low_noise = covered(0.55, 0.5, 0.2, 0.7);
			results.ramp_high_noise = covered(0.55, 0.5, 0.2, 0.8);
			results.above_ramp = covered(0.61, 0.5, 0.2, 1.0);
			results.below_ramp = covered(0.39, 0.5, 0.2, 0.0);
		}
		"#,
		&mut [],
		&[],
		members("f32", &names),
	);
	for (name, kept) in names.into_iter().zip([0.0, 1.0, 0.0, 1.0, 1.0, 0.0, 1.0, 0.0]) {
		assert_eq!(read_f32(&results, name), kept, "{name}");
	}
}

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
		let g = graph(&format!(
			r#"{{ nodes: [{reads}, {{ name: "first", node: "extract", in: "read", index: 0 }}, {{ name: "surface", node: "surface", opacity: "first" }}] }}"#
		));
		let material = world_material(&g, &[], &[], resource_management::types::AlphaMode::Mask(0.5));
		let Err(error) = material_generator().coverage_program(
			CoveragePass::Depth,
			&[AssembledArm {
				key: "1",
				material: &material,
			}],
			&modules,
		) else {
			panic!("expected error for {reads}");
		};
		assert!(error.contains(expected), "{error}");
	}
}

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
	let mut screen_view = executable.buffer("half_resolution_view");
	for (m, v) in [
		("pixel_to_ray_mul", Value::Vec2F([1.0, -1.0])),
		("pixel_to_ray_add", Value::Vec2F([-1.5, 0.5])),
		("view_z_sign", Value::F32(1.0)),
		("depth_unproject_numerator", Value::F32(1.0)),
		("depth_unproject_denominator_offset", Value::F32(1.0 / 128.0)),
	] {
		screen_view.write(m, v).unwrap();
	}
	let mut views = executable.buffer("views");
	views
		.write(
			Place::from(0).member("inverse_view"),
			Value::Mat4x3F([1.0, 0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0, 1.0, 10.0, 0.0, 0.0]),
		)
		.unwrap();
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
			panic!("expected vec3f")
		};
		assert!(
			actual.iter().zip(expected).all(|(a, e)| (a - e).abs() < 0.001),
			"{name}: {actual:?} != {expected:?}"
		);
	}
}

#[test]
pub(super) fn coverage_shaders_keep_only_masked_materials() {
	use resource_management::{resource::storage_backend::QueryPredicate, types::AlphaMode};

	let (generator, g, params, sv) = (material_generator(), graph(MASKED_GRAPH), masked_parameters(), [vec![0.5]]);
	let key = |id, alpha_mode| {
		let mut m = world_material(&g, &params, &sv, alpha_mode);
		m.identity = 3;
		generator.assembled_key(id, &m).expect("coverage shader ID")
	};
	for id in COVERAGE_SHADERS {
		assert_eq!(key(id, AlphaMode::Mask(0.25)), Some(coverage_arm_key(3, [0.5])));
		assert_eq!(key(id, AlphaMode::Opaque), None);
		assert_eq!(key(id, AlphaMode::Blend), None);
	}
	let queried = |id: &str, alpha_mode: AlphaMode| {
		let query = generator
			.assembled_query(id, Query::new("Variant"))
			.expect("assembled shader ID");
		let mode = Query::new("Variant").eq("alpha_mode", alpha_mode.query_value());
		query.predicates.iter().all(|p| match p {
			QueryPredicate::Eq { property, .. } => property != "alpha_mode" || mode.predicates.contains(p),
		})
	};
	for id in UBER_MATERIAL_SHADERS.into_iter().chain(COVERAGE_SHADERS) {
		for alpha_mode in [AlphaMode::Opaque, AlphaMode::Mask(0.25), AlphaMode::Blend] {
			if key(id, alpha_mode).is_some() {
				assert!(queried(id, alpha_mode), "{id} keeps {alpha_mode:?} omitted by query");
			}
		}
	}
	for id in COVERAGE_SHADERS {
		assert!(!queried(id, AlphaMode::Opaque), "{id} queries opaque");
	}
}

pub(super) fn hit_generator() -> VisibilityShaderGenerator {
	material_generator_with(VisibilityFeatures {
		surfel_gi: true,
		..Default::default()
	})
}

#[test]
pub(super) fn materials_get_hit_shaders_only_with_surfel_gi() {
	let (modules, g, params) = (embedded_modules(), graph(TEXTURED_GRAPH), textured_parameters());
	let without = material_generator_with(VisibilityFeatures {
		surfel_gi: false,
		..Default::default()
	});
	assert!(
		without
			.generate_hit(&g, &params, &modules, &mut |_| {})
			.expect("gen")
			.is_none()
	);
	assert!(
		hit_generator()
			.generate_hit(&g, &params, &modules, &mut |_| {})
			.expect("gen")
			.is_some()
	);
}

#[cfg(any(target_os = "macos", target_os = "linux"))]
#[compio::test]
pub(super) async fn material_hit_shaders_lower_to_the_platform_shader_language() {
	use resource_management::shader::ShaderGenerationSettings;
	use resource_management::shader::besl::backends::platform::{PlatformShaderCompiler, PlatformToolchain};

	let (builtins, modules, generator) = (besl::Builtins::new(), embedded_modules(), hit_generator());
	let settings = ShaderGenerationSettings::closest_hit().name("material_hit".to_string());
	for (source, parameters) in [
		(TEXTURED_GRAPH, textured_parameters()),
		(WORLD_MAPPED_GRAPH, textured_parameters()),
		(RELIEF_GRAPH, textured_parameters()),
		(BACKDROP_GRAPH, textured_parameters()),
		(DYNAMIC_GRAPH, dynamic_parameters()),
	] {
		let g = graph(source);
		let shader = generator
			.generate_hit(&g, &parameters, &modules, &mut |_| {})
			.expect("gen")
			.expect("hit shader");
		let mut root = besl::lex(&builtins, shader).expect("link");
		PlatformShaderCompiler::new()
			.generate(&PlatformToolchain::new(), &settings, &mut root)
			.await
			.expect("platform compile");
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

#[test]
pub(super) fn cone_shadow_receiver_plane_depth_gradient_executes_in_the_besl_vm() {
	let results = run_helper_test(
		r#"
		main: fn () -> void {
			let identity: mat4f = mat4f(vec4f(1.0, 0.0, 0.0, 0.0), vec4f(0.0, 1.0, 0.0, 0.0), vec4f(0.0, 0.0, 1.0, 0.0), vec4f(0.0, 0.0, 0.0, 1.0));
			let clip: vec4f = vec4f(0.1, 0.0 - 0.2, 0.5, 1.0);
			let ndc: vec3f = vec3f(0.1, 0.0 - 0.2, 0.5);
			let grad: vec2f = shadow_receiver_plane_depth_gradient(identity, clip, ndc, vec3f(0.2, 0.0, 0.3), vec3f(0.0, 0.0 - 0.4, 0.0 - 0.2));
			results.gradient = grad;
			results.corrected_depth = 0.5 + dot(grad, vec2f(0.6, 0.8) - vec2f(0.55, 0.6));
			results.degenerate = shadow_receiver_plane_depth_gradient(identity, clip, ndc, vec3f(0.0, 0.0, 0.0), vec3f(0.0, 0.0, 0.0));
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
	let Value::Vec2F(gradient) = results.read("gradient").expect("gradient") else {
		panic!("expected vec2f")
	};
	assert!(
		(gradient[0] - 3.0).abs() <= 0.00001 && (gradient[1] + 1.0).abs() <= 0.00001,
		"gradient: {gradient:?}"
	);
	assert!((read_f32(&results, "corrected_depth") - 0.45).abs() <= 0.00001);
	assert_eq!(results.read("degenerate").expect("degenerate"), Value::Vec2F([0.0, 0.0]));
}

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
			value: SpecializationValue::U32(64)
		}]
		.into_iter()
		.chain(variables)
		.collect::<Vec<_>>()
	);
}

pub(super) fn tile_threshold_specialization() -> Node<'static> {
	Node::specialization("tile_threshold", "u32", TILE_THRESHOLD_SPECIALIZATION_ID)
}

pub(super) fn compile_at_tile_threshold(program: &besl::Program, threshold: u32) -> besl::vm::ExecutableProgram {
	let mut specializations = besl::vm::SpecializationValues::new();
	specializations.set("tile_threshold", Value::U32(threshold));
	besl::vm::ExecutableProgram::compile_with_specializations(program, &specializations).expect("tile threshold compile")
}

#[test]
pub(super) fn tile_list_threads_shade_each_pixel_of_their_slot_once_in_the_besl_vm() {
	const WIDTH: u32 = 24;
	const HEIGHT: u32 = 16;
	let (builtins, modules) = (besl::Builtins::new(), embedded_modules());
	let mut statements = Vec::new();
	for src in [
		MATERIAL_EVALUATION_LIST_SOURCE,
		"result: fn () -> void { atomic_add(results.shaded[pixel_coordinates.y * 24 + pixel_coordinates.x], 1); }",
	] {
		let mut func = parse_besl_function(src);
		let besl::parser::Nodes::Function { statements: body, .. } = func.node_mut() else {
			unreachable!()
		};
		statements.append(body);
	}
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
	root.add(vec![
		Node::binding(
			"results",
			Node::buffer(vec![Node::member_array("shaded", "atomicu32", 384)]),
			0,
			true,
			true,
		),
		tile_threshold_specialization(),
	]);
	let mut program = besl::lex(&builtins, root).expect("tile list link");
	let main = program.get_main().unwrap();
	besl::optimization::optimize(&mut program, &main);
	let default_threshold = u32::from(crate::rendering::pipelines::visibility::materials::features::DEFAULT_TILE_THRESHOLD);
	let executables = [default_threshold, 64].map(|t| compile_at_tile_threshold(&program, t));

	let first = |x: u32, y: u32, count: u32| x % 8 + y % 8 * 8 < count;
	let partial = |n: u32| {
		move |x: u32, y: u32| match (x / 8, y / 8) {
			(0, 0) => Some(u32::from(y >= 5)),
			_ if first(x, y, n) => Some(0),
			(1, 0) => Some(1),
			_ => None,
		}
	};
	let whole = |n: u32| {
		move |x: u32, y: u32| match (x / 8, y / 8) {
			(0, 0) | (1, 0) | (0, 1) => Some(0),
			_ if first(x, y, n) => Some(0),
			(2, 0) => Some(1),
			_ => None,
		}
	};
	let coarse = move |x: u32, y: u32| match (x / 8, y / 8) {
		(0, 0) => Some(0),
		_ if first(x, y, 3) => Some(0),
		(1, 0) => Some(1),
		_ => None,
	};
	let coarse_rates = |tx: u32, ty: u32| match (tx, ty) {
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
		let filled = |x: u32, y: u32| {
			let t = rate_of(x / 8, y / 8);
			let (rx, ry) = (1 << (t & 3), 1 << ((t >> 2) & 3));
			let anchor = [x - x % rx + ((t >> 4) & 3) % rx, y - y % ry + ((t >> 6) & 3) % ry];
			anchor != [x, y] && anchor[0] < WIDTH && anchor[1] < HEIGHT && slot_of(anchor[0], anchor[1]) == slot_of(x, y)
		};
		let mut rates = Texture::new(WIDTH / 8, HEIGHT / 8).unwrap();
		for ty in 0..HEIGHT / 8 {
			for tx in 0..WIDTH / 8 {
				rates.write_u32([tx, ty], rate_of(tx, ty)).unwrap();
			}
		}
		let executable = &executables[threshold_index];
		let mut visibility = Texture::new(WIDTH, HEIGHT).unwrap();
		let (mut listed_pixels, mut idle_threads) = (Vec::new(), 0u32);
		for y in 0..HEIGHT {
			for x in 0..WIDTH {
				let slot = slot_of(x, y);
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
		let (tiles, pixels) = (listed_tiles.len() as u32, listed_pixels.len() as u32);
		let tile_groups = tiles.div_ceil(2);
		let spare = idle_threads + tile_groups * 128 - tiles * 64;
		assert_eq!(tile_groups + pixels.saturating_sub(spare).div_ceil(128), groups);

		let (mut counts, mut offsets, mut mapping, mut claims) = (
			executable.buffer("material_count"),
			executable.buffer("material_offset"),
			executable.buffer("pixel_mapping"),
			executable.buffer("material_claims"),
		);
		let (mut mesh_instances, mut work, mut evaluations) = (
			executable.array_buffer("mesh_instances", 2),
			identity_work(executable, 2),
			executable.buffer("material_evaluations"),
		);
		for (m, v) in [
			("material_tiles", tiles),
			("material_pixels", pixels),
			("material_idle_threads", idle_threads),
		] {
			counts.write(Place::from(m).at(0), Value::U32(v)).unwrap();
		}
		offsets.write(0, Value::U32(3)).unwrap();
		for (i, &[x, y]) in listed_tiles.iter().enumerate() {
			mapping.write(3 + i, Value::Vec2U16([x as u16 + 1, y as u16 + 1])).unwrap();
		}
		for (i, &pixel) in listed_pixels.iter().enumerate() {
			mapping.write(3 + tiles as usize + i, Value::Vec2U16(pixel)).unwrap();
		}
		for mesh in [0, 1] {
			mesh_instances
				.write(Place::from(mesh).member("material"), Value::U32(mesh as u32))
				.unwrap();
			evaluations.write(mesh, Value::U32(mesh as u32)).unwrap();
		}
		let (mut push_constant, mut results) = (executable.push_constant_buffer(), executable.buffer("results"));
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
			let lanes: [besl::vm::Lane; 128] = std::array::from_fn(|l| besl::vm::Lane {
				thread_idx: l as u32,
				thread_id: [group * 128 + l as u32, 0],
				..besl::vm::Lane::default()
			});
			executable
				.run_workgroup(&mut descriptors, &crate::rendering::shaders::shader_vm_test::config(), &lanes)
				.expect("tile list VM");
		}
		for y in 0..HEIGHT {
			for x in 0..WIDTH {
				let shaded = results
					.read_as::<u32>(Place::from("shaded").at((y * WIDTH + x) as usize))
					.unwrap();
				let expected = u32::from(slot_of(x, y) == Some(0) && !filled(x, y));
				assert_eq!(shaded, expected, "({x}, {y}) tiles={tiles} pixels={pixels} rev={reversed}");
			}
		}
	}
}

#[test]
pub(super) fn the_proxy_transfer_program_links() {
	use resource_management::types::AlphaMode::{Mask, Opaque};

	let (builtins, modules, generator) = (besl::Builtins::new(), embedded_modules(), material_generator());
	let (masked, plain) = (graph(MASKED_GRAPH), graph(DYNAMIC_GRAPH));
	let (mp, pp) = (masked_parameters(), dynamic_parameters());
	let sv = [vec![vec![0.5]], vec![vec![0.75]]];
	let keys = [
		super::super::proxy_transfer_arm_key(1, sv[0].concat()).to_string(),
		super::super::proxy_transfer_arm_key(2, sv[1].concat()).to_string(),
	];
	let mats = [
		world_material(&masked, &mp, &sv[0], Mask(0.5)),
		world_material(&plain, &pp, &sv[1], Opaque),
	];
	let arms: [AssembledArm; 2] = std::array::from_fn(|i| AssembledArm {
		key: &keys[i],
		material: &mats[i],
	});
	for arms in [&arms[..], &[]] {
		let program = generator
			.proxy_transfer_program(arms, &modules)
			.expect("proxy transfer program");
		besl::lex(&builtins, program).unwrap_or_else(|e| panic!("proxy transfer link: {e:?}"));
	}
}

#[test]
pub(super) fn the_impostor_bake_program_links() {
	use resource_management::types::AlphaMode::{Mask, Opaque};

	let (builtins, modules, generator) = (besl::Builtins::new(), embedded_modules(), material_generator());
	// The textured graph reads the tangent frame, which the others leave out.
	let (masked, plain, textured) = (graph(MASKED_GRAPH), graph(DYNAMIC_GRAPH), graph(TEXTURED_GRAPH));
	let (mp, pp, tp) = (masked_parameters(), dynamic_parameters(), textured_parameters());
	let sv = [vec![vec![0.5]], vec![vec![0.75]], vec![vec![0.5, 0.5, 0.5, 1.0]]];
	let keys = [
		super::super::impostor_bake_arm_key(1, sv[0].concat()).to_string(),
		super::super::impostor_bake_arm_key(2, sv[1].concat()).to_string(),
		super::super::impostor_bake_arm_key(3, sv[2].concat()).to_string(),
	];
	let mats = [
		world_material(&masked, &mp, &sv[0], Mask(0.5)),
		world_material(&plain, &pp, &sv[1], Opaque),
		world_material(&textured, &tp, &sv[2], Opaque),
	];
	let arms: [AssembledArm; 3] = std::array::from_fn(|i| AssembledArm {
		key: &keys[i],
		material: &mats[i],
	});
	for arms in [&arms[..], &[]] {
		let program = generator
			.impostor_bake_program(arms, &modules, &mut |_| {})
			.expect("impostor bake program");
		besl::lex(&builtins, program).unwrap_or_else(|e| panic!("impostor bake link: {e:?}"));
	}
}

/// A bake records only the parameters a program reports, so one that changes a material's or an assembled shader's
/// program without being reported would leave it outdated in the store.
#[test]
fn every_generated_program_reports_each_parameter_that_changes_it() {
	use resource_management::parameters::Parameter;

	use super::super::super::features::{
		MATERIAL_EVALUATION_PARAMETER, PARAMETER_VALUES, RENDER_PARAMETERS, UBER_MATERIAL_SHADERS,
	};

	let modules = embedded_modules();
	let graph = graph(TEXTURED_GRAPH);
	let parameters = textured_parameters();

	// Returns the text of the program `name` stands for, or `None` when the generator builds none, and what it reported.
	let build = |mode: &str, (parameter, value): (&str, &str), name: &str| {
		// The first parameter with a name wins, so the changed one goes before the mode.
		let generator = material_generator_with(VisibilityFeatures::from_parameters(
			&[
				Parameter::new(parameter, value),
				Parameter::new(MATERIAL_EVALUATION_PARAMETER, mode),
			][..],
		));
		let mut read = std::collections::BTreeSet::new();
		let mut report = |name: &str| {
			read.insert(name.to_string());
		};
		let program = match name {
			"material" => generator
				.generate(&graph, &parameters, &[], &modules, &mut report)
				.expect("material")
				.map(|(program, _)| program),
			"hit" => generator
				.generate_hit(&graph, &parameters, &modules, &mut report)
				.expect("hit shader"),
			shader => Some(
				generator
					.generate_assembled(shader, &[], &modules, &mut report)
					.expect("assembled shader")
					.0,
			),
		};
		(program.map(|program| besl::write(&program)), read)
	};

	let mut changed = 0;
	for mode in ["pipelines", "uber", "deferred"] {
		let mut names = vec!["material", "hit"];
		names.extend(UBER_MATERIAL_SHADERS);
		if mode == "deferred" {
			names.extend([LIGHTING_SHADER, LIGHTING_COMPACT_SHADER, LIGHTING_LOCAL_SHADER]);
		}
		for name in names {
			for (parameter, [before, after]) in PARAMETER_VALUES {
				let ((before, read), (after, _)) =
					(build(mode, (parameter, before), name), build(mode, (parameter, after), name));
				if before != after {
					changed += 1;
					assert!(
						read.contains(&format!("{RENDER_PARAMETERS}.{parameter}")),
						"{name} in {mode} changes with {parameter}, but reports only {read:?}"
					);
				}
			}
		}
	}
	assert!(changed > 0, "a generated program should depend on a feature");
}

#[test]
fn standard_surface_links_with_every_map_bound() {
	let graph = graph(include_str!(concat!(
		env!("CARGO_MANIFEST_DIR"),
		"/assets/rendering/standard.bemx"
	)));
	let parameters = [
		"base_color",
		"normal",
		"orm",
		"rma",
		"roughness",
		"metalness",
		"occlusion",
		"emission",
		"opacity",
	]
	.map(|name| parameter(name, ParameterKind::Texture));
	let modules = embedded_modules();
	let shader = material_generator()
		.generate(&graph, &parameters, &[], &modules, &mut |_| {})
		.unwrap()
		.unwrap()
		.0;
	besl::lex(&besl::Builtins::new(), shader).expect("link standard surface");
}
