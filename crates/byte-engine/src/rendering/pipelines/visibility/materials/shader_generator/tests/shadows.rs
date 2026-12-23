//! Tests of shadow helpers: receiver gradients, penumbrae, cascades, reflection normals, and point shadows.

use super::*;

pub(super) fn directional_shadow_function(name: &str) -> &'static str {
	const MODULE: &str = include_str!(concat!(
		env!("CARGO_MANIFEST_DIR"),
		"/assets/rendering/visibility/layouts/directional_shadows.besl"
	));
	let start = MODULE.find(&format!("\n{name}: fn (")).expect(name) + 1;
	let end = MODULE[start..].find("\n}\n").expect("closing brace") + start + 3;
	&MODULE[start..end]
}

fn penumbra_sources() -> [&'static str; 2] {
	[
		directional_shadow_function("sample_directional_shadow_penumbra_dithered"),
		directional_shadow_function("sample_directional_shadow_penumbra"),
	]
}

pub(super) fn column_shadow_map(size: u32, depth: impl Fn(u32) -> f32) -> Texture {
	let mut map = Texture::new_3d(size, size, 1).expect("shadow map");
	for y in 0..size {
		for x in 0..size {
			map.write_3d([x, y, 0], [depth(x), 0.0, 0.0, 1.0]).expect("texel");
		}
	}
	map
}

pub(super) fn assert_f32_results(results: &besl::vm::Buffer, expected: &[(&str, f32)], likely_cause: &str) {
	for &(name, expected) in expected {
		let actual = read_f32(results, name);
		assert!(
			(actual - expected).abs() <= 0.00001,
			"{name}: got {actual}, expected {expected}. {likely_cause}"
		);
	}
}

#[test]
pub(super) fn directional_shadow_receiver_gradient_preserves_orthographic_slopes_in_the_besl_vm() {
	let results = run_helper_test(
		r#"
		main: fn () -> void {
			let scaled: mat4f = mat4f(vec4f(2.0, 0.0, 0.0, 0.0), vec4f(0.0, 3.0, 0.0, 0.0), vec4f(0.0, 0.0, 0.5, 0.0), vec4f(10.0, -7.0, 0.3, 1.0));
			let rotated: mat4f = mat4f(vec4f(0.0, -1.0, 0.25, 0.0), vec4f(1.0, 0.0, 0.5, 0.0), vec4f(0.0, 0.0, 0.125, 0.0), vec4f(-3.0, 4.0, 0.2, 1.0));
			let dx: vec3f = vec3f(1.0, 0.0, 0.2);
			let dy: vec3f = vec3f(0.0, 1.0, -0.3);
			results.scaled = directional_shadow_receiver_gradient(scaled, dx, dy);
			results.rotated = directional_shadow_receiver_gradient(rotated, dx, dy);
			results.reversed = directional_shadow_receiver_gradient(rotated, dy, dx);
			results.degenerate = directional_shadow_receiver_gradient(rotated, dx, dx);
			results.thin = directional_shadow_receiver_gradient(scaled, dx, vec3f(1.0, 0.0000000001, 0.2));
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
		let Value::Vec2F(actual) = results.read(name).expect(name) else {
			panic!("expected vec2f")
		};
		assert!(
			actual.into_iter().zip(expected).all(|(a, e)| (a - e).abs() < 1e-5),
			"{name}: {actual:?} != {expected:?}"
		);
	}
}

#[test]
pub(super) fn directional_shadow_penumbra_ramps_across_an_edge_in_the_besl_vm() {
	let mut shadow_map = column_shadow_map(8, |x| if x >= 4 { 0.9 } else { 0.2 });
	let mut sloped_map = column_shadow_map(8, |x| 0.5 + 0.01 * (x as f32 + 0.5));
	let results = run_helper_test(
		r#"
		main: fn () -> void {
			let flat: vec2f = vec2f(0.0, 0.0);
			let extent: vec2u = vec2u(8, 8);
			results.clear = sample_directional_shadow_penumbra(shadow_map, vec2f(2.0, 4.0) / 8.0, 0.8, flat, u32(0), extent, 0.0);
			results.quarter_covered = sample_directional_shadow_penumbra(shadow_map, vec2f(3.5, 4.0) / 8.0, 0.8, flat, u32(0), extent, 2.0);
			results.on_edge = sample_directional_shadow_penumbra(shadow_map, vec2f(4.0, 4.0) / 8.0, 0.8, flat, u32(0), extent, 2.0);
			results.covered = sample_directional_shadow_penumbra(shadow_map, vec2f(6.0, 4.0) / 8.0, 0.8, flat, u32(0), extent, 2.0);
			results.wide_on_edge = sample_directional_shadow_penumbra(shadow_map, vec2f(4.0, 4.0) / 8.0, 0.8, flat, u32(0), extent, 4.0);
			results.sloped_receiver = sample_directional_shadow_penumbra(sloped_map, vec2f(3.2, 3.5) / 8.0, 0.5321, vec2f(0.08, 0.0), u32(0), extent, 2.0);
		}
		"#,
		&mut [
			("shadow_map", Node::combined_array_image_sampler(), &mut shadow_map),
			("sloped_map", Node::combined_array_image_sampler(), &mut sloped_map),
		],
		&penumbra_sources(),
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
		"incorrect tent weights or texel addressing",
	);
}

#[test]
pub(super) fn cone_shadow_tent_ramps_across_an_edge_in_the_besl_vm() {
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
			results.sloped_receiver = sample_cone_shadow_tent(sloped_map, vec2f(3.2, 3.5) / 8.0, 0.5321, vec2f(0.08, 0.0), u32(0), extent);
			results.past_border = sample_cone_shadow_tent(shadow_map, vec2f(7.5, 4.0) / 8.0, 0.8, flat, u32(0), extent);
			results.past_far_plane = sample_cone_shadow_tent(blocked_map, vec2f(4.0, 4.0) / 8.0, 0.01, vec2f(-1.0, 0.0), u32(0), extent);
		}
		"#,
		&mut [
			("shadow_map", Node::combined_array_image_sampler(), &mut shadow_map),
			("sloped_map", Node::combined_array_image_sampler(), &mut sloped_map),
			("blocked_map", Node::combined_array_image_sampler(), &mut blocked_map),
		],
		&[CONE_SHADOW_TENT_TEXEL_SOURCE, CONE_SHADOW_TENT_SOURCE],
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
		"incorrect cone tent weights or bounds",
	);
}

#[test]
pub(super) fn directional_shadow_penumbra_widens_with_its_radius_in_the_besl_vm() {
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
		&penumbra_sources(),
		members("f32", &["contact", "between", "wide", "widest", "past_reach", "on_edge"]),
	);
	let [contact, between, wide, widest, past_reach, on_edge] =
		["contact", "between", "wide", "widest", "past_reach", "on_edge"].map(|n| read_f32(&results, n));
	assert!((contact - 1.0).abs() <= 1e-5);
	assert!(contact > between && between > wide && wide > widest && widest > 0.5);
	assert!((widest - past_reach).abs() <= 1e-5);
	assert!((on_edge - 0.5).abs() <= 1e-5);
}

#[test]
pub(super) fn directional_shadow_penumbra_follows_a_shallow_edge_in_the_besl_vm() {
	const SIZE: u32 = 32;
	let mut shadow_map = Texture::new_3d(SIZE, SIZE, 1).expect("shadow map");
	for y in 0..SIZE {
		for x in 0..SIZE {
			let depth = if (y as f32 + 0.5) < 12.0 + (x as f32 + 0.5) / 8.0 {
				0.9
			} else {
				0.2
			};
			shadow_map.write_3d([x, y, 0], [depth, 0.0, 0.0, 1.0]).expect("texel");
		}
	}
	let results = run_helper_test(
		r#"
		main: fn () -> void {
			let flat: vec2f = vec2f(0.0, 0.0);
			let extent: vec2u = vec2u(32, 32);
			let deviation: f32 = 0.0;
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
		&penumbra_sources(),
		members("f32", &["deviation"]),
	);
	assert!(read_f32(&results, "deviation") <= 0.04);
}

#[test]
pub(super) fn directional_shadow_cascades_scale_fit_and_hold_receivers_in_the_besl_vm() {
	const HOLDS: &str = "holds: fn (projection: mat4f, position: vec3f) -> u32 {
		when directional_shadow_cascade_holds(projection, position, 2048.0) { true => { return 1; } false => {} }
		return 0;
	}";
	let u32_names = [
		"fits_own",
		"moves_coarser",
		"stops_at_last",
		"keeps_receiver_cascade",
		"inside",
		"past_x",
		"past_y",
		"past_far_side",
		"past_near_side",
	];
	let results = run_helper_test(
		r#"
		main: fn () -> void {
			let projection: mat4f = mat4f(vec4f(0.1, 0.0, 0.0, 0.0), vec4f(0.0, 0.1, 0.0, 0.0), vec4f(0.0, 0.0, 0.01, 0.0), vec4f(0.0, 0.0, 0.0, 1.0));
			results.texels_per_meter = directional_shadow_texels_per_meter(projection, 2048.0);
			results.depth_per_meter = directional_shadow_depth_per_meter(projection);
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
			.chain(members("u32", &u32_names))
			.collect(),
	);
	assert!((read_f32(&results, "texels_per_meter") - 102.4).abs() <= 0.001);
	assert!((read_f32(&results, "depth_per_meter") - 0.01).abs() <= 1e-6);
	for (name, expected) in u32_names.into_iter().zip([0, 2, 1, 2, 1, 0, 0, 0, 0]) {
		assert_eq!(results.read(name).expect(name), Value::U32(expected), "{name}");
	}
}

#[test]
pub(super) fn material_reflection_surface_normal_follows_the_triangle_in_the_besl_vm() {
	use crate::rendering::shaders::shader_vm_test::IDENTITY_MATRIX;

	let builtins = besl::Builtins::new();
	let modules = embedded_modules();
	let mut statements = material_evaluation_prefix_statements(MaterialReconstructionFeatures::default());
	for source in [
		MATERIAL_EVALUATION_DEFAULTS_SOURCE,
		MATERIAL_EVALUATION_GEOMETRY_NORMAL_SOURCE,
		r#"result: fn () -> void {
			results.surface = geometric_normal;
			results.shading = vec3f(normal);
			results.into_surface = dot(geometric_normal, vec3f(0.0, 0.0, 1.0));
		}"#,
	] {
		let mut function = parse_besl_function(source);
		let besl::parser::Nodes::Function { statements: body, .. } = function.node_mut() else {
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
		results_binding(
			vec![
				Node::member("surface", "vec3f"),
				Node::member("shading", "vec3f"),
				Node::member("into_surface", "f32"),
			],
			0,
		),
		super::materials::tile_threshold_specialization(),
	]);
	let mut program = besl::lex(&builtins, root).expect("link");
	let main = program.get_main().unwrap();
	besl::optimization::optimize(&mut program, &main);
	let executable = super::materials::compile_at_tile_threshold(
		&program,
		crate::rendering::pipelines::visibility::materials::features::PIXEL_LISTS_THRESHOLD,
	);
	let names = [
		"views",
		"mesh_instances",
		"vertex_positions",
		"vertex_normals",
		"vertex_indices",
		"meshlet_triangles",
		"meshlets",
		"material_count",
		"material_offset",
		"pixel_mapping",
		"primitive_lods",
		"material_evaluations",
	];
	let mut inputs: Vec<_> = names
		.iter()
		.enumerate()
		.map(|(i, n)| {
			if (2..=5).contains(&i) {
				executable.array_buffer(*n, 3)
			} else {
				executable.buffer(*n)
			}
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
	for (i, pos) in [[-1.0, -1.0, 2.0], [1.0, -1.0, 2.0], [0.0, 1.0, 2.0]].into_iter().enumerate() {
		inputs[2].write(i, Value::Vec3F(pos)).unwrap();
		inputs[3].write(i, Value::Vec2U16([65535, 32768])).unwrap();
		inputs[4].write(i, Value::U16(i as u16)).unwrap();
	}
	inputs[7].write(Place::from("material_pixels").at(0), Value::U32(1)).unwrap();
	inputs[9].write(0, Value::Vec2U16([1, 1])).unwrap();
	let mut visibility = Texture::new(1, 1).unwrap();
	visibility.write_u32([0, 0], instance_visibility(0)).unwrap();
	let mut work = identity_work(&executable, 1);
	let mut push_constant = executable.push_constant_buffer();
	let mut results = executable.buffer("results");
	let mut motion_parameters = executable.buffer("motion_parameters");
	let double_sided = super::super::super::super::layout::shader_data::MESH_INSTANCE_FLAG_DOUBLE_SIDED;
	let cases = [(0, [0, 1, 2]), (double_sided, [0, 1, 2]), (double_sided, [0, 2, 1])];
	for ((flags, indices), face_normals) in cases.into_iter().flat_map(|c| [(c, 0), (c, 1)]) {
		inputs[10]
			.write(Place::from(0).member("face_normals"), Value::U32(face_normals))
			.unwrap();
		inputs[1].write(Place::from(0).member("level"), Value::U32(flags)).unwrap();
		for (i, v) in indices.into_iter().enumerate() {
			inputs[5].write(i, Value::U8(v)).unwrap();
		}
		let mut descriptors = executable.bindings();
		for (name, input) in names.into_iter().zip(&mut inputs) {
			descriptors.bind_buffer(name, input);
		}
		descriptors.bind_buffer("mesh_dispatch_work", &mut work);
		descriptors.bind_image("visibility", &mut visibility);
		descriptors.bind_push_constant(&mut push_constant);
		descriptors.bind_buffer("results", &mut results);
		descriptors.bind_buffer("motion_parameters", &mut motion_parameters);
		run_at(&executable, &mut descriptors, [0, 0]);
		assert_eq!(results.read("surface").unwrap(), Value::Vec3F([0.0, 0.0, -1.0]));
		assert!(read_f32(&results, "into_surface") < 0.0);
		let Value::Vec3F(shading) = results.read("shading").unwrap() else {
			panic!("shading normal")
		};
		if face_normals == 0 {
			assert!(shading[0] > 0.99);
		} else {
			assert_eq!(shading, [0.0, 0.0, -1.0], "flags={flags}, indices={indices:?}");
		}
	}
}

#[test]
pub(super) fn point_shadow_helpers_follow_the_cube_face_and_receiver_plane_in_the_besl_vm() {
	let results = run_helper_test(
		r#"
		main: fn () -> void {
			results.center = point_shadow_receiver_depth(vec3f(0.0, 0.0 - 5.0, 0.0), 0.1, 100.0);
			results.off_axis = point_shadow_receiver_depth(vec3f(4.0, 0.0 - 5.0, 0.0), 0.1, 100.0);
			results.adjacent_face = point_shadow_receiver_depth(vec3f(6.0, 0.0 - 5.0, 0.0), 0.1, 100.0);
			let receiver: vec3f = point_shadow_receiver_vector(normalize(vec3f(1.0, 0.0 - 5.0, 0.0)), vec3f(0.0, 0.0 - 5.0, 0.0), vec3f(0.0, 1.0, 0.0));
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
	assert!((center - read_f32(&results, "off_axis")).abs() < 1e-6);
	assert!(read_f32(&results, "adjacent_face") < center);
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
		"point-shadow helper mismatch",
	);
}

#[test]
pub(super) fn point_shadow_face_taps_decide_like_general_taps_in_the_besl_vm() {
	let (near, far) = (0.1_f32, 20.0_f32);
	let center_depth = (near * far / 2.0 - near) / (far - near);
	let mut point_shadow_map = Texture::new_3d(2, 2, 2).expect("point shadow map");
	for texel in (0..8).map(|i| [i & 1, (i >> 1) & 1, i >> 2]) {
		point_shadow_map
			.write_3d(texel, [center_depth + 1.0 / 65535.0, 0.0, 0.0, 1.0])
			.expect("texel");
	}
	let results = run_helper_test(
		r#"
		test_light_to_surface: fn (receiver: u32) -> vec3f {
			when receiver {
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
		test_receiver_plane_normal: fn (receiver: u32) -> vec3f {
			when receiver {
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
					let light_to_surface: vec3f = test_light_to_surface(receiver);
					let receiver_plane_normal: vec3f = test_receiver_plane_normal(receiver);
					let center_direction: vec3f = light_to_surface / sqrt(dot(light_to_surface, light_to_surface));
					let reference: vec3f = vec3f(0.0, 1.0, 0.0);
					when abs(center_direction.y) > 0.99 { true => { reference = vec3f(0.0, 0.0, 1.0); } false => {} }
					let tangent: vec3f = normalize(cross(reference, center_direction));
					let bitangent: vec3f = cross(center_direction, tangent);
					let face_normal: vec3f = point_shadow_face_normal(center_direction);
					let face_u: vec3f = vec3f(abs(face_normal.y) + face_normal.z, 0.0, -face_normal.x);
					let face_v: vec3f = vec3f(0.0, -abs(face_normal.x) - abs(face_normal.z), face_normal.y);
					let face_center: vec3f = vec3f(dot(center_direction, face_u), dot(center_direction, face_v), dot(center_direction, face_normal));
					let face_tangent: vec3f = vec3f(dot(tangent, face_u), dot(tangent, face_v), dot(tangent, face_normal));
					let face_bitangent: vec3f = vec3f(dot(bitangent, face_u), dot(bitangent, face_v), dot(bitangent, face_normal));
					let face_plane_normal: vec3f = vec3f(dot(receiver_plane_normal, face_u), dot(receiver_plane_normal, face_v), dot(receiver_plane_normal, face_normal));
					let plane_distance: f32 = dot(receiver_plane_normal, light_to_surface);
					let inverse_center_face_distance: f32 = 1.0 / max(max(abs(light_to_surface.x), abs(light_to_surface.y)), abs(light_to_surface.z));
					for (let tap: u32 = 0; tap < 8; tap = tap + 1) {
						let general: f32 = sample_point_shadow_tap(point_shadow_map, resolution, 0, center_direction, tangent, bitangent, light_to_surface, receiver_plane_normal, near, far, point_shadow_poisson_offset(tap), rotation);
						let face: f32 = sample_point_shadow_face_tap(face_u, face_v, face_normal, face_center, face_tangent, face_bitangent, face_plane_normal, plane_distance, 1.0 / plane_distance, inverse_center_face_distance, near, far, point_shadow_map, resolution, 0, point_shadow_poisson_offset(tap), rotation);
						when general != face { true => { mismatches = mismatches + 1.0; } false => {} }
						when receiver < 6 { true => { lit_inside_faces = lit_inside_faces + general; } false => { lit_fallbacks = lit_fallbacks + general; } }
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
	assert_eq!(read_f32(&results, "mismatches"), 0.0);
	let lit = read_f32(&results, "lit_inside_faces");
	assert!(lit > 0.0 && lit < 5.0 * 48.0, "lit={lit}");
	assert_eq!(read_f32(&results, "lit_fallbacks"), 5.0 * 16.0);
}

pub(super) const REFLECTION_EXTENT: u32 = 64;
pub(super) const REFLECTION_FAR: f32 = 100.0;
pub(super) const FLOOR_COLOR: [f32; 3] = [0.2, 0.2, 0.2];
pub(super) const WALL_COLOR: [f32; 3] = [2.0, 1.0, 0.5];
pub(super) const BAR_COLOR: [f32; 3] = [0.0, 5.0, 0.0];
