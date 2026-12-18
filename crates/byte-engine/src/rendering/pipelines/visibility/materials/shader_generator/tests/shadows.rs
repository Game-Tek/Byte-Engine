//! Tests of the shadow helpers: receiver gradients, penumbrae, cascades, and point shadows.

use super::*;

/// Verifies an orthographic sun projection preserves a receiver's depth slope under translation, rotation, and winding,
/// and caps the slope of a plane the light meets almost edge-on at a slope of 20.
#[test]
pub(super) fn directional_shadow_receiver_gradient_preserves_orthographic_slopes_in_the_besl_vm() {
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
pub(super) fn directional_shadow_penumbra_ramps_across_an_edge_in_the_besl_vm() {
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
		&[
			directional_shadow_function("sample_directional_shadow_penumbra_dithered"),
			directional_shadow_function("sample_directional_shadow_penumbra"),
		],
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
pub(super) fn cone_shadow_tent_ramps_across_an_edge_in_the_besl_vm() {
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
pub(super) fn directional_shadow_function(name: &str) -> &'static str {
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
pub(super) fn column_shadow_map(size: u32, depth: impl Fn(u32) -> f32) -> Texture {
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
pub(super) fn assert_f32_results(results: &besl::vm::Buffer, expected: &[(&str, f32)], likely_cause: &str) {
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
pub(super) fn directional_shadow_penumbra_widens_with_its_radius_in_the_besl_vm() {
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
		&[
			directional_shadow_function("sample_directional_shadow_penumbra_dithered"),
			directional_shadow_function("sample_directional_shadow_penumbra"),
		],
		members("f32", &["contact", "between", "wide", "widest", "past_reach", "on_edge"]),
	);

	// The contact tent (radius <= 2) stays fully lit two texels from the edge; wider radii darken monotonically as the
	// 8-gather antipodal bilinear-PCF disk expands up to its 8-texel clamp, while a receiver on the edge stays 0.5.
	let contact = read_f32(&results, "contact");
	let between = read_f32(&results, "between");
	let wide = read_f32(&results, "wide");
	let widest = read_f32(&results, "widest");
	let past_reach = read_f32(&results, "past_reach");
	let on_edge = read_f32(&results, "on_edge");
	assert!((contact - 1.0).abs() <= 0.00001, "Expected contact=1.0, got {contact}.");
	assert!(
		contact > between && between > wide && wide > widest && widest > 0.5,
		"Expected monotonic widening from contact to widest: contact={contact}, between={between}, wide={wide}, widest={widest}."
	);
	assert!(
		(widest - past_reach).abs() <= 0.00001,
		"Expected radius past 8 to clamp to widest ({widest}), got {past_reach}."
	);
	assert!((on_edge - 0.5).abs() <= 0.00001, "Expected on_edge=0.5, got {on_edge}.");
}

/// Verifies the widest directional penumbra follows a shallow occluder edge instead of the map's staircase of it: along
/// a straight edge that climbs one texel every eight, which the map holds as steps eight texels long, the filtered
/// shadow stays within 0.04 of half lit. A tent that reads one texel in every four or sixteen strays by about 0.2, and
/// draws the edge as a staircase of soft blocks.
#[test]
pub(super) fn directional_shadow_penumbra_follows_a_shallow_edge_in_the_besl_vm() {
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
		&[
			directional_shadow_function("sample_directional_shadow_penumbra_dithered"),
			directional_shadow_function("sample_directional_shadow_penumbra"),
		],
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
pub(super) fn directional_shadow_cascades_scale_fit_and_hold_receivers_in_the_besl_vm() {
	// Declared after the helper it calls, which a declaration can only use once it is declared.
	const HOLDS: &str = "holds: fn (projection: mat4f, position: vec3f) -> u32 {
		when directional_shadow_cascade_holds(projection, position, 2048.0) {
			true => {
				return 1;
			}
			false => {}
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

/// Reconstructs a visible triangle whose smooth normals point sideways: reflection visibility must still use its plane.
#[test]
pub(super) fn material_reflection_surface_normal_follows_the_triangle_in_the_besl_vm() {
	let builtins = besl::Builtins::new();
	let modules = embedded_modules();
	use crate::rendering::shaders::shader_vm_test::IDENTITY_MATRIX;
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
			.chain(visibility_shader_module(false, false))
			.collect(),
	);
	root.add(vec![results_binding(
		vec![
			Node::member("surface", "vec3f"),
			Node::member("shading", "vec3f"),
			Node::member("into_surface", "f32"),
		],
		0,
	)]);
	// The fixture's pixel comes from a pixel list.
	root.add(vec![super::materials::tile_threshold_specialization()]);
	let mut program = besl::lex(&builtins, root).expect("material reconstruction links");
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
	// The pixel shows triangle zero of meshlet zero of instance zero.
	let mut visibility = Texture::new(1, 1).unwrap();
	visibility.write_u32([0, 0], instance_visibility(0)).unwrap();
	let mut work = identity_work(&executable, 1);
	let mut push_constant = executable.push_constant_buffer();
	let mut results = executable.buffer("results");
	// Zeroed parameters leave `writes_motion` at 0: the frame writes no motion, so the prefix's motion block skips.
	let mut motion_parameters = executable.buffer("motion_parameters");
	// Reversing the winding must not move the ray origin into a visible double-sided surface.
	let double_sided = super::super::super::super::layout::shader_data::MESH_INSTANCE_FLAG_DOUBLE_SIDED;
	// Without normals of its own, the surface shades with the plane too.
	let cases = [(0, [0, 1, 2]), (double_sided, [0, 1, 2]), (double_sided, [0, 2, 1])];
	for ((flags, indices), face_normals) in cases.into_iter().flat_map(|case| [(case, 0), (case, 1)]) {
		inputs[10]
			.write(Place::from(0).member("face_normals"), Value::U32(face_normals))
			.unwrap();
		inputs[1].write(Place::from(0).member("level"), Value::U32(flags)).unwrap();
		for (index, vertex) in indices.into_iter().enumerate() {
			inputs[5].write(index, Value::U8(vertex)).unwrap();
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
		assert!(
			read_f32(&results, "into_surface") < 0.0,
			"A reflection into the triangle must be rejected."
		);
		let Value::Vec3F(shading) = results.read("shading").unwrap() else {
			panic!("Expected a shading normal.");
		};
		if face_normals == 0 {
			assert!(
				shading[0] > 0.99,
				"Reflection visibility must preserve the smooth shading normal."
			);
		} else {
			assert_eq!(shading, [0.0, 0.0, -1.0], "flags {flags}, corners {indices:?}");
		}
	}
}

/// Verifies the point-shadow helpers: a receiver's depth is the perspective depth of its dominant cube axis, offset taps
/// meet the receiver plane, the plane's orientation does not change as close-camera derivatives shrink, taps snap to the
/// center of the cube texel closest sampling picks at the largest and smallest size class, and receivers beyond the far
/// plane stay lit.
#[test]
pub(super) fn point_shadow_helpers_follow_the_cube_face_and_receiver_plane_in_the_besl_vm() {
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
pub(super) fn point_shadow_face_taps_decide_like_general_taps_in_the_besl_vm() {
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

		// Receiver six's derivatives span no plane, which `point_shadow_receiver_plane_normal` reports as zero.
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
					// The same inputs `sample_point_shadow` prepares for both kinds of tap.
					let light_to_surface: vec3f = test_light_to_surface(receiver);
					let receiver_plane_normal: vec3f = test_receiver_plane_normal(receiver);
					let center_direction: vec3f = light_to_surface / sqrt(dot(light_to_surface, light_to_surface));
					let reference: vec3f = vec3f(0.0, 1.0, 0.0);
					when abs(center_direction.y) > 0.99 {
						true => {
							reference = vec3f(0.0, 0.0, 1.0);
						}
						false => {}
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
						when general != face {
							true => {
								mismatches = mismatches + 1.0;
							}
							false => {}
						}
						when receiver < 6 {
							true => {
								lit_inside_faces = lit_inside_faces + general;
							}
							false => {
								lit_fallbacks = lit_fallbacks + general;
							}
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

pub(super) const REFLECTION_EXTENT: u32 = 64;
pub(super) const REFLECTION_FAR: f32 = 100.0;
pub(super) const FLOOR_COLOR: [f32; 3] = [0.2, 0.2, 0.2];
pub(super) const WALL_COLOR: [f32; 3] = [2.0, 1.0, 0.5];
pub(super) const BAR_COLOR: [f32; 3] = [0.0, 5.0, 0.0];
