//! Tests of traced reflections, indirect diffuse sampling, and displacement shaders.

use super::*;

#[derive(Clone, Copy)]
pub(super) struct ReflectionScene {
	pub(super) wall_z: Option<f32>,
	pub(super) bar_z: Option<f32>,
}

impl ReflectionScene {
	pub(super) fn surface(self, ray: [f32; 2]) -> (f32, [f32; 3]) {
		let mut nearest = if ray[1] < 0.0 {
			(-1.0 / ray[1], FLOOR_COLOR)
		} else {
			(f32::INFINITY, [0.0; 3])
		};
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

const REFLECTION_PYRAMID_MIP_COUNT: u32 = (REFLECTION_EXTENT / 2).ilog2() + 1;
const BLURRED_COLOR: [f32; 3] = [0.75, 0.125, 3.0];

fn reflection_depth_pyramid(scene: ReflectionScene) -> Texture {
	let half = REFLECTION_EXTENT / 2;
	let base: Vec<_> = (0..half * half)
		.map(|i| [scene.surface(ssgi_ray_at(i % half, i / half, half)).0, 0.0, 0.0, 1.0])
		.collect();
	scalar_mip_pyramid(half, &base, REFLECTION_PYRAMID_MIP_COUNT, nearest_nonzero_depth)
}

pub(super) fn reflection_previous_frame(scene: ReflectionScene, exposure: f32) -> (Texture, Texture) {
	let extent = REFLECTION_EXTENT;
	let surfaces: Vec<_> = (0..extent * extent)
		.map(|i| scene.surface(ssgi_ray_at(i % extent, i / extent, extent)))
		.collect();
	let lit: Vec<_> = surfaces
		.iter()
		.map(|&(_, [r, g, b])| [r * exposure, g * exposure, b * exposure, 1.0])
		.collect();
	let depth: Vec<_> = surfaces
		.iter()
		.map(|&(z, _)| [gtao_fixture_device_depth(z), 0.0, 0.0, 1.0])
		.collect();
	(
		Texture::from_texels(extent, extent, &lit),
		Texture::from_texels(extent, extent, &depth),
	)
}

pub(super) fn floor_row_at(z: f32) -> u32 {
	(REFLECTION_EXTENT / 2..REFLECTION_EXTENT)
		.min_by(|&a, &b| {
			let depth = |row| -1.0 / ssgi_ray_at(REFLECTION_EXTENT / 2, row, REFLECTION_EXTENT)[1];
			(depth(a) - z).abs().total_cmp(&(depth(b) - z).abs())
		})
		.expect("floor rows")
}

fn uniform_light_pyramid(exposure: f32) -> Texture {
	let texel = [
		BLURRED_COLOR[0] * exposure,
		BLURRED_COLOR[1] * exposure,
		BLURRED_COLOR[2] * exposure,
		1.0,
	];
	let mip = |level: u32| {
		let side = ((REFLECTION_EXTENT / 2) >> level).max(1);
		Texture::from_texels(side, side, &vec![texel; (side * side) as usize])
	};
	let mut pyramid = mip(0);
	for level in 1..6 {
		pyramid.add_mip(mip(level));
	}
	pyramid
}

pub(super) fn trace_floor_reflection(
	scene: ReflectionScene,
	previous_scene: Option<ReflectionScene>,
	column: u32,
	row: u32,
	roughness: f32,
) -> [f32; 4] {
	const PREVIOUS_EXPOSURE: f32 = 2.0;
	let mut bindings = screen_space_reflection_scope();
	bindings.push(Node::binding(
		"inputs",
		Node::buffer(vec![
			Node::member("view_projection", "mat4f"),
			Node::member("position", "vec4f"),
			Node::member("direction", "vec4f"),
			Node::member("roughness", "f32"),
		]),
		0,
		true,
		false,
	));
	bindings.push(results_binding(vec![Node::member("reflection", "vec4f")], 1));
	let executable = compile_with(
		r#"
		main: fn (material_evaluation: MaterialEvaluation) -> void {
			results.reflection = trace_screen_space_reflection(
				material_evaluation,
				vec3f(inputs.position.x, inputs.position.y, inputs.position.z),
				vec3f(0.0, 1.0, 0.0),
				vec3f(inputs.direction.x, inputs.direction.y, inputs.direction.z),
				(inputs.view_projection * vec4f(inputs.position.x, inputs.position.y, inputs.position.z, 1.0)).w,
				inputs.roughness,
				inputs.view_projection
			);
		}
		"#,
		bindings,
	);

	let ray = ssgi_ray_at(column, row, REFLECTION_EXTENT);
	let z = -1.0 / ray[1];
	let pos = [ray[0] * z, -1.0, z];
	let len = (pos[0] * pos[0] + 1.0 + z * z).sqrt();
	let mut inputs = executable.buffer("inputs");
	for (member, value) in [
		("view_projection", Value::Mat4F(column_major(ssgi_projection()))),
		("position", Value::Vec4F([pos[0], pos[1], pos[2], 1.0])),
		("direction", Value::Vec4F([pos[0] / len, 1.0 / len, z / len, 0.0])),
		("roughness", Value::F32(roughness)),
	] {
		inputs.write(member, value).expect("reflection inputs");
	}
	let mut pyramid_inverse_extents = [[0.0; 4]; 13];
	for level in 0..REFLECTION_PYRAMID_MIP_COUNT {
		let side = ((REFLECTION_EXTENT / 2) >> level) as f32;
		pyramid_inverse_extents[level as usize] = [1.0 / side, 1.0 / side, 0.5 / side, 0.5 / side];
	}
	let mut parameters = executable.buffer("reflection_parameters");
	write_pod(
		&mut parameters,
		&crate::rendering::pipelines::visibility::layout::shader_data::ReflectionShaderParameters {
			world_to_previous_clip: bytemuck::cast(column_major(ssgi_projection())),
			previous_exposure: PREVIOUS_EXPOSURE,
			history_valid: previous_scene.is_some() as u32,
			previous_depth_unproject_numerator: GTAO_DEPTH_NUMERATOR,
			previous_depth_unproject_denominator_offset: GTAO_DEPTH_OFFSET,
			pyramid_inverse_extents,
			max_steps: crate::rendering::pipelines::visibility::render_pass::ReflectionSettings::default().max_steps,
			last_pyramid_level: REFLECTION_PYRAMID_MIP_COUNT - 1,
			..Default::default()
		},
	);
	let mut depth_pyramid = reflection_depth_pyramid(scene);
	let (mut previous_lit, mut previous_depth) = reflection_previous_frame(previous_scene.unwrap_or(scene), PREVIOUS_EXPOSURE);
	let mut light_pyramid = uniform_light_pyramid(PREVIOUS_EXPOSURE);
	let mut results = executable.buffer("results");
	let mut descriptors = executable.bindings();
	descriptors.bind_buffer("inputs", &mut inputs);
	descriptors.bind_buffer("reflection_parameters", &mut parameters);
	descriptors.bind_texture_with_sampler("depth_pyramid", &mut depth_pyramid, Sampler::nearest());
	descriptors.bind_texture("previous_lit", &mut previous_lit);
	descriptors.bind_texture("previous_depth", &mut previous_depth);
	descriptors.bind_texture("previous_lit_pyramid", &mut light_pyramid);
	descriptors.bind_buffer("results", &mut results);
	run_at(&executable, &mut descriptors, [0, 0]);
	results.read_as::<[f32; 4]>("reflection").expect("reflection result")
}

pub(super) fn assert_reflects(reflection: [f32; 4], color: [f32; 3]) {
	for ch in 0..3 {
		assert!(
			(reflection[ch] - color[ch]).abs() < 0.0001,
			"expected {color:?}, got {reflection:?}"
		);
	}
	assert!(reflection[3] > 0.99, "expected confident reflection, got {reflection:?}");
}

#[test]
pub(super) fn reflection_rays_return_the_light_of_the_surface_they_hit() {
	let wall = ReflectionScene {
		wall_z: Some(4.0),
		bar_z: None,
	};
	let column = REFLECTION_EXTENT / 2;
	for z in [1.5, 2.0, 3.0] {
		assert_reflects(
			trace_floor_reflection(wall, Some(wall), column, floor_row_at(z), 0.0),
			WALL_COLOR,
		);
	}

	let barred = ReflectionScene {
		bar_z: Some(1.5),
		..wall
	};
	let row = floor_row_at(2.0);
	assert_eq!(barred.surface(ssgi_ray_at(column, row, REFLECTION_EXTENT)).1, FLOOR_COLOR);
	assert_reflects(trace_floor_reflection(barred, Some(barred), column, row, 0.0), WALL_COLOR);

	let open = ReflectionScene {
		wall_z: None,
		bar_z: None,
	};
	for (name, scene, prev) in [
		("open floor", open, Some(open)),
		("no history", wall, None),
		("disoccluded", wall, Some(open)),
	] {
		let r = trace_floor_reflection(scene, prev, column, row, 0.0);
		assert_eq!(r[3], 0.0, "{name} should miss: {r:?}");
	}
}

#[test]
pub(super) fn rough_reflections_read_the_blurred_light_and_mirrors_read_their_pixel() {
	let wall = ReflectionScene {
		wall_z: Some(4.0),
		bar_z: None,
	};
	let (column, row) = (REFLECTION_EXTENT / 2, floor_row_at(2.0));
	assert_reflects(trace_floor_reflection(wall, Some(wall), column, row, 0.0), WALL_COLOR);
	assert_reflects(trace_floor_reflection(wall, Some(wall), column, row, 0.65), BLURRED_COLOR);
}

/* Screen-space indirect diffuse */

pub(super) const WALL_NORMAL: [f32; 3] = [0.0, 0.0, -1.0];

pub(super) fn sample_indirect_diffuse(
	full_extent: u32,
	[low_depth, low_normals, history]: [&[[f32; 4]]; 3],
	pixel: [u32; 2],
	position: [f32; 3],
	normal: [f32; 3],
) -> [f32; 4] {
	let mut bindings = screen_space_indirect_diffuse_scope(false);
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
	let executable = compile_with(
		r#"
		main: fn (material_evaluation: MaterialEvaluation) -> void {
			results.indirect_diffuse = sample_screen_space_indirect_diffuse(
				material_evaluation, inputs.pixel, inputs.extent,
				vec3f(inputs.position.x, inputs.position.y, inputs.position.z),
				vec3f(inputs.normal.x, inputs.normal.y, inputs.normal.z),
				false
			);
		}
		"#,
		bindings,
	);
	let low = full_extent / 2;
	let mut inputs = executable.buffer("inputs");
	for (m, v) in [
		("pixel", Value::Vec2U(pixel)),
		("extent", Value::Vec2U([full_extent, full_extent])),
		("position", Value::Vec4F([position[0], position[1], position[2], 1.0])),
		("normal", Value::Vec4F([normal[0], normal[1], normal[2], 0.0])),
	] {
		inputs.write(m, v).expect("indirect diffuse inputs");
	}
	let mut view = half_resolution_view_data(&executable, low, low);
	let (mut depth, mut normals, mut history) = (
		Texture::from_texels(low, low, low_depth),
		Texture::from_texels(low, low, low_normals),
		Texture::from_texels(low, low, history),
	);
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

#[test]
pub(super) fn tile_indirect_diffuse_reads_what_the_images_hold() {
	let tile = UBER_WORKGROUP.width();
	for full in [16u32, 21] {
		let low = full.div_ceil(2);
		let texels = (low * low) as usize;
		let depth: Vec<_> = (0..texels)
			.map(|i| {
				[
					if i as u32 % low < low / 2 {
						2.0
					} else {
						6.0 + i as f32 * 0.01
					},
					0.0,
					0.0,
					1.0,
				]
			})
			.collect();
		let normals: Vec<_> = (0..texels)
			.map(|i| if i % 3 == 0 { [0.0; 4] } else { [0.1, -0.2, 0.0, 0.0] })
			.collect();
		let history: Vec<_> = (0..texels)
			.map(|i| [i as f32, (i % 7) as f32, 1.0, 0.25 + (i % 4) as f32 * 0.25])
			.collect();

		let light = |uber: bool| {
			let mut nodes = vec![Node::push_constant(vec![Node::member("indirect_diffuse", "u32")])];
			nodes.extend(screen_space_indirect_diffuse_scope(uber));
			nodes.push(results_binding(
				vec![Node::member_array("indirect", "vec4f", (full * full) as u32)],
				0,
			));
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
						when pixel.x < extent.x && pixel.y < extent.y {{
							true => {{
								let position: vec3f = vec3f(f32(pixel.x) * 0.05 - 0.5, 0.25 - f32(pixel.y) * 0.05, 2.0 + f32(pixel.x % 3));
								let normal: vec3f = normalize(vec3f(0.1, 0.2, -1.0));
								results.indirect[pixel.y * {full} + pixel.x] = sample_screen_space_indirect_diffuse(material_evaluation, pixel, extent, position, normal, false);
							}}
							false => {{}}
						}}
					}}
					"#
				),
				nodes,
			);
			let mut push_constant = uber.then(|| {
				let mut pc = executable.push_constant_buffer();
				pc.write("indirect_diffuse", Value::U32(1)).expect("push constant");
				pc
			});
			let mut view = executable.buffer("half_resolution_view");
			view.write("pixel_to_ray_mul", Value::Vec2F([0.1, -0.1])).expect("SSGI view");
			view.write("pixel_to_ray_add", Value::Vec2F([-0.4, 0.4])).expect("SSGI view");
			let mut lit = crate::rendering::shaders::shader_vm_test::empty_image(full, full);
			let (mut d, mut n, mut h) = (
				Texture::from_texels(low, low, &depth),
				Texture::from_texels(low, low, &normals),
				Texture::from_texels(low, low, &history),
			);
			let mut results = executable.buffer("results");
			for position in crate::rendering::shaders::shader_vm_test::tiles(tile, [full, full]) {
				let lanes = crate::rendering::shaders::shader_vm_test::tile_lanes(position, tile);
				let config = crate::rendering::shaders::shader_vm_test::tile_config(position, tile, [full, full]);
				let mut descriptors = executable.bindings();
				if let Some(pc) = &mut push_constant {
					descriptors.bind_push_constant(pc);
				}
				descriptors.bind_buffer("half_resolution_view", &mut view);
				descriptors.bind_image("lit_map", &mut lit);
				descriptors.bind_texture("depth_pyramid", &mut d);
				descriptors.bind_texture("indirect_diffuse_normals", &mut n);
				descriptors.bind_texture("indirect_diffuse_history", &mut h);
				descriptors.bind_buffer("results", &mut results);
				executable
					.run_workgroup(&mut descriptors, &config, &lanes)
					.expect("indirect diffuse VM");
			}
			(0..(full * full) as usize)
				.map(|i| match results.read(i) {
					Ok(Value::Vec4F(v)) => v,
					v => panic!("unexpected result: {v:?}"),
				})
				.collect::<Vec<_>>()
		};
		for (i, (t, img)) in light(true).iter().zip(&light(false)).enumerate() {
			assert_eq!(t, img, "pixel {i} of {full}px image");
		}
	}
}

pub(super) fn pixel_position(pixel: [u32; 2], extent: u32, z: f32) -> [f32; 3] {
	let ray = ssgi_ray_at(pixel[0], pixel[1], extent);
	[ray[0] * z, ray[1] * z, z]
}

pub(super) fn assert_indirect_diffuse(actual: [f32; 4], expected: [f32; 4], tolerance: f32) {
	assert!(
		actual.iter().zip(expected).all(|(a, e)| (a - e).abs() <= tolerance),
		"expected {expected:?}, got {actual:?}"
	);
}

#[test]
pub(super) fn indirect_diffuse_keeps_light_on_its_own_side_of_a_depth_edge() {
	const FULL: u32 = 16;
	const LOW: u32 = FULL / 2;
	let (near_z, far_z) = (2.0, 10.0);
	let depth: Vec<_> = (0..LOW * LOW)
		.map(|i| [if i % LOW < LOW / 2 { near_z } else { far_z }, 0.0, 0.0, 1.0])
		.collect();
	let history: Vec<_> = (0..LOW * LOW)
		.map(|i| {
			if i % LOW < LOW / 2 {
				[1.0, 0.0, 0.0, 1.0]
			} else {
				[0.0, 1.0, 0.0, 1.0]
			}
		})
		.collect();
	let normals = vec![SSGI_WALL_NORMAL; (LOW * LOW) as usize];
	let images = [depth.as_slice(), normals.as_slice(), history.as_slice()];

	let (near_px, far_px) = ([FULL / 2 - 1, 4], [FULL / 2, 4]);
	assert_indirect_diffuse(
		sample_indirect_diffuse(FULL, images, near_px, pixel_position(near_px, FULL, near_z), WALL_NORMAL),
		[1.0, 0.0, 0.0, 1.0],
		0.0001,
	);
	assert_indirect_diffuse(
		sample_indirect_diffuse(FULL, images, far_px, pixel_position(far_px, FULL, far_z), WALL_NORMAL),
		[0.0, 1.0, 0.0, 1.0],
		0.0001,
	);
}

#[test]
pub(super) fn indirect_diffuse_keeps_light_off_a_touching_surface() {
	const FULL: u32 = 32;
	let [depth, normals, history] = ssgi_contact_images(FULL / 2);
	let images = [depth.as_slice(), normals.as_slice(), history.as_slice()];
	let col = FULL / 2;
	let full_depth = |row| ssgi_floor_depth(ssgi_ray_at(col, row, FULL), Some(SSGI_CONTACT_WALL_Z));
	let floor_row = (0..FULL).find(|&r| full_depth(r) != SSGI_CONTACT_WALL_Z).expect("floor row");

	let (wall_px, floor_px) = ([col, floor_row - 1], [col, floor_row]);
	let wall = sample_indirect_diffuse(
		FULL,
		images,
		wall_px,
		pixel_position(wall_px, FULL, SSGI_CONTACT_WALL_Z),
		WALL_NORMAL,
	);
	let floor = sample_indirect_diffuse(
		FULL,
		images,
		floor_px,
		pixel_position(floor_px, FULL, full_depth(floor_row)),
		[0.0, 1.0, 0.0],
	);
	assert!(wall[0] > 0.99, "wall lost light: {wall:?}");
	assert!(floor[0] < 0.01, "wall leaked onto floor: {floor:?}");
}

#[test]
pub(super) fn indirect_diffuse_centers_radiance_at_odd_extents() {
	for full in [9, 17, 33] {
		let (low, z) = (full / 2, 5.0);
		let depth = vec![[z, 0.0, 0.0, 1.0]; (low * low) as usize];
		let normals = vec![SSGI_WALL_NORMAL; (low * low) as usize];
		let history: Vec<_> = (0..low * low)
			.map(|i| [((i % low) as f32 + 0.5) / low as f32, 0.0, 0.0, 0.5])
			.collect();
		let pixel = [full / 2, full / 2];
		assert_indirect_diffuse(
			sample_indirect_diffuse(
				full,
				[&depth, &normals, &history],
				pixel,
				pixel_position(pixel, full, z),
				WALL_NORMAL,
			),
			[0.5, 0.0, 0.0, 0.5],
			0.00001,
		);
	}
}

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

fn sway_parameters() -> Vec<MaterialParameter> {
	vec![
		parameter("gust_map", ParameterKind::Texture),
		parameter("amplitude", ParameterKind::Value(bemx::Type::Float)),
		parameter("gust", ParameterKind::Dynamic(bemx::Type::Float)),
		parameter("lift", ParameterKind::Dynamic(bemx::Type::Float)),
	]
}

fn with_displacement_program<R>(source: &str, key: &str, amplitude: f32, check: impl FnOnce(Node<'_>) -> R) -> R {
	let (modules, g, params, sv) = (embedded_modules(), graph(source), sway_parameters(), [vec![amplitude]]);
	let material = AssembledMaterial {
		graph: &g,
		parameters: &params,
		identity: 0,
		static_values: &sv,
		alpha_mode: resource_management::types::AlphaMode::Opaque,
		domain: "World",
	};
	let arms = [AssembledArm {
		key,
		material: &material,
	}];
	let program = material_generator()
		.displacement_program(&arms, &modules)
		.expect("displacement program");
	check(program)
}

#[test]
fn displacement_shader_produces_valid_besl() {
	let builtins = besl::Builtins::new();
	with_displacement_program(SWAY_GRAPH, "7", 0.5, |p| {
		besl::lex(&builtins, p).expect("displacement link");
	});
	let modules = embedded_modules();
	let program = material_generator()
		.displacement_program(&[], &modules)
		.expect("empty displacement");
	besl::lex(&builtins, program).expect("empty displacement link");
}

/// A graph that reads vector fields generates evaluation and displacement shaders that link, and a graph that reads
/// more fields than a material table entry holds is refused.
#[test]
fn field_reads_link_in_evaluation_and_displacement_and_too_many_are_refused() {
	let builtins = besl::Builtins::new();
	let wind = r#"{ nodes: [
		{ name: "wind", node: "field", field: "wind" },
		{ name: "ground", node: "position" },
		{ name: "flow", node: "field", field: "flow", position: "ground" },
		{ name: "both", node: "add", in1: "wind", in2: "flow" },
		{ name: "push", node: "swizzle", in: "both", channels: "xyz" },
		{ name: "surface", node: "surface", base_color: "push", displacement: "push" },
	] }"#;
	with_displacement_program(wind, "7", 0.5, |p| {
		besl::lex(&builtins, p).expect("displacement link");
	});
	let g = graph(wind);
	let modules = embedded_modules();
	let (evaluation, _) = material_generator()
		.generate(&g, &[], &[], &modules, &mut |_| {})
		.expect("evaluation program")
		.expect("a material evaluation shader of its own");
	besl::lex(&builtins, evaluation).expect("evaluation link");

	let crowded = graph(
		r#"{ nodes: [
			{ name: "a", node: "field", field: "wind" },
			{ name: "b", node: "field", field: "flow" },
			{ name: "c", node: "field", field: "heat" },
			{ name: "ab", node: "add", in1: "a", in2: "b" },
			{ name: "abc", node: "add", in1: "ab", in2: "c" },
			{ name: "push", node: "swizzle", in: "abc", channels: "xyz" },
			{ name: "surface", node: "surface", base_color: "push" },
		] }"#,
	);
	let Err(error) = material_generator().generate(&crowded, &[], &[], &modules, &mut |_| {}) else {
		panic!("a third field should be refused");
	};
	assert!(error.contains("'heat'") && error.contains("already reads 2"), "{error}");
}

#[cfg(any(target_os = "macos", target_os = "linux"))]
#[compio::test]
async fn displacement_shader_lowers_to_the_platform_shader_language() {
	use resource_management::shader::ShaderGenerationSettings;
	use resource_management::shader::besl::backends::platform::{PlatformShaderCompiler, PlatformToolchain};

	let builtins = besl::Builtins::new();
	let mut root = with_displacement_program(SWAY_GRAPH, "7", 0.5, |p| besl::lex(&builtins, p).expect("link"));
	let settings =
		ShaderGenerationSettings::compute(utils::Extent::line(DISPLACEMENT_WORKGROUP)).name("displacement".to_string());
	PlatformShaderCompiler::new()
		.generate(&PlatformToolchain::new(), &settings, &mut root)
		.await
		.expect("platform compile");
}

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
		let g = graph(&format!(
			r#"{{ nodes: [{reads}, {{ name: "surface", node: "surface", displacement: "read" }}] }}"#
		));
		let material = AssembledMaterial {
			graph: &g,
			parameters: &[],
			identity: 0,
			static_values: &[],
			alpha_mode: resource_management::types::AlphaMode::Opaque,
			domain: "World",
		};
		let Err(error) = material_generator().displacement_program(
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
fn object_positions_are_read_only_by_displacement() {
	let g = graph(
		r#"{ nodes: [{ name: "object", node: "geompropvalue", geomprop: "Pobject", type: "vector3" }, { name: "surface", node: "surface", base_color: "object" }] }"#,
	);
	let Err(error) = material_generator().generate(&g, &[], &[], &embedded_modules(), &mut |_| {}) else {
		panic!("Pobject outside displacement should fail");
	};
	assert!(error.contains("Pobject"), "{error}");
}

#[test]
fn displacement_shader_keeps_only_displacing_materials() {
	use resource_management::types::AlphaMode;

	let generator = material_generator();
	let (sway, plain) = (graph(SWAY_GRAPH), graph(DYNAMIC_GRAPH));
	let (sp, pp, sv) = (sway_parameters(), dynamic_parameters(), [vec![0.5]]);
	for alpha_mode in [AlphaMode::Opaque, AlphaMode::Mask(0.5), AlphaMode::Blend] {
		let key = |g, p| {
			generator
				.assembled_key(
					DISPLACEMENT_SHADER,
					&AssembledMaterial {
						graph: g,
						parameters: p,
						identity: 4,
						static_values: &sv,
						alpha_mode,
						domain: "World",
					},
				)
				.expect("displacement shader ID")
		};
		assert_eq!(key(&sway, &sp), Some(displacement_arm_key(4, [0.5])));
		assert_eq!(key(&plain, &pp), None);
	}
	let query = generator
		.assembled_query(DISPLACEMENT_SHADER, Query::new("Variant"))
		.expect("displacement ID");
	assert!(query.predicates.is_empty());
}

#[test]
fn displacement_moves_a_vertex_by_its_material_in_the_besl_vm() {
	use super::super::super::super::geometry::displacement::{DISPLACEMENT_CHUNKS_PER_ROW, DisplacementPrevious};

	let builtins = besl::Builtins::new();
	let untextured = SWAY_GRAPH
		.replace(
			r#"{ name: "gust_texel", node: "image", texture: "gust_map", type: "float", texcoord: "uv" },"#,
			"",
		)
		.replace(r#"in2: "gust_texel""#, "in2: 1.0");
	let executable = with_displacement_program(&untextured, "7", 0.5, |p| compile(&besl::lex(&builtins, p).expect("link")));

	const VERTICES: usize = 80;
	let (local, source_base, destination_base) = (67u32, 1u32, 10u32);
	let (source, destination) = (source_base + local, destination_base + local);
	let rest = [1.0, 2.0, 0.0];
	let normal = resource_management::resources::geometry::streams::encode_octahedral_normal([0.0, 0.0, 1.0]);
	let (mut positions, mut normals, mut previous, mut uvs) = (
		executable.array_buffer("vertex_positions", VERTICES),
		executable.array_buffer("vertex_normals", VERTICES),
		executable.array_buffer("previous_vertex_deltas", VERTICES),
		executable.array_buffer("vertex_uvs", VERTICES),
	);
	positions.write(source as usize, Value::Vec3F(rest)).unwrap();
	positions.write(destination as usize, Value::Vec3F([7.0, 8.0, 9.0])).unwrap();
	normals.write(source as usize, Value::Vec2U16(normal)).unwrap();
	uvs.write(source as usize, Value::Vec2F16([half::f16::from_f32(0.5); 2]))
		.unwrap();

	let (block, gust, lift, time) = (3u32, 2.0f32, 0.25f32, 0.5f32);
	let mut mesh_instances = executable.array_buffer("mesh_instances", 1);
	mesh_instances
		.write(
			Place::from(0).member("model"),
			Value::Mat4x3F([2.0, 0.0, 0.0, 0.0, 2.0, 0.0, 0.0, 0.0, 2.0, 10.0, 0.0, 0.0]),
		)
		.unwrap();
	mesh_instances
		.write(Place::from(0).member("material"), Value::U32(block << 16))
		.unwrap();
	let mut parameters = executable.array_buffer("material_parameters", 8);
	parameters.write(block as usize, Value::Vec4F([gust, 0.0, 0.0, 0.0])).unwrap();
	parameters
		.write(block as usize + 1, Value::Vec4F([lift, 0.0, 0.0, 0.0]))
		.unwrap();
	let mut frame = executable.buffer("frame");
	frame.write("time", Value::F32(time)).unwrap();

	let (record, first_chunk) = (1u32, DISPLACEMENT_CHUNKS_PER_ROW);
	let mut dispatches = executable.array_buffer("displacement_dispatches", 2);
	for (field, value) in [
		("source_vertex_base", source_base),
		("destination_vertex_base", destination_base),
		("vertex_count", local + 1),
		("instance_index", 0),
		("displacement_arm", 7),
		("previous", DisplacementPrevious::FromRange as u32),
		("first_chunk", first_chunk),
	] {
		dispatches
			.write(Place::from(record as usize).member(field), Value::U32(value))
			.unwrap();
	}
	let chunk_count = first_chunk + 2;
	let mut chunks = executable.array_buffer("displacement_chunks", chunk_count as usize);
	chunks.write(first_chunk as usize + 1, Value::U32(record)).unwrap();
	let mut push_constant = executable.push_constant_buffer();
	push_constant.write("chunk_count", Value::U32(chunk_count)).unwrap();

	let lane = besl::vm::Lane {
		thread_id: [67, 1],
		thread_idx: 3,
		..besl::vm::Lane::default()
	};
	let mut run = |positions: &mut besl::vm::Buffer,
	               normals: &mut besl::vm::Buffer,
	               previous: &mut besl::vm::Buffer,
	               dispatches: &mut besl::vm::Buffer| {
		let mut descriptors = executable.bindings();
		descriptors.bind_buffer("vertex_positions", positions);
		descriptors.bind_buffer("vertex_normals", normals);
		descriptors.bind_buffer("previous_vertex_deltas", previous);
		descriptors.bind_buffer("vertex_uvs", &mut uvs);
		descriptors.bind_buffer("mesh_instances", &mut mesh_instances);
		descriptors.bind_buffer("material_parameters", &mut parameters);
		descriptors.bind_buffer("frame", &mut frame);
		descriptors.bind_buffer("displacement_dispatches", dispatches);
		descriptors.bind_buffer("displacement_chunks", &mut chunks);
		descriptors.bind_push_constant(&mut push_constant);
		executable
			.run_lane(&mut descriptors, &crate::rendering::shaders::shader_vm_test::config(), lane)
			.expect("displacement VM");
	};
	let assert_close3 = |actual: [f32; 3], expected: [f32; 3], tol: f32| {
		for (i, (a, e)) in actual.into_iter().zip(expected).enumerate() {
			assert!((a - e).abs() < tol, "axis {i}: {a} != {e}");
		}
	};
	let read_pos = |buf: &besl::vm::Buffer, i: u32| match buf.read(i as usize).unwrap() {
		Value::Vec3F(v) => v,
		v => panic!("expected vec3f, got {v:?}"),
	};
	let read_delta = |buf: &besl::vm::Buffer, i: u32| match buf.read(i as usize).unwrap() {
		Value::Vec3F16(v) => v.map(half::f16::to_f32),
		v => panic!("expected vec3f16, got {v:?}"),
	};

	run(&mut positions, &mut normals, &mut previous, &mut dispatches);
	let sway = 0.5 * gust * (time + 12.0f32).sin() * rest[1];
	let moved = read_pos(&positions, destination);
	assert_close3(moved, [rest[0] + sway / 2.0, rest[1], rest[2] + lift / 2.0], 0.001);
	assert_close3(
		read_delta(&previous, destination),
		[7.0 - moved[0], 8.0 - moved[1], 9.0 - moved[2]],
		0.01,
	);
	assert_eq!(normals.read(destination as usize).unwrap(), Value::Vec2U16(normal));
	assert_eq!(read_pos(&positions, source), rest);

	dispatches
		.write(
			Place::from(record as usize).member("previous"),
			Value::U32(DisplacementPrevious::IsCurrent as u32),
		)
		.unwrap();
	run(&mut positions, &mut normals, &mut previous, &mut dispatches);
	assert_eq!(read_delta(&previous, destination), [0.0; 3]);

	let skinned_delta = [0.5_f32, -0.25, 1.0];
	previous
		.write(destination as usize, Value::Vec3F16(skinned_delta.map(half::f16::from_f32)))
		.unwrap();
	dispatches
		.write(
			Place::from(record as usize).member("previous"),
			Value::U32(DisplacementPrevious::FromSkinning as u32),
		)
		.unwrap();
	run(&mut positions, &mut normals, &mut previous, &mut dispatches);
	assert_close3(
		read_delta(&previous, destination),
		std::array::from_fn(|i| skinned_delta[i] - (moved[i] - rest[i])),
		0.01,
	);
}
