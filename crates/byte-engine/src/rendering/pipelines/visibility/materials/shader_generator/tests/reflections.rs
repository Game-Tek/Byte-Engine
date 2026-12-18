//! Tests of traced reflections and indirect diffuse sampling.

use super::*;

/// The `ReflectionScene` struct describes a fixture seen by a camera at the origin looking down positive z, through
/// [`ssgi_projection`]: a floor one unit below the camera, an optional wall facing the camera, and an optional
/// horizontal bar floating in front.
#[derive(Clone, Copy)]
pub(super) struct ReflectionScene {
	pub(super) wall_z: Option<f32>,
	/// The bar sits at this depth and covers view rays whose `y / z` lies in `[-0.3, -0.2]`.
	pub(super) bar_z: Option<f32>,
}

impl ReflectionScene {
	/// Returns the depth and color a view ray `(x / z, y / z)` sees, or zero depth for the sky.
	pub(super) fn surface(self, ray: [f32; 2]) -> (f32, [f32; 3]) {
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
/// depth, and each mip after it, down to one texel, keeps the nearest nonzero depth of each 2x2 block, as the pyramid
/// passes reduce them.
/// The mips of the fixture's min depth pyramid: its whole chain, from half of [`REFLECTION_EXTENT`] down to one texel.
const REFLECTION_PYRAMID_MIP_COUNT: u32 = (REFLECTION_EXTENT / 2).ilog2() + 1;

fn reflection_depth_pyramid(scene: ReflectionScene) -> Texture {
	let half = REFLECTION_EXTENT / 2;
	let mut depth: Vec<f32> = (0..half * half)
		.map(|index| scene.surface(ssgi_ray_at(index % half, index / half, half)).0)
		.collect();
	let texels = |depth: &[f32]| depth.iter().map(|&z| [z, 0.0, 0.0, 1.0]).collect::<Vec<_>>();
	let mut pyramid = Texture::from_texels(half, half, &texels(&depth));
	let mut side = half;
	for _ in 1..REFLECTION_PYRAMID_MIP_COUNT {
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
pub(super) fn reflection_previous_frame(scene: ReflectionScene, exposure: f32) -> (Texture, Texture) {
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
pub(super) fn floor_row_at(z: f32) -> u32 {
	(REFLECTION_EXTENT / 2..REFLECTION_EXTENT)
		.min_by(|&a, &b| {
			let depth = |row| -1.0 / ssgi_ray_at(REFLECTION_EXTENT / 2, row, REFLECTION_EXTENT)[1];
			(depth(a) - z).abs().total_cmp(&(depth(b) - z).abs())
		})
		.expect("floor rows")
}

/// The unexposed light every mip of the fixtures' reflection light pyramid holds, unlike any surface's, so a result
/// shows whether a ray read the pyramid or the lit image.
const BLURRED_COLOR: [f32; 3] = [0.75, 0.125, 3.0];

/// Returns a reflection light pyramid whose six mips, from half of [`REFLECTION_EXTENT`] down, all hold
/// [`BLURRED_COLOR`] multiplied by `exposure`.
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

/// Traces the reflection of the camera ray off the floor at full-resolution pixel `(column, row)`, for a floor of
/// `roughness`.
///
/// This frame draws `scene`, and the previous frame, from the same static camera, drew `previous_scene`. The
/// previous frame's light pyramid holds [`BLURRED_COLOR`] everywhere. Returns the helper's unexposed radiance in RGB
/// and its confidence in alpha.
pub(super) fn trace_floor_reflection(
	scene: ReflectionScene,
	previous_scene: Option<ReflectionScene>,
	column: u32,
	row: u32,
	roughness: f32,
) -> [f32; 4] {
	const PREVIOUS_EXPOSURE: f32 = 2.0;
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
					Node::member("roughness", "f32"),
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
		("roughness", Value::F32(roughness)),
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
		(
			"max_steps",
			Value::U32(crate::rendering::pipelines::visibility::render_pass::ReflectionSettings::default().max_steps),
		),
	] {
		parameters.write(member, value).expect("reflection parameters");
	}
	// The fixture's pyramid starts at half of `REFLECTION_EXTENT` and halves exactly down to its last mip.
	for level in 0..REFLECTION_PYRAMID_MIP_COUNT {
		let side = ((REFLECTION_EXTENT / 2) >> level) as f32;
		parameters
			.write(
				Place::from("pyramid_inverse_extents").at(level as usize),
				Value::Vec4F([1.0 / side, 1.0 / side, 0.5 / side, 0.5 / side]),
			)
			.expect("reflection pyramid scales");
	}
	parameters
		.write("last_pyramid_level", Value::U32(REFLECTION_PYRAMID_MIP_COUNT - 1))
		.expect("reflection pyramid's last level");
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
	let mut light_pyramid = uniform_light_pyramid(PREVIOUS_EXPOSURE);
	descriptors.bind_texture("previous_lit_pyramid", &mut light_pyramid);
	descriptors.bind_buffer("results", &mut results);
	run_at(&executable, &mut descriptors, [0, 0]);
	results.read_as::<[f32; 4]>("reflection").expect("reflection result")
}

pub(super) fn assert_reflects(reflection: [f32; 4], color: [f32; 3]) {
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
pub(super) fn reflection_rays_return_the_light_of_the_surface_they_hit() {
	let wall = ReflectionScene {
		wall_z: Some(4.0),
		bar_z: None,
	};
	for z in [1.5, 2.0, 3.0] {
		let reflection = trace_floor_reflection(wall, Some(wall), REFLECTION_EXTENT / 2, floor_row_at(z), 0.0);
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
	assert_reflects(trace_floor_reflection(barred, Some(barred), column, row, 0.0), WALL_COLOR);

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
		let reflection = trace_floor_reflection(scene, previous_scene, column, row, 0.0);
		assert_eq!(reflection[3], 0.0, "Expected the {name} ray to miss, found {reflection:?}.");
	}
}

/// Verifies a rough floor's reflection of a wall reads the previous frame's light blurred to its cone, from the light
/// pyramid, while a mirror floor's reads the wall's own pixel, and that the rough ray still hits.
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

/// The view-space normal of a wall that faces the camera, which looks down positive z.
pub(super) const WALL_NORMAL: [f32; 3] = [0.0, 0.0, -1.0];

/// Reconstructs the indirect diffuse light of `pixel` of a `full_extent` square image from the half-resolution SSGI
/// images, `full_extent / 2` square: the linear depth, the stored normals, and the history. `position` and `normal`
/// are the pixel's view-space surface position and normal, as material evaluation passes them.
pub(super) fn sample_indirect_diffuse(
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
pub(super) fn tile_indirect_diffuse_reads_what_the_images_hold() {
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
				{
					let mut nodes = Vec::new();
					nodes.push(Node::push_constant(vec![Node::member("indirect_diffuse", "u32")]));
					nodes.extend(screen_space_indirect_diffuse_scope(uber));
					nodes.push(results_binding(
						vec![Node::member("indirect", format!("vec4f[{}]", full * full))],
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
			let mut lit = crate::rendering::shaders::shader_vm_test::empty_image(full, full);
			let mut depth = Texture::from_texels(low, low, &depth);
			let mut normals = Texture::from_texels(low, low, &normals);
			let mut history = Texture::from_texels(low, low, &history);
			let mut results = executable.buffer("results");
			for position in crate::rendering::shaders::shader_vm_test::tiles(tile, [full, full]) {
				let lanes = crate::rendering::shaders::shader_vm_test::tile_lanes(position, tile);
				let config = crate::rendering::shaders::shader_vm_test::tile_config(position, tile, [full, full]);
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
pub(super) fn pixel_position(pixel: [u32; 2], extent: u32, z: f32) -> [f32; 3] {
	let ray = ssgi_ray_at(pixel[0], pixel[1], extent);
	[ray[0] * z, ray[1] * z, z]
}

pub(super) fn assert_indirect_diffuse(actual: [f32; 4], expected: [f32; 4], tolerance: f32) {
	assert!(
		actual.iter().zip(expected).all(|(a, e)| (a - e).abs() <= tolerance),
		"Expected indirect diffuse {expected:?}, found {actual:?}."
	);
}

/// Verifies the upsample keeps indirect light on its own side of a depth edge between two walls facing the camera.
#[test]
pub(super) fn indirect_diffuse_keeps_light_on_its_own_side_of_a_depth_edge() {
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
pub(super) fn indirect_diffuse_keeps_light_off_a_touching_surface() {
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
pub(super) fn indirect_diffuse_centers_radiance_at_odd_extents() {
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
		domain: "World",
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
			domain: "World",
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
						domain: "World",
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
/// The vertex is the instance's 68th, in its second chunk, which is the second chunk of the grid's second row, so the
/// thread reaches it only through the row length, the chunk table, and the instance's first chunk.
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

	const VERTICES: usize = 80;
	// The thread's vertex in the instance, the fourth of its second chunk.
	let local = 64 + 3;
	let (source_base, destination_base) = (1u32, 10u32);
	let (source, destination) = (source_base + local, destination_base + local);
	let rest = [1.0, 2.0, 0.0];
	let normal = resource_management::resources::geometry::streams::encode_octahedral_normal([0.0, 0.0, 1.0]);
	let mut positions = executable.array_buffer("vertex_positions", VERTICES);
	positions.write(source as usize, Value::Vec3F(rest)).unwrap();
	// The position the last frame moved the vertex to, which the previous stream keeps.
	positions.write(destination as usize, Value::Vec3F([7.0, 8.0, 9.0])).unwrap();
	let mut normals = executable.array_buffer("vertex_normals", VERTICES);
	normals.write(source as usize, Value::Vec2U16(normal)).unwrap();
	let mut previous = executable.array_buffer("previous_vertex_deltas", VERTICES);
	let mut uvs = executable.array_buffer("vertex_uvs", VERTICES);
	uvs.write(source as usize, Value::Vec2F16([half::f16::from_f32(0.5); 2]))
		.unwrap();

	// Twice the size, placed at x = 10, so the rest vertex is at 12, 4, 0 in the world.
	let mut mesh_instances = executable.array_buffer("mesh_instances", 1);
	mesh_instances
		.write(
			Place::from(0).member("model"),
			Value::Mat4x3F([2.0, 0.0, 0.0, 0.0, 2.0, 0.0, 0.0, 0.0, 2.0, 10.0, 0.0, 0.0]),
		)
		.unwrap();
	// Material 0, whose dynamic parameters start at entry 3: the gust, then the lift.
	let block = 3u32;
	mesh_instances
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

	// The instance is the frame's second record and starts the grid's second row, whose second chunk holds the vertex.
	let (record, first_chunk) = (
		1u32,
		super::super::super::super::geometry::displacement::DISPLACEMENT_CHUNKS_PER_ROW,
	);
	let mut dispatches = executable.array_buffer("displacement_dispatches", 2);
	for (field, value) in [
		("source_vertex_base", source_base),
		("destination_vertex_base", destination_base),
		("vertex_count", local + 1),
		("instance_index", 0),
		("displacement_arm", 7),
		(
			"previous",
			super::super::super::super::geometry::displacement::DisplacementPrevious::FromRange as u32,
		),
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

	// The fourth thread of the second row's second workgroup of 64.
	let lane = besl::vm::Lane {
		thread_id: [64 + 3, 1],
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
			.expect("the displacement shader should run in the VM");
	};
	run(&mut positions, &mut normals, &mut previous, &mut dispatches);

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
	let read_delta = |buffer: &besl::vm::Buffer, index: u32| match buffer.read(index as usize).unwrap() {
		Value::Vec3F16(value) => value.map(half::f16::to_f32),
		other => panic!("Expected a vec3f16 delta, found {other:?}."),
	};
	// `FromRange` writes `previous_position - moved_position` as `vec3f16`.
	let expected_delta = [7.0 - moved[0], 8.0 - moved[1], 9.0 - moved[2]];
	for (axis, (actual, expected)) in read_delta(&previous, destination).into_iter().zip(expected_delta).enumerate() {
		assert!(
			(actual - expected).abs() < 0.01,
			"Axis {axis} of the FromRange delta is {actual}, expected {expected}."
		);
	}
	assert_eq!(normals.read(destination as usize).unwrap(), Value::Vec2U16(normal));
	assert_eq!(read(&positions, source), rest, "the rest vertex stays put");

	// `IsCurrent` writes an exact zero delta so a first deformed frame shows no motion.
	dispatches
		.write(
			Place::from(record as usize).member("previous"),
			Value::U32(super::super::super::super::geometry::displacement::DisplacementPrevious::IsCurrent as u32),
		)
		.unwrap();
	run(&mut positions, &mut normals, &mut previous, &mut dispatches);
	assert_eq!(read_delta(&previous, destination), [0.0, 0.0, 0.0]);

	// `FromSkinning` composes `(P_prev - S_curr) - offset == P_prev - P_curr`.
	let skinned_delta = [0.5_f32, -0.25, 1.0];
	previous
		.write(destination as usize, Value::Vec3F16(skinned_delta.map(half::f16::from_f32)))
		.unwrap();
	dispatches
		.write(
			Place::from(record as usize).member("previous"),
			Value::U32(super::super::super::super::geometry::displacement::DisplacementPrevious::FromSkinning as u32),
		)
		.unwrap();
	run(&mut positions, &mut normals, &mut previous, &mut dispatches);
	let offset = [moved[0] - rest[0], moved[1] - rest[1], moved[2] - rest[2]];
	for (axis, (actual, expected)) in read_delta(&previous, destination)
		.into_iter()
		.zip([
			skinned_delta[0] - offset[0],
			skinned_delta[1] - offset[1],
			skinned_delta[2] - offset[2],
		])
		.enumerate()
	{
		assert!(
			(actual - expected).abs() < 0.01,
			"Axis {axis} of the FromSkinning delta is {actual}, expected {expected}."
		);
	}
}
