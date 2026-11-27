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

/// Renders `scene` into the half-resolution linear depth pyramid the rays march.
pub(super) fn reflection_depth_pyramid(scene: ReflectionScene) -> Texture {
	let half = REFLECTION_EXTENT / 2;
	let depth: Vec<[f32; 4]> = (0..half * half)
		.map(|index| [scene.surface(ssgi_ray_at(index % half, index / half, half)).0, 0.0, 0.0, 1.0])
		.collect();
	// Mip zero holds half-resolution depth.
	Texture::from_texels(half, half, &depth)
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

/// Traces the mirror reflection of the camera ray off the floor at full-resolution pixel `(column, row)`.
///
/// This frame draws `scene`, and the previous frame, from the same static camera, drew `previous_scene`. Returns
/// the helper's unexposed radiance in RGB and its confidence in alpha.
pub(super) fn trace_floor_reflection(
	scene: ReflectionScene,
	previous_scene: Option<ReflectionScene>,
	column: u32,
	row: u32,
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
	let mut depth_pyramid = reflection_depth_pyramid(scene);
	let (mut previous_lit, mut previous_depth) = reflection_previous_frame(previous_scene.unwrap_or(scene), PREVIOUS_EXPOSURE);
	let mut results = executable.buffer("results");
	let mut descriptors = executable.bindings();
	descriptors.bind_buffer("inputs", &mut inputs);
	descriptors.bind_buffer("reflection_parameters", &mut parameters);
	// The engine binds the pyramid with a point sampler, which reflection steps read the texel under them with.
	descriptors.bind_texture_with_sampler("depth_pyramid", &mut depth_pyramid, Sampler::nearest());
	descriptors.bind_texture("previous_lit", &mut previous_lit);
	descriptors.bind_texture("previous_depth", &mut previous_depth);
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
