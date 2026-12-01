//! Tests of contact shadows and sun visibility.

use super::*;

/// Returns the depth pixel `(x, y)` of the contact-shadow image sees on a floor [`CONTACT_SHADOW_CAMERA_HEIGHT`] below
/// the camera and, optionally, a low wall facing the camera at [`CONTACT_SHADOW_WALL_Z`], or zero for the sky.
pub(super) fn contact_shadow_scene_depth([x, y]: [u32; 2], wall: bool) -> f32 {
	let ray = ssgi_ray_at(x, y, CONTACT_SHADOW_EXTENT);
	let wall_height = ray[1] * CONTACT_SHADOW_WALL_Z + CONTACT_SHADOW_CAMERA_HEIGHT;
	if wall && (0.0..=CONTACT_SHADOW_WALL_HEIGHT).contains(&wall_height) {
		return CONTACT_SHADOW_WALL_Z;
	}
	if ray[1] < 0.0 {
		-CONTACT_SHADOW_CAMERA_HEIGHT / ray[1]
	} else {
		0.0
	}
}

/// Returns the positive linear depth of every pixel of the floor scene, with or without the low wall.
pub(super) fn contact_shadow_linear_depth(wall: bool) -> Vec<[f32; 4]> {
	let extent = CONTACT_SHADOW_EXTENT;
	(0..extent * extent)
		.map(|index| {
			[
				contact_shadow_scene_depth([index % extent, index / extent], wall),
				0.0,
				0.0,
				1.0,
			]
		})
		.collect()
}

/// The ray reach the contact-shadow tests trace with. The wall test's rows are laid out for it.
pub(super) const CONTACT_SHADOW_TEST_DISTANCE: f32 = 0.3;

/// Runs the contact-shadow trace at one pixel of the floor scene and returns the value it writes: one where the ray toward the light is clear, falling toward zero where it is blocked.
pub(super) fn run_contact_shadows(wall: bool, direction_to_light: [f32; 3], pixel: [u32; 2]) -> f32 {
	run_contact_shadows_toward(wall, &[direction_to_light], pixel)[0]
}

/// Runs the contact-shadow trace at one pixel of the floor scene with one sun slot per direction, and returns the texel
/// it writes, sun slot `s` in channel `s`.
pub(super) fn run_contact_shadows_toward(wall: bool, directions_to_light: &[[f32; 3]], pixel: [u32; 2]) -> [f32; 4] {
	run_contact_shadow_program(&asset!("contact-shadows.besl"), wall, directions_to_light, pixel)
}

/// Compiles one visibility asset as a project with `features` bakes it, with the code of its left-out features removed.
pub(super) fn baked_asset(source: &str, features: super::super::VisibilityFeatures) -> ExecutableProgram {
	use resource_management::shader::program::ProgramTransform;

	use crate::rendering::pipelines::visibility::CommonShaderGenerator;

	let builtins = besl::Builtins::new();
	let root = crate::rendering::shaders::shader_vm_test::with_engine_modules(source);
	let program = besl::lex(&builtins, CommonShaderGenerator::with_features(features).transform(root)).expect(
		"Failed to link a baked visibility shader. The most likely cause is a statement that reads what a left-out feature's block declared.",
	);
	compile(&program)
}

/// Runs `program`, the contact-shadow trace, as [`run_contact_shadows_toward`] describes.
pub(super) fn run_contact_shadow_program(
	program: &ExecutableProgram,
	wall: bool,
	directions_to_light: &[[f32; 3]],
	pixel: [u32; 2],
) -> [f32; 4] {
	let extent = CONTACT_SHADOW_EXTENT;
	let mut parameters = program.buffer("contact_shadow_parameters");
	for (slot, [x, y, z]) in directions_to_light.iter().copied().enumerate() {
		let length = (x * x + y * y + z * z).sqrt();
		parameters
			.write(
				Place::from("suns").at(slot),
				Value::Vec4F([x / length, y / length, z / length, 0.0]),
			)
			.expect("contact shadow parameters");
	}
	parameters
		.write("max_distance", Value::F32(CONTACT_SHADOW_TEST_DISTANCE))
		.expect("contact shadow parameters");
	for (member, value) in [
		("sun_count", Value::U32(directions_to_light.len() as u32)),
		("later_suns", Value::U32(u32::from(directions_to_light.len() > 1))),
		("pixel_to_ray", Value::Vec4F(fixture_pixel_to_ray(extent, extent))),
		("depth_unproject_numerator", Value::F32(GTAO_DEPTH_NUMERATOR)),
		("depth_unproject_denominator_offset", Value::F32(GTAO_DEPTH_OFFSET)),
	] {
		parameters.write(member, value).expect("contact shadow parameters");
	}
	let device_depth = contact_shadow_linear_depth(wall)
		.iter()
		.map(|texel| [gtao_fixture_device_depth(texel[0]), 0.0, 0.0, 1.0])
		.collect::<Vec<_>>();
	let mut depth = Texture::from_texels(extent, extent, &device_depth);
	let mut output = empty_image(extent, extent);
	let mut descriptors = program.bindings();
	descriptors.bind_buffer("contact_shadow_parameters", &mut parameters);
	descriptors.bind_texture("contact_shadow_depth", &mut depth);
	descriptors.bind_image("contact_shadow_output", &mut output);
	// The trace's lanes share the workgroup's depth tile, so the pixel runs with its whole workgroup.
	run_workgroup_containing::<TILE_WORKGROUP_SIZE>(&program, descriptors, TILE_WORKGROUP_WIDTH, pixel);
	rgba(&output, pixel)
}

/// Texels per side of the sun's shadow map, and of each of its four cascades, in the sun visibility tests.
pub(super) const SUN_SHADOW_MAP_EXTENT: u32 = 512;
/// Half the width, in meters, of the square the test cascade covers.
pub(super) const SUN_CASCADE_HALF_EXTENT: f32 = 6.0;

/// Returns the world-space direction the test sun's light travels: down and toward the camera at 45 degrees, over the
/// low wall of the floor scene, so the wall shadows the quarter meter of floor just in front of it.
pub(super) fn sun_direction() -> math::UnitVector {
	math::Vector::new(0.0, -1.0, -1.0).normalized().expect("sun direction")
}

/// Returns the test sun's cascade: an orthographic view along the light that covers the floor scene. Every cascade
/// uses it, so each receiver's depth cascade is cascade zero.
pub(super) fn sun_cascade_view() -> crate::rendering::View {
	let half_extent = SUN_CASCADE_HALF_EXTENT;
	crate::rendering::View::new_orthographic(
		-half_extent,
		half_extent,
		-half_extent,
		half_extent,
		0.0,
		40.0,
		math::Point::new(0.0, 10.0, 14.0),
		sun_direction(),
	)
}

/// Renders the floor scene with the low wall into the test sun's shadow map: each texel stores the depth of the
/// surface the light meets first along its ray, the wall where the ray crosses it above the floor, else the floor, or
/// zero where the ray meets nothing. Returns the map with four cascade layers for each of `suns` sun slots, the last
/// slot's cascades drawn, and the layers' max-depth and min-depth cell pyramids as the directional shadow pyramid pass
/// builds them.
/// Returns the directional shadow depth pyramid of `cells` per first-level cell, `width` cells wide, with a mip per level
/// through the last, each cell reduced by `reduce` from the 2x2 cells under it, as the level pass builds them.
pub(super) fn shadow_depth_pyramid(width: u32, cells: &[[f32; 4]], reduce: fn(f32, f32) -> f32) -> Texture {
	let mut pyramid = Texture::from_texels(width, cells.len() as u32 / width, cells);
	let (mut level, mut level_width) = (cells.to_vec(), width);
	for _ in DIRECTIONAL_SHADOW_PYRAMID_FIRST_LEVEL..DIRECTIONAL_SHADOW_PYRAMID_LAST_LEVEL {
		let (next_width, next_height) = (level_width / 2, level.len() as u32 / level_width / 2);
		let at = |x: u32, y: u32| level[(y * level_width + x) as usize][0];
		let next = (0..next_width * next_height)
			.map(|index| {
				let (x, y) = (index % next_width * 2, index / next_width * 2);
				[
					reduce(reduce(at(x, y), at(x + 1, y)), reduce(at(x, y + 1), at(x + 1, y + 1))),
					0.0,
					0.0,
					1.0,
				]
			})
			.collect::<Vec<_>>();
		pyramid.add_mip(Texture::from_texels(next_width, next_height, &next));
		(level, level_width) = (next, next_width);
	}
	pyramid
}

/// Returns the cascades' shadow map, then the first level of its max-depth pyramid for the blocker search's gathers,
/// and the max-depth and min-depth pyramids with every level.
pub(super) fn sun_shadow_map(suns: u32) -> (Texture, Texture, Texture, Texture) {
	let extent = SUN_SHADOW_MAP_EXTENT;
	let cascades = super::super::layout::SHADOW_CASCADE_COUNT as u32 * suns;
	let first_drawn_layer = cascades - super::super::layout::SHADOW_CASCADE_COUNT as u32;
	let view_projection = sun_cascade_view().view_projection();
	let inverse_view_projection = math::inverse(view_projection);
	let direction = sun_direction().into_maths();
	let depth_at = |x: u32, y: u32| {
		// The texel center's normalized device position on the near plane, as the receiver projection lays uv out.
		let ndc = [
			(x as f32 + 0.5) / extent as f32 * 2.0 - 1.0,
			1.0 - (y as f32 + 0.5) / extent as f32 * 2.0,
		];
		let near = inverse_view_projection * maths_rs::Vec4f::new(ndc[0], ndc[1], 1.0, 1.0);
		let origin = maths_rs::Vec3f::new(near.x / near.w, near.y / near.w, near.z / near.w);
		let floor_distance = (-CONTACT_SHADOW_CAMERA_HEIGHT - origin.y) / direction.y;
		let wall_distance = (CONTACT_SHADOW_WALL_Z - origin.z) / direction.z;
		let wall_height = origin.y + direction.y * wall_distance + CONTACT_SHADOW_CAMERA_HEIGHT;
		let distance = if wall_distance > 0.0 && (0.0..=CONTACT_SHADOW_WALL_HEIGHT).contains(&wall_height) {
			wall_distance.min(floor_distance)
		} else {
			floor_distance
		};
		if distance <= 0.0 {
			return 0.0;
		}
		let point = origin + direction * distance;
		let clip = view_projection * maths_rs::Vec4f::new(point.x, point.y, point.z, 1.0);
		clip.z / clip.w
	};
	let mut shadow_map = Texture::new_3d(extent, extent, cascades).expect("shadow map fixture");
	let cell_size = 1 << DIRECTIONAL_SHADOW_PYRAMID_FIRST_LEVEL;
	let cells = extent / cell_size;
	let mut pyramid = vec![[0.0f32, 0.0, 0.0, 1.0]; (cells * cells * cascades) as usize];
	let mut minimum_pyramid = pyramid.clone();
	// Every cascade shares the one view, so each is drawn with the same depths.
	for drawn_layer in first_drawn_layer..cascades {
		for y in 0..extent {
			for x in 0..extent {
				let depth = depth_at(x, y);
				shadow_map
					.write_3d([x, y, drawn_layer], [depth, 0.0, 0.0, 1.0])
					.expect("shadow map fixture");
				let cell = ((drawn_layer * cells + y / cell_size) * cells + x / cell_size) as usize;
				pyramid[cell][0] = pyramid[cell][0].max(depth);
				minimum_pyramid[cell][0] = if x % cell_size == 0 && y % cell_size == 0 {
					depth
				} else {
					minimum_pyramid[cell][0].min(depth)
				};
			}
		}
	}
	(
		shadow_map,
		Texture::from_texels(cells, cells * cascades, &pyramid),
		shadow_depth_pyramid(cells, &pyramid, f32::max),
		shadow_depth_pyramid(cells, &minimum_pyramid, f32::min),
	)
}

/// Verifies a project that shadows one sun bakes a trace and a resolve that leave every later sun's channel alone, while
/// the first sun's result stays what a project that shadows more gets.
#[test]
pub(super) fn a_project_that_shadows_one_sun_bakes_no_later_suns() {
	let column = CONTACT_SHADOW_EXTENT / 2;
	let features = |shadowed_suns| super::super::VisibilityFeatures {
		shadowed_suns,
		..Default::default()
	};

	// Two suns behind the low wall shadow the floor just in front of it. One sun's bake traces only the first.
	let wall_row = floor_row_at(CONTACT_SHADOW_WALL_Z - 0.05, CONTACT_SHADOW_WALL_Z);
	let behind_the_wall = [[0.0, 1.0, 1.0], [0.0, 1.0, 1.0]];
	let trace_of = |shadowed_suns| {
		let program = baked_asset(&asset_source!("contact-shadows.besl"), features(shadowed_suns));
		run_contact_shadow_program(&program, true, &behind_the_wall, [column, wall_row])
	};
	assert_eq!(trace_of(2)[..2], [0.0, 0.0]);
	assert_eq!(trace_of(1)[..2], [0.0, 1.0]);

	// The sun in the second slot lights the floor away from the wall. One sun's bake never resolves that slot, so its
	// channel stays zero, which no material reads.
	let lit_row = floor_row_at(CONTACT_SHADOW_WALL_Z - 0.65, CONTACT_SHADOW_WALL_Z - 0.35);
	let resolve_of = |shadowed_suns| {
		let program = baked_asset(&asset_source!("sun-visibility.besl"), features(shadowed_suns));
		run_sun_visibility_program(&program, |_, _, _| 1.0, true, [column, lit_row], 1, 0)
	};
	let [first, second, ..] = resolve_of(2);
	assert_eq!(first, 1.0);
	assert!((second - 1.0).abs() <= 0.000001, "The second sun resolved to {second}.");
	assert_eq!(resolve_of(1)[..2], [1.0, 0.0]);
}

/// Verifies that a project without contact shadows bakes a sun visibility resolve that never reads the trace.
#[test]
pub(super) fn sun_visibility_without_contact_shadows_reaches_no_trace() {
	let builtins = besl::Builtins::new();
	use resource_management::shader::program::ProgramTransform;

	use crate::rendering::pipelines::visibility::CommonShaderGenerator;

	let reaches_trace = |features| {
		let source = crate::rendering::shaders::shader_vm_test::with_engine_modules(&asset_source!("sun-visibility.besl"));
		let root = besl::lex(&builtins, CommonShaderGenerator::with_features(features).transform(source))
			.expect("sun visibility should link");
		let main = root.get_main().expect("sun visibility should contain main");
		resource_management::shader::graph::dependency_order(&root, &main)
			.iter()
			.any(|node| root.name(*node) == Some("contact_shadow_trace"))
	};

	assert!(
		reaches_trace(super::super::VisibilityFeatures::default()),
		"Contact shadows should read the trace."
	);
	assert!(
		!reaches_trace(super::super::VisibilityFeatures {
			contact_shadows: false,
			..Default::default()
		}),
		"The resolve read the trace without contact shadows. The most likely cause is a trace read in `sun-visibility.besl` outside a block that reads `contact_shadows`."
	);
}

/// Verifies that when virtual shadow maps are disabled (the default), baking strips all VSM code and bindings from
/// `sun-visibility.besl` and `meshlet-task.besl`, and excludes every VSM pipeline asset; when enabled, they remain.
#[test]
pub(super) fn virtual_shadows_feature_strips_vsm_code_and_bindings_when_disabled() {
	let builtins = besl::Builtins::new();
	use resource_management::shader::program::ProgramTransform;

	use crate::rendering::pipelines::visibility::CommonShaderGenerator;

	let reaches = |shader: &str, features, symbol: &str| {
		let source = crate::rendering::shaders::shader_vm_test::with_engine_modules(shader);
		let root =
			besl::lex(&builtins, CommonShaderGenerator::with_features(features).transform(source)).expect("shader should link");
		let main = root.get_main().expect("shader should contain main");
		resource_management::shader::graph::dependency_order(&root, &main)
			.iter()
			.any(|node| root.name(*node) == Some(symbol))
	};

	let cascades = super::super::VisibilityFeatures::default();
	let virtual_enabled = super::super::VisibilityFeatures {
		virtual_shadows: true,
		..Default::default()
	};

	let sun_visibility = asset_source!("sun-visibility.besl");
	for symbol in ["sample_virtual_shadow", "sampled_page_table", "sampled_pool", "sampled_frame"] {
		assert!(
			!reaches(&sun_visibility, cascades, symbol),
			"sun-visibility.besl still reaches `{symbol}` when virtual_shadows is disabled."
		);
		assert!(
			reaches(&sun_visibility, virtual_enabled, symbol),
			"sun-visibility.besl should reach `{symbol}` when virtual_shadows is enabled."
		);
	}

	let meshlet_task = asset_source!("meshlet-task.besl");
	for symbol in ["sphere_covers_dirty_pages", "page_hierarchy"] {
		assert!(
			!reaches(&meshlet_task, cascades, symbol),
			"meshlet-task.besl still reaches `{symbol}` when virtual_shadows is disabled."
		);
		assert!(
			reaches(&meshlet_task, virtual_enabled, symbol),
			"meshlet-task.besl should reach `{symbol}` when virtual_shadows is enabled."
		);
	}

	assert!(cascades.excludes("byte_engine/rendering/visibility/virtual-shadow-mark.pipeline"));
	assert!(cascades.excludes("byte_engine/rendering/visibility/virtual-shadow-mesh.besl"));
	assert!(!virtual_enabled.excludes("byte_engine/rendering/visibility/virtual-shadow-mark.pipeline"));
	assert!(!virtual_enabled.excludes("byte_engine/rendering/visibility/virtual-shadow-mesh.besl"));
}

/// The `SunVisibilityGeometry` struct holds the visibility buffer and geometry of the floor scene with the low wall: one
/// identity instance whose only meshlet holds a floor triangle and a wall triangle, and the triangle each pixel sees.
/// The resolve takes each receiver's plane and normal from them.
pub(super) struct SunVisibilityGeometry {
	pub(super) meshes: besl::vm::Buffer,
	pub(super) meshlets: besl::vm::Buffer,
	pub(super) mesh_levels: besl::vm::Buffer,
	pub(super) positions: besl::vm::Buffer,
	pub(super) vertex_indices: besl::vm::Buffer,
	pub(super) primitive_indices: besl::vm::Buffer,
	pub(super) triangle_indices: Texture,
	pub(super) instance_indices: Texture,
}

impl SunVisibilityGeometry {
	/// Builds the floor scene's geometry for `program`. Triangle zero lies on the floor and triangle one on the wall.
	pub(super) fn new(program: &ExecutableProgram) -> Self {
		let extent = CONTACT_SHADOW_EXTENT;
		let mut meshes = program.array_buffer(MESH_DATA, FIXTURE_TABLE_LENGTH);
		meshes
			.write(Place::from(0).member("model"), Value::Mat4x3F(IDENTITY_AFFINE_MATRIX))
			.expect("mesh model matrix");
		let floor_y = -CONTACT_SHADOW_CAMERA_HEIGHT;
		let vertices = [
			[0.0, floor_y, 0.0],
			[1.0, floor_y, 0.0],
			[0.0, floor_y, 1.0],
			[0.0, 0.0, CONTACT_SHADOW_WALL_Z],
			[1.0, 0.0, CONTACT_SHADOW_WALL_Z],
			[0.0, 1.0, CONTACT_SHADOW_WALL_Z],
		];
		let mut positions = program.array_buffer(VERTEX_POSITIONS, vertices.len());
		let mut vertex_indices = program.array_buffer(VERTEX_INDICES, vertices.len());
		let mut primitive_indices = program.array_buffer(PRIMITIVE_INDICES, vertices.len());
		for (index, vertex) in vertices.into_iter().enumerate() {
			positions.write(index, Value::Vec3F(vertex)).expect("scene vertex");
			vertex_indices.write(index, Value::U16(index as u16)).expect("vertex index");
			primitive_indices
				.write(index, Value::U8(index as u8))
				.expect("triangle index");
		}
		let mut meshlets = program.array_buffer(MESHLETS, 1);
		let meshlet = ShaderMeshletData::new(0, 0, [6, 2], [0.0; 4], [0.0; 4], [0.0, 0.0, 1.0], 2.0);
		write_meshlet(&mut meshlets, 0, meshlet);
		// The instance draws level zero, whose vertices start at the first.
		let mesh_levels = program.array_buffer(MESH_LEVELS, 1);
		let mut triangle_indices = Texture::new(extent, extent).expect("triangle index fixture");
		let instance_indices = instance_texture(extent, |_| 0);
		for y in 0..extent {
			for x in 0..extent {
				let wall = contact_shadow_scene_depth([x, y], true) == CONTACT_SHADOW_WALL_Z;
				triangle_indices
					.write_u32([x, y], u32::from(wall))
					.expect("triangle index texel");
			}
		}
		Self {
			meshes,
			meshlets,
			mesh_levels,
			positions,
			vertex_indices,
			primitive_indices,
			triangle_indices,
			instance_indices,
		}
	}

	/// Binds the geometry and the visibility buffer to the resolve's slots.
	pub(super) fn bind<'a>(&'a mut self, descriptors: &mut DescriptorBindings<'a>) {
		descriptors.bind_buffer(MESH_DATA, &mut self.meshes);
		descriptors.bind_buffer(MESHLETS, &mut self.meshlets);
		descriptors.bind_buffer(MESH_LEVELS, &mut self.mesh_levels);
		descriptors.bind_buffer(VERTEX_POSITIONS, &mut self.positions);
		descriptors.bind_buffer(VERTEX_INDICES, &mut self.vertex_indices);
		descriptors.bind_buffer(PRIMITIVE_INDICES, &mut self.primitive_indices);
		descriptors.bind_image("primitive_index", &mut self.triangle_indices);
		descriptors.bind_image(INSTANCE_INDEX, &mut self.instance_indices);
	}
}

/// Runs the sun visibility resolve at one pixel of the floor scene with the low wall, over a contact-shadow trace whose
/// value at each pixel is `trace(column, row, depth)`, where `depth` is the pixel's linear depth, and returns the
/// pixel's sun visibility. With `shadow_map`, the
/// scene's own shadow map shadows it; without, an empty map leaves the sun unshadowed. View space is world space.
pub(super) fn run_sun_visibility(trace: impl Fn(u32, u32, f32) -> f32, shadow_map: bool, pixel: [u32; 2]) -> f32 {
	run_sun_visibility_in_slot(trace, shadow_map, pixel, 0)[0]
}

/// Runs the sun visibility resolve as [`run_sun_visibility`] does, with the test sun in sun slot `sun_slot` and every
/// earlier slot holding the same sun over an empty shadow map and a clear trace. Returns the pixel's texel, sun slot
/// `s` in channel `s`.
pub(super) fn run_sun_visibility_in_slot(
	trace: impl Fn(u32, u32, f32) -> f32,
	shadow_map: bool,
	pixel: [u32; 2],
	sun_slot: usize,
) -> [f32; 4] {
	run_sun_visibility_program(&asset!("sun-visibility.besl"), trace, shadow_map, pixel, sun_slot, 0)
}

/// Runs `program`, the sun visibility resolve, as [`run_sun_visibility_in_slot`] describes, with the sink's camera in
/// view slot `camera_view`. Any other camera slot holds a camera a meter further back, which the resolve must not read.
pub(super) fn run_sun_visibility_program(
	program: &ExecutableProgram,
	trace: impl Fn(u32, u32, f32) -> f32,
	shadow_map: bool,
	pixel: [u32; 2],
	sun_slot: usize,
	camera_view: usize,
) -> [f32; 4] {
	let extent = CONTACT_SHADOW_EXTENT;
	let suns = sun_slot + 1;
	let cascades = super::super::layout::SHADOW_CASCADE_COUNT * suns;
	let linear_depth = contact_shadow_linear_depth(true);
	let trace = linear_depth
		.iter()
		.enumerate()
		.map(|(index, texel)| {
			let mut channels = [1.0; 4];
			channels[sun_slot] = trace(index as u32 % extent, index as u32 / extent, texel[0]);
			channels
		})
		.collect::<Vec<_>>();
	let device_depth = linear_depth
		.iter()
		.map(|texel| [gtao_fixture_device_depth(texel[0]), 0.0, 0.0, 1.0])
		.collect::<Vec<_>>();
	let cells = SUN_SHADOW_MAP_EXTENT >> DIRECTIONAL_SHADOW_PYRAMID_FIRST_LEVEL;
	let (mut shadow_map, mut shadow_cells, mut shadow_maximum_pyramid, mut shadow_minimum_pyramid) = if shadow_map {
		sun_shadow_map(suns as u32)
	} else {
		(
			Texture::new_3d(SUN_SHADOW_MAP_EXTENT, SUN_SHADOW_MAP_EXTENT, cascades as u32).expect("shadow map fixture"),
			empty_image(cells, cells * cascades as u32),
			empty_image(cells, cells * cascades as u32),
			empty_image(cells, cells * cascades as u32),
		)
	};
	let mut views = program.buffer(VIEWS);
	for (member, value) in [
		("view", Value::Mat4x3F(IDENTITY_AFFINE_MATRIX)),
		("inverse_view", Value::Mat4x3F(IDENTITY_AFFINE_MATRIX)),
	] {
		views
			.write(Place::from(camera_view).member(member), value)
			.expect("camera view");
	}
	if camera_view != 0 {
		// The first sink's camera, a meter behind the sink's own, places every receiver a meter off.
		let mut behind = IDENTITY_AFFINE_MATRIX;
		behind[11] = 1.0;
		views
			.write(Place::from(0).member("inverse_view"), Value::Mat4x3F(behind))
			.expect("first sink's camera view");
	}
	let cascade = column_major(sun_cascade_view().view_projection());
	for view_index in 1..=cascades {
		views
			.write(Place::from(view_index).member("view_projection"), Value::Mat4F(cascade))
			.expect("cascade view");
		views
			.write(Place::from(view_index).member("far"), Value::F32(GTAO_FAR))
			.expect("cascade far");
	}
	let mut parameters = program.buffer("sun_visibility_parameters");
	let [x, y, z] = [0.0, 1.0, 1.0f32].map(|component| component / 2.0f32.sqrt());
	for sun in 0..suns {
		parameters
			.write(Place::from("suns").at(sun), Value::Vec4F([x, y, z, 0.0]))
			.expect("sun visibility parameters");
	}
	for (member, value) in [
		("pixel_to_ray", Value::Vec4F(fixture_pixel_to_ray(extent, extent))),
		("max_distance", Value::F32(CONTACT_SHADOW_TEST_DISTANCE)),
		("sun_count", Value::U32(suns as u32)),
		("later_suns", Value::U32(u32::from(suns > 1))),
		("contact_shadows", Value::U32(1)),
		("depth_unproject_numerator", Value::F32(GTAO_DEPTH_NUMERATOR)),
		("depth_unproject_denominator_offset", Value::F32(GTAO_DEPTH_OFFSET)),
		("camera_view", Value::U32(camera_view as u32)),
	] {
		parameters.write(member, value).expect("sun visibility parameters");
	}
	let mut depth = Texture::from_texels(extent, extent, &device_depth);
	let mut trace = Texture::from_texels(extent, extent, &trace);
	let mut output = empty_image(extent, extent);
	let mut geometry = SunVisibilityGeometry::new(&program);
	let mut descriptors = program.bindings();
	geometry.bind(&mut descriptors);
	descriptors.bind_buffer(VIEWS, &mut views);
	descriptors.bind_texture("visibility_depth", &mut depth);
	descriptors.bind_image("sun_visibility_output", &mut output);
	descriptors.bind_texture("contact_shadow_trace", &mut trace);
	descriptors.bind_buffer("sun_visibility_parameters", &mut parameters);
	descriptors.bind_texture("directional_shadow_map", &mut shadow_map);
	descriptors.bind_texture("directional_shadow_min_depth_pyramid", &mut shadow_minimum_pyramid);
	descriptors.bind_texture("directional_shadow_max_depth_pyramid", &mut shadow_cells);
	descriptors.bind_texture("directional_shadow_max_depth_pyramid_reduced", &mut shadow_maximum_pyramid);
	run_workgroup_containing::<TILE_WORKGROUP_SIZE>(&program, descriptors, TILE_WORKGROUP_WIDTH, pixel);
	rgba(&output, pixel)
}

/// Returns the floor's depth at a pixel row of the center column, or zero where that row does not see the floor.
pub(super) fn contact_shadow_floor_z(row: u32) -> f32 {
	let z = contact_shadow_scene_depth([CONTACT_SHADOW_EXTENT / 2, row], true);
	if z == CONTACT_SHADOW_WALL_Z { 0.0 } else { z }
}

/// Returns the first row of the center column whose floor lies between `near` and `far`.
pub(super) fn floor_row_at(near: f32, far: f32) -> u32 {
	(0..CONTACT_SHADOW_EXTENT)
		.find(|&row| (near..far).contains(&contact_shadow_floor_z(row)))
		.expect("a floor row in the band")
}

/// Verifies the floor just in front of a low wall is shadowed when the sun shines over the wall toward the camera,
/// that the shadow fades out, lightening with distance from the wall, where the wall lies near the end of the rays
/// reach, and that floor further away than the ray reaches stays lit.
#[test]
pub(super) fn contact_shadows_darken_the_floor_just_in_front_of_a_low_wall() {
	// The sun is 45 degrees high behind the wall, so the wall's shadow reaches 0.25 units toward the camera. The rays
	// reach 0.3 units, about 0.21 units along the floor, and fade out over their second half, from about 0.106 units.
	let direction_to_light = [0.0, 1.0, 1.0];
	let column = CONTACT_SHADOW_EXTENT / 2;
	let rows_at = |near: f32, far: f32| {
		(0..CONTACT_SHADOW_EXTENT)
			.filter(|&row| (near..far).contains(&contact_shadow_floor_z(row)))
			.collect::<Vec<_>>()
	};
	// Each band of rows, the value every row in it must have, and how the message names that value.
	let bands: [(_, fn(f32) -> bool, _); 3] = [
		(
			rows_at(CONTACT_SHADOW_WALL_Z - 0.09, CONTACT_SHADOW_WALL_Z),
			|value| value == 0.0,
			"shadowed",
		),
		(
			rows_at(CONTACT_SHADOW_WALL_Z - 0.18, CONTACT_SHADOW_WALL_Z - 0.12),
			|value| value > 0.0 && value < 1.0,
			"partly shadowed",
		),
		(rows_at(3.0, CONTACT_SHADOW_WALL_Z - 0.3), |value| value == 1.0, "lit"),
	];
	assert!(bands.iter().all(|(rows, ..)| !rows.is_empty()));

	for (rows, expected, state) in bands {
		for row in rows {
			let value = run_contact_shadows(true, direction_to_light, [column, row]);
			assert!(
				expected(value),
				"Expected floor row {row} at z={} to be {state}, got {value}.",
				contact_shadow_floor_z(row)
			);
		}
	}
}

/// Verifies the sun visibility resolve turns the contact trace's pixel dither into a smooth value on the floor, and
/// keeps a shadowed floor from darkening the top edge of the wall in front of it. The sun's own map is empty, so it
/// shadows nothing.
#[test]
pub(super) fn sun_visibility_smooths_contact_dither_without_crossing_depth_edges() {
	let column = CONTACT_SHADOW_EXTENT / 2;
	// The floor seven units away lies behind the wall, several rows above it on screen.
	let open_floor_row = (0..CONTACT_SHADOW_EXTENT)
		.find(|&row| (6.9..7.1).contains(&contact_shadow_floor_z(row)))
		.expect("a floor row near seven units");
	let checkerboard = |x: u32, y: u32, _: f32| ((x + y) % 2) as f32;
	let smoothed = [0, 1].map(|step| run_sun_visibility(checkerboard, false, [column + step, open_floor_row]));
	assert!(
		smoothed.iter().all(|value| (0.3..0.7).contains(value)) && (smoothed[0] - smoothed[1]).abs() < 0.3,
		"Expected the filter to smooth a checkerboard of zeros and ones, got {smoothed:?}."
	);

	// The wall's top row borders the floor far behind it. Only the floor is shadowed.
	let wall_top_row = (0..CONTACT_SHADOW_EXTENT)
		.find(|&row| contact_shadow_scene_depth([column, row], true) == CONTACT_SHADOW_WALL_Z)
		.expect("a wall row");
	let shadowed_floor = |_, _, z| if z == CONTACT_SHADOW_WALL_Z { 1.0 } else { 0.0 };
	let wall_edge = run_sun_visibility(shadowed_floor, false, [column, wall_top_row]);
	assert_eq!(wall_edge, 1.0, "The floor behind the wall darkened the wall's top edge.");
}

/// Verifies the sun visibility resolve averages the contact trace over the pixels next to a pixel and no further, so a
/// change in one pixel's trace, such as camera jitter makes in grass, stays a pixel wide for temporal antialiasing to
/// average.
#[test]
pub(super) fn sun_visibility_spreads_one_pixels_trace_no_further_than_its_neighbors() {
	let column = CONTACT_SHADOW_EXTENT / 2;
	let row = (0..CONTACT_SHADOW_EXTENT)
		.find(|&row| (6.9..7.1).contains(&contact_shadow_floor_z(row)))
		.expect("a floor row near seven units");
	let shadowed_at = |offset: u32| move |x: u32, y: u32, _: f32| if [x, y] == [column + offset, row] { 0.0 } else { 1.0 };

	let neighbor = run_sun_visibility(shadowed_at(1), false, [column, row]);
	let two_away = run_sun_visibility(shadowed_at(2), false, [column, row]);

	assert!(
		neighbor < 1.0,
		"Expected the shadowed neighbor to darken the pixel, got {neighbor}."
	);
	assert_eq!(two_away, 1.0, "A pixel two away changed the pixel's contact shadow.");
}

/// Verifies the sun visibility resolve filters the shadow map: the floor just in front of the low wall, which the
/// sun's rays over the wall cannot reach, is shadowed even where the contact trace is clear, while the floor further
/// from the wall stays lit, and a clear shadow map still leaves the contact shadow to darken the floor.
#[test]
pub(super) fn sun_visibility_shadows_the_floor_the_wall_hides_from_the_sun() {
	let column = CONTACT_SHADOW_EXTENT / 2;
	// The wall shadows the quarter meter of floor before it, z from 3.75 to 4, and the filter reaches one pixel, a few
	// centimeters, so rows a decimeter inside either side of the shadow's edge resolve fully.
	let shadowed_row = floor_row_at(CONTACT_SHADOW_WALL_Z - 0.2, CONTACT_SHADOW_WALL_Z - 0.05);
	let lit_row = floor_row_at(CONTACT_SHADOW_WALL_Z - 0.65, CONTACT_SHADOW_WALL_Z - 0.35);
	let clear = |_, _, _| 1.0;

	assert_eq!(run_sun_visibility(clear, true, [column, shadowed_row]), 0.0);
	// The tent's weights sum to one only up to rounding, so a filtered lit receiver may fall short of one by a unit in
	// the last place.
	let lit = run_sun_visibility(clear, true, [column, lit_row]);
	assert!(
		(lit - 1.0).abs() <= 0.000001,
		"Expected the floor away from the wall to be lit, got {lit}."
	);
	assert_eq!(run_sun_visibility(|_, _, _| 0.0, false, [column, lit_row]), 0.0);

	// A sun in a later slot resolves its own cascades, the shadow-map layers and views after the earlier suns', into its
	// own channel, while an earlier sun over an empty map stays lit.
	let shadowed = run_sun_visibility_in_slot(clear, true, [column, shadowed_row], 1);
	assert_eq!([shadowed[0], shadowed[1]], [1.0, 0.0]);
	let lit = run_sun_visibility_in_slot(clear, true, [column, lit_row], 1)[1];
	assert!(
		(lit - 1.0).abs() <= 0.000001,
		"Expected the second sun to light the floor away from the wall, got {lit}."
	);
}

/// Verifies the sun visibility resolve places each pixel with its own sink's camera, not the first sink's: a second
/// sink sees the wall's shadow where its own camera puts it, though the first sink's camera stands a meter back.
#[test]
pub(super) fn sun_visibility_places_pixels_with_its_sinks_camera() {
	let column = CONTACT_SHADOW_EXTENT / 2;
	let shadowed_row = floor_row_at(CONTACT_SHADOW_WALL_Z - 0.2, CONTACT_SHADOW_WALL_Z - 0.05);
	let lit_row = floor_row_at(CONTACT_SHADOW_WALL_Z - 0.65, CONTACT_SHADOW_WALL_Z - 0.35);
	let second_sink = super::super::layout::CAMERA_VIEW_OFFSET + 1;
	let resolve = |row| {
		run_sun_visibility_program(
			&asset!("sun-visibility.besl"),
			|_, _, _| 1.0,
			true,
			[column, row],
			0,
			second_sink,
		)[0]
	};

	assert_eq!(resolve(shadowed_row), 0.0);
	let lit = resolve(lit_row);
	assert!(
		(lit - 1.0).abs() <= 0.000001,
		"Expected the floor away from the wall to be lit, got {lit}."
	);
}

/// Verifies the contact-shadow trace marches each sun's own ray: the floor in front of the low wall is shadowed for a
/// sun behind the wall and lit for one in front of it, each in its own channel.
#[test]
pub(super) fn contact_shadows_trace_each_sun_into_its_own_channel() {
	let column = CONTACT_SHADOW_EXTENT / 2;
	let row = (0..CONTACT_SHADOW_EXTENT)
		.find(|&row| (CONTACT_SHADOW_WALL_Z - 0.05..CONTACT_SHADOW_WALL_Z).contains(&contact_shadow_floor_z(row)))
		.expect("a floor row just in front of the wall");

	let texel = run_contact_shadows_toward(true, &[[0.0, 1.0, -1.0], [0.0, 1.0, 1.0]], [column, row]);

	assert_eq!([texel[0], texel[1]], [1.0, 0.0]);
}

/// Verifies a surface that faces away from a sun casts no ray toward it. With the sun below the floor behind the low
/// wall, a ray from the floor just in front of the wall would pass close behind the wall's foot on screen, which
/// would block it.
#[test]
pub(super) fn contact_shadows_cast_no_ray_from_a_surface_that_faces_away_from_the_sun() {
	let column = CONTACT_SHADOW_EXTENT / 2;
	let rows = (0..CONTACT_SHADOW_EXTENT)
		.filter(|&row| (CONTACT_SHADOW_WALL_Z - 0.1..CONTACT_SHADOW_WALL_Z).contains(&contact_shadow_floor_z(row)))
		.collect::<Vec<_>>();
	assert!(!rows.is_empty());

	for row in rows {
		let value = run_contact_shadows(true, [0.0, -0.3, 1.0], [column, row]);
		assert_eq!(
			value, 1.0,
			"Floor row {row} traced a ray toward a sun below the floor. The most likely cause is a march that starts before the facing test in `trace_contact_shadow`."
		);
	}
}

/// Verifies an open floor never shadows itself, even under a low sun whose rays barely leave it.
#[test]
pub(super) fn contact_shadows_leave_an_open_floor_lit() {
	let column = CONTACT_SHADOW_EXTENT / 2;
	for direction_to_light in [[0.0, 1.0, 0.0], [0.0, 0.1, 1.0], [0.0, 0.1, -1.0], [1.0, 0.1, 0.0]] {
		for row in (CONTACT_SHADOW_EXTENT / 2 + 4..CONTACT_SHADOW_EXTENT).step_by(5) {
			let value = run_contact_shadows(false, direction_to_light, [column, row]);
			assert_eq!(
				value, 1.0,
				"Expected open floor row {row} to be lit toward {direction_to_light:?}."
			);
		}
	}
}

/// Builds the light record the pipeline uploads for `light` at `position`, facing `direction`.
pub(super) fn uploaded_light(
	light: crate::rendering::lighting::lights::Lights,
	position: math::Point,
	direction: math::UnitVector,
) -> super::super::layout::shader_data::LightData {
	let transform =
		crate::simulation::space::Transform::from_position(position).rotation(math::orientation_from_direction(direction));
	super::super::scene::light_data(
		&light,
		&transform,
		super::super::shadows::shadow_selection::LightShadow::None,
		None,
	)
}
