//! Tests of contact shadows and sun visibility.

use super::*;

pub(super) const CONTACT_SHADOW_TEST_DISTANCE: f32 = 0.3;
pub(super) const SUN_SHADOW_MAP_EXTENT: u32 = 512;
pub(super) const SUN_CASCADE_HALF_EXTENT: f32 = 6.0;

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

pub(super) fn contact_shadow_linear_depth(wall: bool) -> Vec<[f32; 4]> {
	let e = CONTACT_SHADOW_EXTENT;
	(0..e * e)
		.map(|i| [contact_shadow_scene_depth([i % e, i / e], wall), 0.0, 0.0, 1.0])
		.collect()
}

fn device_depth_texture(wall: bool) -> Texture {
	let texels: Vec<_> = contact_shadow_linear_depth(wall)
		.iter()
		.map(|t| [gtao_fixture_device_depth(t[0]), 0.0, 0.0, 1.0])
		.collect();
	Texture::from_texels(CONTACT_SHADOW_EXTENT, CONTACT_SHADOW_EXTENT, &texels)
}

pub(super) fn run_contact_shadows(wall: bool, direction_to_light: [f32; 3], pixel: [u32; 2]) -> f32 {
	run_contact_shadows_toward(wall, &[direction_to_light], pixel)[0]
}

pub(super) fn run_contact_shadows_toward(wall: bool, directions_to_light: &[[f32; 3]], pixel: [u32; 2]) -> [f32; 4] {
	run_contact_shadow_program(&asset!("contact-shadows.besl"), wall, directions_to_light, pixel)
}

pub(super) fn baked_asset(source: &str, features: super::super::VisibilityFeatures) -> ExecutableProgram {
	use resource_management::shader::program::ProgramTransform;

	use crate::rendering::pipelines::visibility::CommonShaderGenerator;

	let builtins = besl::Builtins::new();
	let root = crate::rendering::shaders::shader_vm_test::with_engine_modules(source);
	let program = besl::lex(&builtins, CommonShaderGenerator::with_features(features).transform(root, &mut |_| {})).expect(
		"Failed to link a baked visibility shader. The most likely cause is a statement that reads what a left-out feature's block declared.",
	);
	compile(&program)
}

fn reaches_symbol(shader: &str, features: super::super::VisibilityFeatures, symbol: &str) -> bool {
	use resource_management::shader::program::ProgramTransform;

	use crate::rendering::pipelines::visibility::CommonShaderGenerator;

	let builtins = besl::Builtins::new();
	let source = crate::rendering::shaders::shader_vm_test::with_engine_modules(shader);
	let root = besl::lex(
		&builtins,
		CommonShaderGenerator::with_features(features).transform(source, &mut |_| {}),
	)
	.expect("link");
	let main = root.get_main().expect("main");
	resource_management::shader::graph::dependency_order(&root, &main)
		.iter()
		.any(|node| root.name(*node) == Some(symbol))
}

fn contact_shadow_parameters(program: &ExecutableProgram, directions_to_light: &[[f32; 3]]) -> Buffer {
	let e = CONTACT_SHADOW_EXTENT;
	let mut params = program.buffer("contact_shadow_parameters");
	for (slot, [x, y, z]) in directions_to_light.iter().copied().enumerate() {
		let len = (x * x + y * y + z * z).sqrt();
		params
			.write(Place::from("suns").at(slot), Value::Vec4F([x / len, y / len, z / len, 0.0]))
			.expect("suns");
	}
	for (m, v) in [
		("max_distance", Value::F32(CONTACT_SHADOW_TEST_DISTANCE)),
		("sun_count", Value::U32(directions_to_light.len() as u32)),
		("later_suns", Value::U32(u32::from(directions_to_light.len() > 1))),
		("pixel_to_ray", Value::Vec4F(fixture_pixel_to_ray(e, e))),
		("depth_unproject_numerator", Value::F32(GTAO_DEPTH_NUMERATOR)),
		("depth_unproject_denominator_offset", Value::F32(GTAO_DEPTH_OFFSET)),
	] {
		params.write(m, v).expect(m);
	}
	params
}

fn run_contact_shadow_with_sun_input(
	program: &ExecutableProgram,
	wall: bool,
	directions_to_light: &[[f32; 3]],
	mut sun_input: Texture,
	pixel: [u32; 2],
) -> Texture {
	let e = CONTACT_SHADOW_EXTENT;
	let mut params = contact_shadow_parameters(program, directions_to_light);
	let mut depth = device_depth_texture(wall);
	let mut output = empty_image(e, e);
	let mut d = program.bindings();
	d.bind_buffer("contact_shadow_parameters", &mut params);
	d.bind_texture("contact_shadow_depth", &mut depth);
	d.bind_texture("sun_visibility_input", &mut sun_input);
	d.bind_image("contact_shadow_output", &mut output);
	run_workgroup_containing::<TILE_WORKGROUP_SIZE>(program, d, TILE_WORKGROUP_WIDTH, pixel);
	output
}

pub(super) fn run_contact_shadow_program(
	program: &ExecutableProgram,
	wall: bool,
	directions_to_light: &[[f32; 3]],
	pixel: [u32; 2],
) -> [f32; 4] {
	let e = CONTACT_SHADOW_EXTENT;
	let sun_input = Texture::from_texels(e, e, &vec![[1.0; 4]; (e * e) as usize]);
	rgba(
		&run_contact_shadow_with_sun_input(program, wall, directions_to_light, sun_input, pixel),
		pixel,
	)
}

pub(super) fn sun_direction() -> math::UnitVector {
	math::Vector::new(0.0, -1.0, -1.0).normalized().expect("sun direction")
}

pub(super) fn sun_cascade_view() -> crate::rendering::View {
	let h = SUN_CASCADE_HALF_EXTENT;
	crate::rendering::View::new_orthographic(-h, h, -h, h, 0.0, 40.0, math::Point::new(0.0, 10.0, 14.0), sun_direction())
}

pub(super) fn shadow_depth_pyramid(width: u32, cells: &[[f32; 4]], reduce: fn(f32, f32) -> f32) -> Texture {
	scalar_mip_pyramid(
		width,
		cells,
		DIRECTIONAL_SHADOW_PYRAMID_LAST_LEVEL - DIRECTIONAL_SHADOW_PYRAMID_FIRST_LEVEL + 1,
		reduce,
	)
}

pub(super) fn sun_shadow_map(suns: u32) -> (Texture, Texture, Texture, Texture) {
	let extent = SUN_SHADOW_MAP_EXTENT;
	let cascades = super::super::layout::SHADOW_CASCADE_COUNT as u32 * suns;
	let first_drawn = cascades - super::super::layout::SHADOW_CASCADE_COUNT as u32;
	let vp = sun_cascade_view().view_projection();
	let inv_vp = math::inverse(vp);
	let dir = sun_direction().into_maths();
	let depth_at = |x: u32, y: u32| {
		let near = inv_vp
			* maths_rs::Vec4f::new(
				(x as f32 + 0.5) / extent as f32 * 2.0 - 1.0,
				1.0 - (y as f32 + 0.5) / extent as f32 * 2.0,
				1.0,
				1.0,
			);
		let origin = maths_rs::Vec3f::new(near.x / near.w, near.y / near.w, near.z / near.w);
		let floor_d = (-CONTACT_SHADOW_CAMERA_HEIGHT - origin.y) / dir.y;
		let wall_d = (CONTACT_SHADOW_WALL_Z - origin.z) / dir.z;
		let wall_h = origin.y + dir.y * wall_d + CONTACT_SHADOW_CAMERA_HEIGHT;
		let dist = if wall_d > 0.0 && (0.0..=CONTACT_SHADOW_WALL_HEIGHT).contains(&wall_h) {
			wall_d.min(floor_d)
		} else {
			floor_d
		};
		if dist <= 0.0 {
			return 0.0;
		}
		let pt = origin + dir * dist;
		let clip = vp * maths_rs::Vec4f::new(pt.x, pt.y, pt.z, 1.0);
		clip.z / clip.w
	};
	let mut shadow_map = Texture::new_3d(extent, extent, cascades).expect("shadow map");
	let cell_size = 1 << DIRECTIONAL_SHADOW_PYRAMID_FIRST_LEVEL;
	let cells = extent / cell_size;
	let mut max_pyr = vec![[0.0f32, 0.0, 0.0, 1.0]; (cells * cells * cascades) as usize];
	let mut min_pyr = max_pyr.clone();
	for layer in first_drawn..cascades {
		for y in 0..extent {
			for x in 0..extent {
				let depth = depth_at(x, y);
				shadow_map.write_3d([x, y, layer], [depth, 0.0, 0.0, 1.0]).expect("texel");
				let cell = ((layer * cells + y / cell_size) * cells + x / cell_size) as usize;
				max_pyr[cell][0] = max_pyr[cell][0].max(depth);
				min_pyr[cell][0] = if x % cell_size == 0 && y % cell_size == 0 {
					depth
				} else {
					min_pyr[cell][0].min(depth)
				};
			}
		}
	}
	(
		shadow_map,
		Texture::from_texels(cells, cells * cascades, &max_pyr),
		shadow_depth_pyramid(cells, &max_pyr, f32::max),
		shadow_depth_pyramid(cells, &min_pyr, f32::min),
	)
}

#[test]
pub(super) fn a_project_that_shadows_one_sun_bakes_no_later_suns() {
	let col = CONTACT_SHADOW_EXTENT / 2;
	let features = |shadowed_suns| super::super::VisibilityFeatures {
		shadowed_suns,
		..Default::default()
	};

	let wall_row = floor_row_at(CONTACT_SHADOW_WALL_Z - 0.05, CONTACT_SHADOW_WALL_Z);
	let trace_of = |suns| {
		run_contact_shadow_program(
			&baked_asset(&asset_source!("contact-shadows.besl"), features(suns)),
			true,
			&[[0.0, 1.0, 1.0]; 2],
			[col, wall_row],
		)
	};
	assert_eq!(trace_of(2)[..2], [0.0, 0.0]);
	assert_eq!(trace_of(1)[..2], [0.0, 1.0]);

	let lit_row = floor_row_at(CONTACT_SHADOW_WALL_Z - 0.65, CONTACT_SHADOW_WALL_Z - 0.35);
	let resolve_of = |suns| {
		run_sun_visibility_program(
			&baked_asset(&asset_source!("sun-visibility.besl"), features(suns)),
			|_, _, _| 1.0,
			true,
			[col, lit_row],
			1,
			0,
		)
	};
	let [first, second, ..] = resolve_of(2);
	assert_eq!(first, 1.0);
	assert!((second - 1.0).abs() <= 1e-6);
	assert_eq!(resolve_of(1)[..2], [1.0, 0.0]);
}

#[test]
pub(super) fn sun_visibility_without_contact_shadows_reaches_no_trace() {
	assert!(!reaches_symbol(
		&asset_source!("sun-visibility.besl"),
		super::super::VisibilityFeatures::default(),
		"contact_shadow_trace"
	));
}

#[test]
pub(super) fn virtual_shadows_feature_strips_vsm_code_and_bindings_when_disabled() {
	let cascades = super::super::VisibilityFeatures::default();
	let vsm = super::super::VisibilityFeatures {
		virtual_shadows: true,
		..Default::default()
	};
	for (shader, symbols) in [
		(
			asset_source!("sun-visibility.besl"),
			&[
				"sample_virtual_shadow",
				"sample_virtual_shadow_quad",
				"sampled_page_table",
				"sampled_pool",
				"sampled_frame",
			][..],
		),
		(
			asset_source!("meshlet-task.besl"),
			&["sphere_covers_dirty_pages", "page_hierarchy"][..],
		),
	] {
		for &sym in symbols {
			assert!(
				!reaches_symbol(&shader, cascades, sym) && reaches_symbol(&shader, vsm, sym),
				"{sym}"
			);
		}
	}
	// Single-sun VSM strips cascade resolve code and bindings to keep register pressure low.
	let sun_vis = asset_source!("sun-visibility.besl");
	for sym in [
		"sample_directional_shadow",
		"sample_directional_shadow_quad",
		"directional_shadow_map",
		"shared_cascade_texels_per_meter",
	] {
		assert!(
			reaches_symbol(&sun_vis, cascades, sym) && !reaches_symbol(&sun_vis, vsm, sym),
			"{sym}"
		);
	}
	for asset in [
		"byte_engine/rendering/visibility/virtual-shadow-mark.pipeline",
		"byte_engine/rendering/visibility/virtual-shadow-mesh.besl",
	] {
		assert!(cascades.excludes(asset) && !vsm.excludes(asset));
	}
}

pub(super) fn run_sun_visibility(trace: impl Fn(u32, u32, f32) -> f32, shadow_map: bool, pixel: [u32; 2]) -> f32 {
	run_sun_visibility_in_slot(trace, shadow_map, pixel, 0)[0]
}

pub(super) fn run_sun_visibility_in_slot(
	trace: impl Fn(u32, u32, f32) -> f32,
	shadow_map: bool,
	pixel: [u32; 2],
	sun_slot: usize,
) -> [f32; 4] {
	run_sun_visibility_program(&asset!("sun-visibility.besl"), trace, shadow_map, pixel, sun_slot, 0)
}

pub(super) fn run_sun_visibility_program(
	program: &ExecutableProgram,
	_trace: impl Fn(u32, u32, f32) -> f32,
	shadow_map: bool,
	pixel: [u32; 2],
	sun_slot: usize,
	camera_view: usize,
) -> [f32; 4] {
	let e = CONTACT_SHADOW_EXTENT;
	let suns = sun_slot + 1;
	let cascades = super::super::layout::SHADOW_CASCADE_COUNT * suns;
	let cells = SUN_SHADOW_MAP_EXTENT >> DIRECTIONAL_SHADOW_PYRAMID_FIRST_LEVEL;
	let (mut shadow_map, mut shadow_cells, mut shadow_max, mut shadow_min) = if shadow_map {
		sun_shadow_map(suns as u32)
	} else {
		(
			Texture::new_3d(SUN_SHADOW_MAP_EXTENT, SUN_SHADOW_MAP_EXTENT, cascades as u32).expect("shadow map"),
			empty_image(cells, cells * cascades as u32),
			empty_image(cells, cells * cascades as u32),
			empty_image(cells, cells * cascades as u32),
		)
	};
	let mut views = program.buffer(VIEWS);
	for m in ["view", "inverse_view"] {
		views
			.write(Place::from(camera_view).member(m), Value::Mat4x3F(IDENTITY_AFFINE_MATRIX))
			.expect(m);
	}
	if camera_view != 0 {
		let mut behind = IDENTITY_AFFINE_MATRIX;
		behind[11] = 1.0;
		views
			.write(Place::from(0).member("inverse_view"), Value::Mat4x3F(behind))
			.expect("camera 0");
	}
	let cascade = column_major(sun_cascade_view().view_projection());
	for i in 1..=cascades {
		views
			.write(Place::from(i).member("view_projection"), Value::Mat4F(cascade))
			.expect("vp");
		views.write(Place::from(i).member("far"), Value::F32(GTAO_FAR)).expect("far");
	}
	let mut params = program.buffer("sun_visibility_parameters");
	let [x, y, z] = [0.0, 1.0, 1.0f32].map(|c| c / 2.0f32.sqrt());
	for sun in 0..suns {
		params
			.write(Place::from("suns").at(sun), Value::Vec4F([x, y, z, 0.0]))
			.expect("sun");
	}
	for (m, v) in [
		("pixel_to_ray", Value::Vec4F(fixture_pixel_to_ray(e, e))),
		("max_distance", Value::F32(CONTACT_SHADOW_TEST_DISTANCE)),
		("sun_count", Value::U32(suns as u32)),
		("later_suns", Value::U32(u32::from(suns > 1))),
		("contact_shadows", Value::U32(1)),
		("depth_unproject_numerator", Value::F32(GTAO_DEPTH_NUMERATOR)),
		("depth_unproject_denominator_offset", Value::F32(GTAO_DEPTH_OFFSET)),
		("camera_view", Value::U32(camera_view as u32)),
		("cascade_shadows", Value::U32(1)),
	] {
		params.write(m, v).expect(m);
	}
	let mut depth = device_depth_texture(true);
	let mut output = empty_image(e, e);
	let mut d = program.bindings();
	d.bind_buffer(VIEWS, &mut views);
	d.bind_texture("visibility_depth", &mut depth);
	d.bind_image("sun_visibility_output", &mut output);
	d.bind_buffer("sun_visibility_parameters", &mut params);
	d.bind_texture("directional_shadow_map", &mut shadow_map);
	d.bind_texture("directional_shadow_min_depth_pyramid", &mut shadow_min);
	d.bind_texture("directional_shadow_max_depth_pyramid", &mut shadow_cells);
	d.bind_texture("directional_shadow_max_depth_pyramid_reduced", &mut shadow_max);
	run_workgroup_containing::<TILE_WORKGROUP_SIZE>(program, d, TILE_WORKGROUP_WIDTH, [pixel[0] / 2, pixel[1] / 2]);
	rgba(&output, pixel)
}

pub(super) fn contact_shadow_floor_z(row: u32) -> f32 {
	let z = contact_shadow_scene_depth([CONTACT_SHADOW_EXTENT / 2, row], true);
	if z == CONTACT_SHADOW_WALL_Z { 0.0 } else { z }
}

pub(super) fn floor_row_at(near: f32, far: f32) -> u32 {
	(0..CONTACT_SHADOW_EXTENT)
		.find(|&r| (near..far).contains(&contact_shadow_floor_z(r)))
		.expect("floor row")
}

#[test]
pub(super) fn contact_shadows_darken_the_floor_just_in_front_of_a_low_wall() {
	let col = CONTACT_SHADOW_EXTENT / 2;
	let rows_at = |near, far| -> Vec<u32> {
		(0..CONTACT_SHADOW_EXTENT)
			.filter(|&r| (near..far).contains(&contact_shadow_floor_z(r)))
			.collect()
	};
	let bands: [(_, fn(f32) -> bool, _); 3] = [
		(
			rows_at(CONTACT_SHADOW_WALL_Z - 0.09, CONTACT_SHADOW_WALL_Z),
			|v| v == 0.0,
			"shadowed",
		),
		(
			rows_at(CONTACT_SHADOW_WALL_Z - 0.18, CONTACT_SHADOW_WALL_Z - 0.12),
			|v| v > 0.0 && v < 1.0,
			"partly",
		),
		(rows_at(3.0, CONTACT_SHADOW_WALL_Z - 0.3), |v| v == 1.0, "lit"),
	];
	assert!(bands.iter().all(|(rows, ..)| !rows.is_empty()));
	for (rows, expected, state) in bands {
		for row in rows {
			let value = run_contact_shadows(true, [0.0, 1.0, 1.0], [col, row]);
			assert!(expected(value), "row {row} expected {state}, got {value}");
		}
	}
}

#[test]
pub(super) fn sun_visibility_smooths_contact_dither_without_crossing_depth_edges() {
	let e = CONTACT_SHADOW_EXTENT;
	let col = e / 2;
	let wall_top = (0..e)
		.find(|&r| contact_shadow_scene_depth([col, r], true) == CONTACT_SHADOW_WALL_Z)
		.expect("wall");
	assert_eq!(run_contact_shadows(true, [0.0, 1.0, 1.0], [col, wall_top]), 1.0);

	let open_row = floor_row_at(3.0, CONTACT_SHADOW_WALL_Z - 0.3);
	let sun_texels: Vec<_> = (0..e * e)
		.map(|i| {
			if [i % e, i / e] == [col, open_row] {
				[0.0, 0.0, 0.0, 1.0]
			} else {
				[1.0; 4]
			}
		})
		.collect();
	let out = run_contact_shadow_with_sun_input(
		&asset!("contact-shadows.besl"),
		false,
		&[[0.0, 1.0, 1.0]],
		Texture::from_texels(e, e, &sun_texels),
		[col, open_row],
	);
	assert_eq!(
		(rgba(&out, [col, open_row])[0], rgba(&out, [col + 1, open_row])[0]),
		(0.0, 1.0)
	);
}

#[test]
pub(super) fn sun_visibility_shadows_the_floor_the_wall_hides_from_the_sun() {
	let col = CONTACT_SHADOW_EXTENT / 2;
	let shadowed_row = floor_row_at(CONTACT_SHADOW_WALL_Z - 0.2, CONTACT_SHADOW_WALL_Z - 0.05);
	let lit_row = floor_row_at(CONTACT_SHADOW_WALL_Z - 0.65, CONTACT_SHADOW_WALL_Z - 0.35);
	let clear = |_, _, _| 1.0;

	assert_eq!(run_sun_visibility(clear, true, [col, shadowed_row]), 0.0);
	assert!((run_sun_visibility(clear, true, [col, lit_row]) - 1.0).abs() <= 1e-6);
	let shadowed = run_sun_visibility_in_slot(clear, true, [col, shadowed_row], 1);
	assert_eq!([shadowed[0], shadowed[1]], [1.0, 0.0]);
	assert!((run_sun_visibility_in_slot(clear, true, [col, lit_row], 1)[1] - 1.0).abs() <= 1e-6);
}

#[test]
pub(super) fn sun_visibility_places_pixels_with_its_sinks_camera() {
	let col = CONTACT_SHADOW_EXTENT / 2;
	let shadowed_row = floor_row_at(CONTACT_SHADOW_WALL_Z - 0.2, CONTACT_SHADOW_WALL_Z - 0.05);
	let lit_row = floor_row_at(CONTACT_SHADOW_WALL_Z - 0.65, CONTACT_SHADOW_WALL_Z - 0.35);
	let second_sink = super::super::layout::CAMERA_VIEW_OFFSET + 1;
	let resolve = |row| {
		run_sun_visibility_program(
			&asset!("sun-visibility.besl"),
			|_, _, _| 1.0,
			true,
			[col, row],
			0,
			second_sink,
		)[0]
	};
	assert_eq!(resolve(shadowed_row), 0.0);
	assert!((resolve(lit_row) - 1.0).abs() <= 1e-6);
}

#[test]
pub(super) fn contact_shadows_trace_each_sun_into_its_own_channel() {
	let col = CONTACT_SHADOW_EXTENT / 2;
	let row = floor_row_at(CONTACT_SHADOW_WALL_Z - 0.05, CONTACT_SHADOW_WALL_Z);
	let texel = run_contact_shadows_toward(true, &[[0.0, 1.0, -1.0], [0.0, 1.0, 1.0]], [col, row]);
	assert_eq!([texel[0], texel[1]], [1.0, 0.0]);
}

#[test]
pub(super) fn contact_shadows_cast_no_ray_from_a_surface_that_faces_away_from_the_sun() {
	let col = CONTACT_SHADOW_EXTENT / 2;
	let rows: Vec<_> = (0..CONTACT_SHADOW_EXTENT)
		.filter(|&r| (CONTACT_SHADOW_WALL_Z - 0.1..CONTACT_SHADOW_WALL_Z).contains(&contact_shadow_floor_z(r)))
		.collect();
	assert!(!rows.is_empty());
	for row in rows {
		assert_eq!(run_contact_shadows(true, [0.0, -0.3, 1.0], [col, row]), 1.0, "row {row}");
	}
}

#[test]
pub(super) fn contact_shadows_leave_an_open_floor_lit() {
	let col = CONTACT_SHADOW_EXTENT / 2;
	for dir in [[0.0, 1.0, 0.0], [0.0, 0.1, 1.0], [0.0, 0.1, -1.0], [1.0, 0.1, 0.0]] {
		for row in (CONTACT_SHADOW_EXTENT / 2 + 4..CONTACT_SHADOW_EXTENT).step_by(5) {
			assert_eq!(run_contact_shadows(false, dir, [col, row]), 1.0, "row {row} dir {dir:?}");
		}
	}
}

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
