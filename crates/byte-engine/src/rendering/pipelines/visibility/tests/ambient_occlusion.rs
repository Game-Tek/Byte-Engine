//! Tests of ground-truth and corner-aware ambient occlusion, and their blur and upscale.

use super::*;

fn cross3(a: [f32; 3], b: [f32; 3]) -> [f32; 3] {
	[a[1] * b[2] - a[2] * b[1], a[2] * b[0] - a[0] * b[2], a[0] * b[1] - a[1] * b[0]]
}

fn norm3(v: [f32; 3]) -> [f32; 3] {
	let len = (v[0] * v[0] + v[1] * v[1] + v[2] * v[2]).sqrt();
	v.map(|c| c / len)
}

fn depth_texel(v: f32) -> [f32; 4] {
	[v, 0.0, 0.0, 1.0]
}

pub(in super::super) fn half_resolution_view_data(program: &ExecutableProgram, width: u32, height: u32) -> besl::vm::Buffer {
	screen_view_buffer(program, HALF_RESOLUTION_VIEW, width, height)
}

pub(super) fn fixture_pixel_to_ray(width: u32, height: u32) -> [f32; 4] {
	let projection = math::projection_matrix(math::Degrees::new(60.0), width as f32 / height as f32, GTAO_NEAR, GTAO_FAR);
	let (px, py, w, h) = (projection[0], projection[5], width as f32, height as f32);
	[2.0 / (w * px), -2.0 / (h * py), (1.0 / w - 1.0) / px, (1.0 - 1.0 / h) / py]
}

pub(super) fn fixture_screen_view(width: u32, height: u32) -> super::super::render_pass::ScreenViewData {
	let [mul_x, mul_y, add_x, add_y] = fixture_pixel_to_ray(width, height);
	let py = math::projection_matrix(math::Degrees::new(60.0), width as f32 / height as f32, GTAO_NEAR, GTAO_FAR)[5];
	super::super::render_pass::ScreenViewData {
		pixel_to_ray_mul: [mul_x, mul_y],
		pixel_to_ray_add: [add_x, add_y],
		projection_pixels_y: height as f32 * py * 0.5,
		view_z_sign: 1.0,
		depth_unproject_numerator: GTAO_DEPTH_NUMERATOR,
		depth_unproject_denominator_offset: GTAO_DEPTH_OFFSET,
	}
}

pub(super) fn screen_view_buffer(program: &ExecutableProgram, descriptor: &str, width: u32, height: u32) -> besl::vm::Buffer {
	let mut view = program.buffer(descriptor);
	write_pod(&mut view, &fixture_screen_view(width, height));
	view
}

pub(super) fn gtao_fixture_linear_depth(depth: f32) -> f32 {
	if depth == 0.0 { 0.0 } else { GTAO_DEPTH_NUMERATOR / (depth + GTAO_DEPTH_OFFSET) }
}

pub(in super::super) fn gtao_fixture_device_depth(linear_depth: f32) -> f32 {
	if linear_depth == 0.0 { 0.0 } else { GTAO_DEPTH_NUMERATOR / linear_depth - GTAO_DEPTH_OFFSET }
}

pub(super) fn reduce_nearest_nonzero_depth(source: &[[f32; 4]], width: u32, height: u32) -> (Vec<[f32; 4]>, u32, u32) {
	reduce_scalar_mip(source, width, height, nearest_nonzero_depth)
}

pub(super) fn run_gtao(
	program: &ExecutableProgram,
	[width, height]: [u32; 2],
	levels: [&[[f32; 4]]; 3],
	coordinate: [u32; 2],
	(radius, samples_per_ray, radial_rays): (f32, u32, u32),
) -> AmbientOcclusionOutput {
	let mut view = half_resolution_view_data(program, width, height);
	let mut parameters = program.buffer(GTAO_PARAMETERS);
	for (member, value) in [
		("radius", Value::F32(radius)),
		("samples_per_ray", Value::U32(samples_per_ray)),
		("radial_rays", Value::U32(radial_rays)),
	] {
		parameters.write(member, value).expect("GTAO parameters");
	}
	let mut depth_pyramid = Texture::from_texels(width, height, levels[0]);
	for (div, texels) in [(2, levels[1]), (4, levels[2])] {
		depth_pyramid.add_mip(Texture::from_texels((width / div).max(1), (height / div).max(1), texels));
	}
	let (mut output, mut bent_normal, mut blue_noise) = (empty_image(width, height), empty_image(width, height), blue_noise_texture());
	let mut descriptors = program.bindings();
	descriptors.bind_buffer(HALF_RESOLUTION_VIEW, &mut view);
	descriptors.bind_buffer(GTAO_PARAMETERS, &mut parameters);
	descriptors.bind_texture("depth_pyramid", &mut depth_pyramid);
	descriptors.bind_image("ao_output", &mut output);
	descriptors.bind_image("bent_normal_output", &mut bent_normal);
	descriptors.bind_texture("blue_noise", &mut blue_noise);
	run_workgroup_containing::<GTAO_WORKGROUP_SIZE>(program, descriptors, GTAO_WORKGROUP_WIDTH, coordinate);
	AmbientOcclusionOutput {
		ao: rgba(&output, coordinate),
		bent_normal: rgba(&bent_normal, coordinate),
		view_vector: gtao_fixture_view_vector([width, height], coordinate, levels[0][(coordinate[1] * width + coordinate[0]) as usize][0]),
	}
}

pub(super) fn gtao_fixture_view_vector([width, height]: [u32; 2], pixel: [u32; 2], linear_depth: f32) -> [f32; 3] {
	let [mul_x, mul_y, add_x, add_y] = fixture_pixel_to_ray(width, height);
	let (rx, ry) = (pixel[0] as f32 * mul_x + add_x, pixel[1] as f32 * mul_y + add_y);
	norm3([-rx * linear_depth, -ry * linear_depth, -linear_depth])
}

#[derive(Debug, Clone, Copy)]
pub(super) struct AmbientOcclusionOutput {
	pub(super) ao: [f32; 4],
	pub(super) bent_normal: [f32; 4],
	pub(super) view_vector: [f32; 3],
}

impl AmbientOcclusionOutput {
	pub(super) fn decoded_bent_normal(&self) -> [f32; 3] {
		let view = self.view_vector;
		let t = norm3(cross3([0.0, 1.0, 0.0], view));
		let b = cross3(view, t);
		let (x, y) = (self.bent_normal[0] * 2.0 - 1.0, self.bent_normal[1] * 2.0 - 1.0);
		let z = (1.0 - x * x - y * y).max(0.0).sqrt();
		std::array::from_fn(|i| t[i] * x + b[i] * y + view[i] * z)
	}
}

pub(super) fn run_gtao_floor_fixture(program: &ExecutableProgram, camera_height: f32, coordinate: [u32; 2]) -> AmbientOcclusionOutput {
	const EXTENT: u32 = 64;
	let [_, mul_y, _, add_y] = fixture_pixel_to_ray(EXTENT, EXTENT);
	let mut linear_depth = vec![depth_texel(0.0); (EXTENT * EXTENT) as usize];
	for y in 0..EXTENT {
		let ray_y = y as f32 * mul_y + add_y;
		if ray_y < 0.0 {
			let depth = -camera_height / ray_y;
			if (GTAO_NEAR..=GTAO_FAR).contains(&depth) {
				for x in 0..EXTENT {
					linear_depth[(y * EXTENT + x) as usize][0] = depth;
				}
			}
		}
	}
	run_gtao_linear_fixture(program, &linear_depth, coordinate)
}

pub(super) fn run_gtao_fixture(
	program: &ExecutableProgram,
	width: u32,
	height: u32,
	depth_texels: &[[f32; 4]],
	coordinate: [u32; 2],
	controls: (f32, u32, u32),
) -> AmbientOcclusionOutput {
	let linear: Vec<_> = depth_texels.iter().map(|t| depth_texel(gtao_fixture_linear_depth(t[0]))).collect();
	let empty = |d: u32| vec![depth_texel(0.0); ((width / d).max(1) * (height / d).max(1)) as usize];
	run_gtao(program, [width, height], [&linear, &empty(2), &empty(4)], coordinate, controls)
}

pub(super) fn run_gtao_hierarchical_fixture(program: &ExecutableProgram, coarse_linear_depth: f32) -> AmbientOcclusionOutput {
	const EXTENT: u32 = 129;
	let linear = vec![depth_texel(gtao_fixture_linear_depth(0.35)); (EXTENT * EXTENT) as usize];
	let coarse_1 = vec![depth_texel(coarse_linear_depth); 64 * 64];
	let coarse_2 = vec![depth_texel(coarse_linear_depth); 32 * 32];
	run_gtao(program, [EXTENT, EXTENT], [&linear, &coarse_1, &coarse_2], [64, 64], (1.0, 4, 6))
}

pub(super) fn run_gtao_depth_pyramid(program: &ExecutableProgram, source: &mut Texture, width: u32, height: u32) -> [Texture; 5] {
	let mut reduced = std::array::from_fn(|level| empty_image((width / (2 << level)).max(1), (height / (2 << level)).max(1)));
	let mut view = half_resolution_view_data(program, width, height);
	let (mut bounds, mut fit) = (program.buffer(RECEIVER_BOUNDS), program.buffer(RECEIVER_FIT));
	let mut push_constant = program.push_constant_buffer();
	push_constant.write("fitted_suns", Value::U32(0)).expect("depth pyramid push constant");
	let mut descriptors = program.bindings();
	descriptors.bind_buffer(HALF_RESOLUTION_VIEW, &mut view);
	descriptors.bind_texture("source_depth", source);
	for (name, image) in REDUCED_DEPTH_NAMES.into_iter().zip(&mut reduced) {
		descriptors.bind_image(name, image);
	}
	descriptors.bind_buffer(RECEIVER_BOUNDS, &mut bounds);
	descriptors.bind_buffer(RECEIVER_FIT, &mut fit);
	descriptors.bind_push_constant(&mut push_constant);
	run_workgroup_containing::<DEPTH_PYRAMID_WORKGROUP_SIZE>(program, descriptors, DEPTH_PYRAMID_WORKGROUP_WIDTH, [0, 0]);
	reduced
}

#[test]
pub(super) fn gtao_depth_pyramid_reduces_odd_extents_to_nearest_linear_depth() {
	let program = asset!("depth-pyramid.besl");
	let texels = [0.0, 0.2, 0.3, 0.4, 0.9, 0.5, 0.6, 0.7, 0.8].map(depth_texel);
	let reduced = run_gtao_depth_pyramid(&program, &mut Texture::from_texels(3, 3, &texels), 3, 3);
	let nearest = depth_texel(gtao_fixture_linear_depth(0.9));
	for level in &reduced {
		assert_rgba_close(rgba(level, [0, 0]), nearest, 0.00001);
	}
	for edge in [0, 1] {
		let texels: Vec<_> = (0..81).map(|i| depth_texel(if [i % 9, i / 9][edge] == 8 { 0.9 } else { 0.1 })).collect();
		let reduced = run_gtao_depth_pyramid(&program, &mut Texture::from_texels(9, 9, &texels), 9, 9);
		assert_rgba_close(rgba(&reduced[0], [3, 3]), nearest, 0.00001);
	}
}

#[test]
pub(super) fn gtao_depth_pyramid_reduces_two_tiles_without_cross_tile_leakage() {
	let program = asset!("depth-pyramid.besl");
	let source_texels: Vec<_> = (0..16 * 8u32)
		.map(|i| {
			let (x, y) = (i % 16, i / 16);
			let block = (y / 2) * 8 + x / 2;
			let max = if block == 11 { 0.0 } else { 0.1 + block as f32 * 0.02 };
			depth_texel(if [x % 2, y % 2] == [block % 2, (block / 2) % 2] { max } else { max * 0.25 })
		})
		.collect();
	let [r1, r2, r3, r4, _] = run_gtao_depth_pyramid(&program, &mut Texture::from_texels(16, 8, &source_texels), 16, 8);
	let e1: Vec<_> = (0..32u32)
		.map(|b| depth_texel(if b == 11 { 0.0 } else { gtao_fixture_linear_depth(0.1 + b as f32 * 0.02) }))
		.collect();
	let (e2, ..) = reduce_nearest_nonzero_depth(&e1, 8, 4);
	let (e3, ..) = reduce_nearest_nonzero_depth(&e2, 4, 2);
	let (e4, ..) = reduce_nearest_nonzero_depth(&e3, 2, 1);
	for (level, expected, width) in [(&r1, &e1, 8), (&r2, &e2, 4), (&r3, &e3, 2), (&r4, &e4, 1)] {
		for (i, &texel) in (0..).zip(expected) {
			assert_rgba_close(rgba(level, [i % width, i / width]), texel, 0.00001);
		}
	}
}

#[test]
pub(super) fn directional_shadow_depth_pyramid_combines_each_cells_four_blocks_in_every_cascade() {
	let program = asset!("directional-shadow-depth-pyramid.besl");
	let (layers, cells) = (4u32, 4u32);
	let cell_max = |l: u32, cx: u32, cy: u32| 0.1 + l as f32 * 0.15 + cy as f32 * 0.04 + cx as f32 * 0.01;
	let extremes = [([0, 1], [6, 3]), ([5, 2], [3, 4]), ([2, 7], [4, 5]), ([7, 4], [1, 2])];
	let mut source = Texture::new_3d(cells * 8, cells * 8, layers).expect("shadow array");
	for l in 0..layers {
		for y in 0..cells * 8 {
			for x in 0..cells * 8 {
				let max = cell_max(l, x / 8, y / 8);
				let (near, far) = extremes[((x / 8 + l) % 4) as usize];
				let d = if [x % 8, y % 8] == near { max } else if [x % 8, y % 8] == far { max * 0.25 } else { max * 0.5 };
				source.write_3d([x, y, l], depth_texel(d)).expect("source texel");
			}
		}
	}
	let names = [
		"reduced_max_depth", "reduced_min_depth",
		"reduced_max_depth_1", "reduced_min_depth_1",
		"reduced_max_depth_2", "reduced_min_depth_2",
	];
	let mut out = [
		empty_image(cells, cells * layers), empty_image(cells, cells * layers),
		empty_image(cells / 2, (cells / 2) * layers), empty_image(cells / 2, (cells / 2) * layers),
		empty_image(cells / 4, (cells / 4) * layers), empty_image(cells / 4, (cells / 4) * layers),
	];
	for l in 0..layers {
		let mut descriptors = program.bindings();
		descriptors.bind_texture("source_depth", &mut source);
		for (name, img) in names.into_iter().zip(&mut out) {
			descriptors.bind_image(name, img);
		}
		run_workgroup_containing::<64>(&program, descriptors, 8, [0, l * 8]);
	}
	for l in 0..layers {
		for cy in 0..cells {
			for cx in 0..cells {
				let max = cell_max(l, cx, cy);
				assert_rgba_close(rgba(&out[0], [cx, l * cells + cy]), depth_texel(max), 0.00001);
				assert_rgba_close(rgba(&out[1], [cx, l * cells + cy]), depth_texel(max * 0.25), 0.00001);
			}
		}
		for c16y in 0..2u32 {
			for c16x in 0..2u32 {
				assert_rgba_close(rgba(&out[2], [c16x, l * 2 + c16y]), depth_texel(cell_max(l, c16x * 2 + 1, c16y * 2 + 1)), 0.00001);
				assert_rgba_close(rgba(&out[3], [c16x, l * 2 + c16y]), depth_texel(cell_max(l, c16x * 2, c16y * 2) * 0.25), 0.00001);
			}
		}
		assert_rgba_close(rgba(&out[4], [0, l]), depth_texel(cell_max(l, 3, 3)), 0.00001);
		assert_rgba_close(rgba(&out[5], [0, l]), depth_texel(cell_max(l, 0, 0) * 0.25), 0.00001);
	}
}

#[test]
pub(super) fn gtao_uses_depth_pyramid_for_distant_samples() {
	let program = asset!("gtao.besl");
	let empty = run_gtao_hierarchical_fixture(&program, 0.0).ao;
	let occupied = run_gtao_hierarchical_fixture(&program, gtao_fixture_linear_depth(0.4)).ao;
	assert!(occupied[0] < empty[0], "expected coarse depth to occlude: empty={empty:?}, occupied={occupied:?}");
}

#[test]
pub(super) fn gtao_writes_white_for_background_and_expected_recessed_foreground_ao() {
	let program = asset!("gtao.besl");
	let bg = run_gtao_fixture(&program, 1, 1, &[depth_texel(0.0)], [0, 0], (1.0, 6, 8));
	assert_rgba_close(bg.ao, [1.0; 4], 0.00001);
	assert_rgba_close(bg.bent_normal, [0.5, 0.5, 0.0, 0.0], 0.00001);

	let mut fg_depth = [depth_texel(0.75); 25];
	fg_depth[12] = depth_texel(0.35);
	assert_rgba_close(
		run_gtao_fixture(&program, 5, 5, &fg_depth, [2, 2], (1.0, 6, 8)).ao,
		[0.03850454, 0.03850454, 0.03850454, 1.0],
		0.00001,
	);
	assert_rgba_close(run_gtao_fixture(&program, 5, 5, &fg_depth, [2, 2], (0.0, 1, 2)).ao, [1.0; 4], 0.00001);
}

#[test]
pub(super) fn gtao_floor_has_no_scale_dependent_normal_seam() {
	let program = asset!("gtao.besl");
	let larger = run_gtao_floor_fixture(&program, 0.1, [32, 63]).ao[0];
	let scaled = run_gtao_floor_fixture(&program, 0.06, [32, 63]).ao[0];
	assert!((larger - scaled).abs() < 0.0005, "scale-dependent AO: large={larger}, scaled={scaled}");
}

pub(super) fn run_gtao_linear_fixture(program: &ExecutableProgram, linear_depth: &[[f32; 4]], coordinate: [u32; 2]) -> AmbientOcclusionOutput {
	const EXTENT: u32 = 64;
	let (d1, w1, h1) = reduce_nearest_nonzero_depth(linear_depth, EXTENT, EXTENT);
	let (d2, ..) = reduce_nearest_nonzero_depth(&d1, w1, h1);
	run_gtao(program, [EXTENT, EXTENT], [linear_depth, &d1, &d2], coordinate, (1.0, 4, 6))
}

pub(super) fn gtao_wall_depths(wall_column: u32) -> Vec<[f32; 4]> {
	(0..64 * 64)
		.map(|i| {
			let col = i % 64;
			let d = if col >= wall_column { 2.0 - 0.1 * (col - wall_column + 1) as f32 } else { 2.0 };
			depth_texel(d.max(0.5))
		})
		.collect()
}

#[test]
pub(super) fn gtao_bends_the_normal_away_from_an_occluder() {
	let program = asset!("gtao.besl");
	let open = run_gtao_linear_fixture(&program, &gtao_wall_depths(64), [32, 32]);
	let open_bn = open.decoded_bent_normal();
	assert!(open.ao[0] > 0.999, "open plane should be unoccluded: {open:?}");
	assert!(open_bn[0].abs() < 0.001 && open_bn[1].abs() < 0.001 && open_bn[2] < -0.999, "open bent normal: {open_bn:?}");

	let walled = run_gtao_linear_fixture(&program, &gtao_wall_depths(36), [32, 32]);
	let walled_bn = walled.decoded_bent_normal();
	assert!(walled.ao[0] < open.ao[0] - 0.03, "wall should occlude: open={open:?}, walled={walled:?}");
	assert!(walled_bn[0] < -0.02 && walled_bn[1].abs() < walled_bn[0].abs(), "bent normal should lean left: {walled_bn:?}");
}

pub(super) fn run_ambient_occlusion_blur_fixture(
	program: &ExecutableProgram,
	width: u32,
	height: u32,
	depth_texels: &[[f32; 4]],
	ao_texels: &[[f32; 4]],
	bent_normal_texels: &[[f32; 4]],
	coordinate: [u32; 2],
) -> AmbientOcclusionOutput {
	let (mut depth, mut ao, mut bn) = (
		Texture::from_texels(width, height, depth_texels),
		Texture::from_texels(width, height, ao_texels),
		Texture::from_texels(width, height, bent_normal_texels),
	);
	let (mut out, mut bn_out) = (empty_image(width, height), empty_image(width, height));
	let mut descriptors = program.bindings();
	descriptors.bind_texture("linear_depth", &mut depth);
	descriptors.bind_texture("ao_source", &mut ao);
	descriptors.bind_image("ao_output", &mut out);
	descriptors.bind_texture("bent_normal_source", &mut bn);
	descriptors.bind_image("bent_normal_output", &mut bn_out);
	run_workgroup_containing::<TILE_WORKGROUP_SIZE>(program, descriptors, TILE_WORKGROUP_WIDTH, coordinate);
	AmbientOcclusionOutput {
		ao: rgba(&out, coordinate),
		bent_normal: rgba(&bn_out, coordinate),
		view_vector: [0.0, 0.0, -1.0],
	}
}

pub(super) fn run_ambient_occlusion_upscale_fixture(
	program: &ExecutableProgram,
	full_extent: [u32; 2],
	device_depth_texels: &[[f32; 4]],
	low_extent: [u32; 2],
	linear_depth_texels: &[[f32; 4]],
	ao_texels: &[[f32; 4]],
	coordinate: [u32; 2],
) -> [f32; 4] {
	let mut view = half_resolution_view_data(program, low_extent[0], low_extent[1]);
	let mut device_depth = Texture::from_texels(full_extent[0], full_extent[1], device_depth_texels);
	let mut linear_depth = Texture::from_texels(low_extent[0], low_extent[1], linear_depth_texels);
	let mut ao = Texture::from_texels(low_extent[0], low_extent[1], ao_texels);
	let mut output = empty_image(full_extent[0], full_extent[1]);
	let mut descriptors = program.bindings();
	descriptors.bind_buffer(HALF_RESOLUTION_VIEW, &mut view);
	descriptors.bind_texture("visibility_depth", &mut device_depth);
	descriptors.bind_texture("ao_source", &mut ao);
	descriptors.bind_image("ao_output", &mut output);
	descriptors.bind_texture("low_resolution_depth", &mut linear_depth);
	run_workgroup_containing::<TILE_WORKGROUP_SIZE>(program, descriptors, TILE_WORKGROUP_WIDTH, [coordinate[0] / 2, coordinate[1] / 2]);
	rgba(&output, coordinate)
}

#[test]
pub(super) fn ambient_occlusion_blur_preserves_uniform_ao_and_smooths_horizontally() {
	let blur_x = asset!("ambient-occlusion-blur-x.besl");
	let depth = [depth_texel(0.5); 25];
	let uniform = run_ambient_occlusion_blur_fixture(&blur_x, 5, 5, &depth, &[depth_texel(0.37); 25], &[[0.25, 0.75, 0.0, 1.0]; 25], [2, 2]);
	assert_rgba_close(uniform.ao, depth_texel(0.37), 0.00001);
	assert_rgba_close(uniform.bent_normal, [0.25, 0.75, 0.0, 1.0], 0.00001);

	let stripe: [[f32; 4]; 25] = std::array::from_fn(|i| depth_texel(if i % 5 == 2 { 1.0 } else { 0.0 }));
	let blurred = run_ambient_occlusion_blur_fixture(&blur_x, 5, 5, &depth, &stripe, &stripe, [2, 2]);
	assert!(blurred.ao[0] < 0.8 && blurred.bent_normal[0] < 0.8, "X blur did not mix columns: {blurred:?}");
}

#[test]
pub(super) fn ambient_occlusion_upscale_is_depth_aware_and_preserves_uniform_ao() {
	let upscale = asset!("ambient-occlusion-upscale.besl");
	assert_rgba_close(
		run_ambient_occlusion_upscale_fixture(
			&upscale, [7, 5], &vec![depth_texel(0.5); 35],
			[4, 3], &vec![depth_texel(gtao_fixture_linear_depth(0.5)); 12], &vec![depth_texel(0.37); 12], [6, 4],
		),
		depth_texel(0.37),
		0.00001,
	);

	let linear: [[f32; 4]; 16] = std::array::from_fn(|i| depth_texel(gtao_fixture_linear_depth(if i % 4 < 2 { 0.7 } else { 0.3 })));
	let ao: [[f32; 4]; 16] = std::array::from_fn(|i| depth_texel(if i % 4 < 2 { 0.2 } else { 0.8 }));
	let run = |dev: &[[f32; 4]], coord| run_ambient_occlusion_upscale_fixture(&upscale, [8, 8], dev, [4, 4], &linear, &ao, coord);

	let step: [[f32; 4]; 64] = std::array::from_fn(|i| depth_texel(if i % 8 < 4 { 0.7 } else { 0.3 }));
	let (left, right) = (run(&step, [3, 3]), run(&step, [4, 3]));
	assert!(left[0] < 0.3 && right[0] > 0.7, "edge bled: left={left:?}, right={right:?}");

	assert_rgba_close(run(&[depth_texel(0.0); 64], [2, 2]), depth_texel(1.0), 0.00001);

	let mixed: [[f32; 4]; 64] = std::array::from_fn(|i| depth_texel(if i % 8 < 3 { 0.7 } else { 0.3 }));
	let (ml, mr) = (run(&mixed, [2, 3]), run(&mixed, [3, 3]));
	assert!(ml[0] < 0.3 && mr[0] > 0.7, "straddling quad bled: left={ml:?}, right={mr:?}");
}

/* SSGI */

pub(super) const SSGI_PARAMETERS: &str = "ssgi_parameters";
pub(super) const SSGI_EXTENT: u32 = 32;
pub(super) const SSGI_LIT_COLOR: [f32; 4] = [2.0, 1.0, 0.5, 1.0];

pub(super) struct CortaoFixture {
	pub(super) prepass: ExecutableProgram,
	pub(super) trace: ExecutableProgram,
	pub(super) occluders: Texture,
	pub(super) bent_normals: Texture,
}

impl CortaoFixture {
	pub(super) fn new() -> Self {
		use super::super::render_pass::{bent_normal_lookup_table, occluder_lookup_table};

		let mut occluders = Texture::new_3d(24, 24, 16).expect("occluder table");
		for (i, blocked) in occluder_lookup_table().into_iter().enumerate() {
			let i = i as u32;
			occluders.write_u32_3d([i % 24, i / 24 % 24, i / (24 * 24)], u32::from(blocked)).expect("occluder texel");
		}
		let bent_normals: Vec<_> = bent_normal_lookup_table()
			.as_chunks::<2>().0
			.iter()
			.map(|t| [f32::from(t[0] as i8) / 127.0, f32::from(t[1] as i8) / 127.0, 0.0, 1.0])
			.collect();
		Self {
			prepass: asset!("cortao-prepass.besl"),
			trace: asset!("cortao.besl"),
			occluders,
			bent_normals: Texture::from_texels(256, 256, &bent_normals),
		}
	}

	pub(super) fn pack(&self, linear_depth: &[[f32; 4]], seed: u32) -> CortaoPacked {
		let (levels, normals) = run_cortao_prepass(&self.prepass, [CORTAO_EXTENT; 2], linear_depth, seed);
		let mut levels = levels.into_iter();
		let mut packed = levels.next().expect("packed level 0");
		for level in levels {
			packed.add_mip(level);
		}
		CortaoPacked { packed, normals, linear_depth: linear_depth.to_vec() }
	}

	pub(super) fn trace(
		&mut self,
		scene: &mut CortaoPacked,
		coordinate: [u32; 2],
		settings: super::super::render_pass::CortaoSettings,
		seed: u32,
	) -> AmbientOcclusionOutput {
		let program = &self.trace;
		let extent = [CORTAO_EXTENT; 2];
		let mut parameters = cortao_parameters_buffer(program, extent, settings, seed);
		let (mut output, mut bent_normal) = (empty_image(CORTAO_EXTENT, CORTAO_EXTENT), empty_image(CORTAO_EXTENT, CORTAO_EXTENT));
		let mut descriptors = program.bindings();
		descriptors.bind_buffer("parameters", &mut parameters);
		descriptors.bind_texture_with_sampler("packed", &mut scene.packed, besl::vm::Sampler::nearest_border());
		descriptors.bind_texture("normals", &mut scene.normals);
		descriptors.bind_texture("occluders", &mut self.occluders);
		descriptors.bind_texture("bent_normals", &mut self.bent_normals);
		descriptors.bind_image("ao_output", &mut output);
		descriptors.bind_image("bent_normal_output", &mut bent_normal);
		run_at(program, &mut descriptors, coordinate);
		AmbientOcclusionOutput {
			ao: rgba(&output, coordinate),
			bent_normal: rgba(&bent_normal, coordinate),
			view_vector: gtao_fixture_view_vector(extent, coordinate, scene.linear_depth[(coordinate[1] * CORTAO_EXTENT + coordinate[0]) as usize][0]),
		}
	}

	pub(super) fn mean_visibility(
		&mut self,
		scene: &mut CortaoPacked,
		coordinate: [u32; 2],
		settings: super::super::render_pass::CortaoSettings,
		frames: u32,
	) -> f32 {
		let total: f32 = (0..frames)
			.map(|f| self.trace(scene, coordinate, settings, f.wrapping_mul(0x9E37_79B9) ^ 0x85EB_CA6B).ao[0])
			.sum();
		total / frames as f32
	}
}

pub(super) struct CortaoPacked {
	pub(super) packed: Texture,
	pub(super) normals: Texture,
	pub(super) linear_depth: Vec<[f32; 4]>,
}

pub(super) fn cortao_parameters_buffer(
	program: &ExecutableProgram,
	[width, height]: [u32; 2],
	settings: super::super::render_pass::CortaoSettings,
	seed: u32,
) -> Buffer {
	let host = super::super::render_pass::cortao_shader_parameters(
		fixture_screen_view(width, height),
		utils::Extent::rectangle(width, height),
		settings,
		seed,
	);
	let mut parameters = program.buffer("parameters");
	for (member, value) in [
		("unproject", Value::Vec4F(host.unproject)),
		("project", Value::Vec4F(host.project)),
		("radius", Value::F32(host.radius)),
		("max_radius_per_depth", Value::F32(host.max_radius_per_depth)),
		("mip_bias", Value::F32(host.mip_bias)),
		("normal_bias", Value::F32(host.normal_bias)),
		("sample_count", Value::U32(host.sample_count)),
		("random_seed", Value::U32(host.random_seed)),
	] {
		parameters.write(member, value).expect("CORTAO constant");
	}
	for (i, entry) in host.samples.iter().flatten().enumerate() {
		parameters.write(Place::from("samples").at(i), Value::Vec4F(*entry)).expect("CORTAO sample");
	}
	parameters
}

pub(super) fn run_cortao_prepass(program: &ExecutableProgram, [width, height]: [u32; 2], linear_depth: &[[f32; 4]], seed: u32) -> (Vec<Texture>, Texture) {
	let mut view = screen_view_buffer(program, SCREEN_VIEW, width, height);
	let mut parameters = cortao_parameters_buffer(program, [width, height], super::super::render_pass::CortaoSettings::new(true), seed);
	let mut depth_pyramid = Texture::from_texels(width, height, linear_depth);
	let mut levels: Vec<_> = (0..5).map(|l| empty_image((width >> l).max(1), (height >> l).max(1))).collect();
	let mut normals = empty_image(width, height);
	let mut descriptors = program.bindings();
	descriptors.bind_buffer(SCREEN_VIEW, &mut view);
	descriptors.bind_texture("depth_pyramid", &mut depth_pyramid);
	descriptors.bind_buffer("parameters", &mut parameters);
	for (l, image) in levels.iter_mut().enumerate() {
		descriptors.bind_image(format!("level_{l}").as_str(), image);
	}
	descriptors.bind_image("normal_output", &mut normals);
	for y in 0..height {
		for x in 0..width {
			run_at(program, &mut descriptors, [x, y]);
		}
	}
	(levels, normals)
}

pub(super) fn cortao_corner_depths(elevation: f32) -> Vec<[f32; 4]> {
	const DISTANCE: f32 = 2.0;
	const WALL: f32 = 0.15;
	let (el, az) = (elevation.to_radians(), 30.0f32.to_radians());
	let to_camera = [-el.cos() * az.cos(), el.sin(), -el.cos() * az.sin()];
	let (camera, forward) = (to_camera.map(|c| c * DISTANCE), to_camera.map(|c| -c));
	let right = norm3(cross3([0.0, 1.0, 0.0], forward));
	let up = cross3(forward, right);
	let [mul_x, mul_y, add_x, add_y] = fixture_pixel_to_ray(CORTAO_EXTENT, CORTAO_EXTENT);
	(0..CORTAO_EXTENT * CORTAO_EXTENT)
		.map(|i| {
			let (rx, ry) = ((i % CORTAO_EXTENT) as f32 * mul_x + add_x, (i / CORTAO_EXTENT) as f32 * mul_y + add_y);
			let dir: [f32; 3] = std::array::from_fn(|a| rx * right[a] + ry * up[a] + forward[a]);
			let at = |d: f32| -> [f32; 3] { std::array::from_fn(|a| camera[a] + d * dir[a]) };
			let floor = Some(-camera[1] / dir[1]).filter(|d| *d > 0.0 && at(*d)[0] <= WALL);
			let wall = Some((WALL - camera[0]) / dir[0]).filter(|d| *d > 0.0 && at(*d)[1] >= 0.0);
			depth_texel(match (floor, wall) {
				(Some(f), Some(w)) => f.min(w),
				(f, w) => f.or(w).unwrap_or(0.0),
			})
		})
		.collect()
}

#[test]
pub(super) fn cortao_leaves_the_sky_and_an_open_plane_fully_open() {
	let mut fixture = CortaoFixture::new();
	let settings = super::super::render_pass::CortaoSettings::new(true);

	let mut sky = fixture.pack(&vec![depth_texel(0.0); (CORTAO_EXTENT * CORTAO_EXTENT) as usize], 7);
	let bg = fixture.trace(&mut sky, [32, 32], settings, 7);
	assert_rgba_close(bg.ao, [1.0; 4], 0.00001);
	assert_rgba_close(bg.bent_normal, [0.5, 0.5, 0.0, 0.0], 0.00001);

	let mut plane = fixture.pack(&gtao_wall_depths(64), 7);
	let open = fixture.trace(&mut plane, [32, 32], settings, 7);
	let bn = open.decoded_bent_normal();
	assert!(open.ao[0] > 0.999, "open plane occluded: {open:?}");
	assert!(bn[0].abs() < 0.07 && bn[1].abs() < 0.07 && bn[2] < -0.99, "open bent normal: {bn:?}");
}

#[test]
pub(super) fn cortao_occludes_a_plane_beside_a_wall_and_bends_its_normal_away() {
	let mut fixture = CortaoFixture::new();
	let settings = super::super::render_pass::CortaoSettings { samples: 16, ..super::super::render_pass::CortaoSettings::new(true) };
	let mut walled = fixture.pack(&gtao_wall_depths(36), 7);
	let visibility = fixture.mean_visibility(&mut walled, [32, 32], settings, 8);
	assert!((0.3..0.95).contains(&visibility), "unexpected wall visibility: {visibility}");
	let leans: Vec<_> = (0..8).map(|f| fixture.trace(&mut walled, [32, 32], settings, f * 977 + 13).decoded_bent_normal()).collect();
	let mean_x = leans.iter().map(|n| n[0]).sum::<f32>() / leans.len() as f32;
	assert!(mean_x < -0.05, "bent normal should lean left: {leans:?}");
}

#[test]
pub(super) fn cortao_gives_a_corner_the_same_occlusion_from_two_view_angles() {
	let mut fixture = CortaoFixture::new();
	let settings = super::super::render_pass::CortaoSettings { radius: 0.4, samples: 16, ..super::super::render_pass::CortaoSettings::new(true) };
	let center = [CORTAO_EXTENT / 2; 2];
	let mut from_above = fixture.pack(&cortao_corner_depths(60.0), 7);
	let mut from_side = fixture.pack(&cortao_corner_depths(30.0), 7);
	let (above, side) = (
		fixture.mean_visibility(&mut from_above, center, settings, 12),
		fixture.mean_visibility(&mut from_side, center, settings, 12),
	);
	let reference = 1.0 - (0.375f32.acos() - 0.375 * (1.0 - 0.375f32 * 0.375).sqrt()) / std::f32::consts::PI;
	assert!((above - reference).abs() < 0.08 && (side - reference).abs() < 0.08, "ref={reference}, above={above}, side={side}");
	assert!((above - side).abs() < 0.1, "view-dependent occlusion: above={above}, side={side}");
}

#[test]
pub(super) fn cortao_keeps_its_occlusion_level_across_sample_counts() {
	let mut fixture = CortaoFixture::new();
	let mut corner = fixture.pack(&cortao_corner_depths(60.0), 7);
	let [few, many] = [4, 16].map(|samples| {
		let settings = super::super::render_pass::CortaoSettings { radius: 0.4, samples, ..super::super::render_pass::CortaoSettings::new(true) };
		fixture.mean_visibility(&mut corner, [CORTAO_EXTENT / 2; 2], settings, 24)
	});
	assert!((few - many).abs() < 0.1, "sample-count drift: 4={few}, 16={many}");
}

#[test]
pub(super) fn cortao_prepass_packs_depth_and_keeps_one_texel_of_each_block_per_level() {
	const EXTENT: u32 = 16;
	let program = asset!("cortao-prepass.besl");
	let linear_depth: Vec<_> = (0..EXTENT * EXTENT)
		.map(|i| depth_texel(2.0 + 0.01 * (i % EXTENT) as f32 + 0.013 * (i / EXTENT) as f32))
		.collect();
	let texel = |level: &Texture, x: u32, y: u32| level.fetch_u32([x, y]).expect("packed texel");

	let (levels, _) = run_cortao_prepass(&program, [EXTENT, EXTENT], &linear_depth, 0x1234_5678);
	for y in 0..EXTENT {
		for x in 0..EXTENT {
			let depth = linear_depth[(y * EXTENT + x) as usize][0];
			let unpacked = f32::from_bits(texel(&levels[0], x, y));
			assert!((unpacked - depth).abs() < depth / 8000.0, "({x}, {y}) holds {unpacked} for {depth}");
		}
	}
	for (level, pair) in levels.windows(2).enumerate() {
		let side = EXTENT >> (level + 1);
		for y in 0..side {
			for x in 0..side {
				let kept = texel(&pair[1], x, y);
				let block = [(0, 0), (1, 0), (0, 1), (1, 1)].map(|(dx, dy)| texel(&pair[0], x * 2 + dx, y * 2 + dy));
				assert!(kept != 0 && block.contains(&kept), "level {} ({x}, {y}): {kept:#x} not in {block:x?}", level + 1);
			}
		}
	}

	let (other_levels, _) = run_cortao_prepass(&program, [EXTENT, EXTENT], &linear_depth, 0x8765_4321);
	let side = EXTENT / 2;
	let changed = (0..side * side)
		.filter(|i| texel(&levels[1], i % side, i / side) != texel(&other_levels[1], i % side, i / side))
		.count();
	assert!(changed > 0, "expected different seed to pick different coarse texels");
}
