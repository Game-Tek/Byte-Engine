//! Tests of ground-truth and corner-aware ambient occlusion, and their blur and upscale.

use super::*;

/// Creates compact camera data for one square GTAO shader fixture.
pub(super) fn half_resolution_view_data(program: &ExecutableProgram, width: u32, height: u32) -> besl::vm::Buffer {
	screen_view_buffer(program, HALF_RESOLUTION_VIEW, width, height)
}

/// Returns the pixel-to-ray scale in xy and offset in zw of a `width` by `height` image seen through the fixture
/// projection, packed as the sun visibility parameters hold them.
pub(super) fn fixture_pixel_to_ray(width: u32, height: u32) -> [f32; 4] {
	let projection = math::projection_matrix(math::Degrees::new(60.0), width as f32 / height as f32, GTAO_NEAR, GTAO_FAR);
	let (projection_x, projection_y, width, height) = (projection[0], projection[5], width as f32, height as f32);
	[
		2.0 / (width * projection_x),
		-2.0 / (height * projection_y),
		(1.0 / width - 1.0) / projection_x,
		(1.0 - 1.0 / height) / projection_y,
	]
}

/// Returns the screen-view constants of a `width` by `height` image seen through the fixture projection, as the
/// passes upload them.
pub(super) fn fixture_screen_view(width: u32, height: u32) -> super::super::render_pass::ScreenViewData {
	let [mul_x, mul_y, add_x, add_y] = fixture_pixel_to_ray(width, height);
	let projection_y = math::projection_matrix(math::Degrees::new(60.0), width as f32 / height as f32, GTAO_NEAR, GTAO_FAR)[5];
	super::super::render_pass::ScreenViewData {
		pixel_to_ray_mul: [mul_x, mul_y],
		pixel_to_ray_add: [add_x, add_y],
		projection_pixels_y: height as f32 * projection_y * 0.5,
		view_z_sign: 1.0,
		depth_unproject_numerator: GTAO_DEPTH_NUMERATOR,
		depth_unproject_denominator_offset: GTAO_DEPTH_OFFSET,
	}
}

/// Creates the screen-view constants of a `width` by `height` image seen through the fixture projection, for the
/// `ScreenView` binding at `slot`.
pub(super) fn screen_view_buffer(program: &ExecutableProgram, descriptor: &str, width: u32, height: u32) -> besl::vm::Buffer {
	let constants = fixture_screen_view(width, height);
	let mut view = program.buffer(descriptor);
	for (member, value) in [
		("pixel_to_ray_mul", Value::Vec2F(constants.pixel_to_ray_mul)),
		("pixel_to_ray_add", Value::Vec2F(constants.pixel_to_ray_add)),
		("projection_pixels_y", Value::F32(constants.projection_pixels_y)),
		("view_z_sign", Value::F32(constants.view_z_sign)),
		("depth_unproject_numerator", Value::F32(constants.depth_unproject_numerator)),
		(
			"depth_unproject_denominator_offset",
			Value::F32(constants.depth_unproject_denominator_offset),
		),
	] {
		view.write(member, value).expect("compact GTAO view data");
	}
	view
}

/// Reconstructs the positive fixture distance encoded by one reversed device depth.
pub(super) fn gtao_fixture_linear_depth(depth: f32) -> f32 {
	if depth == 0.0 {
		return 0.0;
	}
	GTAO_DEPTH_NUMERATOR / (depth + GTAO_DEPTH_OFFSET)
}

/// Encodes a positive fixture distance as the reversed device depth that [`gtao_fixture_linear_depth`] decodes. Zero,
/// the sky, stays zero.
pub(in super::super) fn gtao_fixture_device_depth(linear_depth: f32) -> f32 {
	if linear_depth == 0.0 {
		return 0.0;
	}
	GTAO_DEPTH_NUMERATOR / linear_depth - GTAO_DEPTH_OFFSET
}

/// Reduces one positive-linear-depth image while ignoring zero-valued background texels.
pub(super) fn reduce_nearest_nonzero_depth(source: &[[f32; 4]], width: u32, height: u32) -> (Vec<[f32; 4]>, u32, u32) {
	let reduced_width = width.div_ceil(2).max(1);
	let reduced_height = height.div_ceil(2).max(1);
	let mut reduced = vec![[0.0, 0.0, 0.0, 1.0]; (reduced_width * reduced_height) as usize];
	for y in 0..reduced_height {
		for x in 0..reduced_width {
			let mut nearest = 0.0f32;
			for (offset_x, offset_y) in [(0, 0), (1, 0), (0, 1), (1, 1)] {
				let source_x = (x * 2 + offset_x).min(width - 1);
				let source_y = (y * 2 + offset_y).min(height - 1);
				let depth = source[(source_y * width + source_x) as usize][0];
				if depth != 0.0 && (nearest == 0.0 || depth < nearest) {
					nearest = depth;
				}
			}
			reduced[(y * reduced_width + x) as usize][0] = nearest;
		}
	}
	(reduced, reduced_width, reduced_height)
}

/// Runs the GTAO workgroup containing `coordinate` over a `width` by `height` image and reads that pixel.
///
/// `levels` holds the linear depth of the pyramid's first three mips, each half as wide and high as the one before.
/// `controls` holds the radius, the samples per ray, and the radial ray count. Returns the occlusion and the encoded
/// view-space bent normal at `coordinate`.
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
		parameters.write(member, value).expect("GTAO runtime parameters");
	}
	let mut depth_pyramid = Texture::from_texels(width, height, levels[0]);
	for (divisor, texels) in [(2, levels[1]), (4, levels[2])] {
		depth_pyramid.add_mip(Texture::from_texels(
			(width / divisor).max(1),
			(height / divisor).max(1),
			texels,
		));
	}
	let mut output = empty_image(width, height);
	let mut bent_normal = empty_image(width, height);
	let mut blue_noise = blue_noise_texture();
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
		view_vector: gtao_fixture_view_vector(
			[width, height],
			coordinate,
			levels[0][(coordinate[1] * width + coordinate[0]) as usize][0],
		),
	}
}

/// Returns the unit vector from the surface `linear_depth` units in front of the camera at `pixel` toward the camera,
/// in the fixture's view space, rebuilt the way GTAO rebuilds positions from [`screen_view_buffer`]'s constants.
pub(super) fn gtao_fixture_view_vector([width, height]: [u32; 2], pixel: [u32; 2], linear_depth: f32) -> [f32; 3] {
	let projection = math::projection_matrix(math::Degrees::new(60.0), width as f32 / height as f32, GTAO_NEAR, GTAO_FAR);
	let ray_x = pixel[0] as f32 * 2.0 / (width as f32 * projection[0]) + (1.0 / width as f32 - 1.0) / projection[0];
	let ray_y = pixel[1] as f32 * -2.0 / (height as f32 * projection[5]) + (1.0 - 1.0 / height as f32) / projection[5];
	let toward_camera = [-ray_x * linear_depth, -ray_y * linear_depth, -linear_depth];
	let length = toward_camera.iter().map(|axis| axis * axis).sum::<f32>().sqrt();
	toward_camera.map(|axis| axis / length)
}

/// What an ambient occlusion technique writes at one pixel.
#[derive(Debug, Clone, Copy)]
pub(super) struct AmbientOcclusionOutput {
	pub(super) ao: [f32; 4],
	/// The bent normal's components across the view vector, mapped from -1..1 to 0..1.
	pub(super) bent_normal: [f32; 4],
	/// The pixel's view vector, whose frame the bent normal is stored in.
	pub(super) view_vector: [f32; 3],
}

impl AmbientOcclusionOutput {
	/// Returns the bent normal in view space, rebuilt from its components in the frame `t = normalize(up × V)`,
	/// `b = V × t` and the hemisphere around `V`.
	pub(super) fn decoded_bent_normal(&self) -> [f32; 3] {
		let cross = |a: [f32; 3], b: [f32; 3]| {
			[
				a[1] * b[2] - a[2] * b[1],
				a[2] * b[0] - a[0] * b[2],
				a[0] * b[1] - a[1] * b[0],
			]
		};
		let view = self.view_vector;
		let t = cross([0.0, 1.0, 0.0], view);
		let t_length = t.iter().map(|axis| axis * axis).sum::<f32>().sqrt();
		let t = t.map(|axis| axis / t_length);
		let b = cross(view, t);
		let x = self.bent_normal[0] * 2.0 - 1.0;
		let y = self.bent_normal[1] * 2.0 - 1.0;
		let z = (1.0 - x * x - y * y).max(0.0).sqrt();
		std::array::from_fn(|axis| t[axis] * x + b[axis] * y + view[axis] * z)
	}
}

/// Executes GTAO over a flat floor whose pixel footprint crosses the former absolute normal cutoff.
pub(super) fn run_gtao_floor_fixture(
	program: &ExecutableProgram,
	camera_height: f32,
	coordinate: [u32; 2],
) -> AmbientOcclusionOutput {
	const EXTENT: u32 = 64;
	let projection = math::projection_matrix(math::Degrees::new(60.0), 1.0, GTAO_NEAR, GTAO_FAR);
	let ray_mul_y = -2.0 / (EXTENT as f32 * projection[5]);
	let ray_add_y = (1.0 - 1.0 / EXTENT as f32) / projection[5];
	let mut linear_depth = vec![[0.0, 0.0, 0.0, 1.0]; (EXTENT * EXTENT) as usize];
	for y in 0..EXTENT {
		let ray_y = y as f32 * ray_mul_y + ray_add_y;
		if ray_y >= 0.0 {
			continue;
		}
		let depth = (0.0 - camera_height) / ray_y;
		if !(GTAO_NEAR..=GTAO_FAR).contains(&depth) {
			continue;
		}
		for x in 0..EXTENT {
			linear_depth[(y * EXTENT + x) as usize][0] = depth;
		}
	}
	let (linear_depth_1, width_1, height_1) = reduce_nearest_nonzero_depth(&linear_depth, EXTENT, EXTENT);
	let (linear_depth_2, ..) = reduce_nearest_nonzero_depth(&linear_depth_1, width_1, height_1);
	run_gtao(
		program,
		[EXTENT, EXTENT],
		[&linear_depth, &linear_depth_1, &linear_depth_2],
		coordinate,
		(1.0, 4, 6),
	)
}

/// Executes the standard GTAO shader with one deterministic device-depth fixture and explicit runtime controls.
pub(super) fn run_gtao_fixture(
	program: &ExecutableProgram,
	width: u32,
	height: u32,
	depth_texels: &[[f32; 4]],
	coordinate: [u32; 2],
	controls: (f32, u32, u32),
) -> AmbientOcclusionOutput {
	let linear_depth_texels = depth_texels
		.iter()
		.map(|texel| [gtao_fixture_linear_depth(texel[0]), 0.0, 0.0, 1.0])
		.collect::<Vec<_>>();
	let empty = |divisor: u32| vec![[0.0, 0.0, 0.0, 1.0]; ((width / divisor).max(1) * (height / divisor).max(1)) as usize];
	run_gtao(
		program,
		[width, height],
		[&linear_depth_texels, &empty(2), &empty(4)],
		coordinate,
		controls,
	)
}

/// Runs the production GTAO shader with uniform coarse levels so a fixture can isolate hierarchical sampling.
pub(super) fn run_gtao_hierarchical_fixture(program: &ExecutableProgram, coarse_linear_depth: f32) -> AmbientOcclusionOutput {
	const EXTENT: u32 = 129;
	const CENTER: [u32; 2] = [64, 64];
	let linear_depth_texels = vec![[gtao_fixture_linear_depth(0.35), 0.0, 0.0, 1.0]; (EXTENT * EXTENT) as usize];
	let coarse_1 = vec![[coarse_linear_depth, 0.0, 0.0, 1.0]; 64 * 64];
	let coarse_2 = vec![[coarse_linear_depth, 0.0, 0.0, 1.0]; 32 * 32];
	run_gtao(
		program,
		[EXTENT, EXTENT],
		[&linear_depth_texels, &coarse_1, &coarse_2],
		CENTER,
		(1.0, 4, 6),
	)
}

/// Runs the fused depth pyramid over `source` and returns the five reduced levels.
pub(super) fn run_gtao_depth_pyramid(
	program: &ExecutableProgram,
	source: &mut Texture,
	width: u32,
	height: u32,
) -> [Texture; 5] {
	let mut reduced = std::array::from_fn(|level| {
		let divisor = 2 << level;
		empty_image((width / divisor).max(1), (height / divisor).max(1))
	});
	let mut view = half_resolution_view_data(program, width, height);
	// Without a cascade fit, the pass leaves the bounds alone.
	let mut bounds = program.buffer(RECEIVER_BOUNDS);
	let mut fit = program.buffer(RECEIVER_FIT);
	let mut push_constant = program.push_constant_buffer();
	push_constant
		.write("fitted_suns", Value::U32(0))
		.expect("depth pyramid push constant");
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

/// Verifies each production depth-pyramid texel keeps the nearest nonzero linear depth in its source footprint, which
/// at odd extents includes the last row and column.
#[test]
pub(super) fn gtao_depth_pyramid_reduces_odd_extents_to_nearest_linear_depth() {
	let program = asset!("depth-pyramid.besl");
	let texels = [0.0, 0.2, 0.3, 0.4, 0.9, 0.5, 0.6, 0.7, 0.8].map(|depth| [depth, 0.0, 0.0, 1.0]);
	let mut source = Texture::from_texels(3, 3, &texels);

	let reduced = run_gtao_depth_pyramid(&program, &mut source, 3, 3);

	let nearest = [gtao_fixture_linear_depth(0.9), 0.0, 0.0, 1.0];
	for level in &reduced {
		assert_rgba_close(rgba(level, [0, 0]), nearest, 0.00001);
	}
	for edge in [0, 1] {
		let texels: Vec<_> = (0..81)
			.map(|index| [if [index % 9, index / 9][edge] == 8 { 0.9 } else { 0.1 }, 0.0, 0.0, 1.0])
			.collect();
		let reduced = run_gtao_depth_pyramid(&program, &mut Texture::from_texels(9, 9, &texels), 9, 9);
		assert_rgba_close(rgba(&reduced[0], [3, 3]), nearest, 0.00001);
	}
}

/// Verifies one SIMD group keeps the two adjacent source tiles independent through every emitted level.
#[test]
pub(super) fn gtao_depth_pyramid_reduces_two_tiles_without_cross_tile_leakage() {
	let program = asset!("depth-pyramid.besl");
	let mut source_texels = Vec::with_capacity(16 * 8);
	for y in 0..8u32 {
		for x in 0..16u32 {
			let block = (y / 2) * 8 + x / 2;
			let maximum = if block == 11 { 0.0 } else { 0.1 + block as f32 * 0.02 };
			let maximum_corner = [block % 2, (block / 2) % 2];
			let depth = if [x % 2, y % 2] == maximum_corner {
				maximum
			} else {
				maximum * 0.25
			};
			source_texels.push([depth, 0.0, 0.0, 1.0]);
		}
	}
	let mut source = Texture::from_texels(16, 8, &source_texels);

	let [reduced_1, reduced_2, reduced_3, reduced_4, _] = run_gtao_depth_pyramid(&program, &mut source, 16, 8);

	let expected_1: Vec<[f32; 4]> = (0..32u32)
		.map(|block| {
			let depth = if block == 11 {
				0.0
			} else {
				gtao_fixture_linear_depth(0.1 + block as f32 * 0.02)
			};
			[depth, 0.0, 0.0, 1.0]
		})
		.collect();
	let (expected_2, ..) = reduce_nearest_nonzero_depth(&expected_1, 8, 4);
	let (expected_3, ..) = reduce_nearest_nonzero_depth(&expected_2, 4, 2);
	let (expected_4, ..) = reduce_nearest_nonzero_depth(&expected_3, 2, 1);
	// The expected levels are 8x4, 4x2, 2x1, and 1x1 texels. The last mip of a 1x1 mip above it keeps that texel.
	for (level, expected, width) in [
		(&reduced_1, &expected_1, 8),
		(&reduced_2, &expected_2, 4),
		(&reduced_3, &expected_3, 2),
		(&reduced_4, &expected_4, 1),
	] {
		for (index, &texel) in (0..).zip(expected) {
			assert_rgba_close(rgba(level, [index % width, index / width]), texel, 0.00001);
		}
	}
}

/// Verifies the single-pass directional shadow depth pyramid builds all three mip levels (8x8, 16x16, and 32x32 cells)
/// for every cascade in one 8x8 workgroup dispatch.
#[test]
pub(super) fn directional_shadow_depth_pyramid_combines_each_cells_four_blocks_in_every_cascade() {
	let program = asset!("directional-shadow-depth-pyramid.besl");
	let layer_count = 4u32;
	// One 32x32 tile per cascade (4x4 of 8x8 cells, 2x2 of 16x16 cells, 1x1 of 32x32 cell).
	let (cells_wide, cells_tall) = (4u32, 4u32);
	let cell_maximum =
		|layer: u32, cell_x: u32, cell_y: u32| 0.1 + layer as f32 * 0.15 + cell_y as f32 * 0.04 + cell_x as f32 * 0.01;
	// A cell's nearest and farthest texels sit in different 4x4 blocks, and the pair rotates through the four blocks
	// along a row, so a cell's bounds come out right only when its four threads exchange their blocks' bounds.
	let extreme_texels = [([0, 1], [6, 3]), ([5, 2], [3, 4]), ([2, 7], [4, 5]), ([7, 4], [1, 2])];
	let mut source = Texture::new_3d(cells_wide * 8, cells_tall * 8, layer_count).expect("directional shadow array fixture");
	for layer in 0..layer_count {
		for y in 0..cells_tall * 8 {
			for x in 0..cells_wide * 8 {
				let (cell_x, cell_y) = (x / 8, y / 8);
				let maximum = cell_maximum(layer, cell_x, cell_y);
				let (nearest, farthest) = extreme_texels[((cell_x + layer) % 4) as usize];
				let depth = if [x % 8, y % 8] == nearest {
					maximum
				} else if [x % 8, y % 8] == farthest {
					maximum * 0.25
				} else {
					maximum * 0.5
				};
				source
					.write_3d([x, y, layer], [depth, 0.0, 0.0, 1.0])
					.expect("directional shadow source texel");
			}
		}
	}
	let mut reduced_max_0 = empty_image(cells_wide, cells_tall * layer_count);
	let mut reduced_min_0 = empty_image(cells_wide, cells_tall * layer_count);
	let mut reduced_max_1 = empty_image(cells_wide / 2, (cells_tall / 2) * layer_count);
	let mut reduced_min_1 = empty_image(cells_wide / 2, (cells_tall / 2) * layer_count);
	let mut reduced_max_2 = empty_image(cells_wide / 4, (cells_tall / 4) * layer_count);
	let mut reduced_min_2 = empty_image(cells_wide / 4, (cells_tall / 4) * layer_count);
	for layer in 0..layer_count {
		let mut descriptors = program.bindings();
		descriptors.bind_texture("source_depth", &mut source);
		descriptors.bind_image("reduced_max_depth", &mut reduced_max_0);
		descriptors.bind_image("reduced_min_depth", &mut reduced_min_0);
		descriptors.bind_image("reduced_max_depth_1", &mut reduced_max_1);
		descriptors.bind_image("reduced_min_depth_1", &mut reduced_min_1);
		descriptors.bind_image("reduced_max_depth_2", &mut reduced_max_2);
		descriptors.bind_image("reduced_min_depth_2", &mut reduced_min_2);
		run_workgroup_containing::<64>(&program, descriptors, 8, [0, layer * 8]);
	}
	for layer in 0..layer_count {
		// Mip 0: 4x4 of 8x8 cells per cascade.
		for cell_y in 0..cells_tall {
			for cell_x in 0..cells_wide {
				let packed_cell = [cell_x, layer * cells_tall + cell_y];
				let maximum = cell_maximum(layer, cell_x, cell_y);
				assert_rgba_close(rgba(&reduced_max_0, packed_cell), [maximum, 0.0, 0.0, 1.0], 0.00001);
				assert_rgba_close(rgba(&reduced_min_0, packed_cell), [maximum * 0.25, 0.0, 0.0, 1.0], 0.00001);
			}
		}
		// Mip 1: 2x2 of 16x16 cells per cascade.
		for c16y in 0..2u32 {
			for c16x in 0..2u32 {
				let packed = [c16x, layer * 2 + c16y];
				let expected_max = cell_maximum(layer, c16x * 2 + 1, c16y * 2 + 1);
				let expected_min = cell_maximum(layer, c16x * 2, c16y * 2) * 0.25;
				assert_rgba_close(rgba(&reduced_max_1, packed), [expected_max, 0.0, 0.0, 1.0], 0.00001);
				assert_rgba_close(rgba(&reduced_min_1, packed), [expected_min, 0.0, 0.0, 1.0], 0.00001);
			}
		}
		// Mip 2: 1x1 of 32x32 cell per cascade.
		let expected_max = cell_maximum(layer, 3, 3);
		let expected_min = cell_maximum(layer, 0, 0) * 0.25;
		assert_rgba_close(rgba(&reduced_max_2, [0, layer]), [expected_max, 0.0, 0.0, 1.0], 0.00001);
		assert_rgba_close(rgba(&reduced_min_2, [0, layer]), [expected_min, 0.0, 0.0, 1.0], 0.00001);
	}
}

/// Verifies a level of the directional shadow depth pyramids keeps the nearest and farthest depth of the 2x2 cells under
/// each of its cells, and that threads past the level's edge write nothing.
#[test]
pub(super) fn directional_shadow_depth_pyramid_level_reduces_each_2x2_block_of_both_pyramids() {
	let program = asset!("directional-shadow-depth-pyramid-level.besl");
	// Six by four source cells, so the 8x8 workgroup reaches past the 3x2 level on both axes.
	let (width, height) = (6u32, 4u32);
	let depth = |x: u32, y: u32| 0.05 + (y * width + x) as f32 * 0.03;
	let cells = (0..width * height)
		.map(|index| [depth(index % width, index / width), 0.0, 0.0, 1.0])
		.collect::<Vec<_>>();
	let mut source_max_depth = Texture::from_texels(width, height, &cells);
	let mut source_min_depth = Texture::from_texels(width, height, &cells);
	let mut reduced_max_depth = empty_image(width / 2, height / 2);
	let mut reduced_min_depth = empty_image(width / 2, height / 2);
	let mut descriptors = program.bindings();
	descriptors.bind_image("source_max_depth", &mut source_max_depth);
	descriptors.bind_image("source_min_depth", &mut source_min_depth);
	descriptors.bind_image("level_max_depth", &mut reduced_max_depth);
	descriptors.bind_image("level_min_depth", &mut reduced_min_depth);
	run_workgroup_containing::<64>(&program, descriptors, 8, [0, 0]);
	for y in 0..height / 2 {
		for x in 0..width / 2 {
			// Depth grows right and down, so a block's farthest cell is its top left and its nearest its bottom right.
			let (nearest, farthest) = (depth(x * 2 + 1, y * 2 + 1), depth(x * 2, y * 2));
			assert_rgba_close(rgba(&reduced_max_depth, [x, y]), [nearest, 0.0, 0.0, 1.0], 0.00001);
			assert_rgba_close(rgba(&reduced_min_depth, [x, y]), [farthest, 0.0, 0.0, 1.0], 0.00001);
		}
	}
}

/// Verifies distant GTAO steps consume conservative hierarchy levels instead of always fetching full-resolution depth.
#[test]
pub(super) fn gtao_uses_depth_pyramid_for_distant_samples() {
	let program = asset!("gtao.besl");
	let empty_coarse_depth = run_gtao_hierarchical_fixture(&program, 0.0).ao;
	let occupied_coarse_depth = run_gtao_hierarchical_fixture(&program, gtao_fixture_linear_depth(0.4)).ao;
	assert!(
		occupied_coarse_depth[0] < empty_coarse_depth[0],
		"Expected populated coarse depth to increase distant occlusion, found empty={empty_coarse_depth:?} and occupied={occupied_coarse_depth:?}. The most likely cause is that GTAO stopped selecting hierarchy levels."
	);
}

/// Verifies the standard GTAO shader's background contract and recessed-foreground response.
#[test]
pub(super) fn gtao_writes_white_for_background_and_expected_recessed_foreground_ao() {
	let program = asset!("gtao.besl");
	let background = run_gtao_fixture(&program, 1, 1, &[[0.0, 0.0, 0.0, 1.0]], [0, 0], (1.0, 6, 8));
	assert_rgba_close(background.ao, [1.0, 1.0, 1.0, 1.0], 0.00001);
	assert_rgba_close(background.bent_normal, [0.5, 0.5, 0.0, 0.0], 0.00001);

	// A recessed center surrounded by nearer depth exercises reconstruction, normal estimation, and the
	// adaptive bounded AO integral. The center lies at the bottom of a one-pixel pit about as deep as its distance from
	// the camera, so the horizons on every side stand nearly overhead and close almost the whole hemisphere.
	let mut foreground_depth = [[0.75, 0.0, 0.0, 1.0]; 25];
	foreground_depth[12] = [0.35, 0.0, 0.0, 1.0];
	let foreground = run_gtao_fixture(&program, 5, 5, &foreground_depth, [2, 2], (1.0, 6, 8));
	assert_rgba_close(foreground.ao, [0.03850454, 0.03850454, 0.03850454, 1.0], 0.00001);

	let disabled = run_gtao_fixture(&program, 5, 5, &foreground_depth, [2, 2], (0.0, 1, 2));
	assert_rgba_close(disabled.ao, [1.0, 1.0, 1.0, 1.0], 0.00001);
}

/// Verifies flat-floor normals remain valid when their world-space finite differences become very small.
#[test]
pub(super) fn gtao_floor_has_no_scale_dependent_normal_seam() {
	let program = asset!("gtao.besl");
	let larger_floor = run_gtao_floor_fixture(&program, 0.1, [32, 63]).ao;
	let scaled_floor = run_gtao_floor_fixture(&program, 0.06, [32, 63]).ao;
	assert!(
		(larger_floor[0] - scaled_floor[0]).abs() < 0.0005,
		"Expected geometrically identical floors to preserve AO across world scales, got large={} and scaled={}. The most likely cause is a scale-dependent normal fallback.",
		larger_floor[0],
		scaled_floor[0]
	);
}

/// Runs GTAO at `coordinate` over a 64 by 64 image of positive linear depths, with the pyramid's coarser levels reduced
/// from it, a radius of one world unit, 4 samples per ray, and 6 rays.
pub(super) fn run_gtao_linear_fixture(
	program: &ExecutableProgram,
	linear_depth: &[[f32; 4]],
	coordinate: [u32; 2],
) -> AmbientOcclusionOutput {
	const EXTENT: u32 = 64;
	let (linear_depth_1, width_1, height_1) = reduce_nearest_nonzero_depth(linear_depth, EXTENT, EXTENT);
	let (linear_depth_2, ..) = reduce_nearest_nonzero_depth(&linear_depth_1, width_1, height_1);
	run_gtao(
		program,
		[EXTENT, EXTENT],
		[linear_depth, &linear_depth_1, &linear_depth_2],
		coordinate,
		(1.0, 4, 6),
	)
}

/// Returns a 64 by 64 depth image of a plane two units from the camera that faces it, with a wall rising toward the
/// camera from column `wall_column` on, each column 0.1 units nearer than the one before.
pub(super) fn gtao_wall_depths(wall_column: u32) -> Vec<[f32; 4]> {
	(0..64 * 64)
		.map(|index| {
			let column = index % 64;
			let depth = if column >= wall_column {
				2.0 - 0.1 * (column - wall_column + 1) as f32
			} else {
				2.0
			};
			[depth.max(0.5), 0.0, 0.0, 1.0]
		})
		.collect()
}

/// Verifies an open plane keeps its visibility and its bent normal is its normal, and that a wall beside it occludes it
/// and bends its normal away from the wall.
#[test]
pub(super) fn gtao_bends_the_normal_away_from_an_occluder() {
	let program = asset!("gtao.besl");
	let open = run_gtao_linear_fixture(&program, &gtao_wall_depths(64), [32, 32]);
	let open_bent_normal = open.decoded_bent_normal();
	assert!(
		open.ao[0] > 0.999,
		"Expected an open plane to see its whole hemisphere, found {open:?}. The most likely cause is a horizon that starts above the surface's tangent."
	);
	// The fixture's view space looks down positive z, so a plane facing the camera has the normal (0, 0, -1).
	assert!(
		open_bent_normal[0].abs() < 0.001 && open_bent_normal[1].abs() < 0.001 && open_bent_normal[2] < -0.999,
		"Expected an open plane's bent normal to be its normal, found {open_bent_normal:?}."
	);

	// The wall stands to the right, toward positive screen and view x.
	let walled = run_gtao_linear_fixture(&program, &gtao_wall_depths(36), [32, 32]);
	let walled_bent_normal = walled.decoded_bent_normal();
	assert!(
		walled.ao[0] < open.ao[0] - 0.03,
		"Expected the wall to occlude the plane beside it, found open={open:?} and walled={walled:?}."
	);
	// Three slices see the wall at angles the pixel's noise picks, so the lean carries some y as well, less than its x.
	assert!(
		walled_bent_normal[0] < -0.02 && walled_bent_normal[1].abs() < walled_bent_normal[0].abs(),
		"Expected the bent normal to lean left, away from the wall, found {walled_bent_normal:?}. The most likely cause is a slice direction whose sign doesn't match its screen direction."
	);
}

/// Runs the ambient occlusion blur workgroup that holds `coordinate` and reads that output pixel.
pub(super) fn run_ambient_occlusion_blur_fixture(
	program: &ExecutableProgram,
	width: u32,
	height: u32,
	depth_texels: &[[f32; 4]],
	ao_texels: &[[f32; 4]],
	bent_normal_texels: &[[f32; 4]],
	coordinate: [u32; 2],
) -> AmbientOcclusionOutput {
	let mut depth = Texture::from_texels(width, height, depth_texels);
	let mut ao = Texture::from_texels(width, height, ao_texels);
	let mut bent_normal = Texture::from_texels(width, height, bent_normal_texels);
	let mut output = empty_image(width, height);
	let mut bent_normal_output = empty_image(width, height);
	let mut descriptors = program.bindings();
	descriptors.bind_texture("linear_depth", &mut depth);
	descriptors.bind_texture("ao_source", &mut ao);
	descriptors.bind_image("ao_output", &mut output);
	descriptors.bind_texture("bent_normal_source", &mut bent_normal);
	descriptors.bind_image("bent_normal_output", &mut bent_normal_output);
	run_workgroup_containing::<TILE_WORKGROUP_SIZE>(program, descriptors, TILE_WORKGROUP_WIDTH, coordinate);
	AmbientOcclusionOutput {
		ao: rgba(&output, coordinate),
		bent_normal: rgba(&bent_normal_output, coordinate),
		// The blur filters the stored components as they are and never decodes them.
		view_vector: [0.0, 0.0, -1.0],
	}
}

/// Runs the production depth-aware upscale workgroup whose 2x2 output quads include `coordinate`, and reads that
/// full-resolution output pixel.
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
	let quad = [coordinate[0] / 2, coordinate[1] / 2];
	run_workgroup_containing::<TILE_WORKGROUP_SIZE>(program, descriptors, TILE_WORKGROUP_WIDTH, quad);
	rgba(&output, coordinate)
}

/// Verifies the half-resolution horizontal denoiser preserves uniform AO and smooths its axis.
#[test]
pub(super) fn ambient_occlusion_blur_preserves_uniform_ao_and_smooths_horizontally() {
	let blur_x = asset!("ambient-occlusion-blur-x.besl");
	let depth = [[0.5, 0.0, 0.0, 1.0]; 25];
	let uniform_ao = [[0.37, 0.0, 0.0, 1.0]; 25];
	let uniform_bent_normal = [[0.25, 0.75, 0.0, 1.0]; 25];
	let uniform = run_ambient_occlusion_blur_fixture(&blur_x, 5, 5, &depth, &uniform_ao, &uniform_bent_normal, [2, 2]);
	assert_rgba_close(uniform.ao, [0.37, 0.0, 0.0, 1.0], 0.00001);
	assert_rgba_close(uniform.bent_normal, [0.25, 0.75, 0.0, 1.0], 0.00001);

	// Horizontal variation must be reduced before the final reconstruction stage, in the bent normal as in the occlusion.
	let directional_ao: [[f32; 4]; 25] = std::array::from_fn(|index| [if index % 5 == 2 { 1.0 } else { 0.0 }, 0.0, 0.0, 1.0]);
	let horizontal = run_ambient_occlusion_blur_fixture(&blur_x, 5, 5, &depth, &directional_ao, &directional_ao, [2, 2]);
	assert!(
		horizontal.ao[0] < 0.8 && horizontal.bent_normal[0] < 0.8,
		"Expected X blur to mix neighboring columns, found {horizontal:?}"
	);
}

/// Verifies full-resolution reconstruction preserves uniform input and rejects AO across depth discontinuities.
#[test]
pub(super) fn ambient_occlusion_upscale_is_depth_aware_and_preserves_uniform_ao() {
	let upscale = asset!("ambient-occlusion-upscale.besl");
	let uniform_device_depth = vec![[0.5, 0.0, 0.0, 1.0]; 35];
	let uniform_linear_depth = vec![[gtao_fixture_linear_depth(0.5), 0.0, 0.0, 1.0]; 12];
	let uniform_ao = vec![[0.37, 0.0, 0.0, 1.0]; 12];
	assert_rgba_close(
		run_ambient_occlusion_upscale_fixture(
			&upscale,
			[7, 5],
			&uniform_device_depth,
			[4, 3],
			&uniform_linear_depth,
			&uniform_ao,
			[6, 4],
		),
		[0.37, 0.0, 0.0, 1.0],
		0.00001,
	);

	let full_extent = [8, 8];
	let low_extent = [4, 4];
	let device_depth: [[f32; 4]; 64] = std::array::from_fn(|index| [if index % 8 < 4 { 0.7 } else { 0.3 }, 0.0, 0.0, 1.0]);
	let linear_depth: [[f32; 4]; 16] = std::array::from_fn(|index| {
		[
			gtao_fixture_linear_depth(if index % 4 < 2 { 0.7 } else { 0.3 }),
			0.0,
			0.0,
			1.0,
		]
	});
	let ao: [[f32; 4]; 16] = std::array::from_fn(|index| [if index % 4 < 2 { 0.2 } else { 0.8 }, 0.0, 0.0, 1.0]);
	let left =
		run_ambient_occlusion_upscale_fixture(&upscale, full_extent, &device_depth, low_extent, &linear_depth, &ao, [3, 3]);
	let right =
		run_ambient_occlusion_upscale_fixture(&upscale, full_extent, &device_depth, low_extent, &linear_depth, &ao, [4, 3]);
	assert!(
		left[0] < 0.3 && right[0] > 0.7,
		"Expected reconstruction to preserve the AO edge, found left={left:?} and right={right:?}. The most likely cause is missing low-resolution depth rejection."
	);

	// Sky quads (all four full-resolution depths zero) must early-out to full visibility (1.0).
	let sky_device_depth = vec![[0.0, 0.0, 0.0, 1.0]; 64];
	let sky = run_ambient_occlusion_upscale_fixture(
		&upscale,
		full_extent,
		&sky_device_depth,
		low_extent,
		&linear_depth,
		&ao,
		[2, 2],
	);
	assert_rgba_close(sky, [1.0, 0.0, 0.0, 1.0], 0.00001);

	// Mixed 2x2 quad straddling a depth discontinuity (exercises the per-pixel edge path).
	let mixed_device_depth: [[f32; 4]; 64] =
		std::array::from_fn(|index| [if index % 8 < 3 { 0.7 } else { 0.3 }, 0.0, 0.0, 1.0]);
	let mixed_left = run_ambient_occlusion_upscale_fixture(
		&upscale,
		full_extent,
		&mixed_device_depth,
		low_extent,
		&linear_depth,
		&ao,
		[2, 3],
	);
	let mixed_right = run_ambient_occlusion_upscale_fixture(
		&upscale,
		full_extent,
		&mixed_device_depth,
		low_extent,
		&linear_depth,
		&ao,
		[3, 3],
	);
	assert!(
		mixed_left[0] < 0.3 && mixed_right[0] > 0.7,
		"Expected straddling quad to separate foreground and background AO, found mixed_left={mixed_left:?} and mixed_right={mixed_right:?}."
	);
}

/* SSGI */

pub(super) const SSGI_PARAMETERS: &str = "ssgi_parameters";
pub(super) const SSGI_EXTENT: u32 = 32;
/// The uniform diffuse radiance of the previous frame in trace fixtures, as the trace reports it for a hit.
pub(super) const SSGI_LIT_COLOR: [f32; 4] = [2.0, 1.0, 0.5, 1.0];

/// The `CortaoFixture` struct holds the two production CORTAO programs and its two lookup tables as the trace reads
/// them, so a test compiles and builds them once.
pub(super) struct CortaoFixture {
	pub(super) prepass: ExecutableProgram,
	pub(super) trace: ExecutableProgram,
	pub(super) occluders: Texture,
	pub(super) bent_normals: Texture,
}

impl CortaoFixture {
	pub(super) fn new() -> Self {
		use super::super::render_pass::{bent_normal_lookup_table, occluder_lookup_table};

		// The occluder table is 24 by 24 directions by 16 radii, slice after slice in rows.
		let mut occluders = Texture::new_3d(24, 24, 16).expect("the occluder table");
		for (index, blocked) in occluder_lookup_table().into_iter().enumerate() {
			let index = index as u32;
			occluders
				.write_u32_3d([index % 24, index / 24 % 24, index / (24 * 24)], u32::from(blocked))
				.expect("an occluder table texel");
		}
		// The bent normal table holds signed normalized bytes, which a read returns as -1 through 1.
		let bent_normals: Vec<[f32; 4]> = bent_normal_lookup_table()
			.as_chunks::<2>()
			.0
			.iter()
			.map(|texel| [f32::from(texel[0] as i8) / 127.0, f32::from(texel[1] as i8) / 127.0, 0.0, 1.0])
			.collect();
		Self {
			prepass: asset!("cortao-prepass.besl"),
			trace: asset!("cortao.besl"),
			occluders,
			bent_normals: Texture::from_texels(256, 256, &bent_normals),
		}
	}

	/// Packs `linear_depth`, a [`CORTAO_EXTENT`] square image of positive view depths with zero for the sky, with the
	/// production prepass, and returns what the trace reads: the packed image with its levels, and the normals.
	pub(super) fn pack(&self, linear_depth: &[[f32; 4]], seed: u32) -> CortaoPacked {
		let (levels, normals) = run_cortao_prepass(&self.prepass, [CORTAO_EXTENT; 2], linear_depth, seed);
		let mut levels = levels.into_iter();
		let mut packed = levels.next().expect("the packed image's first level");
		for level in levels {
			packed.add_mip(level);
		}
		CortaoPacked {
			packed,
			normals,
			linear_depth: linear_depth.to_vec(),
		}
	}

	/// Runs the production trace at `coordinate` of a packed image with the frame's random word `seed`, and reads what
	/// it wrote there.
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
		let mut output = empty_image(CORTAO_EXTENT, CORTAO_EXTENT);
		let mut bent_normal = empty_image(CORTAO_EXTENT, CORTAO_EXTENT);
		let mut descriptors = program.bindings();
		descriptors.bind_buffer("parameters", &mut parameters);
		// The pass binds the packed image through a point sampler that reads zero past the screen's edges.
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
			view_vector: gtao_fixture_view_vector(
				extent,
				coordinate,
				scene.linear_depth[(coordinate[1] * CORTAO_EXTENT + coordinate[0]) as usize][0],
			),
		}
	}

	/// Returns the visibility the trace finds at `coordinate`, averaged over `frames` random words, as temporal
	/// antialiasing averages the frames of a jittered sink.
	pub(super) fn mean_visibility(
		&mut self,
		scene: &mut CortaoPacked,
		coordinate: [u32; 2],
		settings: super::super::render_pass::CortaoSettings,
		frames: u32,
	) -> f32 {
		let total: f32 = (0..frames)
			.map(|frame| {
				self.trace(scene, coordinate, settings, frame.wrapping_mul(0x9E37_79B9) ^ 0x85EB_CA6B)
					.ao[0]
			})
			.sum();
		total / frames as f32
	}
}

/// The `CortaoPacked` struct holds one depth image as the CORTAO prepass packed it, with the depths it came from.
pub(super) struct CortaoPacked {
	pub(super) packed: Texture,
	pub(super) normals: Texture,
	pub(super) linear_depth: Vec<[f32; 4]>,
}

/// Fills a CORTAO stage's constants as the pass uploads them for the fixture camera over a `width` by `height` image.
pub(super) fn cortao_parameters_buffer(
	program: &ExecutableProgram,
	[width, height]: [u32; 2],
	settings: super::super::render_pass::CortaoSettings,
	seed: u32,
) -> Buffer {
	use super::super::render_pass::cortao_shader_parameters;

	let view = fixture_screen_view(width, height);
	let host = cortao_shader_parameters(view, utils::Extent::rectangle(width, height), settings, seed);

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
		parameters.write(member, value).expect("a CORTAO constant");
	}
	for (index, entry) in host.samples.iter().flatten().enumerate() {
		parameters
			.write(Place::from("samples").at(index), Value::Vec4F(*entry))
			.expect("a CORTAO sample table entry");
	}
	parameters
}

/// Runs the production CORTAO prepass over every pixel of a `width` by `height` image of positive view depths, and
/// returns the five levels of the packed image and the normals it wrote.
pub(super) fn run_cortao_prepass(
	program: &ExecutableProgram,
	[width, height]: [u32; 2],
	linear_depth: &[[f32; 4]],
	seed: u32,
) -> (Vec<Texture>, Texture) {
	let mut view = screen_view_buffer(program, SCREEN_VIEW, width, height);
	let mut parameters = cortao_parameters_buffer(
		program,
		[width, height],
		super::super::render_pass::CortaoSettings::new(true),
		seed,
	);
	let mut depth_pyramid = Texture::from_texels(width, height, linear_depth);
	let mut levels: Vec<Texture> = (0..5)
		.map(|level| empty_image((width >> level).max(1), (height >> level).max(1)))
		.collect();
	let mut normals = empty_image(width, height);
	let mut descriptors = program.bindings();
	descriptors.bind_buffer(SCREEN_VIEW, &mut view);
	descriptors.bind_texture("depth_pyramid", &mut depth_pyramid);
	descriptors.bind_buffer("parameters", &mut parameters);
	for (level, image) in levels.iter_mut().enumerate() {
		descriptors.bind_image(format!("level_{level}").as_str(), image);
	}
	descriptors.bind_image("normal_output", &mut normals);
	for y in 0..height {
		for x in 0..width {
			run_at(program, &mut descriptors, [x, y]);
		}
	}
	(levels, normals)
}

/// Returns a [`CORTAO_EXTENT`] square depth image of a floor and a wall that meet at a right angle, seen from a camera
/// two units from a point on the floor 0.15 units in front of the wall, which the image's center pixel shows.
///
/// The camera stands `elevation` degrees above the floor and 30 degrees to the side of the wall's normal. Whatever the
/// elevation, the center pixel shows the same point of the same scene, so its true occlusion doesn't change.
pub(super) fn cortao_corner_depths(elevation: f32) -> Vec<[f32; 4]> {
	const DISTANCE: f32 = 2.0;
	const WALL: f32 = 0.15;
	let cross = |a: [f32; 3], b: [f32; 3]| {
		[
			a[1] * b[2] - a[2] * b[1],
			a[2] * b[0] - a[0] * b[2],
			a[0] * b[1] - a[1] * b[0],
		]
	};
	let normalize = |v: [f32; 3]| {
		let length = v.iter().map(|axis| axis * axis).sum::<f32>().sqrt();
		v.map(|axis| axis / length)
	};
	// In the scene's own space the floor is the plane y = 0 where x <= WALL, the wall the plane x = WALL where y >= 0,
	// and the point the camera looks at is the origin.
	let (elevation, azimuth) = (elevation.to_radians(), 30.0f32.to_radians());
	let to_camera = [
		-elevation.cos() * azimuth.cos(),
		elevation.sin(),
		-elevation.cos() * azimuth.sin(),
	];
	let camera = to_camera.map(|axis| axis * DISTANCE);
	let forward = to_camera.map(|axis| -axis);
	let right = normalize(cross([0.0, 1.0, 0.0], forward));
	let up = cross(forward, right);

	let [mul_x, mul_y, add_x, add_y] = fixture_pixel_to_ray(CORTAO_EXTENT, CORTAO_EXTENT);
	(0..CORTAO_EXTENT * CORTAO_EXTENT)
		.map(|index| {
			let ray_x = (index % CORTAO_EXTENT) as f32 * mul_x + add_x;
			let ray_y = (index / CORTAO_EXTENT) as f32 * mul_y + add_y;
			// The ray advances one unit along the view axis per unit of its parameter, which is then the view depth.
			let direction: [f32; 3] = std::array::from_fn(|axis| ray_x * right[axis] + ray_y * up[axis] + forward[axis]);
			let at = |depth: f32| -> [f32; 3] { std::array::from_fn(|axis| camera[axis] + depth * direction[axis]) };
			let floor = Some(-camera[1] / direction[1]).filter(|depth| *depth > 0.0 && at(*depth)[0] <= WALL);
			let wall = Some((WALL - camera[0]) / direction[0]).filter(|depth| *depth > 0.0 && at(*depth)[1] >= 0.0);
			let depth = match (floor, wall) {
				(Some(floor), Some(wall)) => floor.min(wall),
				(floor, wall) => floor.or(wall).unwrap_or(0.0),
			};
			[depth, 0.0, 0.0, 1.0]
		})
		.collect()
}

/// Verifies the sky stays fully open with the view vector as its bent normal, and that a plane facing the camera
/// doesn't occlude itself: its samples lie on its own surface, outside the hemisphere above it.
#[test]
pub(super) fn cortao_leaves_the_sky_and_an_open_plane_fully_open() {
	let mut fixture = CortaoFixture::new();
	let settings = super::super::render_pass::CortaoSettings::new(true);

	let mut sky = fixture.pack(&vec![[0.0, 0.0, 0.0, 1.0]; (CORTAO_EXTENT * CORTAO_EXTENT) as usize], 7);
	let background = fixture.trace(&mut sky, [32, 32], settings, 7);
	assert_rgba_close(background.ao, [1.0, 1.0, 1.0, 1.0], 0.00001);
	assert_rgba_close(background.bent_normal, [0.5, 0.5, 0.0, 0.0], 0.00001);

	let mut plane = fixture.pack(&gtao_wall_depths(64), 7);
	let open = fixture.trace(&mut plane, [32, 32], settings, 7);
	let open_bent_normal = open.decoded_bent_normal();
	assert!(
		open.ao[0] > 0.999,
		"Expected an open plane to see its whole hemisphere, found {open:?}. The most likely cause is a sample on the pixel's own surface that passes the hemisphere test."
	);
	// The fixture's view space looks down positive z, so a plane facing the camera has the normal (0, 0, -1). With no
	// ray blocked, the bent normal is the mean of the sixteen rays, a few hundredths off the normal.
	assert!(
		open_bent_normal[0].abs() < 0.07 && open_bent_normal[1].abs() < 0.07 && open_bent_normal[2] < -0.99,
		"Expected an open plane's bent normal to be its normal, found {open_bent_normal:?}."
	);
}

/// Verifies a wall beside a plane occludes it and bends its normal away from the wall.
#[test]
pub(super) fn cortao_occludes_a_plane_beside_a_wall_and_bends_its_normal_away() {
	let mut fixture = CortaoFixture::new();
	let settings = super::super::render_pass::CortaoSettings {
		samples: 16,
		..super::super::render_pass::CortaoSettings::new(true)
	};

	// The wall stands to the right, toward positive screen and view x, four pixels from the pixel read.
	let mut walled = fixture.pack(&gtao_wall_depths(36), 7);
	let visibility = fixture.mean_visibility(&mut walled, [32, 32], settings, 8);
	assert!(
		(0.3..0.95).contains(&visibility),
		"Expected the wall to occlude part of the plane's hemisphere, found a visibility of {visibility}."
	);
	let leans: Vec<[f32; 3]> = (0..8)
		.map(|frame| {
			fixture
				.trace(&mut walled, [32, 32], settings, frame * 977 + 13)
				.decoded_bent_normal()
		})
		.collect();
	let mean_x = leans.iter().map(|normal| normal[0]).sum::<f32>() / leans.len() as f32;
	assert!(
		mean_x < -0.05,
		"Expected the bent normal to lean left, away from the wall, found {leans:?}. The most likely cause is a mirrored axis between CORTAO's view space and the engine's."
	);
}

/// Verifies the property CORTAO claims over horizon searches: a point in a corner gets the occlusion its geometry
/// has, whether the camera looks down on it or along the floor, because the rays spread around the surface normal, not
/// the view vector.
#[test]
pub(super) fn cortao_gives_a_corner_the_same_occlusion_from_two_view_angles() {
	let mut fixture = CortaoFixture::new();
	let settings = super::super::render_pass::CortaoSettings {
		radius: 0.4,
		samples: 16,
		..super::super::render_pass::CortaoSettings::new(true)
	};
	let center = [CORTAO_EXTENT / 2, CORTAO_EXTENT / 2];

	let mut from_above = fixture.pack(&cortao_corner_depths(60.0), 7);
	let mut from_the_side = fixture.pack(&cortao_corner_depths(30.0), 7);
	let above = fixture.mean_visibility(&mut from_above, center, settings, 12);
	let side = fixture.mean_visibility(&mut from_the_side, center, settings, 12);

	// The wall blocks the rays that reach it within the search radius: those whose component toward the wall is at
	// least 0.15 / 0.4. Cosine-weighted rays are uniform over the unit disk, where that is a segment of area
	// acos(0.375) - 0.375 sqrt(1 - 0.375²), 0.267 of the disk.
	let reference = 1.0 - (0.375f32.acos() - 0.375 * (1.0 - 0.375f32 * 0.375).sqrt()) / std::f32::consts::PI;
	assert!(
		(above - reference).abs() < 0.08 && (side - reference).abs() < 0.08,
		"Expected the visibility a ray-traced corner has, {reference}, found {above} from above and {side} from the side."
	);
	assert!(
		(above - side).abs() < 0.1,
		"Expected one occlusion from both cameras, found {above} from above and {side} from the side. The most likely cause is an occluder size or direction that depends on the view."
	);
}

/// Verifies fewer samples change the noise, not the level: a corner's occlusion at 4 samples matches its occlusion at
/// 16 once frames average.
#[test]
pub(super) fn cortao_keeps_its_occlusion_level_across_sample_counts() {
	let mut fixture = CortaoFixture::new();
	let center = [CORTAO_EXTENT / 2, CORTAO_EXTENT / 2];
	let mut corner = fixture.pack(&cortao_corner_depths(60.0), 7);

	let [few, many] = [4, 16].map(|samples| {
		let settings = super::super::render_pass::CortaoSettings {
			radius: 0.4,
			samples,
			..super::super::render_pass::CortaoSettings::new(true)
		};
		fixture.mean_visibility(&mut corner, center, settings, 24)
	});

	assert!(
		(few - many).abs() < 0.1,
		"Expected the same occlusion level at 4 and 16 samples, found {few} and {many}. The most likely cause is a sample weight that doesn't scale occluders with the area each sample stands for."
	);
}

/// Verifies the packed image holds each pixel's depth to one part in eight thousand, and that every texel of a coarser
/// level is one of the four texels under it, so a coarse read returns a real surface instead of a blend of two.
#[test]
pub(super) fn cortao_prepass_packs_depth_and_keeps_one_texel_of_each_block_per_level() {
	const EXTENT: u32 = 16;
	let program = asset!("cortao-prepass.besl");
	// A plane tilted both ways, so every texel holds another depth.
	let linear_depth: Vec<[f32; 4]> = (0..EXTENT * EXTENT)
		.map(|index| {
			[
				2.0 + 0.01 * (index % EXTENT) as f32 + 0.013 * (index / EXTENT) as f32,
				0.0,
				0.0,
				1.0,
			]
		})
		.collect();
	let texel = |level: &Texture, x: u32, y: u32| level.fetch_u32([x, y]).expect("a packed texel");

	let (levels, _) = run_cortao_prepass(&program, [EXTENT, EXTENT], &linear_depth, 0x1234_5678);

	for y in 0..EXTENT {
		for x in 0..EXTENT {
			let depth = linear_depth[(y * EXTENT + x) as usize][0];
			let unpacked = f32::from_bits(texel(&levels[0], x, y));
			assert!(
				(unpacked - depth).abs() < depth / 8000.0,
				"({x}, {y}) holds {unpacked} for {depth}"
			);
		}
	}
	for (level, pair) in levels.windows(2).enumerate() {
		let side = EXTENT >> (level + 1);
		for y in 0..side {
			for x in 0..side {
				let kept = texel(&pair[1], x, y);
				let block = [(0, 0), (1, 0), (0, 1), (1, 1)].map(|(dx, dy)| texel(&pair[0], x * 2 + dx, y * 2 + dy));
				assert!(
					kept != 0 && block.contains(&kept),
					"level {} texel ({x}, {y}) holds {kept:#x}, which isn't one of {block:x?}",
					level + 1
				);
			}
		}
	}

	// Another frame's random word keeps other texels, so over frames a coarse texel stands for its whole block.
	let (other_levels, _) = run_cortao_prepass(&program, [EXTENT, EXTENT], &linear_depth, 0x8765_4321);
	let side = EXTENT / 2;
	let changed = (0..side * side)
		.filter(|index| texel(&levels[1], index % side, index / side) != texel(&other_levels[1], index % side, index / side))
		.count();
	assert!(
		changed > 0,
		"Expected another random word to keep other texels in the first coarser level."
	);
}
