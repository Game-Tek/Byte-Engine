//! Tests of screen queries and the backdrop copy.

use super::*;

/// Runs one screen query read, `name`, over a 4 × 4 visibility buffer where texel `lane` holds `instance(lane)`, for
/// `points`, starting from `previous` in the instances it writes, and returns those instances.
pub(super) fn run_screen_query(
	name: &str,
	instance: impl Fn(usize) -> u32,
	points: &[[u32; 2]],
	previous: [u32; 16],
) -> Vec<u32> {
	let program = match name {
		"screen-query" => asset!("screen-query.besl"),
		_ => asset!("screen-query-blended.besl"),
	};
	let mut point_buffer = program.buffer("points");
	for index in 0..16 {
		let point = points.get(index).copied().unwrap_or([u32::MAX; 2]);
		point_buffer.write(index, Value::Vec2U(point)).expect("screen query point");
	}
	let mut instances = program.buffer("instances");
	for (index, value) in previous.into_iter().enumerate() {
		instances.write(index, Value::U32(value)).expect("previous instance");
	}
	let mut texture = visibility_texture(4, instance);
	// The fixture's instances reach 115, so the work items name that many.
	let mut work = identity_work(&program, 128);
	let mut descriptors = program.bindings();
	descriptors.bind_buffer("points", &mut point_buffer);
	descriptors.bind_buffer("instances", &mut instances);
	descriptors.bind_buffer(MESH_DISPATCH_WORK, &mut work);
	descriptors.bind_image(VISIBILITY, &mut texture);
	for lane in 0..16 {
		program
			.run_lane(
				&mut descriptors,
				&config(),
				Lane {
					thread_idx: lane,
					..Lane::default()
				},
			)
			.expect("screen query lane");
	}
	(0..16)
		.map(|index| instances.read_as::<u32>(index).expect("instance"))
		.collect()
}

/// Verifies the opaque read finds the instance at each queried pixel, and none for a point outside the buffer or an
/// unused entry.
#[test]
pub(super) fn screen_query_reads_the_instance_at_each_point() {
	let instances = run_screen_query(
		"screen-query",
		|lane| if lane == 6 { u32::MAX } else { lane as u32 + 100 },
		&[[1, 0], [2, 1], [3, 3], [4, 0]],
		[7; 16],
	);

	assert_eq!(&instances[..4], &[101, u32::MAX, 115, u32::MAX]);
	assert!(instances[4..].iter().all(|&instance| instance == u32::MAX));
}

/// Verifies the blended read replaces an opaque instance only where the transparent layer drew a surface.
#[test]
pub(super) fn screen_query_blended_read_keeps_the_opaque_instance_where_nothing_blended_was_drawn() {
	let mut previous = [u32::MAX; 16];
	previous[0] = 40;
	previous[1] = 41;
	let instances = run_screen_query(
		"screen-query-blended",
		|lane| if lane == 0 { 9 } else { u32::MAX },
		&[[0, 0], [1, 0]],
		previous,
	);

	assert_eq!(&instances[..2], &[9, 41]);
}

/// Verifies the half-resolution backdrop holds, at each texel, the mean of the 2 x 2 pixels of the opaque scene's light
/// it covers, which blended materials read behind them.
#[test]
pub(super) fn backdrop_averages_each_block_of_light() {
	let program = asset!("backdrop.besl");
	// Two 2 x 2 blocks, side by side, with different light in each pixel.
	let lit = [
		[0.25, 0.5, 2.0, 1.0],
		[4.0, 3.0, 1.0, 1.0],
		[1.0, 1.0, 1.0, 1.0],
		[0.0, 0.0, 0.0, 1.0],
		[0.75, 1.5, 0.0, 1.0],
		[0.0, 1.0, 3.0, 1.0],
		[3.0, 3.0, 3.0, 1.0],
		[8.0, 0.0, 4.0, 1.0],
	];

	let mut source_lit = Texture::from_texels(4, 2, &lit);
	let mut color = empty_image(2, 1);
	let mut push_constant = program.push_constant_buffer();
	push_constant.write("origin_x", Value::U32(0)).expect("origin_x");
	push_constant.write("origin_y", Value::U32(0)).expect("origin_y");
	push_constant.write("extent_x", Value::U32(2)).expect("extent_x");
	push_constant.write("extent_y", Value::U32(1)).expect("extent_y");
	let mut descriptors = program.bindings();
	descriptors.bind_texture("source_lit", &mut source_lit);
	descriptors.bind_image("color", &mut color);
	descriptors.bind_push_constant(&mut push_constant);
	for pixel in [[0, 0], [1, 0]] {
		run_at(&program, &mut descriptors, pixel);
	}

	for x in 0..2usize {
		let block = [lit[2 * x], lit[2 * x + 1], lit[4 + 2 * x], lit[4 + 2 * x + 1]];
		let mean = std::array::from_fn(|channel| block.iter().map(|texel| texel[channel]).sum::<f32>() / 4.0);
		assert_rgba_close(rgba(&color, [x as u32, 0]), mean, 0.00001);
	}
}

/// Verifies a clipped backdrop dispatch offsets into the destination image and writes only texels inside its rectangle.
#[test]
pub(super) fn backdrop_copies_only_clipped_rect() {
	let program = asset!("backdrop.besl");
	let lit = [
		[1.0, 0.0, 0.0, 1.0],
		[1.0, 0.0, 0.0, 1.0],
		[0.0, 2.0, 0.0, 1.0],
		[0.0, 2.0, 0.0, 1.0],
		[1.0, 0.0, 0.0, 1.0],
		[1.0, 0.0, 0.0, 1.0],
		[0.0, 2.0, 0.0, 1.0],
		[0.0, 2.0, 0.0, 1.0],
	];

	let mut source_lit = Texture::from_texels(4, 2, &lit);
	let mut color = empty_image(2, 1);
	let mut push_constant = program.push_constant_buffer();
	push_constant.write("origin_x", Value::U32(1)).expect("origin_x");
	push_constant.write("origin_y", Value::U32(0)).expect("origin_y");
	push_constant.write("extent_x", Value::U32(1)).expect("extent_x");
	push_constant.write("extent_y", Value::U32(1)).expect("extent_y");
	let mut descriptors = program.bindings();
	descriptors.bind_texture("source_lit", &mut source_lit);
	descriptors.bind_image("color", &mut color);
	descriptors.bind_push_constant(&mut push_constant);
	for pixel in [[0, 0], [1, 0]] {
		run_at(&program, &mut descriptors, pixel);
	}

	// Texel (0, 0) lies outside the clipped rect and stays untouched; texel (1, 0) receives the right 2x2 block.
	assert_rgba_close(rgba(&color, [0, 0]), [0.0, 0.0, 0.0, 0.0], 0.00001);
	assert_rgba_close(rgba(&color, [1, 0]), [0.0, 2.0, 0.0, 1.0], 0.00001);
}
