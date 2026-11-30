//! Tests of the min depth pyramid's level pass, which reduces each mip past the first pass's from the mip above it.

use super::*;

/// Runs the level pass over one 8x8 workgroup, reducing `source`, `source_width` texels wide, into `level`, and
/// returns `level`. `edges_only` rewrites only the level's last column and row.
fn reduce(source: &[f32], source_width: u32, mut level: Texture, edges_only: bool) -> Texture {
	let program = asset!("depth-pyramid-level.besl");
	let texels: Vec<[f32; 4]> = source.iter().map(|&depth| [depth, 0.0, 0.0, 1.0]).collect();
	let mut source = Texture::from_texels(source_width, source.len() as u32 / source_width, &texels);
	let mut push_constant = program.push_constant_buffer();
	push_constant
		.write("edges_only", Value::U32(edges_only as u32))
		.expect("depth pyramid level push constant");
	let mut descriptors = program.bindings();
	descriptors.bind_image("source_level", &mut source);
	descriptors.bind_image("level", &mut level);
	descriptors.bind_push_constant(&mut push_constant);
	run_workgroup_containing::<64>(&program, descriptors, 8, [0, 0]);
	level
}

/// Verifies a texel keeps the nearest nonzero depth of its 2x2 block, and the last texel of each side also that of the
/// column and row an odd side leaves over, so no depth of the mip above escapes the mip: a 5x3 mip reduces to 2x1.
#[test]
pub(super) fn depth_pyramid_level_keeps_the_nearest_depth_of_every_texel_above_odd_sides_included() {
	#[rustfmt::skip]
	let source = [
		9.0, 8.0, 7.0, 6.0, 5.0,
		0.0, 4.0, 6.0, 7.0, 8.0,
		3.0, 9.0, 9.0, 9.0, 2.0,
	];
	let level = reduce(&source, 5, empty_image(2, 1), false);
	// The first texel's block is columns 0-1 and, on the only row, rows 0-2: the 3 of the leftover row is nearest.
	assert_eq!(rgba(&level, [0, 0])[0], 3.0);
	// The last texel takes columns 2-4, the leftover column too, and rows 0-2: the 2 in the leftover corner.
	assert_eq!(rgba(&level, [1, 0])[0], 2.0);

	// Zero is the sky, which every texel skips unless its whole footprint is sky.
	let sky = reduce(&[0.0, 0.0, 0.0, 4.0], 2, empty_image(1, 1), false);
	assert_eq!(rgba(&sky, [0, 0])[0], 4.0);
	let all_sky = reduce(&[0.0; 4], 2, empty_image(1, 1), false);
	assert_eq!(rgba(&all_sky, [0, 0])[0], 0.0);
}

/// Verifies the edges pass rewrites a mip's last column and row from the mip above, leftovers included, and leaves
/// every other texel as the first pass wrote it.
#[test]
pub(super) fn depth_pyramid_level_edges_rewrite_only_the_last_column_and_row() {
	const SIDE: u32 = 7;
	// Depth grows with x and y, so a texel's nearest depth is its footprint's first texel's.
	let source: Vec<f32> = (0..SIDE * SIDE)
		.map(|index| 1.0 + (index % SIDE + index / SIDE) as f32)
		.collect();
	let written = Texture::from_texels(3, 3, &[[99.0, 0.0, 0.0, 1.0]; 9]);
	let level = reduce(&source, SIDE, written, true);
	for y in 0..3 {
		for x in 0..3 {
			let expected = if x == 2 || y == 2 {
				1.0 + (2 * x + 2 * y) as f32
			} else {
				99.0
			};
			assert_eq!(rgba(&level, [x, y])[0], expected, "texel {x}, {y}");
		}
	}
}
