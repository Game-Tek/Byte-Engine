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

/// Verifies the single-pass `depth-pyramid-tail.besl` patches odd-edge leftovers of `source_level` from `edge_source`
/// and reduces all remaining mips down to 1x1 in one 16x16 workgroup, matching repeated `nearest_nonzero` reductions.
#[test]
pub(super) fn depth_pyramid_tail_reduces_full_tail_and_patches_source_edges_in_one_pass() {
	let program = asset!("depth-pyramid-tail.besl");
	let nearest = |a: f32, b: f32| match (a == 0.0, b == 0.0) {
		(true, _) => b,
		(_, true) => a,
		_ => a.min(b),
	};
	let reduce_cpu = |src: &[f32], sw: u32, sh: u32| -> (Vec<f32>, u32, u32) {
		let (dw, dh) = ((sw / 2).max(1), (sh / 2).max(1));
		let mut out = vec![0.0f32; (dw * dh) as usize];
		for y in 0..dh {
			for x in 0..dw {
				let fx = x * 2;
				let fy = y * 2;
				let lx = if x + 1 == dw { sw - 1 } else { fx + 1 };
				let ly = if y + 1 == dh { sh - 1 } else { fy + 1 };
				let mut d = 0.0f32;
				for sy in fy..=ly {
					for sx in fx..=lx {
						d = nearest(d, src[(sy * sw + sx) as usize]);
					}
				}
				out[(y * dw + x) as usize] = d;
			}
		}
		(out, dw, dh)
	};

	// Edge source 20x11 (odd height) -> source_level 10x5 -> tail mips 5x2, 2x1, 1x1 (3 tail levels).
	let (ew, eh) = (20u32, 11u32);
	let edge_src: Vec<f32> = (0..ew * eh)
		.map(|i| if i % 7 == 0 { 0.0 } else { 1.0 + ((i * 13) % 41) as f32 })
		.collect();
	let (expected_src, sw, sh) = reduce_cpu(&edge_src, ew, eh);
	// Corrupt the last row of source_level to verify `fix_source_edges` recomputes and writes it back from edge_source.
	let mut initial_src = expected_src.clone();
	for x in 0..sw {
		initial_src[((sh - 1) * sw + x) as usize] = 999.0;
	}

	let to_tex = |data: &[f32], w: u32, h: u32| {
		let texels: Vec<[f32; 4]> = data.iter().map(|&d| [d, 0.0, 0.0, 1.0]).collect();
		Texture::from_texels(w, h, &texels)
	};
	let mut edge_tex = to_tex(&edge_src, ew, eh);
	let mut src_tex = to_tex(&initial_src, sw, sh);
	let mut tail_texs = [
		empty_image(5, 2),
		empty_image(2, 1),
		empty_image(1, 1),
		empty_image(1, 1),
		empty_image(1, 1),
		empty_image(1, 1),
		empty_image(1, 1),
		empty_image(1, 1),
	];

	let mut push_constant = program.push_constant_buffer();
	push_constant.write("tail_levels", Value::U32(3)).expect("tail_levels");
	push_constant
		.write("fix_source_edges", Value::U32(1))
		.expect("fix_source_edges");
	let mut descriptors = program.bindings();
	descriptors.bind_image("edge_source", &mut edge_tex);
	descriptors.bind_image("source_level", &mut src_tex);
	for (i, tex) in tail_texs.iter_mut().enumerate() {
		descriptors.bind_image(format!("level_{i}").as_str(), tex);
	}
	descriptors.bind_push_constant(&mut push_constant);
	run_workgroup_containing::<256>(&program, descriptors, 16, [0, 0]);

	// Source level's corrupted last row must be repaired to match `expected_src`.
	for y in 0..sh {
		for x in 0..sw {
			assert_eq!(rgba(&src_tex, [x, y])[0], expected_src[(y * sw + x) as usize]);
		}
	}
	// Each tail mip must match CPU reduction down to 1x1.
	let mut cur = expected_src;
	let (mut cw, mut ch) = (sw, sh);
	for (level, tex) in tail_texs.iter().take(3).enumerate() {
		let (next, nw, nh) = reduce_cpu(&cur, cw, ch);
		for y in 0..nh {
			for x in 0..nw {
				assert_eq!(
					rgba(tex, [x, y])[0],
					next[(y * nw + x) as usize],
					"tail level {level} at ({x}, {y})"
				);
			}
		}
		cur = next;
		cw = nw;
		ch = nh;
	}
}
