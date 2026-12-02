//! Tests of the reflection light pyramid, which blurs the previous frame's light for reflections wider than a pixel.

use super::*;

/// The lit image's side in the fixtures, so the first mip fills one 8x8 workgroup.
const LIT_SIDE: u32 = 16;

/// A light that changes from texel to texel in every channel, so a filter that drops or misplaces a tap shows.
fn varied_light() -> Vec<[f32; 4]> {
	(0..LIT_SIDE * LIT_SIDE)
		.map(|index| {
			let [x, y] = [(index % LIT_SIDE) as f32, (index / LIT_SIDE) as f32];
			[
				0.1 + x * 0.3 + y * y * 0.05,
				2.0 - y * 0.1 + (x * 0.7).sin(),
				(x * y * 0.11).cos() + 1.5,
				1.0,
			]
		})
		.collect()
}

/// Builds the first mip from `light`, a [`LIT_SIDE`]-wide lit image, and returns it.
fn first_mip(light: &[[f32; 4]]) -> Texture {
	let program = asset!("reflection-light-pyramid.besl");
	let mut source = Texture::from_texels(LIT_SIDE, LIT_SIDE, light);
	let mut level = empty_image(LIT_SIDE / 2, LIT_SIDE / 2);
	let mut descriptors = program.bindings();
	descriptors.bind_texture("source_light", &mut source);
	descriptors.bind_image("level", &mut level);
	run_workgroup_containing::<64>(&program, descriptors, 8, [0, 0]);
	level
}

/// Builds a later mip from `source`, a `width`-by-`height` mip above it, and returns it.
fn later_mip(source: &[[f32; 4]], width: u32, height: u32) -> Texture {
	let program = asset!("reflection-light-pyramid-level.besl");
	let mut source = Texture::from_texels(width, height, source);
	let mut level_a = empty_image((width / 2).max(1), (height / 2).max(1));
	let mut level_b = empty_image((width / 4).max(1), (height / 4).max(1));
	let mut push_constant = program.push_constant_buffer();
	push_constant
		.write("write_second", Value::U32(0))
		.expect("reflection light pyramid level push constant");
	let mut descriptors = program.bindings();
	descriptors.bind_image("source_level", &mut source);
	descriptors.bind_image("level_a", &mut level_a);
	descriptors.bind_image("level_b", &mut level_b);
	descriptors.bind_push_constant(&mut push_constant);
	run_workgroup_containing::<256>(&program, descriptors, 16, [0, 0]);
	level_a
}

/// Builds two consecutive later mips in one fused dispatch from `source`, a `width`-by-`height` mip above them.
fn fused_two_mips(source: &[[f32; 4]], width: u32, height: u32) -> (Texture, Texture) {
	let program = asset!("reflection-light-pyramid-level.besl");
	let a_width = (width / 2).max(1);
	let a_height = (height / 2).max(1);
	let b_width = (a_width / 2).max(1);
	let b_height = (a_height / 2).max(1);
	let mut source = Texture::from_texels(width, height, source);
	let mut level_a = empty_image(a_width, a_height);
	let mut level_b = empty_image(b_width, b_height);
	let mut push_constant = program.push_constant_buffer();
	push_constant
		.write("write_second", Value::U32(1))
		.expect("reflection light pyramid level push constant");
	let groups_x = a_width.div_ceil(16);
	let groups_y = a_height.div_ceil(16);
	for gy in 0..groups_y {
		for gx in 0..groups_x {
			let mut descriptors = program.bindings();
			descriptors.bind_image("source_level", &mut source);
			descriptors.bind_image("level_a", &mut level_a);
			descriptors.bind_image("level_b", &mut level_b);
			descriptors.bind_push_constant(&mut push_constant);
			run_workgroup_containing::<256>(&program, descriptors, 16, [gx * 16, gy * 16]);
		}
	}
	(level_a, level_b)
}

/// Verifies the first mip keeps a uniform light as it is, and spreads one bright texel by Jimenez's weights: a texel
/// under both the center tap and an inner block gives the texel above it a sixteenth of its light.
#[test]
pub(super) fn reflection_light_pyramid_keeps_uniform_light_and_spreads_a_texel_by_the_13_tap_weights() {
	let uniform = first_mip(&vec![[0.25, 0.5, 4.0, 1.0]; (LIT_SIDE * LIT_SIDE) as usize]);
	for y in 0..LIT_SIDE / 2 {
		for x in 0..LIT_SIDE / 2 {
			assert_rgba_close(rgba(&uniform, [x, y]), [0.25, 0.5, 4.0, 1.0], 1e-5);
		}
	}

	let mut lone = vec![[0.0, 0.0, 0.0, 1.0]; (LIT_SIDE * LIT_SIDE) as usize];
	lone[(7 * LIT_SIDE + 7) as usize] = [16.0, 32.0, 64.0, 1.0];
	assert_rgba_close(rgba(&first_mip(&lone), [3, 3]), [1.0, 2.0, 4.0, 1.0], 1e-5);
}

/// Verifies every later mip filters the mip above it as the first mip filters the lit image, edges included,
/// though it loads texels through workgroup shared memory in f16 where the first mip reads bilinear taps.
#[test]
pub(super) fn reflection_light_pyramid_levels_filter_as_the_first_mip_does() {
	let light = varied_light();
	let (first, later) = (first_mip(&light), later_mip(&light, LIT_SIDE, LIT_SIDE));
	for y in 0..LIT_SIDE / 2 {
		for x in 0..LIT_SIDE / 2 {
			assert_rgba_close(rgba(&later, [x, y]), rgba(&first, [x, y]), 2e-2);
		}
	}
}

/// Verifies fused two-mip downsampling (`write_second = 1`) matches two sequential single-mip passes on both
/// power-of-two and odd-dimensioned inputs, including workgroup and image boundaries.
#[test]
pub(super) fn reflection_light_pyramid_fused_two_mips_matches_sequential_passes() {
	for [width, height] in [[32u32, 32u32], [20, 11]] {
		let source: Vec<[f32; 4]> = (0..width * height)
			.map(|index| {
				let [x, y] = [(index % width) as f32, (index / width) as f32];
				[
					0.1 + x * 0.15 + y * 0.07,
					1.5 + (x * 0.4).sin() - y * 0.05,
					1.2 + (x * y * 0.09).cos(),
					1.0,
				]
			})
			.collect();
		let (fused_a, fused_b) = fused_two_mips(&source, width, height);

		let a_width = width / 2;
		let a_height = height / 2;
		let seq_a = later_mip(&source, width, height);
		let seq_a_texels: Vec<[f32; 4]> = (0..a_width * a_height)
			.map(|index| rgba(&seq_a, [index % a_width, index / a_width]))
			.collect();
		let seq_b = later_mip(&seq_a_texels, a_width, a_height);

		for y in 0..a_height {
			for x in 0..a_width {
				assert_rgba_close(rgba(&fused_a, [x, y]), rgba(&seq_a, [x, y]), 1e-3);
			}
		}
		for y in 0..a_height / 2 {
			for x in 0..a_width / 2 {
				assert_rgba_close(rgba(&fused_b, [x, y]), rgba(&seq_b, [x, y]), 2e-2);
			}
		}
	}
}
