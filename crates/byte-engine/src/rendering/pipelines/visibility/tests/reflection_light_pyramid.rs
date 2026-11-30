//! Tests of the reflection light pyramid, which blurs the previous frame's light for reflections wider than a pixel.

use super::*;

/// The lit image's side in the fixtures, so the first mip fills one 8x8 workgroup.
const LIT_SIDE: u32 = 16;

/// A light that changes from texel to texel in every channel, so a filter that drops or misplaces a tap shows.
fn varied_light() -> Vec<[f32; 4]> {
	(0..LIT_SIDE * LIT_SIDE)
		.map(|index| {
			let [x, y] = [(index % LIT_SIDE) as f32, (index / LIT_SIDE) as f32];
			[0.1 + x * 0.3 + y * y * 0.05, 2.0 - y * 0.1 + (x * 0.7).sin(), (x * y * 0.11).cos() + 1.5, 1.0]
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

/// Builds a later mip from `source`, a [`LIT_SIDE`]-wide mip above it, and returns it.
fn later_mip(source: &[[f32; 4]]) -> Texture {
	let program = asset!("reflection-light-pyramid-level.besl");
	let mut source = Texture::from_texels(LIT_SIDE, LIT_SIDE, source);
	let mut level = empty_image(LIT_SIDE / 2, LIT_SIDE / 2);
	let mut descriptors = program.bindings();
	descriptors.bind_image("source_level", &mut source);
	descriptors.bind_image("level", &mut level);
	run_workgroup_containing::<64>(&program, descriptors, 8, [0, 0]);
	level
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

/// Verifies every later mip filters the mip above it exactly as the first mip filters the lit image, edges included,
/// though it loads texels where the first mip reads bilinear taps.
#[test]
pub(super) fn reflection_light_pyramid_levels_filter_as_the_first_mip_does() {
	let light = varied_light();
	let (first, later) = (first_mip(&light), later_mip(&light));
	for y in 0..LIT_SIDE / 2 {
		for x in 0..LIT_SIDE / 2 {
			assert_rgba_close(rgba(&later, [x, y]), rgba(&first, [x, y]), 1e-4);
		}
	}
}
