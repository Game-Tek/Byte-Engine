//! Tests of the mask of marked instances, which `marked.besl` makes from a draw with one sample per pixel.

use super::*;

/// The side of the test masks, in pixels: whole workgroups.
const SIDE: u32 = 48;
/// The ID of a pixel nothing marked covers, which `scene_records.besl` spells `VISIBILITY_EMPTY`.
const EMPTY: u32 = u32::MAX;

/// Makes the mask of a marked surface at reversed depth `marked_depth` that covers the pixels whose centers are
/// `inside`, in front of or behind a scene of uniform `scene_depth`.
fn mask(inside: impl Fn(f32, f32) -> bool, marked_depth: f32, scene_depth: f32) -> Texture {
	let program = asset!("marked.besl");
	let mut ids = empty_image(SIDE, SIDE);
	let mut depth = empty_image(SIDE, SIDE);
	for y in 0..SIDE {
		for x in 0..SIDE {
			let covered = inside(x as f32 + 0.5, y as f32 + 0.5);
			ids.write_u32([x, y], if covered { 1 } else { EMPTY }).expect("marked ID");
			depth
				.write([x, y], [if covered { marked_depth } else { 0.0 }, 0.0, 0.0, 1.0])
				.expect("marked depth");
		}
	}
	// The scene is drawn at half the resolution.
	let scene_texels = [[scene_depth, 0.0, 0.0, 1.0]; (SIDE / 2 * SIDE / 2) as usize];
	let mut scene_depth = Texture::from_texels(SIDE / 2, SIDE / 2, &scene_texels);
	let mut mask = empty_image(SIDE, SIDE);
	for tile in 0..(SIDE / 8) * (SIDE / 8) {
		let mut descriptors = program.bindings();
		descriptors.bind_image("ids", &mut ids);
		descriptors.bind_texture("depth", &mut depth);
		descriptors.bind_texture("scene_depth", &mut scene_depth);
		descriptors.bind_image("mask", &mut mask);
		run_workgroup_containing::<64>(&program, descriptors, 8, [tile % (SIDE / 8) * 8, tile / (SIDE / 8) * 8]);
	}
	mask
}

/// Verifies the coverage follows a sloped edge instead of its steps: each column holds as much of the surface as the
/// edge leaves in it, which a mask of whole pixels misses by up to half a pixel.
#[test]
fn coverage_follows_slopes_without_steps() {
	for run in [1.0_f32, 2.5, 4.0, 7.0, 12.0] {
		let edge = |x: f32| 14.3 + x / run * 0.6;
		let mask = mask(|x, y| y < edge(x), 0.5, 0.1);
		// The runs that leave the image have no end to tell their slope by.
		let worst = (16..SIDE - 16)
			.map(|x| {
				let covered: f32 = (0..SIDE).map(|y| rgba(&mask, [x, y])[0]).sum();
				(covered - edge(x as f32 + 0.5)).abs()
			})
			.fold(0.0, f32::max);
		assert!(worst < 0.3, "An edge that rises once in {run} pixels is {worst} pixels off.");
	}
}

/// Verifies straight edges and square corners stay exactly where they are.
#[test]
fn coverage_keeps_square_silhouettes_sharp() {
	let inside = |x: f32, y: f32| x < 20.0 && y > 9.0;
	let mask = mask(inside, 0.5, 0.1);
	for y in 0..SIDE {
		for x in 0..SIDE {
			let expected = f32::from(u8::from(inside(x as f32 + 0.5, y as f32 + 0.5)));
			assert_eq!(rgba(&mask, [x, y])[0], expected, "pixel {x}, {y}");
		}
	}
}

/// Verifies a crack one pixel wide doesn't open the mask, which an outline would draw a dot in.
#[test]
fn cracks_are_covered() {
	let crack = |x: f32, y: f32| (x as u32 == 20 && y < 30.0) || (x as u32 == 9 && y as u32 == 40);
	let mask = mask(|x, y| !crack(x, y), 0.5, 0.1);
	for y in 0..SIDE {
		for x in 0..SIDE {
			assert_eq!(rgba(&mask, [x, y])[0], 1.0, "pixel {x}, {y}");
		}
	}
}

/// Verifies the mask says which marked parts the scene hides, and counts a surface at the scene's own depth as shown.
#[test]
fn mask_tells_hidden_parts_apart() {
	let surface = |x: f32, _: f32| x < 20.0;
	for (marked_depth, shown) in [(0.5, 1.0), (0.3, 1.0), (0.1, 0.0)] {
		let mask = mask(surface, marked_depth, 0.3);
		assert_eq!(rgba(&mask, [4, 4])[..2], [1.0, shown], "marked at {marked_depth}");
	}
}

/// Verifies every pixel of a block says whether the marked instances reach the block, so readers can skip it.
#[test]
fn mask_flags_the_blocks_it_touches() {
	let mask = mask(|x, y| (17.0..19.0).contains(&x) && (17.0..19.0).contains(&y), 0.5, 0.1);
	for y in 0..SIDE {
		for x in 0..SIDE {
			let touched = x / 8 == 2 && y / 8 == 2;
			assert_eq!(rgba(&mask, [x, y])[2], f32::from(u8::from(touched)), "pixel {x}, {y}");
		}
	}
}
