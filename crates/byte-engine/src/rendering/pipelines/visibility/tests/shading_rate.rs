//! The variable rate shading contract: the rate the `shading-rate` stage picks for a tile, by Yang et al.'s rule, and
//! the pixels `shading-rate-fill` completes from their block's anchor. See the variable rate shading section of the
//! rendering reference.

use besl::vm::{ExecutableProgram, Place, Texture, Value};

use super::task_culling::IDENTITY_AFFINE_MATRIX;
use super::*;

/// The `RateCase` struct describes one tile the rate stage rates: the previous frame's light at each pixel, and the
/// constants that differ between cases.
struct RateCase {
	light: fn(u32, u32) -> f32,
	surface: bool,
	history: bool,
	sensitivity: f32,
	/// The circle of confusion, in render pixels, at every depth, or `None` without a pass that blurs by the lens.
	lens_blur: Option<f32>,
	/// How far the surface moved right since the previous frame, in render pixels.
	motion: f32,
	/// The shutter fraction and longest blur, end to end, of the pass that blurs by motion; a fraction of 0 is no pass.
	motion_blur: [f32; 2],
}

impl Default for RateCase {
	fn default() -> Self {
		Self {
			light: |_, _| 0.5,
			surface: true,
			history: true,
			sensitivity: 0.15,
			lens_blur: None,
			motion: 0.0,
			motion_blur: [0.0, 0.0],
		}
	}
}

/// Runs the rate stage over one 8 x 8 tile in which instance 0, at the identity transform, covers every pixel at depth
/// 0.5, and returns the tile's texel. Both frames see through the identity transform, so nothing is disoccluded; the
/// case's motion comes in through the jitter, which motion leaves out.
fn rate_of(case: RateCase) -> u32 {
	let program = asset!("shading-rate.besl");
	let mut parameters = program.buffer("shading_rate_parameters");
	let identity = Value::Mat4F([1.0, 0.0, 0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0, 0.0, 1.0]);
	for (member, value) in [
		("world_from_clip", identity.clone()),
		("previous_view_projection", identity),
		("jitter", Value::Vec2F([-case.motion, 0.0])),
		// Linear depth 1 / (d + 0) is 2 at the previous depth of 0.5, above the 1 the identity transform gives the point.
		("previous_depth_unproject", Value::Vec2F([1.0, 0.0])),
		("circle_of_confusion", Value::Vec2F([case.lens_blur.unwrap_or(0.0), 0.0])),
		("lens_blur_bounds", Value::Vec2F([0.0, 64.0])),
		("motion_blur", Value::Vec2F(case.motion_blur)),
		("sensitivity", Value::F32(case.sensitivity)),
		("environment_luminance", Value::F32(0.05)),
		("exposure_ratio", Value::F32(1.0)),
		("history_valid", Value::U32(case.history as u32)),
		("previous_transforms_valid", Value::U32(0)),
		("lens_blur", Value::U32(case.lens_blur.is_some() as u32)),
		("frame", Value::U32(0)),
		("copies_motion", Value::U32(0)),
	] {
		parameters.write(member, value).expect("shading rate parameters");
	}
	let mut mesh_instances = program.array_buffer(MESH_INSTANCES, 1);
	mesh_instances
		.write(Place::from(0).member("model"), Value::Mat4x3F(IDENTITY_AFFINE_MATRIX))
		.expect("instance model");
	let mut work = identity_work(&program, 1);
	let mut previous_clip_transforms = program.array_buffer("previous_clip_transforms", 1);
	let id = if case.surface { instance_visibility(0) } else { u32::MAX };
	let mut visibility = Texture::new(8, 8).unwrap();
	let mut depth = Texture::new(8, 8).unwrap();
	let mut previous_depth = Texture::new(8, 8).unwrap();
	let mut previous_lit = Texture::new(8, 8).unwrap();
	for y in 0..8 {
		for x in 0..8 {
			visibility.write_u32([x, y], id).unwrap();
			depth.write([x, y], [0.5, 0.0, 0.0, 0.0]).unwrap();
			previous_depth.write([x, y], [0.5, 0.0, 0.0, 0.0]).unwrap();
			let light = (case.light)(x, y);
			previous_lit.write([x, y], [light, light, light, 1.0]).unwrap();
		}
	}
	let mut rates = Texture::new(1, 1).unwrap();
	rates.write_u32([0, 0], u32::MAX).unwrap();
	let mut descriptors = program.bindings();
	descriptors.bind_buffer("shading_rate_parameters", &mut parameters);
	descriptors.bind_buffer(MESH_INSTANCES, &mut mesh_instances);
	descriptors.bind_buffer(MESH_DISPATCH_WORK, &mut work);
	descriptors.bind_buffer("previous_clip_transforms", &mut previous_clip_transforms);
	descriptors.bind_image(VISIBILITY, &mut visibility);
	descriptors.bind_image("rates", &mut rates);
	descriptors.bind_texture("depth", &mut depth);
	descriptors.bind_texture("previous_depth", &mut previous_depth);
	descriptors.bind_texture("previous_lit", &mut previous_lit);
	run_workgroup_containing::<64>(&program, descriptors, 8, [0, 0]);
	rates.fetch_u32([0, 0]).unwrap()
}

/// Quarter rate horizontally and half rate vertically, anchored at each block's corner: a tile never takes quarter
/// rate on both axes.
const QUARTER_BY_HALF: u32 = 2 | (1 << 2);

/// A checkerboard of black and white pixels, whose error along both axes is far above the threshold.
fn checkerboard(x: u32, y: u32) -> f32 {
	((x + y) % 2) as f32
}

#[test]
fn a_flat_tile_shades_at_quarter_by_half_rate() {
	assert_eq!(rate_of(RateCase::default()), QUARTER_BY_HALF);
}

#[test]
fn a_tile_of_contrast_shades_at_full_rate() {
	assert_eq!(
		rate_of(RateCase {
			light: checkerboard,
			..RateCase::default()
		}),
		0
	);
}

/// Yang et al.'s rule coarsens along the axis with less error: stripes that change along x keep full rate along x, and
/// are flat along y.
#[test]
fn a_tile_shades_each_axis_by_its_own_error() {
	assert_eq!(
		rate_of(RateCase {
			light: |x, _| (x % 2) as f32,
			..RateCase::default()
		}),
		2 << 2
	);
}

/// A blur 20 render pixels wide hides the checkerboard, as motion blur of that length would.
#[test]
fn a_tile_the_lens_blurs_shades_coarser() {
	assert_eq!(
		rate_of(RateCase {
			light: checkerboard,
			lens_blur: Some(20.0),
			..RateCase::default()
		}),
		QUARTER_BY_HALF
	);
}

/// Motion alone hides nothing: the eye can follow a moving surface, so it shades as if it stood still.
#[test]
fn a_moving_tile_keeps_its_rate_without_motion_blur() {
	assert_eq!(
		rate_of(RateCase {
			light: checkerboard,
			motion: 20.0,
			..RateCase::default()
		}),
		0
	);
}

/// A pass that smears the motion over the whole frame hides the checkerboard along the motion, and only along it.
#[test]
fn a_tile_motion_blur_smears_shades_coarser_along_the_motion() {
	assert_eq!(
		rate_of(RateCase {
			light: checkerboard,
			motion: 20.0,
			motion_blur: [1.0, 64.0],
			..RateCase::default()
		}),
		2
	);
}

/// The smear is no longer than the pass's longest blur, and half a pixel of blur hides no checkerboard.
#[test]
fn a_tile_shades_by_no_more_than_the_longest_motion_blur() {
	assert_eq!(
		rate_of(RateCase {
			light: checkerboard,
			motion: 20.0,
			motion_blur: [1.0, 0.5],
			..RateCase::default()
		}),
		0
	);
}

#[test]
fn a_tile_shades_at_full_rate_without_history_surfaces_or_sensitivity() {
	for case in [
		RateCase {
			history: false,
			..RateCase::default()
		},
		RateCase {
			surface: false,
			..RateCase::default()
		},
		RateCase {
			sensitivity: 0.0,
			..RateCase::default()
		},
	] {
		assert_eq!(rate_of(case), 0);
	}
}

/// Compiles the fill as a project with variable rate shading and without SSGI or subsurface scattering bakes it.
fn fill_program() -> ExecutableProgram {
	sun_shadows::baked_asset(
		&crate::rendering::shaders::shader_vm_test::asset_source("visibility/shading-rate-fill.besl"),
		super::super::VisibilityFeatures {
			shading_rate: true,
			ssgi: false,
			subsurface: false,
			..Default::default()
		},
	)
}

/// The light material evaluation left at a pixel in the fill fixture, unique to the pixel.
fn shaded_light(x: u32, y: u32) -> [f32; 4] {
	[x as f32, y as f32, 0.0, 1.0]
}

/// In a tile at 2 x 2 whose left five columns show instance 0 and the rest instance 1, every pixel takes its anchor's
/// light only where the anchor shows its own triangle.
#[test]
fn the_fill_copies_each_anchor_within_its_triangle() {
	let program = fill_program();
	let mut parameters = program.buffer("shading_rate_parameters");
	parameters.write("copies_motion", Value::U32(1)).expect("fill parameters");
	let instance = |x: u32| u32::from(x >= 5);
	let mut visibility = Texture::new(8, 8).unwrap();
	let mut lit = Texture::new(8, 8).unwrap();
	let mut velocity = Texture::new(8, 8).unwrap();
	let mut reactive = Texture::new(8, 8).unwrap();
	for y in 0..8 {
		for x in 0..8 {
			visibility.write_u32([x, y], instance_visibility(instance(x))).unwrap();
			lit.write([x, y], shaded_light(x, y)).unwrap();
			velocity.write([x, y], shaded_light(x, y)).unwrap();
		}
	}
	let mut rates = Texture::new(1, 1).unwrap();
	rates.write_u32([0, 0], 1 | (1 << 2)).unwrap();
	let mut descriptors = program.bindings();
	descriptors.bind_buffer("shading_rate_parameters", &mut parameters);
	descriptors.bind_image(VISIBILITY, &mut visibility);
	descriptors.bind_image("rates", &mut rates);
	descriptors.bind_image("lit_map", &mut lit);
	descriptors.bind_image("velocity_map", &mut velocity);
	descriptors.bind_image("reactive_map", &mut reactive);
	run_workgroup_containing::<64>(&program, descriptors, 8, [0, 0]);

	for y in 0..8 {
		for x in 0..8 {
			let anchor = [x - x % 2, y - y % 2];
			let expected = if instance(anchor[0]) == instance(x) {
				shaded_light(anchor[0], anchor[1])
			} else {
				shaded_light(x, y)
			};
			assert_eq!(lit.fetch([x, y]).unwrap(), expected, "light at ({x}, {y})");
			assert_eq!(velocity.fetch([x, y]).unwrap(), expected, "motion at ({x}, {y})");
		}
	}
}
