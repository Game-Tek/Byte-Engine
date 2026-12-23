//! Variable rate shading contract: `shading-rate` tile selection and `shading-rate-fill` anchor completion.

use besl::vm::{ExecutableProgram, Place, Texture, Value};

use super::task_culling::IDENTITY_AFFINE_MATRIX;
use super::*;

struct RateCase {
	light: fn(u32, u32) -> f32,
	surface: bool,
	history: bool,
	sensitivity: f32,
	lens_blur: Option<f32>,
	motion: f32,
	motion_blur: [f32; 2],
	opaque: Option<[u32; 4]>,
	blurred: Option<[u32; 4]>,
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
			opaque: None,
			blurred: None,
		}
	}
}

const QUARTER_BY_HALF: u32 = 2 | (1 << 2);

fn checkerboard(x: u32, y: u32) -> f32 {
	((x + y) % 2) as f32
}

fn rate_of(case: RateCase) -> u32 {
	let program = asset!("shading-rate.besl");
	let mut parameters = program.buffer("shading_rate_parameters");
	let identity = Value::Mat4F(IDENTITY_MATRIX);
	for (member, value) in [
		("world_from_clip", identity.clone()),
		("previous_view_projection", identity),
		("jitter", Value::Vec2F([-case.motion, 0.0])),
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
		("opaque_count", Value::U32(case.opaque.is_some() as u32)),
		("blurred_count", Value::U32(case.blurred.is_some() as u32)),
	] {
		parameters.write(member, value).expect(member);
	}
	for (member, rect) in [("opaque_tiles", case.opaque), ("blurred_tiles", case.blurred)] {
		parameters
			.write(Place::from(member).at(0), Value::Vec4U(rect.unwrap_or_default()))
			.expect(member);
	}
	let mut mesh_instances = program.array_buffer(MESH_INSTANCES, 1);
	mesh_instances
		.write(Place::from(0).member("model"), Value::Mat4x3F(IDENTITY_AFFINE_MATRIX))
		.expect("model");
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

#[test]
fn shading_rate_scales_per_axis_with_content_contrast() {
	for (case, expected) in [
		(RateCase::default(), QUARTER_BY_HALF),
		(
			RateCase {
				light: checkerboard,
				..Default::default()
			},
			0,
		),
		(
			RateCase {
				light: |x, _| (x % 2) as f32,
				..Default::default()
			},
			2 << 2,
		),
	] {
		assert_eq!(rate_of(case), expected);
	}
}

#[test]
fn a_tile_the_lens_blurs_shades_coarser() {
	assert_eq!(
		rate_of(RateCase {
			light: checkerboard,
			lens_blur: Some(20.0),
			..Default::default()
		}),
		QUARTER_BY_HALF
	);
}

#[test]
fn shading_rate_coarsens_along_motion_blur_within_max_length() {
	for (motion_blur, expected) in [([0.0, 0.0], 0), ([1.0, 64.0], 2), ([1.0, 0.5], 0)] {
		assert_eq!(
			rate_of(RateCase {
				light: checkerboard,
				motion: 20.0,
				motion_blur,
				..Default::default()
			}),
			expected,
			"motion_blur={motion_blur:?}"
		);
	}
}

#[test]
fn shading_rate_respects_overlay_coverage() {
	for (case, expected) in [
		(
			RateCase {
				light: checkerboard,
				opaque: Some([0, 0, 1, 1]),
				blurred: Some([0, 0, 1, 1]),
				..Default::default()
			},
			255,
		),
		(
			RateCase {
				light: checkerboard,
				history: false,
				blurred: Some([0, 0, 1, 1]),
				..Default::default()
			},
			QUARTER_BY_HALF,
		),
		(
			RateCase {
				light: checkerboard,
				opaque: Some([1, 0, 2, 1]),
				blurred: Some([0, 1, 1, 2]),
				..Default::default()
			},
			0,
		),
	] {
		assert_eq!(rate_of(case), expected);
	}
}

#[test]
fn a_tile_shades_at_full_rate_without_history_surfaces_or_sensitivity() {
	for case in [
		RateCase {
			history: false,
			..Default::default()
		},
		RateCase {
			surface: false,
			..Default::default()
		},
		RateCase {
			sensitivity: 0.0,
			..Default::default()
		},
	] {
		assert_eq!(rate_of(case), 0);
	}
}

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

fn shaded_light(x: u32, y: u32) -> [f32; 4] {
	[x as f32, y as f32, 0.0, 1.0]
}

fn run_fill(rate: u32, vis_id: impl Fn(u32) -> u32, reactive_init: Option<[f32; 4]>) -> (Texture, Texture, Texture) {
	let program = fill_program();
	let mut parameters = program.buffer("shading_rate_parameters");
	parameters.write("copies_motion", Value::U32(1)).expect("copies_motion");
	let mut visibility = Texture::new(8, 8).unwrap();
	let mut lit = Texture::new(8, 8).unwrap();
	let mut velocity = Texture::new(8, 8).unwrap();
	let mut reactive = Texture::new(8, 8).unwrap();
	for y in 0..8 {
		for x in 0..8 {
			visibility.write_u32([x, y], vis_id(x)).unwrap();
			lit.write([x, y], shaded_light(x, y)).unwrap();
			velocity.write([x, y], shaded_light(x, y)).unwrap();
			if let Some(r) = reactive_init {
				reactive.write([x, y], r).unwrap();
			}
		}
	}
	let mut rates = Texture::new(1, 1).unwrap();
	rates.write_u32([0, 0], rate).unwrap();
	let mut descriptors = program.bindings();
	descriptors.bind_buffer("shading_rate_parameters", &mut parameters);
	descriptors.bind_image(VISIBILITY, &mut visibility);
	descriptors.bind_image("rates", &mut rates);
	descriptors.bind_image("lit_map", &mut lit);
	descriptors.bind_image("velocity_map", &mut velocity);
	descriptors.bind_image("reactive_map", &mut reactive);
	run_workgroup_containing::<64>(&program, descriptors, 8, [0, 0]);
	(lit, velocity, reactive)
}

#[test]
fn the_fill_copies_each_anchor_within_its_triangle() {
	let instance = |x: u32| u32::from(x >= 5);
	let (lit, velocity, _) = run_fill(1 | (1 << 2), |x| instance_visibility(instance(x)), None);
	for y in 0..8 {
		for x in 0..8 {
			let anchor = [x - x % 2, y - y % 2];
			let expected = if instance(anchor[0]) == instance(x) {
				shaded_light(anchor[0], anchor[1])
			} else {
				shaded_light(x, y)
			};
			assert_eq!(lit.fetch([x, y]).unwrap(), expected, "lit ({x}, {y})");
			assert_eq!(velocity.fetch([x, y]).unwrap(), expected, "vel ({x}, {y})");
		}
	}
}

#[test]
fn the_fill_clears_a_covered_tile() {
	let surface = |x: u32| x < 6;
	let (lit, velocity, reactive) = run_fill(
		255,
		|x| if surface(x) { instance_visibility(0) } else { u32::MAX },
		Some([1.0, 0.0, 0.0, 0.0]),
	);
	for y in 0..8 {
		for x in 0..8 {
			let (light, react) = if surface(x) {
				([0.0; 4], [0.0; 4])
			} else {
				(shaded_light(x, y), [1.0, 0.0, 0.0, 0.0])
			};
			assert_eq!(lit.fetch([x, y]).unwrap(), light, "lit ({x}, {y})");
			assert_eq!(velocity.fetch([x, y]).unwrap(), light, "vel ({x}, {y})");
			assert_eq!(reactive.fetch([x, y]).unwrap(), react, "reactive ({x}, {y})");
		}
	}
}
