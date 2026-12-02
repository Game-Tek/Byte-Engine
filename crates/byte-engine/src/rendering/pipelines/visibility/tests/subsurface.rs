//! Tests of subsurface scattering.

use super::*;

/// The `SubsurfaceFixture` struct holds what material evaluation leaves for the subsurface pass, one entry per pixel
/// of a [`SUBSURFACE_FIXTURE_SIDE`]-wide square, and the lit image before the pass.
#[derive(Clone)]
pub(super) struct SubsurfaceFixture {
	/// Positive view depth, in meters.
	pub(super) depth: Vec<f32>,
	pub(super) diffuse: Vec<[f32; 3]>,
	pub(super) scale: Vec<[f32; 3]>,
	/// The square root of the albedo, and whether the pixel scatters.
	pub(super) albedo_root: Vec<([f32; 3], bool)>,
	pub(super) lit: Vec<[f32; 3]>,
	/// The blue noise slice that turns each pixel's disk, as in a jittered frame, or `None` for a still disk.
	pub(super) turn_slice: Option<u32>,
}

impl SubsurfaceFixture {
	/// A flat surface 1 m away whose every pixel scatters with `diffuse` light, profile scale `scale`, and an albedo
	/// root of `albedo_root`, over a lit image of `lit`.
	pub(super) fn uniform(diffuse: [f32; 3], scale: [f32; 3], albedo_root: [f32; 3], lit: [f32; 3]) -> Self {
		let pixels = (SUBSURFACE_FIXTURE_SIDE * SUBSURFACE_FIXTURE_SIDE) as usize;
		Self {
			depth: vec![1.0; pixels],
			diffuse: vec![diffuse; pixels],
			scale: vec![scale; pixels],
			albedo_root: vec![(albedo_root, true); pixels],
			lit: vec![lit; pixels],
			turn_slice: None,
		}
	}

	/// Returns the index of every pixel left of column `column`.
	pub(super) fn left_of(column: u32) -> impl Iterator<Item = usize> {
		(0..SUBSURFACE_FIXTURE_SIDE * SUBSURFACE_FIXTURE_SIDE)
			.filter(move |index| index % SUBSURFACE_FIXTURE_SIDE < column)
			.map(|index| index as usize)
	}

	/// Runs the subsurface pass over the workgroup holding `coordinate` and reads the lit image there.
	pub(super) fn run(&self, program: &ExecutableProgram, coordinate: [u32; 2]) -> [f32; 3] {
		let side = SUBSURFACE_FIXTURE_SIDE;
		let texels = |values: &[[f32; 3]], alpha: f32| values.iter().map(|[r, g, b]| [*r, *g, *b, alpha]).collect::<Vec<_>>();
		let device_depth = self
			.depth
			.iter()
			.map(|z| [GTAO_DEPTH_NUMERATOR / z - GTAO_DEPTH_OFFSET, 0.0, 0.0, 1.0])
			.collect::<Vec<_>>();
		let albedo_root = self
			.albedo_root
			.iter()
			.map(|([r, g, b], scatters)| [*r, *g, *b, if *scatters { 1.0 } else { 0.0 }])
			.collect::<Vec<_>>();
		let mut view = screen_view_buffer(program, "view", side, side);
		let mut depth = Texture::from_texels(side, side, &device_depth);
		let mut diffuse = Texture::from_texels(side, side, &texels(&self.diffuse, 1.0));
		let mut scale = Texture::from_texels(side, side, &texels(&self.scale, 0.0));
		let mut albedo = Texture::from_texels(side, side, &albedo_root);
		let mut parameters = program.buffer("parameters");
		parameters
			.write("noise_slice", Value::U32(self.turn_slice.unwrap_or(0)))
			.expect("subsurface parameters");
		parameters
			.write("rotates", Value::U32(self.turn_slice.is_some() as u32))
			.expect("subsurface parameters");
		let mut blue_noise = blue_noise_texture();
		let mut descriptors = program.bindings();
		descriptors.bind_buffer("view", &mut view);
		descriptors.bind_texture("depth", &mut depth);
		descriptors.bind_texture("diffuse_light", &mut diffuse);
		descriptors.bind_texture("profile_scale", &mut scale);
		descriptors.bind_texture("albedo_root", &mut albedo);
		descriptors.bind_buffer("parameters", &mut parameters);
		descriptors.bind_texture("blue_noise", &mut blue_noise);
		run_at(program, &mut descriptors, coordinate);
		let base = self.lit[(coordinate[1] * side + coordinate[0]) as usize];
		match descriptors.output(0) {
			Some(Value::Vec4F([r, g, b, _])) => [base[0] + r, base[1] + g, base[2] + b],
			None => base,
			other => panic!("unexpected subsurface fragment output: {other:?}"),
		}
	}
}

/// Asserts each channel of `actual` is within `tolerance` of `expected`.
pub(super) fn assert_rgb_close(actual: [f32; 3], expected: [f32; 3], tolerance: f32) {
	for (channel, (actual, expected)) in actual.iter().zip(expected).enumerate() {
		assert!(
			(actual - expected).abs() <= tolerance,
			"channel {channel}: expected {expected}, found {actual}"
		);
	}
}

/// Evenly lit skin keeps its brightness: the spread light, weighted by the albedo's other root, adds to the lit image
/// exactly what the pixel's own diffuse light would.
#[test]
pub(super) fn subsurface_keeps_the_brightness_of_evenly_lit_skin() {
	let program = asset!("subsurface.besl");
	let fixture = SubsurfaceFixture::uniform([0.4, 0.2, 0.1], [0.05, 0.03, 0.01], [0.5, 0.6, 0.7], [0.1, 0.1, 0.1]);
	assert_rgb_close(fixture.run(&program, [8, 8]), [0.1 + 0.2, 0.1 + 0.12, 0.1 + 0.07], 0.001);
}

/// A jittered frame turns each pixel's disk by the blue noise, which moves where the samples land but not how they
/// weigh: evenly lit skin keeps its brightness in every slice, while light from one bright pixel lands differently from
/// slice to slice.
#[test]
pub(super) fn subsurface_turned_disks_keep_brightness_and_move_the_spread() {
	let program = asset!("subsurface.besl");
	for slice in [0, 7, 31] {
		let mut fixture = SubsurfaceFixture::uniform([0.4, 0.2, 0.1], [0.05, 0.03, 0.01], [0.5, 0.6, 0.7], [0.1, 0.1, 0.1]);
		fixture.turn_slice = Some(slice);
		assert_rgb_close(fixture.run(&program, [8, 8]), [0.1 + 0.2, 0.1 + 0.12, 0.1 + 0.07], 0.001);
	}
	let spread = |turn_slice| {
		let mut fixture = SubsurfaceFixture::uniform([0.0; 3], [0.05; 3], [1.0; 3], [0.0; 3]);
		for index in SubsurfaceFixture::left_of(5) {
			fixture.diffuse[index] = [1.0; 3];
		}
		fixture.turn_slice = turn_slice;
		fixture.run(&program, [8, 8])[0]
	};
	let still = spread(None);
	assert!((0..4).any(|slice| (spread(Some(slice)) - still).abs() > 1e-4), "{still}");
}

/// Pixels of other materials neither give scattered light nor take it.
#[test]
pub(super) fn subsurface_spreads_light_only_between_subsurface_pixels() {
	let program = asset!("subsurface.besl");
	let mut fixture = SubsurfaceFixture::uniform([0.4, 0.4, 0.4], [0.05, 0.05, 0.05], [1.0, 1.0, 1.0], [0.0, 0.0, 0.0]);
	// The left half is a bright surface that doesn't scatter, with its own light already in the lit image.
	for index in SubsurfaceFixture::left_of(8) {
		fixture.diffuse[index] = [100.0, 100.0, 100.0];
		fixture.albedo_root[index].1 = false;
		fixture.lit[index] = [7.0, 7.0, 7.0];
	}
	assert_rgb_close(fixture.run(&program, [8, 8]), [0.4, 0.4, 0.4], 0.001);
	assert_rgb_close(fixture.run(&program, [7, 8]), [7.0, 7.0, 7.0], 0.0);
}

/// Light bleeds across an edge in the image, but much less across one that is also a step in depth.
#[test]
pub(super) fn subsurface_bleeds_less_across_a_step_in_depth() {
	let program = asset!("subsurface.besl");
	let mut flat = SubsurfaceFixture::uniform([0.0, 0.0, 0.0], [0.05, 0.05, 0.05], [1.0, 1.0, 1.0], [0.0, 0.0, 0.0]);
	for index in SubsurfaceFixture::left_of(8) {
		flat.diffuse[index] = [1.0, 1.0, 1.0];
	}
	let mut stepped = flat.clone();
	for index in SubsurfaceFixture::left_of(8) {
		stepped.depth[index] = 1.5;
	}
	let across_flat = flat.run(&program, [8, 8])[0];
	let across_step = stepped.run(&program, [8, 8])[0];
	assert!(
		across_flat > 0.05,
		"expected light to bleed across a flat edge, found {across_flat}"
	);
	assert!(
		across_step < across_flat * 0.25,
		"expected a step in depth to cut the bleed, found {across_step} against {across_flat}"
	);
}

/// A profile scale of zero spreads nothing: the pixel keeps its own diffuse light, whatever its neighbors hold.
#[test]
pub(super) fn subsurface_with_a_zero_radius_keeps_the_pixel_light() {
	let program = asset!("subsurface.besl");
	let mut fixture = SubsurfaceFixture::uniform([5.0, 5.0, 5.0], [0.0, 0.0, 0.0], [0.5, 0.5, 0.5], [0.0, 0.0, 0.0]);
	fixture.diffuse[(8 * SUBSURFACE_FIXTURE_SIDE + 8) as usize] = [0.2, 0.4, 0.6];
	assert_rgb_close(fixture.run(&program, [8, 8]), [0.1, 0.2, 0.3], 0.0001);
}

/// The side of the square images the CORTAO fixtures run over.
pub(super) const CORTAO_EXTENT: u32 = 64;
