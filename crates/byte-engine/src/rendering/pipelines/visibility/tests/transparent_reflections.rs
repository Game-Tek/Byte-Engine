//! Tests of the transparent reflections' temporal pass, which blends each traced block's reflection with the light the
//! block showed in the previous frame.

use super::*;

/// The half-resolution side of the fixtures, so one 8x8 workgroup covers every block.
const HALF_SIDE: u32 = 8;

/// The block the tests read, away from the edges so its 3x3 neighborhood is whole.
const CENTER: [u32; 2] = [4, 4];

/// Rebuilds every block's surface at (x, y, 1) for its pixel's raster position (x, y), whatever its depth, with the
/// camera at the origin looking down +z.
fn surface_at_unit_depth() -> [f32; 16] {
	columns([
		1.0, 0.0, 0.0, 0.0, //
		0.0, 1.0, 0.0, 0.0, //
		0.0, 0.0, 0.0, 1.0, //
		0.0, 0.0, 0.0, 1.0,
	])
}

/// A previous camera at the origin looking down +z, moved `shift` along x: clip space (x − shift, y, 0, z).
fn previous_clip(shift: f32) -> [f32; 16] {
	columns([
		1.0, 0.0, 0.0, -shift, //
		0.0, 1.0, 0.0, 0.0, //
		0.0, 0.0, 0.0, 0.0, //
		0.0, 0.0, 1.0, 0.0,
	])
}

/// Converts a matrix written row by row to the column-major order the BESL VM multiplies with.
fn columns(rows: [f32; 16]) -> [f32; 16] {
	std::array::from_fn(|index| rows[(index % 4) * 4 + index / 4])
}

/// The `TemporalFixture` struct holds one frame's inputs to the temporal pass over a [`HALF_SIDE`]-square image.
struct TemporalFixture {
	/// Each block's traced light in rgb and hit distance in w, row by row.
	traced: Vec<[f32; 4]>,
	/// Each block's blended depth, zero where the trace skipped it.
	depth: Vec<f32>,
	/// The previous frame's blend, with one in w where a block was traced.
	previous: Vec<[f32; 4]>,
	history_valid: bool,
	/// How far the previous camera stood to the side, along x.
	camera_shift: f32,
	exposure: f32,
	previous_exposure: f32,
}

impl TemporalFixture {
	/// Every block traced, at hit distance zero, under a still camera and one exposure, with `traced` light and
	/// `previous` blends.
	fn new(traced: impl Fn([u32; 2]) -> f32, previous: impl Fn([u32; 2]) -> f32) -> Self {
		let blocks = || (0..HALF_SIDE * HALF_SIDE).map(|index| [index % HALF_SIDE, index / HALF_SIDE]);
		Self {
			traced: blocks()
				.map(|block| [traced(block); 3])
				.map(|[r, g, b]| [r, g, b, 0.0])
				.collect(),
			depth: vec![0.5; (HALF_SIDE * HALF_SIDE) as usize],
			previous: blocks()
				.map(|block| [previous(block); 3])
				.map(|[r, g, b]| [r, g, b, 1.0])
				.collect(),
			history_valid: true,
			camera_shift: 0.0,
			exposure: 1.0,
			previous_exposure: 1.0,
		}
	}

	/// Runs the temporal pass and returns every block's blend, row by row.
	fn run(&self) -> Vec<[f32; 4]> {
		let program = asset!("transparent-ssr-temporal.besl");
		let mut views = program.buffer(VIEWS);
		views
			.write(
				Place::from(0).member("inverse_view_projection"),
				Value::Mat4F(surface_at_unit_depth()),
			)
			.expect("inverse view projection");
		views
			.write(
				Place::from(0).member("inverse_view"),
				Value::Mat4x3F([1.0, 0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0]),
			)
			.expect("inverse view");
		let mut lighting = program.buffer("lighting_data");
		lighting.write("exposure", Value::F32(self.exposure)).expect("exposure");
		let mut parameters = program.buffer("reflection_parameters");
		for (field, value) in [
			("world_to_previous_clip", Value::Mat4F(previous_clip(self.camera_shift))),
			("previous_exposure", Value::F32(self.previous_exposure)),
			("history_valid", Value::U32(u32::from(self.history_valid))),
		] {
			parameters.write(field, value).expect("reflection parameter");
		}
		let depth = self.depth.iter().map(|&depth| [depth, 0.0, 0.0, 1.0]).collect::<Vec<_>>();
		let mut opaque_depth = empty_image(HALF_SIDE * 2, HALF_SIDE * 2);
		let mut reflection_depth = Texture::from_texels(HALF_SIDE, HALF_SIDE, &depth);
		let mut traced = Texture::from_texels(HALF_SIDE, HALF_SIDE, &self.traced);
		let mut previous = Texture::from_texels(HALF_SIDE, HALF_SIDE, &self.previous);
		let mut history = empty_image(HALF_SIDE, HALF_SIDE);
		let mut push_constant = program.push_constant_buffer();
		push_constant.write("camera_view", Value::U32(0)).expect("camera view");
		let mut descriptors = program.bindings();
		descriptors.bind_buffer(VIEWS, &mut views);
		descriptors.bind_buffer("lighting_data", &mut lighting);
		descriptors.bind_buffer("reflection_parameters", &mut parameters);
		descriptors.bind_texture("opaque_depth", &mut opaque_depth);
		descriptors.bind_image("reflection_depth", &mut reflection_depth);
		descriptors.bind_image("reflection_output", &mut traced);
		descriptors.bind_texture("previous_reflection_history", &mut previous);
		descriptors.bind_image("reflection_history", &mut history);
		descriptors.bind_push_constant(&mut push_constant);
		run_workgroup_containing::<64>(&program, descriptors, 8, [0, 0]);
		(0..HALF_SIDE * HALF_SIDE)
			.map(|index| rgba(&history, [index % HALF_SIDE, index / HALF_SIDE]))
			.collect()
	}

	/// Runs the temporal pass and returns [`CENTER`]'s blend.
	fn run_center(&self) -> [f32; 4] {
		self.run()[(CENTER[1] * HALF_SIDE + CENTER[0]) as usize]
	}
}

/// A light that alternates between zero and ten from block to block, so the neighborhood's box spans the history the
/// tests place in it.
fn checkerboard([x, y]: [u32; 2]) -> f32 {
	if (x + y) % 2 == 0 { 0.0 } else { 10.0 }
}

/// Verifies that a reflection that flips between two lights every frame, as a block traced through a jittered view
/// does, settles: after a few frames each frame's blend moves by a tenth of the flip at most.
#[test]
pub(super) fn transparent_reflection_history_settles_a_flickering_block() {
	let flicker = |frame: u32| move |[x, y]: [u32; 2]| if (x + y + frame).is_multiple_of(2) { 0.0 } else { 1.0 };
	let mut previous = TemporalFixture::new(flicker(0), |_| 0.0).run();
	let mut last_center = previous[(CENTER[1] * HALF_SIDE + CENTER[0]) as usize][0];
	for frame in 1..30 {
		let mut fixture = TemporalFixture::new(flicker(frame), |_| 0.0);
		fixture.previous = previous;
		previous = fixture.run();
		let center = previous[(CENTER[1] * HALF_SIDE + CENTER[0]) as usize][0];
		if frame >= 20 {
			assert!(
				(center - last_center).abs() < 0.1,
				"frame {frame}: the blend moved from {last_center} to {center}, while the traced light flips by 1"
			);
		}
		last_center = center;
	}
}

/// Verifies that the history follows the reflected image: with the camera moved to the side, a block reads the
/// previous light where the previous view showed its virtual point, which a surface point, a point past it, and the
/// environment's direction each reach at another place.
#[test]
pub(super) fn transparent_reflection_history_follows_the_virtual_point() {
	// The previous light grows by one per block along x, so where a block reads it says where it reprojected to.
	let read_at = |distance: f32| {
		let mut fixture = TemporalFixture::new(checkerboard, |[x, _]| x as f32);
		fixture.camera_shift = 0.5;
		for texel in &mut fixture.traced {
			texel[3] = distance;
		}
		fixture.run_center()[0]
	};
	// The center block's surface lies at (x, y, 1), so its distance from the camera puts the virtual point at depth 2.
	let [x, y] = [CENTER[0] * 2, CENTER[1] * 2].map(|pixel| (pixel as f32 + 0.5) / (HALF_SIDE * 2) as f32 * 2.0 - 1.0);
	let surface_distance = (x * x + y * y + 1.0).sqrt();
	let environment = read_at(-1.0);
	// The camera moved 0.5 along x: x over depth shifts by 0.5 at depth 1 and 0.25 at depth 2, half of that in uv, and
	// eight blocks per uv; the blend keeps 0.9 of the previous light, and this block's own traced light is zero.
	assert!(
		(read_at(0.0) - environment + 0.9 * 2.0).abs() < 1e-3,
		"a surface point shifts by two blocks"
	);
	assert!(
		(read_at(surface_distance) - environment + 0.9 * 1.0).abs() < 1e-3,
		"a virtual point at depth 2 shifts by one block"
	);
	let still = TemporalFixture::new(checkerboard, |[x, _]| x as f32).run_center()[0];
	assert!(
		(environment - still).abs() < 1e-3,
		"the environment's direction doesn't shift"
	);
}

/// Verifies that the blend is this frame's light alone without usable history: no history for the sink, a previous
/// position off screen, or no traced block under it; that the previous light is converted to this frame's exposure;
/// and that a block the trace skipped holds nothing.
#[test]
pub(super) fn transparent_reflection_history_uses_only_usable_history() {
	let center_light = checkerboard(CENTER);
	let unusable = || TemporalFixture::new(checkerboard, |_| f32::NAN);
	let mut no_history = unusable();
	no_history.history_valid = false;
	let mut off_screen = TemporalFixture::new(checkerboard, |_| 3.0);
	off_screen.camera_shift = 5.0;
	let mut untraced = unusable();
	untraced.previous.fill([0.0; 4]);
	for fixture in [no_history, off_screen, untraced] {
		assert_rgba_close(fixture.run_center(), [center_light, center_light, center_light, 1.0], 1e-4);
	}

	let mut brighter = TemporalFixture::new(checkerboard, |_| 3.0);
	brighter.exposure = 2.0;
	let doubled = 0.9 * 6.0 + 0.1 * center_light;
	assert_rgba_close(brighter.run_center(), [doubled, doubled, doubled, 1.0], 1e-4);

	let mut skipped = TemporalFixture::new(checkerboard, |_| 3.0);
	skipped.depth[(CENTER[1] * HALF_SIDE + CENTER[0]) as usize] = 0.0;
	assert_rgba_close(skipped.run_center(), [0.0; 4], 0.0);
}
