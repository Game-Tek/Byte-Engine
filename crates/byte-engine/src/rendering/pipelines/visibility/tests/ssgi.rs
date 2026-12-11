//! Tests of screen-space global illumination tracing and its temporal filter.

use super::*;

/// Returns the square fixture projection that [`half_resolution_view_data`] also encodes. The screen-space reflection tests
/// share it.
pub(in super::super) fn ssgi_projection() -> maths_rs::Mat4f {
	math::projection_matrix(math::Degrees::new(60.0), 1.0, GTAO_NEAR, GTAO_FAR)
}

/// Creates SSGI per-frame parameters. `previous_clip` is `None` when the frame has no usable history.
pub(super) fn ssgi_parameters(
	program: &ExecutableProgram,
	previous_clip: Option<maths_rs::Mat4f>,
	frame_index: u32,
) -> besl::vm::Buffer {
	let mut parameters = program.buffer(SSGI_PARAMETERS);
	for (member, value) in [
		(
			"current_view_to_previous_clip",
			Value::Mat4F(column_major(previous_clip.unwrap_or_else(maths_rs::Mat4f::identity))),
		),
		(
			"current_view_to_previous_view",
			Value::Mat4F(column_major(maths_rs::Mat4f::identity())),
		),
		(
			"noise_slice",
			Value::U32(frame_index % crate::rendering::shaders::lookup_textures::BLUE_NOISE_SLICES),
		),
		("history_valid", Value::U32(previous_clip.is_some() as u32)),
		("history_exposure_ratio", Value::F32(1.0)),
	] {
		parameters.write(member, value).expect("SSGI parameters");
	}
	parameters
}

/// Returns the engine's blue noise as the RG8 texture the SSGI trace and GTAO read, each byte `k` as `k / 255`.
pub(super) fn blue_noise_texture() -> Texture {
	use crate::rendering::shaders::lookup_textures::{BLUE_NOISE, BLUE_NOISE_SIDE, BLUE_NOISE_SLICES};

	let texels: Vec<[f32; 4]> = BLUE_NOISE
		.as_chunks::<2>()
		.0
		.iter()
		.map(|texel| [texel[0] as f32 / 255.0, texel[1] as f32 / 255.0, 0.0, 1.0])
		.collect();
	Texture::from_texels(BLUE_NOISE_SIDE, BLUE_NOISE_SIDE * BLUE_NOISE_SLICES, &texels)
}

/// Returns the view-space ray `(x / z, y / z)` through the center of pixel `(x, y)` of a square fixture image
/// `extent` pixels wide, seen through [`ssgi_projection`].
pub(in super::super) fn ssgi_ray_at(x: u32, y: u32, extent: u32) -> [f32; 2] {
	let projection = ssgi_projection();
	[
		(2.0 * (x as f32 + 0.5) / extent as f32 - 1.0) / projection[0],
		(1.0 - 2.0 * (y as f32 + 0.5) / extent as f32) / projection[5],
	]
}

/// Returns the depth a ray sees in a scene with a floor one unit below the camera and, optionally, a facing wall.
pub(in super::super) fn ssgi_floor_depth(ray: [f32; 2], wall_z: Option<f32>) -> f32 {
	let floor_z = if ray[1] < 0.0 { -1.0 / ray[1] } else { f32::INFINITY };
	let depth = wall_z.map_or(floor_z, |wall_z| floor_z.min(wall_z));
	if depth <= GTAO_FAR { depth } else { 0.0 }
}

/// Renders `scene` into the half-resolution depth the trace marches, `extent` pixels square, and the full-resolution
/// diffuse radiance it reads, whose alpha holds each pixel's depth. `scene` maps a pixel ray to its depth and radiance.
pub(super) fn ssgi_scene_images(extent: u32, scene: impl Fn([f32; 2]) -> (f32, [f32; 3])) -> (Vec<[f32; 4]>, Vec<[f32; 4]>) {
	let image = |extent: u32| {
		(0..extent * extent)
			.map(|index| scene(ssgi_ray_at(index % extent, index / extent, extent)))
			.collect::<Vec<_>>()
	};
	let depth = image(extent).into_iter().map(|(z, _)| [z, 0.0, 0.0, 1.0]).collect();
	let radiance = image(extent * 2).into_iter().map(|(z, [r, g, b])| [r, g, b, z]).collect();
	(depth, radiance)
}

/// Builds the floor and optional wall scene lit uniformly with [`SSGI_LIT_COLOR`], `extent` pixels square.
pub(super) fn ssgi_floor_scene(extent: u32, wall_z: Option<f32>) -> (Vec<[f32; 4]>, Vec<[f32; 4]>) {
	let [r, g, b, _] = SSGI_LIT_COLOR;
	ssgi_scene_images(extent, |ray| (ssgi_floor_depth(ray, wall_z), [r, g, b]))
}

/// Runs the SSGI trace at one pixel of the floor and optional wall scene and returns the raw radiance it writes.
pub(super) fn run_ssgi_trace(
	program: &ExecutableProgram,
	wall_z: Option<f32>,
	history: bool,
	frame_index: u32,
	pixel: [u32; 2],
) -> [f32; 4] {
	let (depth, radiance) = ssgi_floor_scene(SSGI_EXTENT, wall_z);
	run_ssgi_trace_outputs(program, SSGI_EXTENT, &depth, &radiance, history, frame_index, &[pixel], 1.0)[0].0
}

/// Runs the SSGI trace at `extent` pixels square with a full-resolution previous radiance image, twice the trace
/// extent on each axis, and returns the raw radiance and the stored normal it writes at each of `pixels`.
///
/// The trace shares a depth tile across its workgroup, so this runs each 8x8 workgroup that holds one of `pixels` once.
pub(super) fn run_ssgi_trace_outputs(
	program: &ExecutableProgram,
	extent: u32,
	depth: &[[f32; 4]],
	radiance: &[[f32; 4]],
	history: bool,
	frame_index: u32,
	pixels: &[[u32; 2]],
	history_exposure_ratio: f32,
) -> Vec<([f32; 4], [f32; 4])> {
	let mut view = screen_view_buffer(program, SCREEN_VIEW, extent, extent);
	// A static camera reprojects through the unchanged projection.
	let mut parameters = ssgi_parameters(program, history.then(ssgi_projection), frame_index);
	parameters
		.write("history_exposure_ratio", Value::F32(history_exposure_ratio))
		.unwrap();
	let mut depth_pyramid = Texture::from_texels(extent, extent, depth);
	let mut previous_lit = Texture::from_texels(extent * 2, extent * 2, radiance);
	let mut blue_noise = blue_noise_texture();
	let mut output = empty_image(extent, extent);
	let mut normals = empty_image(extent, extent);
	let mut workgroups: Vec<[u32; 2]> = pixels
		.iter()
		.map(|pixel| pixel.map(|coordinate| coordinate - coordinate % TILE_WORKGROUP_WIDTH))
		.collect();
	workgroups.sort_unstable();
	workgroups.dedup();
	for workgroup_base in workgroups {
		let mut descriptors = program.bindings();
		descriptors.bind_buffer(SCREEN_VIEW, &mut view);
		descriptors.bind_buffer(SSGI_PARAMETERS, &mut parameters);
		descriptors.bind_texture("depth_pyramid", &mut depth_pyramid);
		descriptors.bind_image("raw_output", &mut output);
		descriptors.bind_texture("previous_radiance_map", &mut previous_lit);
		descriptors.bind_image("normal_output", &mut normals);
		descriptors.bind_texture("blue_noise", &mut blue_noise);
		run_workgroup_containing::<TILE_WORKGROUP_SIZE>(program, descriptors, TILE_WORKGROUP_WIDTH, workgroup_base);
	}
	pixels
		.iter()
		.map(|&pixel| (rgba(&output, pixel), rgba(&normals, pixel)))
		.collect()
}

/// Verifies rays that hit visible geometry return last frame's light there, and that some rays do hit a nearby wall.
#[test]
pub(super) fn ssgi_trace_gathers_last_frame_light_from_geometry_that_rays_hit() {
	let program = asset!("ssgi-trace.besl");
	let (depth, _) = ssgi_floor_scene(SSGI_EXTENT, Some(4.0));
	// This floor pixel lies about 0.3 units in front of the wall, so rays leaning toward the wall hit it.
	let pixel = [SSGI_EXTENT / 2, 23];
	assert!(depth[(pixel[1] * SSGI_EXTENT + pixel[0]) as usize][0] < 4.0);

	let mut hits = 0;
	for frame_index in 0..32 {
		let radiance = run_ssgi_trace(&program, Some(4.0), true, frame_index, pixel);
		if radiance[3] == 0.0 {
			assert_rgba_close(radiance, [0.0; 4], 0.0);
		} else {
			assert_rgba_close(radiance, SSGI_LIT_COLOR, 0.0001);
			hits += 1;
		}
	}
	assert!(
		hits > 4 && hits < 32,
		"Expected some but not all rays to hit the wall, found {hits} hits in 32 frames."
	);
}

/// Verifies daylight-strength history keeps its bounce energy when the camera switches to a daylight exposure.
#[test]
pub(super) fn ssgi_trace_preserves_daylight_radiance_across_an_exposure_change() {
	let program = asset!("ssgi-trace.besl");
	let (depth, mut radiance) = ssgi_floor_scene(SSGI_EXTENT, Some(4.0));
	let exposure = 1.0 / (1.2 * 32768.0);
	for color in &mut radiance {
		color[..3].copy_from_slice(&[20000.0, 10000.0, 5000.0]);
	}
	let pixel = [SSGI_EXTENT / 2, 23];
	let mut hits = 0;
	for frame_index in 0..8 {
		let (gathered, _) = run_ssgi_trace_outputs(
			&program,
			SSGI_EXTENT,
			&depth,
			&radiance,
			true,
			frame_index,
			&[pixel],
			exposure,
		)[0];
		if gathered[3] != 0.0 {
			assert_rgba_close(
				gathered,
				[20000.0 * exposure, 10000.0 * exposure, 5000.0 * exposure, 1.0],
				0.0001,
			);
			hits += 1;
		}
	}
	assert!(hits > 0, "The daylight fixture must gather bounce light.");
}

/// Verifies a flat floor never occludes itself, so every ray misses and the environment lights the pixel.
#[test]
pub(super) fn ssgi_trace_reports_misses_on_an_unoccluded_floor_or_without_history() {
	let program = asset!("ssgi-trace.besl");
	// Without history no radiance of this sink exists yet, so the trace gathers nothing either.
	for (wall_z, history) in [(None, true), (Some(4.0), false)] {
		for frame_index in 0..16 {
			assert_rgba_close(
				run_ssgi_trace(&program, wall_z, history, frame_index, [SSGI_EXTENT / 2, 23]),
				[0.0; 4],
				0.0,
			);
		}
	}
}

/// Verifies the trace stores the camera-facing normal it rebuilds as the octahedral pair the denoiser and upscale
/// decode, and marks a pixel without a surface with the zero pair.
#[test]
pub(super) fn ssgi_trace_stores_octahedral_normals() {
	let program = asset!("ssgi-trace.besl");
	let (mut depth, radiance) = ssgi_floor_scene(SSGI_EXTENT, Some(4.0));
	let column = SSGI_EXTENT / 2;
	let wall_row = (0..SSGI_EXTENT)
		.find(|&row| depth[(row * SSGI_EXTENT + column) as usize][0] == 4.0 && row > 2)
		.expect("a wall row away from the image edge");
	let stored = |depth: &[[f32; 4]], pixel| {
		run_ssgi_trace_outputs(&program, SSGI_EXTENT, depth, &radiance, false, 0, &[pixel], 1.0)[0].1
	};

	assert_rgba_close(stored(&depth, [column, wall_row]), SSGI_WALL_NORMAL, 0.0001);
	depth[(wall_row * SSGI_EXTENT + column) as usize] = [0.0; 4];
	assert_rgba_close(stored(&depth, [column, wall_row]), [0.0; 4], 0.0);
}

pub(super) const SSGI_TEMPORAL_EXTENT: u32 = 8;
/// The stored view-space normal of a wall that faces the camera, (0, 0, -1). View space is y-up and the camera looks
/// down positive z. The trace stores normals as an octahedral pair in RG, which folds the lower z hemisphere into the
/// corners.
pub(in super::super) const SSGI_WALL_NORMAL: [f32; 4] = [1.0, 1.0, 0.0, 0.0];
/// The stored view-space normal of the floor below the camera, (0, 1, 0).
pub(super) const SSGI_FLOOR_NORMAL: [f32; 4] = [0.0, 1.0, 0.0, 0.0];

/// The `SsgiTemporalFixture` struct supplies matching current and previous surfaces for temporal-filter tests.
/// Every image is `extent` pixels square.
pub(super) struct SsgiTemporalFixture {
	pub(super) extent: u32,
	pub(super) depth: Vec<[f32; 4]>,
	pub(super) normals: Vec<[f32; 4]>,
	pub(super) raw: Vec<[f32; 4]>,
	pub(super) previous_depth: Vec<[f32; 4]>,
	pub(super) previous_normals: Vec<[f32; 4]>,
	pub(super) previous_history: [f32; 4],
	pub(super) history: bool,
	pub(super) history_exposure_ratio: f32,
	pub(super) current_to_previous_view: maths_rs::Mat4f,
}

impl SsgiTemporalFixture {
	/// A camera-facing wall at depth five with uniform inputs and matching previous depth.
	pub(super) fn uniform(raw: [f32; 4], previous_history: [f32; 4], history: bool) -> Self {
		let texel_count = (SSGI_TEMPORAL_EXTENT * SSGI_TEMPORAL_EXTENT) as usize;
		Self {
			extent: SSGI_TEMPORAL_EXTENT,
			depth: vec![[5.0, 0.0, 0.0, 1.0]; texel_count],
			normals: vec![SSGI_WALL_NORMAL; texel_count],
			raw: vec![raw; texel_count],
			previous_depth: vec![[5.0, 0.0, 0.0, 1.0]; texel_count],
			previous_normals: vec![SSGI_WALL_NORMAL; texel_count],
			previous_history,
			history,
			history_exposure_ratio: 1.0,
			current_to_previous_view: maths_rs::Mat4f::identity(),
		}
	}

	pub(super) fn run(&self, pixel: [u32; 2]) -> [f32; 4] {
		let program = asset!("ssgi-temporal.besl");
		let extent = self.extent;
		let texel_count = (extent * extent) as usize;
		let mut view = screen_view_buffer(&program, SCREEN_VIEW, extent, extent);
		let mut parameters = ssgi_parameters(
			&program,
			self.history.then(|| ssgi_projection() * self.current_to_previous_view),
			0,
		);
		parameters
			.write(
				"current_view_to_previous_view",
				Value::Mat4F(column_major(self.current_to_previous_view)),
			)
			.unwrap();
		parameters
			.write("history_exposure_ratio", Value::F32(self.history_exposure_ratio))
			.unwrap();
		let mut depth_pyramid = Texture::from_texels(extent, extent, &self.depth);
		let mut raw = Texture::from_texels(extent, extent, &self.raw);
		let mut output = empty_image(extent, extent);
		let mut previous_history = Texture::from_texels(extent, extent, &vec![self.previous_history; texel_count]);
		let mut previous_depth_pyramid = Texture::from_texels(extent, extent, &self.previous_depth);
		let mut normals = Texture::from_texels(extent, extent, &self.normals);
		let mut previous_normals = Texture::from_texels(extent, extent, &self.previous_normals);
		let mut descriptors = program.bindings();
		descriptors.bind_buffer(SCREEN_VIEW, &mut view);
		descriptors.bind_buffer(SSGI_PARAMETERS, &mut parameters);
		descriptors.bind_texture("depth_pyramid", &mut depth_pyramid);
		descriptors.bind_texture("raw_radiance", &mut raw);
		descriptors.bind_image("history_output", &mut output);
		descriptors.bind_texture("previous_history", &mut previous_history);
		descriptors.bind_texture("previous_depth_pyramid", &mut previous_depth_pyramid);
		descriptors.bind_texture("surface_normals", &mut normals);
		descriptors.bind_texture("previous_surface_normals", &mut previous_normals);
		run_workgroup_containing::<TILE_WORKGROUP_SIZE>(&program, descriptors, TILE_WORKGROUP_WIDTH, pixel);
		rgba(&output, pixel)
	}
}

/// Verifies how the temporal stage uses history: it blends reprojected history of the same surface in with a 90%
/// weight, rescales its light, not its hit fraction, by an exposure change, and uses only this frame's rays when there
/// is no history or the previous frame saw another surface there, at another depth or facing another way, as where a
/// foot meets the floor.
#[test]
pub(super) fn ssgi_temporal_accumulates_history_only_of_the_same_surface() {
	let raw = [0.4, 0.2, 0.1, 0.5];
	let unusable = |history| SsgiTemporalFixture::uniform(raw, [f32::NAN; 4], history);
	let mut rescaled = SsgiTemporalFixture::uniform([2.0, 1.0, 0.5, 0.25], [0.5, 0.25, 0.125, 0.75], true);
	rescaled.history_exposure_ratio = 4.0;
	let mut disoccluded = unusable(true);
	disoccluded.previous_depth = vec![[8.0, 0.0, 0.0, 1.0]; disoccluded.previous_depth.len()];
	let mut turned = unusable(true);
	turned.previous_normals = vec![SSGI_FLOOR_NORMAL; turned.previous_normals.len()];

	for (fixture, expected) in [
		(
			SsgiTemporalFixture::uniform([1.0; 4], [0.0, 0.5, 0.0, 0.0], true),
			[0.1, 0.55, 0.1, 0.1],
		),
		(rescaled, [2.0, 1.0, 0.5, 0.7]),
		(unusable(false), raw),
		(disoccluded, raw),
		(turned, raw),
	] {
		assert_rgba_close(fixture.run([4, 4]), expected, 0.00001);
	}
}

/// Verifies the spatial filter does not average rays from a surface at a different depth.
#[test]
pub(super) fn ssgi_temporal_filter_keeps_light_on_its_own_surface() {
	let mut fixture = SsgiTemporalFixture::uniform([0.0; 4], [0.0; 4], false);
	let half = SSGI_TEMPORAL_EXTENT / 2;
	for index in 0..fixture.depth.len() {
		let near = (index as u32 % SSGI_TEMPORAL_EXTENT) < half;
		fixture.depth[index] = [if near { 2.0 } else { 10.0 }, 0.0, 0.0, 1.0];
		fixture.raw[index] = if near { [1.0; 4] } else { [0.0; 4] };
	}
	assert_rgba_close(fixture.run([half - 1, 4]), [1.0; 4], 0.0001);
	assert_rgba_close(fixture.run([half, 4]), [0.0; 4], 0.0001);
}

/// The depth of the wall that stands on the floor of [`ssgi_floor_depth`] in the contact scene.
pub(in super::super) const SSGI_CONTACT_WALL_Z: f32 = 4.0;

/// Renders the contact scene, a wall at [`SSGI_CONTACT_WALL_Z`] standing on the floor of [`ssgi_floor_depth`], into
/// `extent` square images of its depth, its view-space normals, and its light, which only the wall gathered.
pub(in super::super) fn ssgi_contact_images(extent: u32) -> [Vec<[f32; 4]>; 3] {
	let (mut depth, mut normals, mut light) = (Vec::new(), Vec::new(), Vec::new());
	for index in 0..extent * extent {
		let z = ssgi_floor_depth(ssgi_ray_at(index % extent, index / extent, extent), Some(SSGI_CONTACT_WALL_Z));
		let wall = z == SSGI_CONTACT_WALL_Z;
		depth.push([z, 0.0, 0.0, 1.0]);
		normals.push(if wall { SSGI_WALL_NORMAL } else { SSGI_FLOOR_NORMAL });
		light.push(if wall { [1.0; 4] } else { [0.0; 4] });
	}
	[depth, normals, light]
}

/// Verifies the spatial filter keeps light off a surface that touches the center's surface at the same depth, as a
/// floor meets a wall or a foot.
#[test]
pub(super) fn ssgi_temporal_filter_keeps_light_off_a_touching_surface() {
	const EXTENT: u32 = 16;
	let mut fixture = SsgiTemporalFixture::uniform([0.0; 4], [0.0; 4], false);
	let [depth, normals, raw] = ssgi_contact_images(EXTENT);
	fixture.extent = EXTENT;
	fixture.previous_depth = depth.clone();
	fixture.previous_normals = normals.clone();
	fixture.depth = depth;
	fixture.normals = normals;
	fixture.raw = raw;
	let column = EXTENT / 2;
	let floor_row = (0..EXTENT)
		.find(|&row| fixture.depth[(row * EXTENT + column) as usize][0] != SSGI_CONTACT_WALL_Z)
		.expect("the wall stands on the floor");
	let floor_z = fixture.depth[(floor_row * EXTENT + column) as usize][0];
	assert!(
		(SSGI_CONTACT_WALL_Z - floor_z) / SSGI_CONTACT_WALL_Z < 0.02,
		"The fixture floor next to the wall must share its depth, found {floor_z}."
	);

	let floor = fixture.run([column, floor_row]);
	let wall = fixture.run([column, floor_row - 1]);
	assert!(
		floor[0] < 0.01,
		"Expected no wall light on the floor next to it, found {floor:?}."
	);
	assert!(wall[0] > 0.99, "Expected the wall to keep its light, found {wall:?}.");
}

/// Verifies rays from a wall find the floor in front of it, a surface seen at a grazing angle that one march step
/// can cross by more than the hit thickness.
#[test]
pub(super) fn ssgi_trace_finds_a_grazing_floor_that_rays_cross_between_steps() {
	let program = asset!("ssgi-trace.besl");
	let (depth, _) = ssgi_floor_scene(SSGI_EXTENT, Some(4.0));
	// This wall pixel sits just above the floor, so about half of its cosine-weighted rays point down into it.
	let pixel = [SSGI_EXTENT / 2, 22];
	assert_eq!(depth[(pixel[1] * SSGI_EXTENT + pixel[0]) as usize][0], 4.0);

	let hits = (0..64)
		.map(|frame_index| run_ssgi_trace(&program, Some(4.0), true, frame_index, pixel))
		.filter(|radiance| radiance[3] != 0.0)
		.inspect(|&radiance| assert_rgba_close(radiance, SSGI_LIT_COLOR, 0.0001))
		.count();
	assert!(
		hits >= 24,
		"Expected about half the rays to hit the floor, found {hits} hits in 64 frames."
	);
}

/// Verifies rays from a surface that faces the camera reach the floor between it and the camera.
///
/// Every ray from such a surface heads toward the camera, and its projection grows without bound near the camera
/// plane. Cutting the ray to the screen-space reach must not also shrink its world-space path.
#[test]
pub(super) fn ssgi_trace_rays_toward_the_camera_reach_the_floor_in_front_of_a_wall() {
	const EXTENT: u32 = 256;
	const WALL_Z: f32 = 4.0;
	let program = asset!("ssgi-trace.besl");
	let (depth, radiance) = ssgi_floor_scene(EXTENT, Some(WALL_Z));
	// This wall pixel sits half a unit above the floor, whose nearest visible part lies about 35 pixels lower.
	let pixel = [EXTENT / 2, 155];
	assert_eq!(depth[(pixel[1] * EXTENT + pixel[0]) as usize][0], WALL_Z);

	let hits = (0..64)
		.map(|frame_index| run_ssgi_trace_outputs(&program, EXTENT, &depth, &radiance, true, frame_index, &[pixel], 1.0)[0].0)
		.filter(|radiance| radiance[3] != 0.0)
		.inspect(|&radiance| assert_rgba_close(radiance, SSGI_LIT_COLOR, 0.0001))
		.count();
	// About a third of cosine-weighted rays point down steeply enough to land on the floor within reach.
	assert!(
		hits >= 16,
		"Expected about a third of the rays to hit the floor, found {hits} hits in 64 frames."
	);
}

/// Returns the view-space depth and light that a ray through `ray` sees in a scene with the green floor of
/// [`ssgi_floor_depth`] and a red pillar whose front face stands at depth three.
pub(super) fn ssgi_pillar_scene(ray: [f32; 2]) -> (f32, [f32; 3]) {
	const PILLAR_Z: f32 = 3.0;
	if (ray[0] * PILLAR_Z).abs() <= 0.25 && (-1.0..=0.5).contains(&(ray[1] * PILLAR_Z)) {
		return (PILLAR_Z, [1.0, 0.0, 0.0]);
	}
	(ssgi_floor_depth(ray, None), [0.0, 1.0, 0.0])
}

/// Verifies floor rays that reach a pillar take its light and never read the floor seen past the pillar's edge.
///
/// A floor cannot light itself, so every hit from a floor pixel in front of the pillar must carry the pillar's red.
#[test]
pub(super) fn ssgi_trace_does_not_read_the_background_past_a_silhouette() {
	let program = asset!("ssgi-trace.besl");
	let (depth, radiance) = ssgi_scene_images(SSGI_EXTENT, ssgi_pillar_scene);
	// Floor pixels just in front of the pillar's base and beside it, where rays that lean forward reach its face.
	let pillar_columns: Vec<u32> = (0..SSGI_EXTENT)
		.filter(|&column| depth[(20 * SSGI_EXTENT + column) as usize][0] == 3.0)
		.collect();
	let first_floor_row = (0..SSGI_EXTENT)
		.find(|&row| row > 20 && depth[(row * SSGI_EXTENT + pillar_columns[0]) as usize][0] != 3.0)
		.expect("the pillar stands on the floor");
	let pixels: Vec<[u32; 2]> = (first_floor_row..first_floor_row + 3)
		.flat_map(|row| (pillar_columns[0] - 2..=pillar_columns[pillar_columns.len() - 1] + 2).map(move |column| [column, row]))
		.collect();
	assert!(
		pixels
			.iter()
			.all(|pixel| depth[(pixel[1] * SSGI_EXTENT + pixel[0]) as usize][0] < 3.0)
	);

	let mut hits = 0;
	for frame_index in 0..32 {
		let outputs = run_ssgi_trace_outputs(&program, SSGI_EXTENT, &depth, &radiance, true, frame_index, &pixels, 1.0);
		for (&pixel, &(radiance, _)) in pixels.iter().zip(&outputs) {
			if radiance[3] != 0.0 {
				hits += 1;
				assert!(
					radiance[0] > radiance[1],
					"Floor pixel {pixel:?} read {radiance:?}, the floor behind the pillar, in frame {frame_index}."
				);
			}
		}
	}
	assert!(hits > 0, "Expected some floor rays to hit the pillar.");
}

/* Contact shadows */

pub(super) const CONTACT_SHADOW_EXTENT: u32 = 128;
pub(super) const CONTACT_SHADOW_CAMERA_HEIGHT: f32 = 2.0;
pub(super) const CONTACT_SHADOW_WALL_Z: f32 = 4.0;
pub(super) const CONTACT_SHADOW_WALL_HEIGHT: f32 = 0.25;

/// Camera rotation must retain history for a static floor even when its view-space normals differ substantially.
#[test]
pub(super) fn ssgi_temporal_retains_static_surface_history_after_camera_rotation() {
	let extent = SSGI_TEMPORAL_EXTENT;
	let (sine, cosine) = 60.0f32.to_radians().sin_cos();
	let mut rotation = maths_rs::Mat4f::identity();
	rotation[0] = cosine;
	rotation[1] = -sine;
	rotation[4] = sine;
	rotation[5] = cosine;
	let texel_count = (extent * extent) as usize;
	let mut fixture = SsgiTemporalFixture::uniform([0.1, 0.1, 0.1, 0.5], [2.0, 2.0, 2.0, 0.5], true);
	fixture.current_to_previous_view = rotation;
	fixture.normals.fill(SSGI_FLOOR_NORMAL);
	let normal_length = sine.abs() + cosine.abs();
	fixture
		.previous_normals
		.fill([-sine / normal_length, cosine / normal_length, 0.0, 0.0]);
	// Intersect both cameras' rays with the same floor, one unit below the camera.
	for index in 0..texel_count {
		let ray = ssgi_ray_at(index as u32 % extent, index as u32 / extent, extent);
		let previous_y = -sine * ray[0] + cosine * ray[1];
		fixture.depth[index][0] = if ray[1] < 0.0 { -1.0 / ray[1] } else { 0.0 };
		fixture.previous_depth[index][0] = if previous_y < 0.0 { -1.0 / previous_y } else { 0.0 };
	}
	assert_rgba_close(fixture.run([4, 6]), [1.81, 1.81, 1.81, 0.5], 0.00001);
}

/// A pixel's hemisphere samples over one cycle of the trace's blue noise slices must cover every quadrant of the sample
/// square, so its rays take distinct azimuth and elevation combinations.
#[test]
pub(super) fn ssgi_animated_blue_noise_covers_two_dimensional_hemisphere_samples() {
	let builtins = besl::Builtins::new();
	use crate::rendering::shaders::lookup_textures::{BLUE_NOISE, BLUE_NOISE_SIDE, BLUE_NOISE_SLICES};

	// The thread index carries the noise value the trace computes for one pixel and frame, in steps of 2^-20.
	const VALUE_STEPS: f32 = 1048576.0;
	let source = asset_source!("ssgi-trace.besl");
	let source = source.split("main: fn").next().unwrap();
	let program = compile(&asset_program(
		&builtins,
		&format!(
			"{source}
probe_output: descriptor<{{ type: StorageImage<rgba16f>, binding: 0, access: write }}>;
main: fn (input: StageInput) -> void {{
	let sample: vec2f = hilbert_square(f32(input.thread_idx) / {VALUE_STEPS:?});
	write(probe_output, input.thread_id, vec4f(sample.x, sample.y, 0.0, 1.0));
}}
"
		),
	));
	let mut output = empty_image(32, 32);
	for pixel in [[16, 16], [16, 22], [8, 24]] {
		let mut quadrant_counts = [0; 4];
		let mut moments = [0.0; 3];
		let texel = (pixel[1] % BLUE_NOISE_SIDE * BLUE_NOISE_SIDE + pixel[0] % BLUE_NOISE_SIDE) as usize;
		let frames = BLUE_NOISE_SLICES as usize;
		for frame in 0..frames {
			// The trace's rescaled direction channel in this frame's slice.
			let slice_texel = frame * (BLUE_NOISE_SIDE * BLUE_NOISE_SIDE) as usize + texel;
			let value = (BLUE_NOISE[slice_texel * 2] as f32 + 0.5) / 256.0;
			let mut descriptors = program.bindings();
			descriptors.bind_image("probe_output", &mut output);
			program
				.run_lane(
					&mut descriptors,
					&config(),
					Lane {
						thread_idx: (value * VALUE_STEPS) as u32,
						thread_id: pixel,
						..Lane::default()
					},
				)
				.unwrap();
			let sample = rgba(&output, pixel);
			quadrant_counts[(sample[0] >= 0.5) as usize + 2 * (sample[1] >= 0.5) as usize] += 1;
			moments[0] += sample[0] / frames as f32;
			moments[1] += sample[1] / frames as f32;
			moments[2] += sample[0] * sample[1] / frames as f32;
		}
		assert!(
			quadrant_counts.iter().all(|count| *count >= 4),
			"{pixel:?}: {quadrant_counts:?}"
		);
		assert!(
			(moments[0] - 0.5).abs() < 0.1 && (moments[1] - 0.5).abs() < 0.1,
			"{moments:?}"
		);
		assert!((moments[2] - 0.25).abs() < 0.06, "{moments:?}");
	}
}
