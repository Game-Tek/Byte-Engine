//! Tests of the temporal and spatial filters.

use super::*;

/// What the previous frame's history holds at every pixel of the temporal fixture: its light, the confidence it
/// accumulated, its luminance's variance, and the depth the previous frame saw there.
#[derive(Clone, Copy)]
pub(super) struct History {
	pub(super) light: [f32; 4],
	pub(super) confidence: f32,
	pub(super) variance: f32,
	pub(super) depth: f32,
}

/// The temporal tests' stand-in for the resolve: it accumulates each pixel's estimate and confidence as the resolve
/// does, with `surfel_temporal_reproject` and `surfel_temporal_blend`, but reads them and the pixel's normal from
/// fixture images instead of gathering them from surfels.
pub(super) const TEMPORAL_STAND_IN: &str = "
use ::byte_engine::rendering::visibility::layouts::screen_trace::*;
use ::byte_engine::rendering::visibility::layouts::surfel_resolve::*;
use ::byte_engine::rendering::visibility::layouts::surfel_temporal::*;

temporal_estimate: descriptor<{ type: Texture2D, binding: 0, access: read }>;
temporal_confidence: descriptor<{ type: Texture2D, binding: 1, access: read }>;
temporal_normals: descriptor<{ type: Texture2D, binding: 2, access: read }>;

main: fn (input: StageInput, screen_trace: ScreenTrace, surfel_resolve: SurfelResolve, surfel_temporal: SurfelTemporal) -> void {
	let pixel: vec2u = input.thread_id;
	let z: f32 = fetch(screen_trace.depth_pyramid, pixel).x;
	let reprojected: SurfelHistory = surfel_temporal_reproject(
		surfel_resolve,
		surfel_temporal,
		view_position(screen_trace, vec2f(f32(pixel.x), f32(pixel.y)), z),
		decode_stored_normal(fetch(temporal_normals, pixel))
	);
	surfel_temporal_blend(
		surfel_temporal,
		pixel,
		reprojected,
		fetch(temporal_estimate, pixel),
		fetch(temporal_confidence, pixel).x
	);
}
";

/// Runs the resolve's temporal accumulation over a camera-facing wall at [`RECONSTRUCTION_DEPTH`] whose every pixel
/// resolved `estimate` with `confidence`, over `history` reprojected by a camera that didn't move, and returns pixel
/// (4, 4)'s history and weights.
pub(super) fn run_temporal(estimate: [f32; 4], confidence: f32, history: Option<History>) -> ([f32; 4], [f32; 4]) {
	let builtins = besl::Builtins::new();
	let program =
		compile(&besl::lex(&builtins, with_engine_modules(TEMPORAL_STAND_IN)).expect("the temporal stand-in should link"));
	let extent = TEMPORAL_EXTENT;
	let texels = |value: [f32; 4]| Texture::from_texels(extent, extent, &vec![value; (extent * extent) as usize]);
	let mut view = screen_view_buffer(&program, "screen_view", extent, extent);
	let mut parameters = program.buffer("surfel_resolve_parameters");
	for (member, value) in [
		("current_view_to_previous_clip", Value::Mat4F(column_major(ssgi_projection()))),
		("current_view_to_previous_view", Value::Mat4F(IDENTITY_MATRIX)),
		("history_valid", Value::U32(history.is_some() as u32)),
		("history_exposure_ratio", Value::F32(1.0)),
	] {
		parameters.write(member, value).expect("surfel resolve parameters");
	}
	let previous = history.unwrap_or(History {
		light: [f32::NAN; 4],
		confidence: f32::NAN,
		variance: f32::NAN,
		depth: RECONSTRUCTION_DEPTH,
	});
	let mut depth = texels([RECONSTRUCTION_DEPTH, 0.0, 0.0, 1.0]);
	let mut raw = texels(estimate);
	let mut confidences = texels([confidence, 0.0, 0.0, 0.0]);
	let mut previous_history = texels(previous.light);
	let mut previous_weights = texels([previous.confidence, previous.variance, 0.0, 0.0]);
	let mut previous_depth = texels([previous.depth, 0.0, 0.0, 1.0]);
	let mut normals = texels(SSGI_WALL_NORMAL);
	let mut previous_normals = texels(SSGI_WALL_NORMAL);
	let mut history_output = empty_image(extent, extent);
	let mut weights_output = empty_image(extent, extent);
	let mut descriptors = program.bindings();
	descriptors.bind_buffer("screen_view", &mut view);
	descriptors.bind_buffer("surfel_resolve_parameters", &mut parameters);
	descriptors.bind_texture("depth_pyramid", &mut depth);
	descriptors.bind_texture("temporal_estimate", &mut raw);
	descriptors.bind_texture("temporal_confidence", &mut confidences);
	descriptors.bind_texture("surfel_previous_history", &mut previous_history);
	descriptors.bind_texture("surfel_previous_weights", &mut previous_weights);
	descriptors.bind_texture("surfel_previous_depth", &mut previous_depth);
	descriptors.bind_texture("temporal_normals", &mut normals);
	descriptors.bind_texture("surfel_previous_normals", &mut previous_normals);
	descriptors.bind_image("surfel_history_output", &mut history_output);
	descriptors.bind_image("surfel_weights_output", &mut weights_output);
	run_workgroup_containing::<TILE_WORKGROUP_SIZE>(&program, descriptors, TILE_WORKGROUP_WIDTH, [4, 4]);
	(rgba(&history_output, [4, 4]), rgba(&weights_output, [4, 4]))
}

/// Verifies a pixel blends its estimate into the history of its surface by the confidence behind each, keeps their
/// luminance's variance, and counts at most 16 frames of history, so its light can still follow.
#[test]
pub(super) fn surfel_temporal_blends_the_estimate_into_history_by_confidence() {
	let history = |confidence: f32| History {
		light: [1.0; 4],
		confidence,
		variance: 0.01,
		depth: RECONSTRUCTION_DEPTH,
	};
	// An estimate 0.2 above the history is about one and a half deviations away: noise, not a change.
	let (light, weights) = run_temporal([1.2, 1.2, 1.2, 1.0], 1.0, Some(history(3.0)));
	assert_rgba_close(light, [1.05, 1.05, 1.05, 1.0], 0.0001);
	// The variance blends in the estimate's spread around the blend, as Welford's update does: (3 × 0.01 + 0.2 × 0.15) / 4.
	assert_rgba_close(weights, [4.0, 0.015, 0.0, 0.0], 0.0001);

	let (_, weights) = run_temporal([1.0; 4], 1.0, Some(history(40.0)));
	assert_eq!(weights[0], 17.0);
}

/// Verifies an estimate many deviations from the history replaces most of it, as when a light turns on, by the
/// confidence behind the estimate: a trusted estimate takes half the pixel's light at once, while a young surfel's, a
/// quarter trusted, barely moves it.
#[test]
pub(super) fn surfel_temporal_follows_a_change_by_the_confidence_behind_it() {
	let history = History {
		light: [1.0; 4],
		confidence: 16.0,
		variance: 0.0001,
		depth: RECONSTRUCTION_DEPTH,
	};
	let (light, weights) = run_temporal([3.0, 3.0, 3.0, 1.0], 1.0, Some(history));
	assert_rgba_close(light, [2.0, 2.0, 2.0, 1.0], 0.0001);
	assert_eq!(weights[0], 2.0);
	// The history keeps 16 - 15 × 0.25 = 12.25 frames of confidence: (12.25 + 3 × 0.25) / 12.5 = 1.04.
	let (light, weights) = run_temporal([3.0, 3.0, 3.0, 1.0], 0.25, Some(history));
	assert_rgba_close(light, [1.04, 1.04, 1.04, 1.0], 0.0001);
	assert!((weights[0] - 12.5).abs() < 0.0001, "{weights:?}");
}

/// Verifies a pixel takes no history from where the previous frame saw another surface, and that a pixel neither its
/// estimate nor its history knows stays empty for the spatial pass to fill.
#[test]
pub(super) fn surfel_temporal_rejects_history_of_another_surface() {
	let elsewhere = History {
		light: [8.0; 4],
		confidence: 16.0,
		variance: 0.01,
		depth: 8.0,
	};
	let estimate = [0.4, 0.2, 0.1, 0.5];
	let (light, weights) = run_temporal(estimate, 0.5, Some(elsewhere));
	assert_rgba_close(light, estimate, 0.00001);
	assert_eq!(weights[0], 0.5);

	let (light, weights) = run_temporal(estimate, 0.0, None);
	assert_eq!((light, weights), ([0.0; 4], [0.0; 4]));
}

/// Runs the spatial pass over the workgroup holding `pixel` of a [`SPATIAL_EXTENT`] square image of camera-facing walls,
/// where `texel` gives each pixel's depth, history light, and confidence, and returns the pixel's output.
pub(super) fn run_spatial(texel: impl Fn([u32; 2]) -> (f32, [f32; 4], f32), pixel: [u32; 2]) -> [f32; 4] {
	let program = asset!("surfel-spatial.besl");
	let extent = SPATIAL_EXTENT;
	let image = |value: &dyn Fn((f32, [f32; 4], f32)) -> [f32; 4]| {
		let texels: Vec<[f32; 4]> = (0..extent * extent)
			.map(|index| value(texel([index % extent, index / extent])))
			.collect();
		Texture::from_texels(extent, extent, &texels)
	};
	let mut view = screen_view_buffer(&program, "screen_view", extent, extent);
	let mut depth = image(&|(depth, ..)| [depth, 0.0, 0.0, 1.0]);
	let mut history = image(&|(_, light, _)| light);
	let mut weights = image(&|(.., confidence)| [confidence, 0.0, 0.0, 0.0]);
	let mut normals = image(&|_| SSGI_WALL_NORMAL);
	let mut output = empty_image(extent, extent);
	let mut descriptors = program.bindings();
	descriptors.bind_buffer("screen_view", &mut view);
	descriptors.bind_texture("depth_pyramid", &mut depth);
	descriptors.bind_texture("surfel_temporal_history", &mut history);
	descriptors.bind_texture("surfel_temporal_weights", &mut weights);
	descriptors.bind_texture("surfel_spatial_normals", &mut normals);
	descriptors.bind_image("surfel_output", &mut output);
	run_workgroup_containing::<TILE_WORKGROUP_SIZE>(&program, descriptors, TILE_WORKGROUP_WIDTH, pixel);
	rgba(&output, pixel)
}

/// Verifies a pixel whose history holds no confidence takes the light of its neighbors on its surface; that a pixel deep
/// in a strip no surfel lights yet, as the camera turns toward it, takes the light of the nearest surface the screen
/// knows, even at another depth; and that where nothing on the screen knows any light, a pixel takes none, with a hit
/// fraction of one, rather than the sky that walls may hide.
#[test]
pub(super) fn surfel_spatial_fills_an_unknown_pixel_from_the_nearest_known_light() {
	let lit = [0.5, 0.25, 0.125, 0.75];
	let hole = [16, 16];

	let filled = run_spatial(
		|texel| {
			let confidence = if texel == hole { 0.0 } else { 1.0 };
			(RECONSTRUCTION_DEPTH, lit, confidence)
		},
		hole,
	);
	assert_rgba_close(filled, lit, 0.0001);

	// Only a band along the left edge knows its light, nearer than the strip and about 30 texels from the pixel: past
	// the reach of the spiral, within the first ring.
	let strip = [40, 32];
	let band = |texel: [u32; 2]| {
		if texel[0] < 12 {
			(RECONSTRUCTION_DEPTH * 0.5, lit, 1.0)
		} else {
			(RECONSTRUCTION_DEPTH, [0.0; 4], 0.0)
		}
	};
	assert_rgba_close(run_spatial(band, strip), lit, 0.0001);

	let unknown = run_spatial(|_| (RECONSTRUCTION_DEPTH, [0.0; 4], 0.0), hole);
	assert_rgba_close(unknown, [0.0, 0.0, 0.0, 1.0], 0.0001);
}

/// Verifies the filter keeps each surface's light apart: next to a nearer wall's edge, a confident pixel and an unknown
/// one both take their own wall's light, not the nearer wall's.
#[test]
pub(super) fn surfel_spatial_keeps_light_on_its_own_surface() {
	let far = [0.5, 0.25, 0.125, 0.75];
	let near = [4.0, 4.0, 4.0, 1.0];
	let hole = [15, 16];
	let texel = |texel: [u32; 2]| {
		if texel[0] >= 16 {
			(RECONSTRUCTION_DEPTH * 0.5, near, 1.0)
		} else {
			(RECONSTRUCTION_DEPTH, far, if texel == hole { 0.0 } else { 1.0 })
		}
	};
	assert_rgba_close(run_spatial(texel, [14, 16]), far, 0.0001);
	assert_rgba_close(run_spatial(texel, hole), far, 0.01);
}
