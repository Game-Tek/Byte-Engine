//! Tests of surfel ray integration, the guide, radial depth, clearance, and the hemisphere map.

use super::*;

/// Packs a point of the unit square into two 16-bit coordinates, as the trace does.
pub(super) fn pack_point(point: [f32; 2]) -> u32 {
	let quantize = |value: f32| (value.clamp(0.0, 1.0) * 65535.0 + 0.5) as u32;
	quantize(point[0]) | (quantize(point[1]) << 16)
}

/// Places a settled surfel in slot 0 whose long mean holds `count` rays, runs the grid, gives each of its rays the
/// result of the same index in `results`, from the cosine-weighted distribution toward [`SETTLED_POINTS`], and folds
/// them into its estimate at `exposure`.
pub(super) fn integrate_settled_surfel(
	passes: &SurfelPasses,
	set: &mut SurfelSet,
	count: f32,
	exposure: f32,
	results: [([f32; 3], f32); 4],
) {
	integrate_settled_surfel_toward(passes, set, count, exposure, results, SETTLED_POINTS);
}

/// Does what [`integrate_settled_surfel`] does, with each ray leaving toward the point of the equal-area square of the
/// same index in `points`.
pub(super) fn integrate_settled_surfel_toward(
	passes: &SurfelPasses,
	set: &mut SurfelSet,
	count: f32,
	exposure: f32,
	results: [([f32; 3], f32); 4],
	points: [[f32; 2]; 4],
) {
	let rays = settle_surfel(passes, set, count, SETTLED_RECEIVED, exposure);
	integrate_rays(passes, set, &rays, results, points);
}

/// Places a surfel in slot 0 that received `received` rays and whose long mean holds `count` of them, runs the grid at
/// `exposure`, and returns the rays the budget granted it as (ray, sample) pairs: [`SETTLED_RAYS`] for a mature surfel,
/// and [`YOUNG_RAYS`] for a young one. Until the grid runs again, every frame grants it the same rays.
pub(super) fn settle_surfel(
	passes: &SurfelPasses,
	set: &mut SurfelSet,
	count: f32,
	received: f32,
	exposure: f32,
) -> Vec<(usize, u32)> {
	set.place(0, [0.5, 0.05, 0.5], UP);
	set.set_estimate(0, "count", Value::F32(count));
	set.set_estimate(0, "rays", Value::F32(received));
	for (member, value) in [("exposure", exposure), ("previous_exposure", exposure)] {
		set.parameters.write(member, Value::F32(value)).expect("exposure");
	}
	passes.run_grid(set);
	let granted = set.granted_rays();
	let expected = if received < WARM_UP_RAYS { YOUNG_RAYS } else { SETTLED_RAYS };
	assert_eq!(granted.len(), expected as usize);
	granted
		.into_iter()
		.enumerate()
		.map(|(ray, (slot, sample))| {
			assert_eq!(slot, 0);
			(ray, sample)
		})
		.collect()
}

/// Gives each of `rays` the result of its sample's index in `results`, from the cosine-weighted distribution toward the
/// point of the equal-area square of the same index in `points`, and folds them into slot 0's estimate. A young
/// surfel's 32 rays take the four results in turn, so their average is the four's.
pub(super) fn integrate_rays(
	passes: &SurfelPasses,
	set: &mut SurfelSet,
	rays: &[(usize, u32)],
	results: [([f32; 3], f32); 4],
	points: [[f32; 2]; 4],
) {
	let drawn = results.map(|(radiance, distance)| DrawnRay {
		radiance,
		distance,
		weight: 1.0,
		guided: false,
		back_face: false,
	});
	integrate_drawn_rays(passes, set, rays, drawn, points);
}

/// What one fixture ray brings back: its radiance, how far it went (negative for a miss), its weight in the surfel's
/// light, whether the surfel's guide drew it rather than the cosine-weighted distribution, and whether it hit the back
/// of a surface.
#[derive(Clone, Copy)]
pub(super) struct DrawnRay {
	pub(super) radiance: [f32; 3],
	pub(super) distance: f32,
	pub(super) weight: f32,
	pub(super) guided: bool,
	pub(super) back_face: bool,
}

/// Gives each of `rays` the result of its sample's index in `drawn`, toward the point of the equal-area square of the
/// same index in `points`, and folds them into slot 0's estimate. A young surfel's 32 rays take the four in turn.
pub(super) fn integrate_drawn_rays(
	passes: &SurfelPasses,
	set: &mut SurfelSet,
	rays: &[(usize, u32)],
	drawn: [DrawnRay; 4],
	points: [[f32; 2]; 4],
) {
	for &(ray, sample) in rays {
		let index = sample as usize % drawn.len();
		let drawn = drawn[index];
		let flags = u32::from(drawn.guided) | u32::from(drawn.back_face) << 1;
		for (member, value) in [
			("radiance", Value::Vec3F(drawn.radiance)),
			("distance", Value::F32(drawn.distance)),
			("direction", Value::U32(pack_point(points[index]))),
			("weight", Value::F32(drawn.weight)),
			("flags", Value::U32(flags)),
		] {
			set.ray_results
				.write(Place::from(ray).member(member), value)
				.expect("ray result");
		}
	}
	dispatch(&passes.integrate, set, CAPACITY);
}

pub(super) fn vec4(value: Value) -> [f32; 4] {
	match value {
		Value::Vec4F(value) => value,
		value => panic!("Unexpected vector: {value:?}."),
	}
}

/// Verifies a new surfel's first estimate is the average of its rays: pre-exposed light, with misses bringing the
/// environment's light, and the fraction of rays that hit. Lookups trust the surfel by the share of a mature surfel's
/// rays it received: its first 32 rays earn a quarter.
#[test]
pub(super) fn surfel_integrate_estimates_bounce_and_occluded_fraction() {
	let passes = SurfelPasses::new();
	let mut set = SurfelSet::new(&passes);
	set.environment_radiance = Texture::from_texels(1, 1, &[[0.5, 1.0, 1.5, 1.0]]);
	let rays = settle_surfel(&passes, &mut set, 0.0, 0.0, 2.0);
	integrate_rays(&passes, &mut set, &rays, SETTLED_RESULTS, SETTLED_POINTS);

	// The hits bring (2, 4, 6) and (2, 0, 2) and the two misses the environment's (0.5, 1, 1.5) each, averaged over the
	// rays at an exposure of 2.
	let expected = [2.5, 3.0, 5.5, 0.5];
	assert_rgba_close(vec4(set.estimate(0, "mean")), expected, 0.0001);
	assert_eq!(set.estimate(0, "count"), Value::F32(32.0));
	assert_eq!(set.estimate(0, "rays"), Value::F32(32.0));
	assert_eq!(set.record(0, "irradiance"), Value::Vec4F16(expected.map(f16::from_f32)));
	assert_eq!(set.record(0, "weight"), Value::F32(0.25));
}

/// Verifies a young estimate averages its rays evenly: 32 new rays on top of the 96 it holds weigh a quarter, and they
/// make the surfel mature.
#[test]
pub(super) fn surfel_integrate_averages_a_young_surfels_rays_evenly() {
	let passes = SurfelPasses::new();
	let mut set = SurfelSet::new(&passes);
	set.set_estimate(0, "mean", Value::Vec4F([1.0, 1.0, 1.0, 0.0]));
	let rays = settle_surfel(&passes, &mut set, 96.0, 96.0, 1.0);
	integrate_rays(&passes, &mut set, &rays, [([5.0, 5.0, 5.0], 1.0); 4], SETTLED_POINTS);

	assert_rgba_close(vec4(set.estimate(0, "mean")), [2.0, 2.0, 2.0, 0.25], 0.0001);
	assert_eq!(set.estimate(0, "count"), Value::F32(128.0));
	assert_eq!(set.record(0, "weight"), Value::F32(1.0));
}

/// Verifies a settled estimate counts a sample far above its recent light only up to eight deviations above its short
/// mean, so one bright frame barely moves the light lookups read.
#[test]
pub(super) fn surfel_integrate_clamps_fireflies() {
	let passes = SurfelPasses::new();
	let mut set = SurfelSet::new(&passes);
	for (member, value) in [
		("mean", [1.0, 1.0, 1.0, 0.5]),
		("short_mean", [1.0, 1.0, 1.0, 0.5]),
		("variance", [0.01; 4]),
	] {
		set.set_estimate(0, member, Value::Vec4F(value));
	}
	set.set_estimate(0, "blend", Value::F32(1.0));
	integrate_settled_surfel(&passes, &mut set, 400.0, 1.0, [([100.0, 100.0, 100.0], 1.0); 4]);

	// The clamped sample, 0.1 + 1.0 + 8 × 0.1 = 1.9, moves the short mean a tenth of the way.
	let short_mean = vec4(set.estimate(0, "short_mean"));
	assert_rgba_close(short_mean, [1.09, 1.09, 1.09, 0.55], 0.0001);
	let mean = vec4(set.estimate(0, "mean"));
	assert!(mean[..3].iter().all(|&channel| channel > 1.0 && channel < 1.01), "{mean:?}");
}

/// Verifies a settled estimate keeps converging on light that looks steady but is noisy: an error under a third of a
/// deviation, which the estimator's own catch-up leaves nearly alone, shrinks by more than half within 100 frames, as
/// it does in an even average of the frames the estimate holds.
#[test]
pub(super) fn surfel_integrate_keeps_converging_after_it_settles() {
	let passes = SurfelPasses::new();
	let mut set = SurfelSet::new(&passes);
	// The light alternates between 0 and 0.2 a frame, a mean of 0.1 with a deviation of 0.1, and the estimate starts
	// 0.03 above it.
	for (member, value) in [
		("mean", [0.13, 0.13, 0.13, 1.0]),
		("short_mean", [0.1, 0.1, 0.1, 1.0]),
		("variance", [0.01, 0.01, 0.01, 0.0]),
	] {
		set.set_estimate(0, member, Value::Vec4F(value));
	}
	set.set_estimate(0, "blend", Value::F32(1.0 / 32.0));
	let rays = settle_surfel(&passes, &mut set, 160.0, SETTLED_RECEIVED, 1.0);
	for frame in 0..100 {
		let light = if frame % 2 == 0 { 0.0 } else { 0.2 };
		integrate_rays(&passes, &mut set, &rays, [([light; 3], 1.0); 4], SETTLED_POINTS);
	}

	let mean = vec4(set.estimate(0, "mean"));
	assert!(mean[..3].iter().all(|&channel| (channel - 0.1).abs() < 0.015), "{mean:?}");
}

/// Verifies the hit fraction counts each ray the cosine-weighted distribution drew once and no ray the guide drew, while
/// the light keeps every ray's weight. Weighed like the light, the first frame's hit fraction would read 0.875 where
/// every ray hits, and 0.125 where only the guided rays do.
#[test]
pub(super) fn surfel_integrate_counts_only_cosine_rays_toward_the_hit_fraction() {
	let passes = SurfelPasses::new();
	// Half the rays from each distribution, weighted as a guide that holds most of its light in their cell weighs them.
	let ray = |radiance: f32, distance: f32, guided: bool| DrawnRay {
		radiance: [radiance; 3],
		distance,
		weight: if guided { 0.25 } else { 1.5 },
		guided,
		back_face: false,
	};

	let mut enclosed = SurfelSet::new(&passes);
	let rays = settle_surfel(&passes, &mut enclosed, 0.0, 0.0, 1.0);
	let drawn = [
		ray(4.0, 1.0, false),
		ray(4.0, 1.0, false),
		ray(4.0, 1.0, true),
		ray(4.0, 1.0, true),
	];
	integrate_drawn_rays(&passes, &mut enclosed, &rays, drawn, SETTLED_POINTS);
	// The light averages 4 × (1.5 + 1.5 + 0.25 + 0.25) / 4 = 3.5.
	assert_rgba_close(vec4(enclosed.estimate(0, "mean")), [3.5, 3.5, 3.5, 1.0], 0.0001);

	let mut open = SurfelSet::new(&passes);
	let rays = settle_surfel(&passes, &mut open, 0.0, 0.0, 1.0);
	let drawn = [
		ray(0.0, -1.0, false),
		ray(0.0, -1.0, false),
		ray(4.0, 1.0, true),
		ray(4.0, 1.0, true),
	];
	integrate_drawn_rays(&passes, &mut open, &rays, drawn, SETTLED_POINTS);
	assert_eq!(vec4(open.estimate(0, "mean"))[3], 0.0);
}

/// Verifies a frame whose rays all came from the guide moves the light and leaves the hit fraction as it was, for a
/// young estimate and for a settled one whose short mean strayed from its long mean.
#[test]
pub(super) fn surfel_integrate_keeps_the_hit_fraction_when_the_guide_drew_every_ray() {
	let passes = SurfelPasses::new();
	let guided = DrawnRay {
		radiance: [5.0; 3],
		distance: 1.0,
		weight: 1.0,
		guided: true,
		back_face: false,
	};

	let mut young = SurfelSet::new(&passes);
	young.set_estimate(0, "mean", Value::Vec4F([1.0, 1.0, 1.0, 0.25]));
	let rays = settle_surfel(&passes, &mut young, 96.0, 96.0, 1.0);
	integrate_drawn_rays(&passes, &mut young, &rays, [guided; 4], SETTLED_POINTS);
	// The 32 new rays weigh a quarter of the 128: 1 + (5 - 1) / 4 = 2.
	assert_rgba_close(vec4(young.estimate(0, "mean")), [2.0, 2.0, 2.0, 0.25], 0.0001);

	let mut settled = SurfelSet::new(&passes);
	for (member, value) in [
		("mean", [1.0, 1.0, 1.0, 0.9]),
		("short_mean", [1.0, 1.0, 1.0, 0.5]),
		("variance", [0.01, 0.01, 0.01, 0.0]),
	] {
		settled.set_estimate(0, member, Value::Vec4F(value));
	}
	settled.set_estimate(0, "blend", Value::F32(1.0));
	let rays = settle_surfel(&passes, &mut settled, 400.0, SETTLED_RECEIVED, 1.0);
	integrate_drawn_rays(&passes, &mut settled, &rays, [guided; 4], SETTLED_POINTS);
	assert_eq!(vec4(settled.estimate(0, "mean"))[3], 0.9);
	assert_eq!(vec4(settled.estimate(0, "short_mean"))[3], 0.5);
	assert_eq!(vec4(settled.estimate(0, "variance"))[3], 0.0);
}

/// Verifies a surfel's guide learns where its rays found light, the sky's light where they missed, and that the sum it
/// keeps for drawing rays stays the sum of its cells.
#[test]
pub(super) fn surfel_guide_stays_normalized_after_an_update() {
	let passes = SurfelPasses::new();
	let mut set = SurfelSet::new(&passes);
	integrate_settled_surfel(&passes, &mut set, 160.0, 1.0, SETTLED_RESULTS);
	// The sky turns on for the second frame, so only the rays that missed then learn it.
	set.environment_radiance = Texture::from_texels(1, 1, &[[0.5; 4]]);
	integrate_settled_surfel(&passes, &mut set, 164.0, 1.0, SETTLED_RESULTS);

	let guide = set.guide(0);
	let Value::F32(mass) = set.estimate(0, "guide_mass") else {
		panic!("Expected a guide mass.");
	};
	let sum: f32 = guide.iter().sum();
	assert!(mass > 0.0, "the hits should have taught the guide some light");
	assert!((mass - sum).abs() <= sum * 0.0001, "mass {mass} against the cells' sum {sum}");
	let cell = |point: [f32; 2]| (point[1] * 8.0) as usize * 8 + (point[0] * 8.0) as usize;
	assert!(guide[cell(SETTLED_POINTS[0])] > 0.0);
	assert!(
		guide[cell(SETTLED_POINTS[1])] > 0.0,
		"a miss should teach the guide the sky's light"
	);
	// No ray left toward the square's corner.
	assert_eq!(guide[cell([0.99, 0.99])], 0.0);
}

/// Verifies a surfel's radial depth follows a nearer hit five times faster than a farther one, counts a hit past twice
/// the surfel's radius, and a miss, as twice the radius, and fills an empty cell with its first ray as it is.
#[test]
pub(super) fn surfel_radial_depth_blends_nearer_hits_faster() {
	let passes = SurfelPasses::new();
	let reach = 2.0 * surfel_radius([0.5, 0.05, 0.5]);
	// Every ray leaves toward one direction, so the four fold into one cell, one after another.
	let toward = [[0.5, 0.5]; 4];
	let blend = |start: [f32; 4], rate: f32| {
		(0..4).fold(start, |cell, _| {
			std::array::from_fn(|moment| cell[moment] + (moments(reach)[moment] - cell[moment]) * rate)
		})
	};
	// Hits 1.5 m away, past the reach, are nearer than cells at 1 m; hits 0.5 m away, also past it, are farther than
	// cells at 0.1 m.
	for (start, distance, rate) in [(1.0, 1.5, 0.05), (0.1, 0.5, 0.01)] {
		let mut set = SurfelSet::new(&passes);
		set.set_depths(0, start);
		integrate_settled_surfel_toward(&passes, &mut set, 160.0, 1.0, [([1.0; 3], distance); 4], toward);

		let changed: Vec<usize> = (0..DEPTH_CELLS)
			.filter(|&cell| set.depth(0, cell) != moments(start))
			.collect();
		assert_eq!(changed.len(), 1, "cells at {start} m changed: {changed:?}");
		assert_rgba_close(set.depth(0, changed[0]), blend(moments(start), rate), 0.0001);
	}

	let mut set = SurfelSet::new(&passes);
	integrate_settled_surfel_toward(&passes, &mut set, 160.0, 1.0, [([0.0; 3], -1.0); 4], toward);
	let filled: Vec<[f32; 4]> = (0..DEPTH_CELLS)
		.map(|cell| set.depth(0, cell))
		.filter(|depth| depth[3] != 0.0)
		.collect();
	assert_eq!(filled.len(), 1, "cells the misses filled: {filled:?}");
	assert_rgba_close(filled[0], moments(reach), 0.0001);
}

/// Verifies a surfel's clearance reaches almost to twice its radius while every ray leaves the reach without a hit, and
/// stops just short of a wall once one ray hits it: the four-moment bound sees no shadow nearer than the wall, though
/// Cantelli's inequality, from the cell's mean and spread alone, can't clear any distance there.
#[test]
pub(super) fn surfel_clearance_stops_short_of_the_nearest_wall() {
	let passes = SurfelPasses::new();
	let reach = 2.0 * surfel_radius([0.5, 0.05, 0.5]);
	let clearance = |set: &SurfelSet| match set.clearances.read(0) {
		Ok(Value::F32(clearance)) => clearance,
		value => panic!("Unexpected clearance: {value:?}."),
	};

	let mut set = SurfelSet::new(&passes);
	integrate_settled_surfel(&passes, &mut set, 160.0, 1.0, [([0.0; 3], -1.0); 4]);
	let open = clearance(&set);
	assert!(
		open > 0.9 * reach && open < reach,
		"an open surfel's clearance {open} against its reach {reach}"
	);

	let wall = 0.1;
	integrate_settled_surfel(
		&passes,
		&mut set,
		160.0,
		1.0,
		[([0.0; 3], -1.0), ([0.0; 3], wall), ([0.0; 3], -1.0), ([0.0; 3], -1.0)],
	);
	let walled = clearance(&set);
	assert!(
		walled > 0.9 * wall && walled < wall,
		"the clearance {walled} should stop just short of the wall {wall} m away"
	);
}

/// Verifies the equal-area map sends the square's points to unit directions of the upper hemisphere and back, and
/// spreads them evenly in solid angle: half of a uniform grid of points lands within 60 degrees of the axis, the cap
/// that holds half of the hemisphere's solid angle.
#[test]
pub(super) fn surfel_hemisphere_map_round_trips_and_keeps_solid_angle() {
	let builtins = besl::Builtins::new();
	const MAP_STAND_IN: &str = "
use ::byte_engine::rendering::visibility::layouts::surfel_gi::*;
MapResults: struct {
	round_trip_error: f32,
	length_error: f32,
	below_horizon: u32,
	upper_half: u32,
}
results: descriptor<{ type: MapResults, binding: 0, access: read_write }>;
main: fn () -> void {
	for (let row: u32 = 0; row < 64; row = row + 1) {
		for (let column: u32 = 0; column < 64; column = column + 1) {
			let point: vec2f = vec2f((f32(column) + 0.5) / 64.0, (f32(row) + 0.5) / 64.0);
			let direction: vec3f = surfel_square_to_hemisphere(point);
			let back: vec2f = surfel_hemisphere_to_square(direction);
			results.round_trip_error = max(results.round_trip_error, max(abs(back.x - point.x), abs(back.y - point.y)));
			results.length_error = max(results.length_error, abs(length(direction) - 1.0));
			when direction.z < 0.0 {
				true => {
					results.below_horizon = results.below_horizon + 1;
				}
				false => {}
			}
			when direction.z > 0.5 {
				true => {
					results.upper_half = results.upper_half + 1;
				}
				false => {}
			}
		}
	}
}
";
	let program =
		compile(&besl::lex(&builtins, with_engine_modules(MAP_STAND_IN)).expect("the hemisphere map stand-in should link"));
	let mut results = program.buffer("results");
	let mut descriptors = program.bindings();
	descriptors.bind_buffer("results", &mut results);
	run_workgroup(&program, descriptors, &[Lane::default()]);

	let read = |member: &str| results.read(member).expect("map result");
	let Value::F32(round_trip) = read("round_trip_error") else {
		panic!()
	};
	let Value::F32(length) = read("length_error") else { panic!() };
	assert!(round_trip < 0.0001, "round trip error {round_trip}");
	assert!(length < 0.00001, "length error {length}");
	assert_eq!(read("below_horizon"), Value::U32(0));
	let Value::U32(upper) = read("upper_half") else { panic!() };
	// The grid's points sample the square's area, which the map keeps as solid angle.
	assert!(
		(upper as f32 / 4096.0 - 0.5).abs() < 0.03,
		"{upper} of 4096 points above z = 0.5"
	);
}

/// One sink whose camera sits at the grid origin and sees a wall [`WALL_DEPTH`] ahead in every resolve pixel.
pub(super) struct WallSink {
	pub(super) program: ExecutableProgram,
	pub(super) view: Buffer,
	pub(super) parameters: Buffer,
	pub(super) spawns: Buffer,
	pub(super) depth: Texture,
	pub(super) normals: Texture,
	/// The light and the weights the resolve accumulated. Without a previous frame's history, the light is the
	/// pixel's estimate and the first weight its confidence.
	pub(super) history: Texture,
	pub(super) weights: Texture,
}
