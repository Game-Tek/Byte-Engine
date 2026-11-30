//! Tests of how surfels spawn, validate, age, and die.

use super::*;

/// A scene of one quad, two triangles around its `corners` in order, placed once without a transform.
pub(super) fn quad_scene([a, b, c, d]: [[f32; 3]; 4]) -> AccelerationStructure {
	AccelerationStructure::new(
		vec![BottomLevelStructure::new(vec![vec![[a, b, c], [a, c, d]]])],
		vec![Instance {
			transform: [[1.0, 0.0, 0.0, 0.0], [0.0, 1.0, 0.0, 0.0], [0.0, 0.0, 1.0, 0.0]],
			custom_index: 0,
			mask: 0xFF,
			hit_group_offset: 0,
			bottom_level: 0,
		}],
	)
}

/// Verifies a surfel whose support ray found its surface once votes itself out when the surface moves away, while a
/// surfel whose surface the rays never found, such as one on a masked surface, lives on, and that each surfel is
/// checked on its own frames.
#[test]
pub(super) fn surfel_validate_votes_out_a_surfel_whose_surface_moved() {
	let passes = SurfelPasses::new();
	let mut set = SurfelSet::new(&passes);
	// Slot 0 lies on the floor, and slot 7 floats above it.
	set.place(0, [0.5, 0.0, 0.5], UP);
	set.place(7, [0.5, 1.0, 0.5], UP);
	let floor = floor_at(0.0);

	// Frame 1 checks neither: each slot checks on the frames where its slot plus the frame is a multiple of 8.
	passes.validate(&mut set, &floor, 1);
	assert_eq!(set.state(0, "supported"), 0);
	passes.validate(&mut set, &floor, 0);
	assert_eq!(set.state(0, "supported"), 1);
	passes.validate(&mut set, &floor, 1);
	assert_eq!(set.state(7, "supported"), 0);
	assert_eq!(set.state(7, "touched"), 0, "a surfel never supported should live on");

	// The floor drops half a meter, out of reach of the surfel that lay on it.
	passes.validate(&mut set, &floor_at(-0.5), 8);
	assert_eq!(set.state(0, "touched"), KILL);
	assert_eq!(set.pool_count("lost"), 1);
}

/// Verifies a mature surfel whose rays keep hitting the backs of surfaces, as under a box that now covers it, votes
/// itself out within a few updates, while one whose rays hit a back face now and then lives on.
#[test]
pub(super) fn surfel_integrate_votes_out_a_surfel_buried_in_geometry() {
	let passes = SurfelPasses::new();
	let ray = |back_face: bool| DrawnRay {
		radiance: [0.0; 3],
		distance: 0.05,
		weight: 1.0,
		guided: false,
		back_face,
	};

	let mut buried = SurfelSet::new(&passes);
	let rays = settle_surfel(&passes, &mut buried, 400.0, SETTLED_RECEIVED, 1.0);
	for update in 0..3 {
		integrate_drawn_rays(&passes, &mut buried, &rays, [ray(true); 4], SETTLED_POINTS);
		assert_eq!(buried.state(0, "touched"), 0, "update {update}");
	}
	// Its share of back faces passes one half on the fourth update: 1 - 0.8⁴ = 0.59.
	integrate_drawn_rays(&passes, &mut buried, &rays, [ray(true); 4], SETTLED_POINTS);
	assert_eq!(buried.state(0, "touched"), KILL);
	assert_eq!(buried.pool_count("lost"), 1);

	let mut grazing = SurfelSet::new(&passes);
	let rays = settle_surfel(&passes, &mut grazing, 400.0, SETTLED_RECEIVED, 1.0);
	for _ in 0..20 {
		integrate_drawn_rays(
			&passes,
			&mut grazing,
			&rays,
			[ray(true), ray(false), ray(false), ray(false)],
			SETTLED_POINTS,
		);
	}
	assert_eq!(grazing.state(0, "touched"), 0);
}

/// Verifies a settled surfel's long mean forgets its rays with the frames since its last update: after 480 frames
/// without rays, as a full pool may leave a surfel, it holds e⁻² of them, so new light moves it about seven times as
/// far as right after an update.
#[test]
pub(super) fn surfel_integrate_forgets_old_rays_with_elapsed_frames() {
	let passes = SurfelPasses::new();
	let mut moved = Vec::new();
	for elapsed in [0, 480] {
		let mut set = SurfelSet::new(&passes);
		for (member, value) in [
			("mean", [1.0, 1.0, 1.0, 1.0]),
			("short_mean", [1.0, 1.0, 1.0, 1.0]),
			("variance", [0.01; 4]),
		] {
			set.set_estimate(0, member, Value::Vec4F(value));
		}
		set.set_estimate(0, "blend", Value::F32(1.0 / 32.0));
		let rays = settle_surfel(&passes, &mut set, 400.0, SETTLED_RECEIVED, 1.0);
		set.parameters.write("frame_index", Value::U32(elapsed)).expect("frame index");
		integrate_rays(&passes, &mut set, &rays, [([1.2; 3], 1.0); 4], SETTLED_POINTS);
		assert_eq!(set.estimate(0, "updated"), Value::U32(elapsed));
		moved.push(vec4(set.estimate(0, "mean"))[0] - 1.0);
	}
	// The light moves the mean by 0.2 times 4 / 404 right after an update, and by 0.2 times 4 / (400 e⁻² + 4) later.
	assert!((moved[0] - 0.2 * 4.0 / 404.0).abs() < 0.0005, "{moved:?}");
	assert!(
		(moved[1] - 0.2 * 4.0 / (400.0 * (-2.0f32).exp() + 4.0)).abs() < 0.001,
		"{moved:?}"
	);
}

/// Verifies a tile with an uncovered area asks for a surfel at a pixel no surfel reaches, though pixels the nearby
/// surfel barely covers also qualify and come first in the tile.
#[test]
pub(super) fn surfel_resolve_elects_the_least_covered_pixel_of_an_uncovered_tile() {
	let passes = SurfelPasses::new();
	let mut set = SurfelSet::new(&passes);
	let mut sink = WallSink::new();
	let surfel = WallSink::wall_point([1, 1]);
	set.place(0, surfel, WALL_NORMAL);
	passes.run_grid(&mut set);
	sink.resolve(&mut set);

	assert_eq!(sink.spawn("requested"), Value::U32(1));
	let Value::Vec3F(position) = sink.spawn("position") else {
		panic!("Expected a spawn position.");
	};
	assert!(
		distance(position, surfel) > NEAR_RADIUS * LOOKUP_SCALE,
		"The spawn at {position:?} should lie beyond the reach of the surfel at {surfel:?}."
	);
	assert!(
		(position[2] - WALL_DEPTH).abs() < 0.0001,
		"The spawn at {position:?} should lie on the wall."
	);
	assert_eq!(sink.spawn("normal"), Value::U32(encode_normal(WALL_NORMAL)));
}

/// Verifies a pixel that many overlapping surfels cover votes to kill one of them, the heaviest, and only that one.
#[test]
pub(super) fn surfel_resolve_kills_the_heaviest_surfel_of_an_overcrowded_pixel() {
	let passes = SurfelPasses::new();
	let mut set = SurfelSet::new(&passes);
	let mut sink = WallSink::new();
	let stacked = 0..5;
	for slot in stacked.clone() {
		set.place(slot, WallSink::wall_point([3, 3]), WALL_NORMAL);
	}
	passes.run_grid(&mut set);
	sink.resolve(&mut set);

	let killed: Vec<u32> = stacked.filter(|&slot| set.state(slot, "touched") == KILL).collect();
	assert_eq!(
		killed.len(),
		1,
		"Expected one stacked surfel to be voted out, found {killed:?}."
	);
}

/// Verifies a tile gathers its surfels' light every other frame and keeps its pixels' history in between, and that a
/// pixel whose history holds little gathers in every frame, so a newly seen surface takes its light at once.
#[test]
pub(super) fn surfel_resolve_gathers_every_other_frame_unless_the_history_is_weak() {
	let passes = SurfelPasses::new();
	let mut set = SurfelSet::new(&passes);
	let mut sink = WallSink::new();
	let lit = [1.0, 1.0, 1.0, 0.5];
	set.place(0, WallSink::wall_point([3, 3]), WALL_NORMAL);
	set.set_record(0, "irradiance", Value::Vec4F16(lit.map(f16::from_f32)));
	set.set_record(0, "weight", Value::F32(1.0));
	passes.run_grid(&mut set);
	// Close enough to the surfel's light that the blend reads it as noise, not a change.
	let history = [0.9, 0.9, 0.9, 0.5];
	let gather = |set: &mut SurfelSet, sink: &mut WallSink, frame: u32, confidence: f32| {
		set.parameters.write("frame_index", Value::U32(frame)).expect("frame index");
		sink.resolve_over_history(set, history, confidence);
		(sink.light([3, 3]), sink.confidence([3, 3]))
	};

	// The resolve's only tile takes its turn in even frames. In an odd one, its settled history stays as it was.
	let (light, confidence) = gather(&mut set, &mut sink, 1, 16.0);
	assert_rgba_close(light, history, 0.00001);
	assert!((confidence - 16.0).abs() < 0.001, "{confidence}");
	// In its turn, the surfel's light blends in by its full confidence.
	let (light, confidence) = gather(&mut set, &mut sink, 2, 16.0);
	assert_rgba_close(
		light,
		std::array::from_fn(|channel| (history[channel] * 16.0 + lit[channel]) / 17.0),
		0.001,
	);
	assert!((confidence - 17.0).abs() < 0.001, "{confidence}");
	// A weak history gathers out of turn.
	let (light, confidence) = gather(&mut set, &mut sink, 1, 2.0);
	assert_rgba_close(
		light,
		std::array::from_fn(|channel| (history[channel] * 2.0 + lit[channel]) / 3.0),
		0.001,
	);
	assert!((confidence - 3.0).abs() < 0.001, "{confidence}");
}

/// Verifies the allocator takes slots from the free stack while it holds any, then slots no surfel has used, and
/// spawns nothing once both run out; a spawn starts with its parent's light, which lookups trust as much as 32 of its
/// own rays.
#[test]
pub(super) fn surfel_allocate_spawns_from_the_free_stack_until_it_is_empty() {
	let passes = SurfelPasses::new();
	let program = asset!("surfel-allocate.besl");
	let requests = [[0.5, 0.05, 0.5], [1.5, 0.05, 0.5], [2.5, 0.05, 0.5]];
	let parent_light = [0.5, 0.25, 0.125, 1.0].map(f16::from_f32);

	// A pool of four slots: first with slots 0 and 2 live and 1 and 3 free again, then with two slots never used.
	for (high_water, live, free, expected) in [(4, [0, 2], vec![3, 1], vec![1, 3]), (2, [0, 1], vec![], vec![2, 3])] {
		let mut set = SurfelSet::new(&passes);
		set.parameters
			.write("surfel_capacity", Value::U32(4))
			.expect("surfel capacity");
		for slot in live {
			set.place(slot, [-1.0, 0.05, 0.0], UP);
			set.set_state(slot, "life", 7);
		}
		set.set_record(0, "irradiance", Value::Vec4F16(parent_light));
		for (index, slot) in free.iter().enumerate() {
			set.free.write(index, Value::U32(*slot)).expect("free slot");
		}
		set.set_pool_count("free_count", free.len() as u32);
		set.set_pool_count("high_water", high_water);

		let mut parameters = program.buffer("surfel_resolve_parameters");
		parameters
			.write("spawn_tile_count", Value::U32(requests.len() as u32 + 1))
			.expect("spawn tile count");
		let mut spawns = program.array_buffer("surfel_spawns", requests.len() + 1);
		for (tile, position) in requests.iter().enumerate() {
			for (member, value) in [
				("position", Value::Vec3F(*position)),
				("normal", Value::U32(encode_normal(UP))),
				("parent", Value::U32(if tile == 0 { 0 } else { NO_SURFEL })),
				("requested", Value::U32(1)),
			] {
				spawns.write(Place::from(tile).member(member), value).expect("spawn request");
			}
		}

		let lanes: Vec<_> = (0..64)
			.map(|lane| Lane {
				thread_idx: lane,
				thread_id: [lane, 0],
				..Lane::default()
			})
			.collect();
		let mut descriptors = program.bindings();
		set.bind(&program, &mut descriptors);
		descriptors.bind_buffer("surfel_resolve_parameters", &mut parameters);
		descriptors.bind_buffer("surfel_spawns", &mut spawns);
		run_workgroup(&program, descriptors, &lanes);

		let spawned: Vec<u32> = (0..4).filter(|&slot| set.state(slot, "life") == 1).collect();
		assert_eq!(spawned, expected, "high water {high_water}");
		assert_eq!(set.pool_count("free_count"), 0);
		assert_eq!(set.pool_count("high_water"), 4);
		assert_eq!(set.pool_count("spawned"), 2);
		let mut positions = Vec::new();
		for slot in spawned {
			assert_eq!(set.state(slot, "cell"), NO_SURFEL);
			let Value::Vec3F(position) = set.record(slot, "position") else {
				panic!("Expected a surfel position.");
			};
			let (light, prior) = if position == requests[0] {
				(parent_light, 32.0)
			} else {
				([f16::ZERO; 4], 0.0)
			};
			assert_eq!(
				set.record(slot, "irradiance"),
				Value::Vec4F16(light),
				"surfel at {position:?}"
			);
			assert_eq!(set.record(slot, "weight"), Value::F32(prior / MATURE_RAYS));
			// The estimate starts from the same light, worth the prior's rays, which the surfel's own rays outweigh.
			assert_eq!(set.estimate(slot, "mean"), Value::Vec4F(light.map(f16::to_f32)));
			assert_eq!(set.estimate(slot, "count"), Value::F32(prior));
			assert_eq!(set.estimate(slot, "rays"), Value::F32(prior));
			positions.push(position);
		}
		assert!(
			positions.iter().all(|position| requests.contains(position)) && positions[0] != positions[1],
			"Expected two distinct requested positions, found {positions:?}."
		);
	}
}

/// The temporal fixtures' half-resolution image: one 8 × 8 workgroup.
pub(super) const TEMPORAL_EXTENT: u32 = 8;
/// The spatial fixtures' half-resolution image, wide enough for the farthest spiral taps around its center and for a
/// first fallback ring.
pub(super) const SPATIAL_EXTENT: u32 = 64;
/// The depth of the camera-facing wall the temporal and spatial fixtures see.
pub(super) const RECONSTRUCTION_DEPTH: f32 = 5.0;
