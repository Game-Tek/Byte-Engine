//! Tests of how surfels spawn, validate, age, and die.

use super::*;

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

#[test]
pub(super) fn surfel_validate_votes_out_a_surfel_whose_surface_moved() {
	let passes = SurfelPasses::new();
	let mut set = SurfelSet::new(&passes);
	set.place(0, [0.5, 0.0, 0.5], UP);
	set.place(7, [0.5, 1.0, 0.5], UP);
	let floor = floor_at(0.0);

	passes.validate(&mut set, &floor, 1);
	assert_eq!(set.state(0, "supported"), 0);
	passes.validate(&mut set, &floor, 0);
	assert_eq!(set.state(0, "supported"), 1);
	passes.validate(&mut set, &floor, 1);
	assert_eq!((set.state(7, "supported"), set.state(7, "touched")), (0, 0));

	passes.validate(&mut set, &floor_at(-0.5), 8);
	assert_eq!((set.state(0, "touched"), set.pool_count("lost")), (KILL, 1));
}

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
	integrate_drawn_rays(&passes, &mut buried, &rays, [ray(true); 4], SETTLED_POINTS);
	assert_eq!((buried.state(0, "touched"), buried.pool_count("lost")), (KILL, 1));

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

#[test]
pub(super) fn surfel_integrate_forgets_old_rays_with_elapsed_frames() {
	let passes = SurfelPasses::new();
	let moved: Vec<f32> = [0, 480]
		.into_iter()
		.map(|elapsed| {
			let mut set = SurfelSet::new(&passes);
			for (m, v) in [("mean", [1.0; 4]), ("short_mean", [1.0; 4]), ("variance", [0.01; 4])] {
				set.set_estimate(0, m, Value::Vec4F(v));
			}
			set.set_estimate(0, "blend", Value::F32(1.0 / 32.0));
			let rays = settle_surfel(&passes, &mut set, 400.0, SETTLED_RECEIVED, 1.0);
			set.parameters.write("frame_index", Value::U32(elapsed)).expect("frame_index");
			integrate_rays(&passes, &mut set, &rays, [([1.2; 3], 1.0); 4], SETTLED_POINTS);
			assert_eq!(set.estimate(0, "updated"), Value::U32(elapsed));
			vec4(set.estimate(0, "mean"))[0] - 1.0
		})
		.collect();
	assert!((moved[0] - 0.2 * 4.0 / 404.0).abs() < 0.0005, "{moved:?}");
	assert!(
		(moved[1] - 0.2 * 4.0 / (400.0 * (-2.0f32).exp() + 4.0)).abs() < 0.001,
		"{moved:?}"
	);
}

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
	let Value::Vec3F(pos) = sink.spawn("position") else {
		panic!("spawn position")
	};
	assert!(distance(pos, surfel) > NEAR_RADIUS * LOOKUP_SCALE, "{pos:?}");
	assert!((pos[2] - WALL_DEPTH).abs() < 0.0001, "{pos:?}");
	assert_eq!(sink.spawn("normal"), Value::U32(encode_normal(WALL_NORMAL)));
}

#[test]
pub(super) fn surfel_resolve_kills_the_heaviest_surfel_of_an_overcrowded_pixel() {
	let passes = SurfelPasses::new();
	let mut set = SurfelSet::new(&passes);
	let mut sink = WallSink::new();
	for slot in 0..5 {
		set.place(slot, WallSink::wall_point([3, 3]), WALL_NORMAL);
	}
	passes.run_grid(&mut set);
	sink.resolve(&mut set);

	let killed = (0..5).filter(|&s| set.state(s, "touched") == KILL).count();
	assert_eq!(killed, 1);
}

#[test]
pub(super) fn surfel_resolve_gathers_every_fourth_frame_unless_the_history_is_weak() {
	let passes = SurfelPasses::new();
	let mut set = SurfelSet::new(&passes);
	let mut sink = WallSink::new();
	let lit = [1.0, 1.0, 1.0, 0.5];
	set.place(0, WallSink::wall_point([3, 3]), WALL_NORMAL);
	set.set_record(0, "irradiance", Value::Vec4F16(lit.map(f16::from_f32)));
	set.set_record(0, "weight", Value::F32(1.0));
	passes.run_grid(&mut set);
	let history = [0.9, 0.9, 0.9, 0.5];

	for (frame, conf, expected_light, expected_conf) in [
		(1, 16.0, history, 16.0),
		(4, 16.0, std::array::from_fn(|c| (history[c] * 16.0 + lit[c]) / 17.0), 17.0),
		(1, 2.0, std::array::from_fn(|c| (history[c] * 2.0 + lit[c]) / 3.0), 3.0),
	] {
		set.parameters.write("frame_index", Value::U32(frame)).expect("frame_index");
		sink.resolve_over_history(&mut set, history, conf);
		assert_rgba_close(sink.light([3, 3]), expected_light, 0.001);
		assert!((sink.confidence([3, 3]) - expected_conf).abs() < 0.001);
	}
}

#[test]
pub(super) fn surfel_allocate_spawns_from_the_free_stack_until_it_is_empty() {
	let passes = SurfelPasses::new();
	let program = asset!("surfel-allocate.besl");
	let requests = [[0.5, 0.05, 0.5], [1.5, 0.05, 0.5], [2.5, 0.05, 0.5]];
	let parent_light = [0.5, 0.25, 0.125, 1.0].map(f16::from_f32);

	for (high_water, live, free, expected) in [(4, [0, 2], vec![3, 1], vec![1, 3]), (2, [0, 1], vec![], vec![2, 3])] {
		let mut set = SurfelSet::new(&passes);
		set.parameters.write("surfel_capacity", Value::U32(4)).expect("cap");
		for slot in live {
			set.place(slot, [-1.0, 0.05, 0.0], UP);
			set.set_state(slot, "life", 7);
		}
		set.set_record(0, "irradiance", Value::Vec4F16(parent_light));
		for (i, slot) in free.iter().enumerate() {
			set.free.write(i, Value::U32(*slot)).expect("free");
		}
		set.set_pool_count("free_count", free.len() as u32);
		set.set_pool_count("high_water", high_water);

		let mut parameters = program.buffer("surfel_resolve_parameters");
		parameters
			.write("spawn_tile_count", Value::U32(requests.len() as u32 + 1))
			.expect("tiles");
		let mut spawns = program.array_buffer("surfel_spawns", requests.len() + 1);
		for (tile, pos) in requests.iter().enumerate() {
			for (m, v) in [
				("position", Value::Vec3F(*pos)),
				("normal", Value::U32(encode_normal(UP))),
				("parent", Value::U32(if tile == 0 { 0 } else { NO_SURFEL })),
				("requested", Value::U32(1)),
			] {
				spawns.write(Place::from(tile).member(m), v).expect(m);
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

		let spawned: Vec<u32> = (0..4).filter(|&s| set.state(s, "life") == 1).collect();
		assert_eq!(spawned, expected, "high_water={high_water}");
		assert_eq!(
			(
				set.pool_count("free_count"),
				set.pool_count("high_water"),
				set.pool_count("spawned")
			),
			(0, 4, 2)
		);
		let mut positions = Vec::new();
		for slot in spawned {
			assert_eq!(set.state(slot, "cell"), NO_SURFEL);
			let Value::Vec3F(pos) = set.record(slot, "position") else {
				panic!("pos")
			};
			let (light, prior) = if pos == requests[0] {
				(parent_light, 32.0)
			} else {
				([f16::ZERO; 4], 0.0)
			};
			assert_eq!(set.record(slot, "irradiance"), Value::Vec4F16(light));
			assert_eq!(set.record(slot, "weight"), Value::F32(prior / MATURE_RAYS));
			assert_eq!(set.estimate(slot, "mean"), Value::Vec4F(light.map(f16::to_f32)));
			assert_eq!(set.estimate(slot, "count"), Value::F32(prior));
			assert_eq!(set.estimate(slot, "rays"), Value::F32(prior));
			positions.push(pos);
		}
		assert!(positions.iter().all(|p| requests.contains(p)) && positions[0] != positions[1]);
	}
}

pub(super) const TEMPORAL_EXTENT: u32 = 8;
pub(super) const SPATIAL_EXTENT: u32 = 64;
pub(super) const RECONSTRUCTION_DEPTH: f32 = 5.0;
