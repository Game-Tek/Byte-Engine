use resource_management::{
	Reference,
	resources::{
		geometry::animation::{Animation, ClipEvent, NodeTrack, RotationCurve, TranslationCurve},
		geometry::skeleton::{LocalTransform, Skeleton},
	},
};

use super::super::tests::{TEST_FRAME_RATE, packed_test_animation_bytes, test_animation, test_motion, test_motion_from};
use super::*;
use crate::{MediaTime, animation::test_node};

fn ready(result: Result<Option<AnimationGraphPose<'_>>, AnimationGraphPlayerError>) -> AnimationGraphPose<'_> {
	result
		.expect("animation evaluation should succeed")
		.expect("resident initial clip should produce a pose")
}

#[test]
fn player_prefetches_direct_neighbors_as_it_enters_graph_states() {
	let idle_animation = test_animation("idle", 0.0);
	let start_animation = test_animation("start", 1.0);
	let byte_budget = packed_test_animation_bytes("idle", 0.0)
		+ packed_test_animation_bytes("start", 1.0)
		+ packed_test_animation_bytes("walk", 2.0)
		+ packed_test_animation_bytes("backward", -1.0);
	let mut pool = AnimationPool::detached(byte_budget);
	pool.admit("idle.animation".into(), idle_animation);

	let builder = AnimationGraph::builder();
	let idle = builder.state("idle").with(AnimationClip::looping("idle.animation"));
	let walk = builder.state("walk").with(AnimationClip::looping("walk.animation"));
	let backward = builder.state("backward").with(AnimationClip::looping("backward.animation"));
	let _unrelated = builder.state("unrelated").with(AnimationClip::looping("unrelated.animation"));
	let start_walk = idle
		.to(walk)
		.with(AnimationClip::once("start.animation"))
		.when(MediaTime::ZERO);
	idle.to(backward).when(MediaTime::ZERO);
	let mut graph = builder.build(idle).expect("graph should build");
	let mut player = pool.create_player(&graph, None);

	assert!(!pool.entries.contains_key("start.animation"));
	player
		.advance(&mut graph, MediaTime::ZERO, idle.id(), &mut pool)
		.expect("enters the initial idle state");

	assert!(pool.entries.contains_key("start.animation"));
	assert!(pool.entries.contains_key("backward.animation"));
	assert!(!pool.entries.contains_key("walk.animation"));
	assert!(!pool.entries.contains_key("unrelated.animation"));

	pool.admit("start.animation".into(), start_animation);
	player
		.advance(&mut graph, MediaTime::ZERO, walk.id(), &mut pool)
		.expect("starts the walk transition clip");

	assert_eq!(player.state(), Some(start_walk.id()));
	assert!(pool.entries.contains_key("walk.animation"));
	assert!(!pool.entries.contains_key("unrelated.animation"));
}

#[test]
fn player_returns_root_motion_and_removes_it_from_the_visual_pose() {
	let mut pool = pool_with(vec![
		("idle.animation", test_animation("idle", 1.0)),
		("run.animation", test_animation("run", 3.0)),
	]);

	let builder = AnimationGraph::builder();
	let idle = builder.state("idle").with(AnimationClip::looping("idle.animation"));
	let run = builder.state("run").with(AnimationClip::looping("run.animation"));
	idle.to(run).when(MediaTime::ZERO);
	let mut graph = builder.build(idle).expect("graph should build");
	let mut player = pool.create_player(&graph, Some(RootMotionSettings::full("root")));

	let initial = ready(player.advance(&mut graph, MediaTime::ZERO, idle.id(), &mut pool));

	assert_eq!(initial.local_pose[0], LocalTransform::identity());
	let root_motion = ready(player.advance(&mut graph, MediaTime::from_millis(500), idle.id(), &mut pool)).root_motion;

	assert_eq!(root_motion.translation, math::Vector::new(0.5, 0.0, 0.0));
	assert_eq!(
		ready(player.advance(&mut graph, MediaTime::ZERO, idle.id(), &mut pool)).local_pose[0].translation,
		math::Vector::zero()
	);

	let switched = ready(player.advance(&mut graph, MediaTime::ZERO, run.id(), &mut pool));

	assert_eq!(switched.root_motion.translation, math::Vector::zero());
	assert_eq!(player.state(), Some(run.id().into()));
	assert_eq!(
		ready(player.advance(&mut graph, MediaTime::from_millis(500), run.id(), &mut pool))
			.root_motion
			.translation,
		math::Vector::new(1.5, 0.0, 0.0)
	);
	assert_eq!(
		ready(player.advance(&mut graph, MediaTime::from_millis(750), run.id(), &mut pool))
			.root_motion
			.translation,
		math::Vector::new(2.25, 0.0, 0.0)
	);
}

#[test]
fn players_sharing_a_graph_play_as_each_would_alone() {
	let clips = || {
		pool_with(vec![
			("idle.animation", test_animation("idle", 1.0)),
			("run.animation", test_animation("run", 3.0)),
		])
	};
	let graph = || {
		let builder = AnimationGraph::builder();
		let idle = builder.state("idle").with(AnimationClip::looping("idle.animation"));
		let run = builder.state("run").with(AnimationClip::looping("run.animation"));
		idle.to(run).when(MediaTime::from_millis(200));
		run.to(idle).when(MediaTime::from_millis(200));
		(builder.build(idle).expect("graph should build"), idle.id(), run.id())
	};
	let (mut shared, idle, run) = graph();
	let (mut alone, alone_idle, alone_run) = graph();
	let mut shared_pool = clips();
	let mut alone_pool = clips();

	// The first player enters every state before the second exists, so the second plays from what the graph bound.
	let mut first = shared_pool.create_player(&shared, Some(RootMotionSettings::full("root")));
	for (delta, state) in [(0, run), (300, run), (100, idle), (300, idle)] {
		ready(first.advance(&mut shared, MediaTime::from_millis(delta), state, &mut shared_pool));
	}
	let mut second = shared_pool.create_player(&shared, Some(RootMotionSettings::full("root")));
	let mut solo = alone_pool.create_player(&alone, Some(RootMotionSettings::full("root")));

	for (delta, requested) in [(0, false), (300, false), (100, true), (150, true), (250, true), (100, false)] {
		let delta = MediaTime::from_millis(delta);
		let (state, alone_state) = if requested { (run, alone_run) } else { (idle, alone_idle) };
		// The first player keeps playing elsewhere in the graph between the other two's frames.
		ready(first.advance(&mut shared, MediaTime::from_millis(70), run, &mut shared_pool));
		let shared_pose = ready(second.advance(&mut shared, delta, state, &mut shared_pool));
		let solo_pose = ready(solo.advance(&mut alone, delta, alone_state, &mut alone_pool));

		assert_eq!(shared_pose.local_pose, solo_pose.local_pose);
		assert_eq!(shared_pose.global_pose, solo_pose.global_pose);
		assert_eq!(shared_pose.root_motion, solo_pose.root_motion);
	}
}

#[test]
fn round_robins_play_their_next_clip_each_time_a_player_enters_them() {
	let mut pool = pool_with(vec![
		("idle.animation", test_animation("idle", 0.0)),
		("first.animation", test_animation("first", 1.0)),
		("second.animation", test_animation("second", 2.0)),
		("third.animation", test_animation("third", 3.0)),
	]);
	let builder = AnimationGraph::builder();
	let idle = builder.state("idle").with(AnimationClip::looping("idle.animation"));
	let dead = builder.state("dead").round_robin([
		AnimationClip::once("first.animation"),
		AnimationClip::once("second.animation"),
		AnimationClip::once("third.animation"),
	]);
	builder.any_state_to(dead, MediaTime::ZERO);
	dead.to(idle).anytime(MediaTime::ZERO);
	let mut graph = builder.build(idle).expect("graph should build");

	// Enters the round robin from the idle, plays its clip to the end, and returns where the clip left the root.
	let fall = |player: &mut AnimationGraphPlayer, graph: &mut AnimationGraph, pool: &mut AnimationPool| {
		ready(player.advance(graph, MediaTime::ZERO, idle.id(), pool));
		ready(player.advance(graph, MediaTime::ZERO, dead.id(), pool));
		ready(player.advance(graph, MediaTime::from_millis(1000), dead.id(), pool)).local_pose[0]
			.translation
			.x()
	};

	let mut first = pool.create_player(&graph, None);
	let falls: Vec<f32> = (0..4).map(|_| fall(&mut first, &mut graph, &mut pool)).collect();
	assert_eq!(falls, [1.0, 2.0, 3.0, 1.0]);

	// Another player of the graph keeps its own turn.
	let mut second = pool.create_player(&graph, None);
	math::assert_float_eq!(fall(&mut second, &mut graph, &mut pool), 1.0);
}

#[test]
fn players_advanced_together_match_each_player_advanced_alone() {
	let mut pool = pool_with(vec![
		("idle.animation", test_animation("idle", 1.0)),
		("run.animation", test_animation("run", 3.0)),
	]);
	let builder = AnimationGraph::builder();
	let idle = builder.state("idle").with(AnimationClip::looping("idle.animation"));
	let run = builder.state("run").with(AnimationClip::looping("run.animation"));
	idle.to(run).anytime(MediaTime::from_millis(200));
	run.to(idle).anytime(MediaTime::from_millis(200));
	let mut graph = builder.build(idle).expect("graph should build");
	// Enough players that a crowd spreads over more than one lane wherever the machine has the lanes.
	let count = 3 * PLAYERS_PER_LANE;
	let mut crowd: Vec<_> = (0..count)
		.map(|_| pool.create_player(&graph, Some(RootMotionSettings::full("root"))))
		.collect();
	let mut alone: Vec<_> = (0..count)
		.map(|_| pool.create_player(&graph, Some(RootMotionSettings::full("root"))))
		.collect();
	let mut alley = crate::core::execution::alley::Alley::with_parallelism(4);

	for (frame, delta) in [0, 16, 16, 33, 8, 16, 50, 16, 16, 16].into_iter().enumerate() {
		let delta = MediaTime::from_millis(delta);
		// Each player switches between the states on its own schedule, so the crowd holds every phase of a blend.
		let request = |player: usize| if (frame + player) % 5 < 2 { run.id() } else { idle.id() };
		for (player, crowd) in crowd.iter_mut().enumerate() {
			crowd.request(request(player)).expect("requests come from the graph");
		}
		pool.advance_players(&mut crowd, std::slice::from_mut(&mut graph), delta, &mut alley)
			.expect("players should advance");

		for (player, (crowd, alone)) in crowd.iter().zip(&mut alone).enumerate() {
			let alone = ready(alone.advance(&mut graph, delta, request(player), &mut pool));
			let crowd = crowd.pose().expect("a resident initial clip gives every player a pose");
			assert_eq!(crowd.local_pose, alone.local_pose, "player {player} in frame {frame}");
			assert_eq!(crowd.global_pose, alone.global_pose, "player {player} in frame {frame}");
			assert_eq!(crowd.root_motion, alone.root_motion, "player {player} in frame {frame}");
			assert_eq!(crowd.state, alone.state, "player {player} in frame {frame}");
		}
	}
}

#[test]
fn player_cancels_loading_transition_states_and_completes_loaded_ones() {
	let idle_animation = test_animation("idle", 0.0);
	let start_animation = test_animation("start", 1.0);
	let walk_animation = test_animation("walk", 2.0);
	let byte_budget = packed_test_animation_bytes("idle", 0.0)
		+ packed_test_animation_bytes("start", 1.0)
		+ packed_test_animation_bytes("walk", 2.0);
	let mut pool = AnimationPool::detached(byte_budget);
	pool.admit("idle.animation".into(), idle_animation);

	let builder = AnimationGraph::builder();
	let idle = builder.state("idle").with(AnimationClip::looping("idle.animation"));
	let walk = builder.state("walk").with(AnimationClip::looping("walk.animation"));
	let start_walk = idle
		.to(walk)
		.with(AnimationClip::once("start.animation"))
		.when(MediaTime::ZERO);
	let mut graph = builder.build(idle).expect("graph should build");
	let mut player = pool.create_player(&graph, None);

	player
		.advance(&mut graph, MediaTime::ZERO, idle.id(), &mut pool)
		.expect("initial idle pose");
	player
		.advance(&mut graph, MediaTime::ZERO, walk.id(), &mut pool)
		.expect("queues start-walk clip");

	assert_eq!(player.state(), Some(idle.id()));
	player
		.advance(&mut graph, MediaTime::ZERO, idle.id(), &mut pool)
		.expect("cancels stale start-walk request");

	assert_eq!(player.state(), Some(idle.id()));

	pool.admit("start.animation".into(), start_animation);
	pool.admit("walk.animation".into(), walk_animation);
	player
		.advance(&mut graph, MediaTime::ZERO, walk.id(), &mut pool)
		.expect("starts transition state");

	assert_eq!(player.state(), Some(start_walk.id()));
	player
		.advance(&mut graph, MediaTime::from_seconds(1), idle.id(), &mut pool)
		.expect("finishes transition-state clip and enters its completion state despite the request changing");

	assert_eq!(player.state(), Some(walk.id()));
}

#[test]
fn player_enters_completion_states_in_the_frame_a_one_shot_ends() {
	let mut pool = pool_with(vec![
		("idle.animation", test_animation("idle", 0.0)),
		("start.animation", test_animation("start", 1.0)),
		("walk.animation", test_animation("walk", 2.0)),
	]);
	let builder = AnimationGraph::builder();
	let idle = builder.state("idle").with(AnimationClip::looping("idle.animation"));
	let walk = builder.state("walk").with(AnimationClip::looping("walk.animation"));
	let start_walk = idle
		.to(walk)
		.with(AnimationClip::once("start.animation"))
		.anytime(MediaTime::ZERO);
	let mut graph = builder.build(idle).expect("graph should build");
	let mut player = pool.create_player(&graph, Some(RootMotionSettings::full("root")));

	ready(player.advance(&mut graph, MediaTime::ZERO, idle.id(), &mut pool));
	ready(player.advance(&mut graph, MediaTime::ZERO, walk.id(), &mut pool));
	assert_eq!(player.state(), Some(start_walk.id()));
	ready(player.advance(&mut graph, MediaTime::from_millis(750), walk.id(), &mut pool));

	// The last 250 ms of the start clip move 0.25, and the 250 ms left over play the walk loop for another 0.5.
	let crossing = ready(player.advance(&mut graph, MediaTime::from_millis(500), walk.id(), &mut pool));
	math::assert_float_eq!(crossing.root_motion.translation.x(), 0.75);
	assert_eq!(player.state(), Some(walk.id()));

	// Playback continues from the carried-over walk time instead of repeating the start clip's last pose.
	let next = ready(player.advance(&mut graph, MediaTime::from_millis(250), walk.id(), &mut pool));
	math::assert_float_eq!(next.root_motion.translation.x(), 0.5);
}

#[test]
fn waiting_routes_start_in_the_frame_their_source_reaches_a_wait_frame() {
	let mut pool = pool_with(vec![
		("idle.animation", test_animation("idle", 1.0)),
		("walk.animation", test_animation("walk", 4.0)),
	]);
	let builder = AnimationGraph::builder();
	let idle = builder.state("idle").with(AnimationClip::looping("idle.animation"));
	let walk = builder.state("walk").with(AnimationClip::looping("walk.animation"));
	// Frame 5 of a 10 fps clip is half a second in.
	idle.to(walk).at_frame(5).anytime(MediaTime::ZERO);
	let mut graph = builder.build(idle).expect("graph should build");
	let mut player = pool.create_player(&graph, Some(RootMotionSettings::full("root")));

	ready(player.advance(&mut graph, MediaTime::ZERO, idle.id(), &mut pool));
	ready(player.advance(&mut graph, MediaTime::from_millis(200), idle.id(), &mut pool));
	ready(player.advance(&mut graph, MediaTime::from_millis(200), walk.id(), &mut pool));
	assert_eq!(player.state(), Some(idle.id()), "the route must wait for frame 5");
	assert_eq!(player.waiting_for(), Some(walk.id()));

	// Requesting another state cancels the wait.
	ready(player.advance(&mut graph, MediaTime::ZERO, idle.id(), &mut pool));
	assert_eq!(player.waiting_for(), None);

	// Idle plays the 100 ms up to frame 5, moving 0.1, and walk the 100 ms left over, moving 0.4.
	let crossing = ready(player.advance(&mut graph, MediaTime::from_millis(200), walk.id(), &mut pool));
	math::assert_float_eq!(crossing.root_motion.translation.x(), 0.5);
	assert_eq!(player.state(), Some(walk.id()));
	assert_eq!(player.waiting_for(), None);
}

#[test]
fn time_until_route_reports_the_nearest_wait_point_of_each_route() {
	let mut pool = pool_with(vec![
		("idle.animation", test_animation("idle", 1.0)),
		("walk.animation", test_animation("walk", 4.0)),
		("run.animation", test_animation("run", 4.0)),
	]);
	let builder = AnimationGraph::builder();
	let idle = builder.state("idle").with(AnimationClip::looping("idle.animation"));
	let walk = builder.state("walk").with(AnimationClip::looping("walk.animation"));
	let run = builder.state("run").with(AnimationClip::looping("run.animation"));
	let crouch = builder.state("crouch").with(AnimationClip::looping("idle.animation"));
	// Frames of a 10 fps clip: 2 is 200 ms in, 5 is 500 ms in and 8 is 800 ms in.
	idle.to(walk).at_frame(5).anytime(MediaTime::ZERO);
	idle.to(run).at_frames("idle.animation", [2, 8]).anytime(MediaTime::ZERO);
	idle.to(crouch).anytime(MediaTime::ZERO);
	let mut graph = builder.build(idle).expect("graph should build");
	let mut player = pool.create_player(&graph, Some(RootMotionSettings::full("root")));
	assert_eq!(
		player.time_until_route(&graph, walk.id()),
		None,
		"nothing plays before the initial clip loads"
	);

	ready(player.advance(&mut graph, MediaTime::ZERO, idle.id(), &mut pool));
	ready(player.advance(&mut graph, MediaTime::from_millis(300), idle.id(), &mut pool));
	let millis = |time: Option<MediaTime>| time.map(|time| (time.as_seconds_f32() * 1000.0).round() as i64);
	assert_eq!(millis(player.time_until_route(&graph, walk.id())), Some(200));
	assert_eq!(
		millis(player.time_until_route(&graph, run.id())),
		Some(500),
		"frame 2 has passed, so frame 8 is next"
	);
	assert_eq!(
		player.time_until_route(&graph, crouch.id()),
		Some(MediaTime::ZERO),
		"a route that does not wait starts at once"
	);
	assert_eq!(
		player.time_until_route(&graph, idle.id()),
		None,
		"the playing state has no route to itself"
	);

	// A looping source wraps around to the first wait point.
	ready(player.advance(&mut graph, MediaTime::from_millis(600), idle.id(), &mut pool));
	assert_eq!(millis(player.time_until_route(&graph, run.id())), Some(300));
}

#[test]
fn matching_routes_choose_the_earliest_supported_stop_and_keep_the_blend_position() {
	let mut pool = pool_with(vec![
		("forward.animation", test_animation("forward", 1.0)),
		("side.animation", test_animation("side", 1.0)),
		("idle.animation", test_animation("idle", 1.0)),
		("stop.animation", test_animation("stop", 1.0)),
	]);
	let builder = AnimationGraph::builder();
	let space = builder.planar_space("locomotion");
	let walk = space.state("walk").planar(
		AnimationBlend::new()
			.sample([0.0, 0.0], AnimationClip::looping("idle.animation"))
			.sample([1.0, 0.0], AnimationClip::looping("forward.animation"))
			.sample([0.0, 1.0], AnimationClip::looping("side.animation")),
	);
	let idle = space.state("idle").with(AnimationClip::looping("idle.animation"));
	let forward_only = walk
		.to(idle)
		.matching()
		.at_frames("forward.animation", [4])
		.with(AnimationClip::once("stop.animation"))
		.anytime(MediaTime::ZERO);
	let _late = walk
		.to(idle)
		.matching()
		.at_frames("forward.animation", [8])
		.at_frames("side.animation", [8])
		.with(AnimationClip::once("stop.animation"))
		.anytime(MediaTime::ZERO);
	let early = walk
		.to(idle)
		.matching()
		.at_frames("forward.animation", [5])
		.at_frames("side.animation", [5])
		.with(AnimationClip::once("stop.animation"))
		.anytime(MediaTime::ZERO);
	let _tie = walk
		.to(idle)
		.matching()
		.at_frames("forward.animation", [5])
		.at_frames("side.animation", [5])
		.with(AnimationClip::once("stop.animation"))
		.anytime(MediaTime::ZERO);
	let mut graph = builder.build(walk).unwrap();
	let mut player = pool.create_player(&graph, None);
	// The idle sample contributes too, but no alternative fits it. Only the fitted gait clips constrain selection.
	ready(player.advance(&mut graph, MediaTime::ZERO, walk.id().at([0.3, 0.3]), &mut pool));
	ready(player.advance(&mut graph, MediaTime::from_millis(300), walk.id().at([0.3, 0.3]), &mut pool));
	let wait = player.time_until_route(&graph, idle.id()).unwrap().as_seconds_f32();
	assert!((wait - 0.2).abs() < 1.0e-4);
	ready(player.advance(&mut graph, MediaTime::from_millis(250), idle.id(), &mut pool));
	assert_eq!(player.state(), Some(early.id()));
	ready(player.advance(&mut graph, MediaTime::from_millis(1100), idle.id(), &mut pool));
	assert_eq!(player.state(), Some(idle.id()));
	// A pure forward blend can take the earlier alternative that the mixed blend excluded.
	let mut forward = pool.create_player(&graph, None);
	ready(forward.advance(&mut graph, MediaTime::ZERO, walk.id().at([1.0, 0.0]), &mut pool));
	ready(forward.advance(&mut graph, MediaTime::from_millis(300), walk.id().at([1.0, 0.0]), &mut pool));
	ready(forward.advance(&mut graph, MediaTime::from_millis(150), idle.id(), &mut pool));
	assert_eq!(forward.state(), Some(forward_only.id()));
}

#[test]
fn routes_enter_their_target_at_an_entry_frame() {
	let mut pool = pool_with(vec![
		("idle.animation", test_animation("idle", 1.0)),
		("stop.animation", test_animation("stop", 1.0)),
		("walk.animation", test_animation("walk", 4.0)),
	]);
	let builder = AnimationGraph::builder();
	let idle = builder.state("idle").with(AnimationClip::looping("idle.animation"));
	let walk = builder.state("walk").with(AnimationClip::looping("walk.animation"));
	idle.to(walk).entering_at_frame("walk.animation", 5).anytime(MediaTime::ZERO);
	walk.to(idle)
		.entering_at_frame("idle.animation", 2)
		.with(AnimationClip::once("stop.animation"))
		.anytime(MediaTime::ZERO);
	let mut graph = builder.build(idle).expect("graph should build");
	let mut player = pool.create_player(&graph, None);

	ready(player.advance(&mut graph, MediaTime::ZERO, idle.id(), &mut pool));
	let entered = ready(player.advance(&mut graph, MediaTime::ZERO, walk.id(), &mut pool)).local_pose[0];
	assert_eq!(player.state(), Some(walk.id()));
	math::assert_float_eq!(entered.translation.x(), 2.0);

	// The stop clip's completion starts idle at frame 2 and plays the 100 ms left over from there.
	ready(player.advance(&mut graph, MediaTime::ZERO, idle.id(), &mut pool));
	let landed = ready(player.advance(&mut graph, MediaTime::from_millis(1100), idle.id(), &mut pool)).local_pose[0];
	assert_eq!(player.state(), Some(idle.id()));
	math::assert_float_eq!(landed.translation.x(), 0.3);
}

#[test]
fn one_shot_routes_start_from_the_pose_and_pace_of_their_source() {
	// The walk moves at 3 m/s and wraps every second; the stop picks up where frame 5 of the walk is, at x = 1.5. A
	// stop that keeps the walk's pace leaves the blend nothing to hide, so the pose must keep its pace across it. A
	// slower stop leaves a difference in pace the blend takes up, which a 250 ms blend at 30 fps spreads over more
	// than a frame; the waiting route used to count the stop's own travel as an offset and the plain one to decay
	// its offset over the frame it was measured at.
	for (stop_end, most) in [(3.0, 1e-3), (2.0, 0.06)] {
		for waits in [true, false] {
			let mut pool = pool_with(vec![
				("idle.animation", test_animation("idle", 0.0)),
				("walk.animation", test_animation("walk", 3.0)),
				(
					"stop.animation",
					test_motion_from("stop", [1.5, 0.0, 0.0], [stop_end, 0.0, 0.0], 0.5),
				),
			]);
			let builder = AnimationGraph::builder();
			let idle = builder.state("idle").with(AnimationClip::looping("idle.animation"));
			let walk = builder.state("walk").with(AnimationClip::looping("walk.animation"));
			let route = walk.to(idle);
			let route = if waits { route.at_frame(5) } else { route };
			route
				.with(AnimationClip::once("stop.animation"))
				.exit(MediaTime::from_millis(250))
				.anytime(MediaTime::from_millis(250));
			let mut graph = builder.build(walk).expect("graph should build");
			let mut player = pool.create_player(&graph, None);

			let frame = MediaTime::from_seconds_f32(1.0 / 30.0);
			ready(player.advance(&mut graph, MediaTime::ZERO, walk.id(), &mut pool));
			// The waiting route is asked for early and reaches frame 5 partway through a frame; the plain one is asked
			// for on the frame the walk reaches x = 1.5.
			let (lead, request_at) = if waits {
				(MediaTime::from_millis(380), 2)
			} else {
				(MediaTime::from_millis(500), 3)
			};
			ready(player.advance(&mut graph, lead - frame * 3, walk.id(), &mut pool));
			let positions: Vec<f32> = (0..12)
				.map(|index| {
					let requested = if index >= request_at { idle.id() } else { walk.id() };
					ready(player.advance(&mut graph, frame, requested, &mut pool)).local_pose[0]
						.translation
						.x()
				})
				.collect();
			let jolt = positions
				.windows(3)
				.map(|window| (window[2] - 2.0 * window[1] + window[0]).abs())
				.fold(0.0, f32::max);
			assert!(
				jolt < most,
				"a {} route into a stop ending at {stop_end} changed pace by {jolt} m per frame: {positions:?}",
				if waits { "waiting" } else { "plain" }
			);
		}
	}
}

#[test]
fn hand_over_near_a_frame_boundary_keeps_a_changing_blend_bounded() {
	let mut pool = pool_with(vec![
		("slow.animation", test_motion("slow", [1.0, 0.0, 0.0], 1.0)),
		("fast.animation", test_motion("fast", [3.0, 0.0, 0.0], 1.0)),
		("idle.animation", test_motion("idle", [0.0, 0.0, 0.0], 1.0)),
	]);
	let builder = AnimationGraph::builder();
	let space = builder.linear_space("speed");
	let idle = space.state("idle").with(AnimationClip::looping("idle.animation"));
	let walk = space.state("walk").linear(
		AnimationBlend::new()
			.sample(0.0, AnimationClip::looping("idle.animation"))
			.sample(1.0, AnimationClip::looping("idle.animation")),
	);
	idle.to(walk)
		.with(
			AnimationBlend::new()
				.sample(0.0, AnimationClip::once("slow.animation"))
				.sample(1.0, AnimationClip::once("fast.animation")),
		)
		.exit(MediaTime::from_millis(150))
		.anytime(MediaTime::ZERO);
	let mut graph = builder.build(idle).unwrap();
	let mut player = pool.create_player(&graph, None);
	ready(player.advance(&mut graph, MediaTime::ZERO, idle.id(), &mut pool));
	ready(player.advance(&mut graph, MediaTime::ZERO, walk.id().at(1.0), &mut pool));
	// A gait weight changes on the frame whose one-shot ends only a few microseconds into the frame.
	ready(player.advance(
		&mut graph,
		MediaTime::from_seconds_f32(0.999994),
		walk.id().at(1.0),
		&mut pool,
	));
	let pose = ready(player.advance(
		&mut graph,
		MediaTime::from_seconds_f32(1.0 / 60.0),
		walk.id().at(0.99),
		&mut pool,
	));
	let x = pose.local_pose[0].translation.x();
	assert!(
		(0.0..=3.1).contains(&x),
		"handover invented motion outside the authored poses: {x}"
	);
}

#[test]
fn hand_over_blends_across_a_loop_wrap_without_a_lurch() {
	let mut pool = pool_with(vec![
		("idle.animation", test_animation("idle", 0.0)),
		("stop.animation", test_animation("stop", 1.0)),
		("walk.animation", test_animation("walk", 4.0)),
	]);
	let builder = AnimationGraph::builder();
	let idle = builder.state("idle").with(AnimationClip::looping("idle.animation"));
	let walk = builder.state("walk").with(AnimationClip::looping("walk.animation"));
	idle.to(walk)
		.entering_at_frame("walk.animation", 10)
		.with(AnimationClip::once("stop.animation"))
		.exit(MediaTime::from_millis(1000))
		.anytime(MediaTime::ZERO);
	let mut graph = builder.build(idle).expect("graph should build");
	let mut player = pool.create_player(&graph, None);

	ready(player.advance(&mut graph, MediaTime::ZERO, idle.id(), &mut pool));
	ready(player.advance(&mut graph, MediaTime::ZERO, walk.id(), &mut pool));
	let before = ready(player.advance(&mut graph, MediaTime::from_millis(900), walk.id(), &mut pool)).local_pose[0];
	math::assert_float_eq!(before.translation.x(), 0.9);

	// The stop clip ends 100 ms in, and the walk, entered at its last frame, plays the 20 ms left over across its
	// wrap, where its root jumps back from 4 to 0. The blend hides that jump, and its velocity, measured inside one
	// cycle, moves the pose no faster than the walk does.
	let after = ready(player.advance(&mut graph, MediaTime::from_millis(120), walk.id(), &mut pool)).local_pose[0];
	assert_eq!(player.state(), Some(walk.id()));
	assert!(
		(after.translation.x() - before.translation.x()).abs() < 0.12 * 4.0,
		"the hand-over moved the root from {} to {}",
		before.translation.x(),
		after.translation.x()
	);
}

#[test]
fn player_inertializes_one_shot_exits_and_keeps_their_root_motion() {
	let mut pool = pool_with(vec![
		("idle.animation", test_animation("idle", 0.0)),
		("start.animation", test_animation("start", 1.0)),
		("walk.animation", test_animation("walk", 2.0)),
	]);
	let builder = AnimationGraph::builder();
	let idle = builder.state("idle").with(AnimationClip::looping("idle.animation"));
	let walk = builder.state("walk").with(AnimationClip::looping("walk.animation"));
	idle.to(walk)
		.with(AnimationClip::once("start.animation"))
		.exit(MediaTime::from_millis(500))
		.anytime(MediaTime::ZERO);
	let mut graph = builder.build(idle).expect("graph should build");

	let mut visual = pool.create_player(&graph, None);
	let mut moving = pool.create_player(&graph, Some(RootMotionSettings::full("root")));
	for player in [&mut visual, &mut moving] {
		ready(player.advance(&mut graph, MediaTime::ZERO, idle.id(), &mut pool));
		ready(player.advance(&mut graph, MediaTime::ZERO, walk.id(), &mut pool));
		ready(player.advance(&mut graph, MediaTime::from_millis(750), walk.id(), &mut pool));
	}

	// The start clip ends at x = 1 and the walk loop's leftover 250 ms sit at x = 0.5; the blend keeps the pose
	// between them instead of cutting to the walk loop.
	let crossing = ready(visual.advance(&mut graph, MediaTime::from_millis(500), walk.id(), &mut pool)).local_pose[0]
		.translation
		.x();
	assert!(
		crossing > 0.5 && crossing < 1.0,
		"blended pose should sit between both clips, got {crossing}"
	);
	assert_eq!(visual.state(), Some(walk.id()));
	let settled = ready(visual.advance(&mut graph, MediaTime::from_millis(500), walk.id(), &mut pool)).local_pose[0]
		.translation
		.x();
	math::assert_float_eq!(settled, 1.5);

	// Root motion stays continuous: the start clip's last 250 ms plus the walk loop's leftover 250 ms, then the
	// walk loop alone while the pose still blends.
	math::assert_float_eq!(
		ready(moving.advance(&mut graph, MediaTime::from_millis(500), walk.id(), &mut pool))
			.root_motion
			.translation
			.x(),
		0.75
	);
	math::assert_float_eq!(
		ready(moving.advance(&mut graph, MediaTime::from_millis(100), walk.id(), &mut pool))
			.root_motion
			.translation
			.x(),
		0.2
	);
}

/// Admits clips into a pool sized for exactly them.
fn pool_with(clips: Vec<(&str, PackedAnimationData)>) -> AnimationPool {
	let mut pool = AnimationPool::detached(clips.iter().map(|(_, clip)| clip.resident_bytes()).sum());
	for (id, clip) in clips {
		pool.admit(id.into(), clip);
	}
	pool
}

#[test]
fn linear_blends_mix_pose_and_root_motion_by_position() {
	let mut pool = pool_with(vec![
		("slow.animation", test_animation("slow", 1.0)),
		("fast.animation", test_animation("fast", 3.0)),
	]);
	let builder = AnimationGraph::builder();
	let speed = builder.state("speed").linear(
		AnimationBlend::new()
			.sample(1.0, AnimationClip::looping("fast.animation"))
			.sample(0.0, AnimationClip::looping("slow.animation")),
	);
	let mut graph = builder.build(speed).expect("graph should build");
	let mut visual = pool.create_player(&graph, None);
	let mut moving = pool.create_player(&graph, Some(RootMotionSettings::full("root")));

	ready(visual.advance(&mut graph, MediaTime::ZERO, speed.id().at(0.25), &mut pool));
	// A quarter of the way to the fast clip: 0.75 of the slow clip's 0.5 plus 0.25 of the fast clip's 1.5.
	let pose = ready(visual.advance(&mut graph, MediaTime::from_millis(500), speed.id().at(0.25), &mut pool));
	math::assert_float_eq!(pose.local_pose[0].translation.x(), 0.75);

	ready(moving.advance(&mut graph, MediaTime::ZERO, speed.id().at(0.25), &mut pool));
	let root_motion =
		ready(moving.advance(&mut graph, MediaTime::from_millis(500), speed.id().at(0.25), &mut pool)).root_motion;
	math::assert_float_eq!(root_motion.translation.x(), 0.75);
}

#[test]
fn blended_clips_share_one_phase_over_a_weighted_duration() {
	let mut pool = pool_with(vec![
		("short.animation", test_motion("short", [1.0, 0.0, 0.0], 1.0)),
		("long.animation", test_motion("long", [1.0, 0.0, 0.0], 3.0)),
	]);
	let builder = AnimationGraph::builder();
	let cycle = builder.state("cycle").linear(
		AnimationBlend::new()
			.sample(0.0, AnimationClip::looping("short.animation"))
			.sample(1.0, AnimationClip::looping("long.animation")),
	);
	let mut graph = builder.build(cycle).expect("graph should build");
	let mut player = pool.create_player(&graph, None);

	ready(player.advance(&mut graph, MediaTime::ZERO, cycle.id().at(0.5), &mut pool));
	// An even mix of 1 s and 3 s cycles lasts 2 s, so after 1 s both clips sit halfway through: x = 0.5 in each.
	let pose = ready(player.advance(&mut graph, MediaTime::from_seconds(1), cycle.id().at(0.5), &mut pool));
	math::assert_float_eq!(pose.local_pose[0].translation.x(), 0.5);
}

#[test]
fn planar_blends_move_toward_the_requested_direction() {
	let mut pool = pool_with(vec![
		("forward.animation", test_motion("forward", [0.0, 0.0, 1.0], 1.0)),
		("right.animation", test_motion("right", [1.0, 0.0, 0.0], 1.0)),
		("backward.animation", test_motion("backward", [0.0, 0.0, -1.0], 1.0)),
		("left.animation", test_motion("left", [-1.0, 0.0, 0.0], 1.0)),
	]);
	let builder = AnimationGraph::builder();
	let walk = builder.state("walk").planar(
		AnimationBlend::new()
			.sample([0.0, 1.0], AnimationClip::looping("forward.animation"))
			.sample([1.0, 0.0], AnimationClip::looping("right.animation"))
			.sample([0.0, -1.0], AnimationClip::looping("backward.animation"))
			.sample([-1.0, 0.0], AnimationClip::looping("left.animation")),
	);
	let mut graph = builder.build(walk).expect("graph should build");
	let mut player = pool.create_player(&graph, Some(RootMotionSettings::full("root")));

	ready(player.advance(&mut graph, MediaTime::ZERO, walk.id().at([0.5, 0.5]), &mut pool));
	let root_motion =
		ready(player.advance(&mut graph, MediaTime::from_millis(500), walk.id().at([0.5, 0.5]), &mut pool)).root_motion;
	// Halfway between forward and right walks diagonally, at the clips' shared speed of 1 m/s mixed evenly.
	math::assert_float_eq!(root_motion.translation.x(), 0.25);
	math::assert_float_eq!(root_motion.translation.z(), 0.25);

	// Requesting the state without a position keeps the last one.
	let root_motion = ready(player.advance(&mut graph, MediaTime::from_millis(500), walk.id(), &mut pool)).root_motion;
	math::assert_float_eq!(root_motion.translation.x(), 0.25);
	math::assert_float_eq!(root_motion.translation.z(), 0.25);
}

#[test]
fn blends_entered_on_their_own_continue_at_their_space_position() {
	let mut pool = pool_with(vec![
		("forward.animation", test_motion("forward", [0.0, 0.0, 1.0], 1.0)),
		("right.animation", test_motion("right", [1.0, 0.0, 0.0], 1.0)),
		("backward.animation", test_motion("backward", [0.0, 0.0, -1.0], 1.0)),
		("left.animation", test_motion("left", [-1.0, 0.0, 0.0], 1.0)),
		("jump.animation", test_motion("jump", [0.0, 0.0, 0.0], 0.5)),
	]);
	let builder = AnimationGraph::builder();
	let moving = builder.planar_space("moving");
	let directions = |name: &str| {
		moving.state(name).planar(
			AnimationBlend::new()
				.sample([0.0, 1.0], AnimationClip::looping("forward.animation"))
				.sample([1.0, 0.0], AnimationClip::looping("right.animation"))
				.sample([0.0, -1.0], AnimationClip::looping("backward.animation"))
				.sample([-1.0, 0.0], AnimationClip::looping("left.animation")),
		)
	};
	let walk = directions("walk");
	let landed = directions("landed");
	walk.to(landed)
		.with(AnimationClip::once("jump.animation"))
		.when(MediaTime::ZERO);
	let mut graph = builder.build(walk).expect("graph should build");
	let mut player = pool.create_player(&graph, Some(RootMotionSettings::full("root")));

	ready(player.advance(&mut graph, MediaTime::ZERO, walk.id().at([1.0, 0.0]), &mut pool));
	ready(player.advance(&mut graph, MediaTime::ZERO, landed.id(), &mut pool));
	// The jump clip ends after 0.5 s and hands the rest of the frame to the landing, which nobody gave a position.
	let root_motion = ready(player.advance(&mut graph, MediaTime::from_millis(750), landed.id(), &mut pool)).root_motion;

	// The landing walks right like the walk did, rather than standing at the centre where the directions cancel.
	math::assert_float_eq!(root_motion.translation.x(), 0.25);
	math::assert_float_eq!(root_motion.translation.z(), 0.0);
}

#[test]
fn one_shot_blends_follow_their_space_position_until_they_finish() {
	let mut pool = pool_with(vec![
		("forward.animation", test_motion("forward", [0.0, 0.0, 1.0], 1.0)),
		("right.animation", test_motion("right", [1.0, 0.0, 0.0], 1.0)),
		("backward.animation", test_motion("backward", [0.0, 0.0, -1.0], 1.0)),
		("left.animation", test_motion("left", [-1.0, 0.0, 0.0], 1.0)),
		("idle.animation", test_motion("idle", [0.0, 0.0, 0.0], 1.0)),
	]);
	let directions = |playback: fn(&'static str) -> AnimationClip| {
		AnimationBlend::new()
			.sample([0.0, 1.0], playback("forward.animation"))
			.sample([1.0, 0.0], playback("right.animation"))
			.sample([0.0, -1.0], playback("backward.animation"))
			.sample([-1.0, 0.0], playback("left.animation"))
	};
	let builder = AnimationGraph::builder();
	let moving = builder.planar_space("moving");
	let walk = moving.state("walk").planar(directions(AnimationClip::looping));
	let idle = moving.state("idle").with(AnimationClip::looping("idle.animation"));
	// The stop must complete, so requesting the walk again while it plays only moves the space's position.
	let stop = walk.to(idle).with(directions(AnimationClip::once)).when(MediaTime::ZERO);
	idle.to(walk).when(MediaTime::ZERO);
	let mut graph = builder.build(walk).expect("graph should build");
	let mut player = pool.create_player(&graph, Some(RootMotionSettings::full("root")));

	ready(player.advance(&mut graph, MediaTime::ZERO, walk.id().at([1.0, 0.0]), &mut pool));
	ready(player.advance(&mut graph, MediaTime::ZERO, idle.id(), &mut pool));
	let root_motion =
		ready(player.advance(&mut graph, MediaTime::from_millis(250), walk.id().at([0.0, 1.0]), &mut pool)).root_motion;

	// The stop set off to the right but follows the space forward as soon as the request points there.
	assert_eq!(player.state(), Some(stop.id()));
	math::assert_float_eq!(root_motion.translation.x(), 0.0);
	math::assert_float_eq!(root_motion.translation.z(), 0.25);

	// A request without a position leaves the weights alone, so the stop keeps heading forward.
	let root_motion = ready(player.advance(&mut graph, MediaTime::from_millis(250), idle.id(), &mut pool)).root_motion;
	assert_eq!(player.state(), Some(stop.id()));
	math::assert_float_eq!(root_motion.translation.x(), 0.0);
	math::assert_float_eq!(root_motion.translation.z(), 0.25);
}

#[test]
fn position_blends_keep_their_source_weights_under_later_requests() {
	let mut pool = pool_with(vec![
		("forward.animation", test_motion("forward", [0.0, 0.0, 1.0], 1.0)),
		("right.animation", test_motion("right", [1.0, 0.0, 0.0], 1.0)),
		("left.animation", test_motion("left", [-1.0, 0.0, 0.0], 1.0)),
	]);
	let builder = AnimationGraph::builder();
	let moving = builder.planar_space("moving");
	let walk = moving.state("walk").planar(
		AnimationBlend::new()
			.sample([0.0, 1.0], AnimationClip::looping("forward.animation"))
			.sample([1.0, 0.0], AnimationClip::looping("right.animation"))
			.sample([-1.0, 0.0], AnimationClip::looping("left.animation")),
	);
	let mut graph = builder.build(walk).expect("graph should build");
	let mut player = pool.create_player(&graph, Some(RootMotionSettings::full("root")));
	let frame = MediaTime::from_millis(100);

	ready(player.advance(&mut graph, MediaTime::ZERO, walk.id().at([-1.0, 0.0]), &mut pool));
	ready(player.advance(&mut graph, frame, walk.id().at([-1.0, 0.0]), &mut pool));

	// A turnaround asks for the right loop with a 300 ms blend, then keeps asking for it plainly every frame, as
	// an application does. The root motion ramps from left to right across the three frames instead of flipping
	// once the plain requests arrive.
	let first = ready(player.advance(
		&mut graph,
		frame,
		walk.id().at([1.0, 0.0]).inertialized(MediaTime::from_millis(300)),
		&mut pool,
	))
	.root_motion;
	let second = ready(player.advance(&mut graph, frame, walk.id().at([1.0, 0.0]), &mut pool)).root_motion;
	let third = ready(player.advance(&mut graph, frame, walk.id().at([1.0, 0.0]), &mut pool)).root_motion;
	math::assert_float_eq!(first.translation.x(), -0.1 / 3.0);
	math::assert_float_eq!(second.translation.x(), 0.1 / 3.0);
	math::assert_float_eq!(third.translation.x(), 0.1);
}

#[test]
fn one_shot_blends_inertialize_to_a_new_position_while_they_have_time_left() {
	let mut pool = pool_with(vec![
		("forward.animation", test_motion("forward", [0.0, 0.0, 1.0], 1.0)),
		("right.animation", test_motion("right", [1.0, 0.0, 0.0], 1.0)),
		("backward.animation", test_motion("backward", [0.0, 0.0, -1.0], 1.0)),
		("idle.animation", test_motion("idle", [0.0, 0.0, 0.0], 1.0)),
	]);
	let directions = |playback: fn(&'static str) -> AnimationClip| {
		AnimationBlend::new()
			.sample([0.0, 1.0], playback("forward.animation"))
			.sample([1.0, 0.0], playback("right.animation"))
			.sample([0.0, -1.0], playback("backward.animation"))
	};
	let builder = AnimationGraph::builder();
	let moving = builder.planar_space("moving");
	let walk = moving.state("walk").planar(directions(AnimationClip::looping));
	let idle = moving.state("idle").with(AnimationClip::looping("idle.animation"));
	let stop = walk.to(idle).with(directions(AnimationClip::once)).when(MediaTime::ZERO);
	idle.to(walk).when(MediaTime::ZERO);
	let mut graph = builder.build(walk).expect("graph should build");
	let mut player = pool.create_player(&graph, Some(RootMotionSettings::full("root")));
	let blend = MediaTime::from_millis(200);
	let frame = MediaTime::from_millis(100);

	ready(player.advance(&mut graph, MediaTime::ZERO, walk.id().at([1.0, 0.0]), &mut pool));
	ready(player.advance(&mut graph, MediaTime::ZERO, idle.id(), &mut pool));
	ready(player.advance(&mut graph, frame, idle.id(), &mut pool));

	// With 900 ms of the stop left, an inertialized request blends it from heading right to heading forward over
	// two frames, starting from the pose on screen: halfway through after the first.
	let request = walk.id().at([0.0, 1.0]).inertialized(blend);
	let halfway = ready(player.advance(&mut graph, frame, request, &mut pool)).root_motion;
	assert_eq!(player.state(), Some(stop.id()));
	math::assert_float_eq!(halfway.translation.x(), 0.05);
	math::assert_float_eq!(halfway.translation.z(), 0.05);
	ready(player.advance(&mut graph, frame, request, &mut pool));
	let settled = ready(player.advance(&mut graph, frame, idle.id(), &mut pool)).root_motion;
	math::assert_float_eq!(settled.translation.x(), 0.0);
	math::assert_float_eq!(settled.translation.z(), 0.1);

	// With 100 ms left, less than the blend, the weights move at once so the stop still ends on time.
	ready(player.advance(&mut graph, MediaTime::from_millis(500), idle.id(), &mut pool));
	let at_once = ready(player.advance(
		&mut graph,
		MediaTime::from_millis(50),
		walk.id().at([1.0, 0.0]).inertialized(blend),
		&mut pool,
	))
	.root_motion;
	assert_eq!(player.state(), Some(stop.id()));
	math::assert_float_eq!(at_once.translation.x(), 0.05);
	math::assert_float_eq!(at_once.translation.z(), 0.0);
	ready(player.advance(&mut graph, MediaTime::from_millis(100), idle.id(), &mut pool));
	assert_eq!(player.state(), Some(idle.id()), "the stop ends on time and hands over");
}

#[test]
fn one_shot_blends_to_a_new_position_start_routes_whose_target_loaded_meanwhile() {
	let mut runs = vec![
		("run-forward.animation", test_motion("run-forward", [0.0, 0.0, 3.0], 1.0)),
		("run-right.animation", test_motion("run-right", [3.0, 0.0, 0.0], 1.0)),
		("run-backward.animation", test_motion("run-backward", [0.0, 0.0, -3.0], 1.0)),
	];
	let mut clips = vec![
		("forward.animation", test_motion("forward", [0.0, 0.0, 1.0], 1.0)),
		("right.animation", test_motion("right", [1.0, 0.0, 0.0], 1.0)),
		("backward.animation", test_motion("backward", [0.0, 0.0, -1.0], 1.0)),
		("idle.animation", test_motion("idle", [0.0, 0.0, 0.0], 1.0)),
	];
	let budget = clips.iter().chain(&runs).map(|(_, clip)| clip.resident_bytes()).sum();
	let mut pool = AnimationPool::detached(budget);
	for (id, clip) in clips.drain(..) {
		pool.admit(id.into(), clip);
	}
	let directions = |prefix: &str, playback: fn(String) -> AnimationClip| {
		AnimationBlend::new()
			.sample([0.0, 1.0], playback(format!("{prefix}forward.animation")))
			.sample([1.0, 0.0], playback(format!("{prefix}right.animation")))
			.sample([0.0, -1.0], playback(format!("{prefix}backward.animation")))
	};
	let builder = AnimationGraph::builder();
	let moving = builder.planar_space("moving");
	let idle = moving.state("idle").with(AnimationClip::looping("idle.animation"));
	let walk = moving.state("walk").planar(directions("", AnimationClip::looping));
	let run = moving.state("run").planar(directions("run-", AnimationClip::looping));
	let start = idle
		.to(walk)
		.with(directions("", AnimationClip::once))
		.anytime(MediaTime::ZERO);
	walk.to(run).anytime(MediaTime::from_millis(200));
	let mut graph = builder.build(idle).expect("graph should build");
	let mut player = pool.create_player(&graph, None);
	let frame = MediaTime::from_millis(100);

	ready(player.advance(&mut graph, MediaTime::ZERO, idle.id(), &mut pool));
	ready(player.advance(&mut graph, MediaTime::ZERO, walk.id().at([1.0, 0.0]), &mut pool));
	ready(player.advance(&mut graph, frame, walk.id().at([1.0, 0.0]), &mut pool));
	assert_eq!(player.state(), Some(start.id()));

	// The start selects its route to the run, which waits for the run's clip, and blends to the run's position.
	let request = run.id().at([0.0, 1.0]).inertialized(MediaTime::from_millis(200));
	ready(player.advance(&mut graph, frame, request, &mut pool));
	assert_eq!(player.state(), Some(start.id()));

	// The run's clips load while the start blends, and the run starts once the blend lets it.
	for (id, clip) in runs.drain(..) {
		pool.admit(id.into(), clip);
	}
	for _ in 0..8 {
		ready(player.advance(&mut graph, frame, request, &mut pool));
	}
	assert_eq!(player.state(), Some(run.id().into()));
}

#[test]
fn routes_wait_for_the_frames_of_the_heaviest_named_clip() {
	let mut pool = pool_with(vec![
		("slow.animation", test_animation("slow", 1.0)),
		("fast.animation", test_animation("fast", 2.0)),
		("idle.animation", test_animation("idle", 0.0)),
	]);
	let builder = AnimationGraph::builder();
	let speed = builder.state("speed").linear(
		AnimationBlend::new()
			.sample(0.0, AnimationClip::looping("slow.animation"))
			.sample(1.0, AnimationClip::looping("fast.animation")),
	);
	let idle = builder.state("idle").with(AnimationClip::looping("idle.animation"));
	// Frames of a 10 fps clip: 2 is 200 ms in and 7 is 700 ms in. Both clips last 1 s, and so does any mix.
	speed
		.to(idle)
		.at_frames("slow.animation", [2])
		.at_frames("fast.animation", [7])
		.anytime(MediaTime::ZERO);
	let mut graph = builder.build(speed).expect("graph should build");
	let mut player = pool.create_player(&graph, None);
	let millis = |player: &AnimationGraphPlayer, graph: &AnimationGraph, position: f32| {
		player
			.time_until_route(graph, idle.id())
			.map(|time| (time.as_seconds_f32() * 1000.0).round() as i64)
			.map(|time| (position, time))
	};

	for (position, expected) in [(0.25, 200), (0.75, 700), (0.5, 200)] {
		ready(player.advance(&mut graph, MediaTime::ZERO, speed.id().at(position), &mut pool));
		assert_eq!(
			millis(&player, &graph, position),
			Some((position, expected)),
			"the clip that weighs the most, or the first named among equals, picks the frames"
		);
	}
}

#[test]
fn anytime_direct_routes_cut_short_one_shot_clips_and_when_routes_wait() {
	for interruptible in [true, false] {
		let mut pool = pool_with(vec![
			("idle.animation", test_animation("idle", 0.0)),
			("start.animation", test_animation("start", 1.0)),
			("walk.animation", test_animation("walk", 2.0)),
		]);
		let builder = AnimationGraph::builder();
		let idle = builder.state("idle").with(AnimationClip::looping("idle.animation"));
		let walk = builder.state("walk").with(AnimationClip::looping("walk.animation"));
		let start = idle
			.to(walk)
			.with(AnimationClip::once("start.animation"))
			.anytime(MediaTime::ZERO);
		let stop = walk.to(idle);
		if interruptible {
			stop.anytime(MediaTime::ZERO);
		} else {
			stop.when(MediaTime::ZERO);
		}
		let mut graph = builder.build(idle).expect("graph should build");
		let mut player = pool.create_player(&graph, None);

		ready(player.advance(&mut graph, MediaTime::ZERO, idle.id(), &mut pool));
		ready(player.advance(&mut graph, MediaTime::ZERO, walk.id(), &mut pool));
		ready(player.advance(&mut graph, MediaTime::from_millis(100), walk.id(), &mut pool));
		assert_eq!(player.state(), Some(start.id()));
		ready(player.advance(&mut graph, MediaTime::from_millis(100), idle.id(), &mut pool));

		let expected = if interruptible { idle.id() } else { start.id() };
		assert_eq!(player.state(), Some(expected), "interruptible: {interruptible}");
	}
}

#[test]
fn one_shots_take_their_completions_matching_routes_without_waiting() {
	let mut pool = pool_with(vec![
		("idle.animation", test_animation("idle", 0.0)),
		("start.animation", test_animation("start", 1.0)),
		("walk.animation", test_animation("walk", 2.0)),
	]);
	let builder = AnimationGraph::builder();
	let idle = builder.state("idle").with(AnimationClip::looping("idle.animation"));
	let walk = builder.state("walk").with(AnimationClip::looping("walk.animation"));
	let start = idle
		.to(walk)
		.with(AnimationClip::once("start.animation"))
		.anytime(MediaTime::ZERO);
	walk.to(idle)
		.matching()
		.at_frames("walk.animation", [9])
		.anytime(MediaTime::ZERO);
	let mut graph = builder.build(idle).expect("graph should build");
	let mut player = pool.create_player(&graph, None);

	ready(player.advance(&mut graph, MediaTime::ZERO, idle.id(), &mut pool));
	ready(player.advance(&mut graph, MediaTime::ZERO, walk.id(), &mut pool));
	ready(player.advance(&mut graph, MediaTime::from_millis(100), walk.id(), &mut pool));
	assert_eq!(player.state(), Some(start.id()));
	// The walk's frames name moments of the walk, which is not playing, so the start is cut short at once.
	assert_eq!(player.time_until_route(&graph, idle.id()), Some(MediaTime::ZERO));
	ready(player.advance(&mut graph, MediaTime::from_millis(100), idle.id(), &mut pool));
	assert_eq!(player.state(), Some(idle.id()));
}

#[test]
fn anytime_routes_redirect_a_blend_in_progress_from_the_pose_on_screen_and_root_motion() {
	for interruptible in [true, false] {
		let mut pool = pool_with(vec![
			("idle.animation", test_animation("idle", 0.0)),
			("walk.animation", test_animation("walk", 2.0)),
			("run.animation", test_animation("run", 4.0)),
		]);
		let builder = AnimationGraph::builder();
		let idle = builder.state("idle").with(AnimationClip::looping("idle.animation"));
		let walk = builder.state("walk").with(AnimationClip::looping("walk.animation"));
		let run = builder.state("run").with(AnimationClip::looping("run.animation"));
		idle.to(walk).anytime(MediaTime::from_seconds(1));
		let onward = walk.to(run);
		if interruptible {
			onward.anytime(MediaTime::from_seconds(1));
		} else {
			onward.when(MediaTime::from_seconds(1));
		}
		let mut graph = builder.build(idle).expect("graph should build");
		let mut player = pool.create_player(&graph, None);
		let mut moving = pool.create_player(&graph, Some(RootMotionSettings::full("root")));
		let frame = MediaTime::from_millis(16);
		// No clip travels further than the run in one frame, so neither may the blend.
		let fastest = 4.0 * frame.as_seconds_f32() + 1.0e-4;

		ready(player.advance(&mut graph, MediaTime::ZERO, idle.id(), &mut pool));
		ready(moving.advance(&mut graph, MediaTime::ZERO, idle.id(), &mut pool));
		let mut shown = 0.0;
		let requests = std::iter::repeat_n(walk.id(), 10).chain(std::iter::repeat_n(run.id(), 5));
		for (frame_index, requested) in requests.enumerate() {
			let x = ready(player.advance(&mut graph, frame, requested, &mut pool)).local_pose[0]
				.translation
				.x();
			if frame_index == 10 {
				if interruptible {
					assert_eq!(player.state(), Some(run.id().into()));
					// The pose keeps moving from where it was shown, at most a few frames' travel of the fastest
					// clip.
					assert!(
						(x - shown).abs() < 4.0 * frame.as_seconds_f32() * 3.0,
						"the pose jumped from {shown} to {x}"
					);
				} else {
					assert_eq!(player.state(), Some(walk.id()));
				}
			}
			shown = x;
			let travel = ready(moving.advance(&mut graph, frame, requested, &mut pool))
				.root_motion
				.translation
				.x();
			assert!(travel.abs() <= fastest, "root motion jumped {travel} in one frame");
		}
	}
}

#[test]
fn rings_with_a_centre_sample_cross_the_middle_without_side_clips() {
	// The side clips also rise, so any share they get shows up in the pose's height.
	let mut pool = pool_with(vec![
		("still.animation", test_motion("still", [0.0, 0.0, 0.0], 1.0)),
		("forward.animation", test_motion("forward", [0.0, 0.0, 1.0], 1.0)),
		("right.animation", test_motion("right", [1.0, 1.0, 0.0], 1.0)),
		("backward.animation", test_motion("backward", [0.0, 0.0, -1.0], 1.0)),
		("left.animation", test_motion("left", [-1.0, 1.0, 0.0], 1.0)),
	]);
	let builder = AnimationGraph::builder();
	let walk = builder.state("walk").planar(
		AnimationBlend::new()
			.sample([0.0, 1.0], AnimationClip::looping("forward.animation"))
			.sample([1.0, 0.0], AnimationClip::looping("right.animation"))
			.sample([0.0, 0.0], AnimationClip::looping("still.animation"))
			.sample([0.0, -1.0], AnimationClip::looping("backward.animation"))
			.sample([-1.0, 0.0], AnimationClip::looping("left.animation")),
	);
	let mut graph = builder.build(walk).expect("graph should build");
	let mut player = pool.create_player(&graph, None);

	ready(player.advance(&mut graph, MediaTime::ZERO, walk.id().at([0.0, -0.5]), &mut pool));
	let pose = ready(player.advance(&mut graph, MediaTime::from_millis(500), walk.id().at([0.0, -0.5]), &mut pool));

	// Halfway back mixes the backward clip and the centre evenly, and no side clip.
	math::assert_float_eq!(pose.local_pose[0].translation.y(), 0.0);
	math::assert_float_eq!(pose.local_pose[0].translation.z(), -0.25);
}

#[test]
fn inertialized_requests_blend_a_position_jump_and_plain_ones_switch_at_once() {
	for inertialized in [true, false] {
		let mut pool = pool_with(vec![
			("forward.animation", test_motion("forward", [0.0, 0.0, 1.0], 1.0)),
			("backward.animation", test_motion("backward", [0.0, 0.0, -1.0], 1.0)),
		]);
		let builder = AnimationGraph::builder();
		let walk = builder.state("walk").linear(
			AnimationBlend::new()
				.sample(-1.0, AnimationClip::looping("backward.animation"))
				.sample(1.0, AnimationClip::looping("forward.animation")),
		);
		let mut graph = builder.build(walk).expect("graph should build");
		let mut player = pool.create_player(&graph, None);
		let frame = MediaTime::from_millis(16);

		ready(player.advance(&mut graph, MediaTime::ZERO, walk.id().at(1.0), &mut pool));
		let mut shown = 0.0;
		for _ in 0..20 {
			shown = ready(player.advance(&mut graph, frame, walk.id().at(1.0), &mut pool)).local_pose[0]
				.translation
				.z();
		}
		let turnaround = if inertialized {
			walk.id().at(-1.0).inertialized(MediaTime::from_millis(200))
		} else {
			walk.id().at(-1.0)
		};
		let jumped = ready(player.advance(&mut graph, frame, turnaround, &mut pool)).local_pose[0]
			.translation
			.z();

		// Twenty frames into the forward clip sit at z = +0.32 and the backward clip at -0.34, a 0.66 jump. The
		// inertialized blend starts moving toward it, front-loaded, but covers well under half of it in a frame.
		if inertialized {
			assert!((jumped - shown).abs() < 0.2, "the pose jumped from {shown} to {jumped}");
		} else {
			assert!(jumped < -0.3, "a plain request should switch at once, got {jumped}");
		}
		let mut settled = 0.0;
		for _ in 0..15 {
			settled = ready(player.advance(&mut graph, frame, walk.id().at(-1.0), &mut pool)).local_pose[0]
				.translation
				.z();
		}
		// Once the blend is over, the pose is the backward clip's alone, which runs to -1 over the cycle.
		let expected = -(36.0 * frame.as_seconds_f32());
		assert!(
			(settled - expected).abs() < 1.0e-3,
			"settled at {settled}, expected {expected}"
		);
		assert_eq!(player.state(), Some(walk.id().into()));
	}
}

#[test]
fn blend_and_round_robin_states_reject_overlapping_positions_empty_clip_lists_and_mixed_playback() {
	let builder = AnimationGraph::builder();
	let empty = builder.state("empty").round_robin([]);
	assert_eq!(
		builder.build(empty).err(),
		Some(AnimationGraphBuildError::EmptyRoundRobin { state: 0 })
	);

	let builder = AnimationGraph::builder();
	let mixed = builder.state("mixed").round_robin([
		AnimationClip::looping("loop.animation"),
		AnimationClip::once("once.animation"),
	]);
	assert_eq!(
		builder.build(mixed).err(),
		Some(AnimationGraphBuildError::MixedBlendPlayback { state: 0 })
	);

	let builder = AnimationGraph::builder();
	let overlapping = builder.state("overlapping").linear(
		AnimationBlend::new()
			.sample(0.0, AnimationClip::looping("first.animation"))
			.sample(0.0, AnimationClip::looping("second.animation")),
	);
	assert!(matches!(
		builder.build(overlapping),
		Err(AnimationGraphBuildError::InvalidBlend { state: 0, .. })
	));

	let builder = AnimationGraph::builder();
	let mixed = builder.state("mixed").linear(
		AnimationBlend::new()
			.sample(0.0, AnimationClip::looping("loop.animation"))
			.sample(1.0, AnimationClip::once("once.animation")),
	);
	assert_eq!(
		builder.build(mixed).err(),
		Some(AnimationGraphBuildError::MixedBlendPlayback { state: 0 })
	);
}

#[test]
fn player_interrupts_active_anytime_transition_states() {
	let mut pool = pool_with(vec![
		("idle.animation", test_animation("idle", 0.0)),
		("start.animation", test_animation("start", 1.0)),
		("stop.animation", test_animation("stop", 1.0)),
		("walk.animation", test_animation("walk", 2.0)),
	]);
	let builder = AnimationGraph::builder();
	let idle = builder.state("idle").with(AnimationClip::looping("idle.animation"));
	let walk = builder.state("walk").with(AnimationClip::looping("walk.animation"));
	let start_walk = idle
		.to(walk)
		.with(AnimationClip::once("start.animation"))
		.anytime(MediaTime::ZERO);
	let stop_walk = walk
		.to(idle)
		.with(AnimationClip::once("stop.animation"))
		.anytime(MediaTime::ZERO);
	let mut graph = builder.build(idle).expect("graph should build");
	let mut player = pool.create_player(&graph, None);

	ready(player.advance(&mut graph, MediaTime::ZERO, idle.id(), &mut pool));
	ready(player.advance(&mut graph, MediaTime::ZERO, walk.id(), &mut pool));
	assert_eq!(player.state(), Some(start_walk.id()));
	ready(player.advance(&mut graph, MediaTime::ZERO, idle.id(), &mut pool));
	assert_eq!(player.state(), Some(stop_walk.id()));
	ready(player.advance(&mut graph, MediaTime::from_seconds(1), idle.id(), &mut pool));
	ready(player.advance(&mut graph, MediaTime::ZERO, idle.id(), &mut pool));
	assert_eq!(player.state(), Some(idle.id()));
}

#[test]
fn must_complete_one_shots_hold_other_requests_until_they_end() {
	let mut pool = pool_with(vec![
		("idle.animation", test_animation("idle", 0.0)),
		("start.animation", test_animation("start", 1.0)),
		("walk.animation", test_animation("walk", 2.0)),
		("dead.animation", test_animation("dead", 3.0)),
	]);
	let builder = AnimationGraph::builder();
	let idle = builder.state("idle").with(AnimationClip::looping("idle.animation"));
	let walk = builder.state("walk").with(AnimationClip::looping("walk.animation"));
	let dead = builder.state("dead").with(AnimationClip::once("dead.animation"));
	let start = idle
		.to(walk)
		.with(AnimationClip::once("start.animation"))
		.when(MediaTime::ZERO);
	walk.to(idle).anytime(MediaTime::ZERO);
	builder.any_state_to(dead, MediaTime::ZERO);
	let mut graph = builder.build(idle).expect("graph should build");
	let mut player = pool.create_player(&graph, None);

	ready(player.advance(&mut graph, MediaTime::ZERO, idle.id(), &mut pool));
	ready(player.advance(&mut graph, MediaTime::ZERO, walk.id(), &mut pool));
	assert_eq!(player.state(), Some(start.id()));

	// The walk's anytime route back to the idle would cut an interruptible start short; this one plays on.
	ready(player.advance(&mut graph, MediaTime::from_millis(100), idle.id(), &mut pool));
	assert_eq!(
		player.state(),
		Some(start.id()),
		"the one-shot must play through another request"
	);

	// Once it ends, the request that held resolves from the walk it completed into.
	ready(player.advance(&mut graph, MediaTime::from_seconds(1), idle.id(), &mut pool));
	ready(player.advance(&mut graph, MediaTime::ZERO, idle.id(), &mut pool));
	assert_eq!(
		player.state(),
		Some(idle.id()),
		"the held request resolves after the one-shot"
	);

	// An any-state route still cuts a must-complete one-shot short.
	ready(player.advance(&mut graph, MediaTime::ZERO, walk.id(), &mut pool));
	assert_eq!(player.state(), Some(start.id()));
	ready(player.advance(&mut graph, MediaTime::from_millis(100), dead.id(), &mut pool));
	assert_eq!(player.state(), Some(dead.id()), "an any-state route cuts the one-shot short");
}

/// Builds a player on an idle clip over a Hips -> Spine -> Head hierarchy (with non-zero bone translations).
fn layered_player(graph: &AnimationGraph) -> (AnimationGraphPlayer, AnimationPool) {
	let skeleton = Skeleton {
		nodes: vec![
			test_node(Some("Hips"), None, LocalTransform::identity()),
			test_node(
				Some("Spine"),
				Some(0),
				LocalTransform {
					translation: math::Vector::new(0.0, 1.0, 0.0),
					..LocalTransform::identity()
				},
			),
			test_node(
				Some("Head"),
				Some(1),
				LocalTransform {
					translation: math::Vector::new(0.0, 0.5, 0.0),
					..LocalTransform::identity()
				},
			),
		],
		root_bone: None,
	};
	let idle = Animation {
		name: Some("idle".into()),
		skeleton: Reference::in_memory("layered.skeleton", skeleton),
		duration: 1.0,
		frame_rate: None,
		tracks: Vec::new(),
		root_displacement: None,
		events: Vec::new(),
	};
	let mut pool = AnimationPool::detached(idle.estimated_resident_bytes());
	pool.admit("idle.animation".into(), PackedAnimationData::from_resource(idle));
	let player = pool.create_player(graph, None);
	(player, pool)
}

/// Returns the yaw about +Y and the pitch the node's global transform looks along.
fn node_angles(pose: &AnimationGraphPose, node: usize) -> (f32, f32) {
	let forward = pose.global_pose[node].columns()[2];
	(forward[0].atan2(forward[2]), -forward[1])
}

#[test]
fn additive_object_space_layer_distributes_rotation_by_mask_weights() {
	let builder = AnimationGraph::builder();
	let idle = builder.state("idle").with(AnimationClip::looping("idle.animation"));
	let aim = builder
		.layer("aim")
		.mask(BoneMask::weighted([("Spine", 0.4), ("Head", 0.6)]))
		.additive()
		.in_object_space()
		.id();
	let mut graph = builder.build(idle).expect("graph should build");
	let (mut player, mut pool) = layered_player(&graph);
	let frame = MediaTime::from_millis(100);

	// Without a layer update, the pose follows the clip.
	let pose = ready(player.advance(&mut graph, frame, idle.id(), &mut pool));
	math::assert_float_eq!(node_angles(&pose, 2).0, 0.0);

	// Spine takes 40% and Head takes 60% of the object-space yaw, composing to the full turn at Head.
	player.set_layer(aim.rotation(yaw(0.5))).expect("layer update should succeed");
	let pose = ready(player.advance(&mut graph, frame, idle.id(), &mut pool));
	math::assert_float_eq!(node_angles(&pose, 0).0, 0.0);
	math::assert_float_eq!(node_angles(&pose, 1).0, 0.2);
	math::assert_float_eq!(node_angles(&pose, 2).0, 0.5);

	// Layer weight scales the contribution uniformly.
	player
		.set_layer(aim.rotation(yaw(0.5)).weight(0.5))
		.expect("weighted layer update should succeed");
	let pose = ready(player.advance(&mut graph, frame, idle.id(), &mut pool));
	math::assert_float_eq!(node_angles(&pose, 1).0, 0.1);
	math::assert_float_eq!(node_angles(&pose, 2).0, 0.25);

	// Clearing the layer restores the underlying pose at once.
	player.set_layer(aim.clear()).expect("clear should succeed");
	let pose = ready(player.advance(&mut graph, frame, idle.id(), &mut pool));
	math::assert_float_eq!(node_angles(&pose, 1).0, 0.0);
	math::assert_float_eq!(node_angles(&pose, 2).0, 0.0);
}

#[test]
fn override_layer_preserves_untouched_channels_and_supports_subtree_masks() {
	let builder = AnimationGraph::builder();
	let idle = builder.state("idle").with(AnimationClip::looping("idle.animation"));
	let upper = builder
		.layer("upper")
		.mask(BoneMask::subtree("Spine", 1.0).with_node("Head", 0.5))
		.overriding()
		.in_object_space()
		.id();
	let mut graph = builder.build(idle).expect("graph should build");
	let (mut player, mut pool) = layered_player(&graph);
	let frame = MediaTime::from_millis(100);

	// Rotation-only override must not clobber Spine's or Head's rest translations.
	player
		.set_layer(upper.rotation(yaw(0.8)))
		.expect("layer update should succeed");
	let pose = ready(player.advance(&mut graph, frame, idle.id(), &mut pool));
	math::assert_float_eq!(node_angles(&pose, 0).0, 0.0);
	math::assert_float_eq!(node_angles(&pose, 1).0, 0.8);
	// Head already inherited Spine's 0.8 yaw in object space, so blending 0.5 toward 0.8 stays at 0.8.
	math::assert_float_eq!(node_angles(&pose, 2).0, 0.8);
	// Rest translation of Spine (0, 1, 0) + Head (0, 0.5, 0) remains intact.
	math::assert_float_eq!(pose.global_pose[1].columns()[3][1], 1.0);
	math::assert_float_eq!(pose.global_pose[2].columns()[3][1], 1.5);
}

#[test]
fn additive_local_layer_stacks_in_authored_order() {
	let builder = AnimationGraph::builder();
	let idle = builder.state("idle").with(AnimationClip::looping("idle.animation"));
	let first = builder
		.layer("first")
		.mask(BoneMask::weighted([("Head", 1.0)]))
		.additive()
		.in_local_space()
		.id();
	let second = builder
		.layer("second")
		.mask(BoneMask::weighted([("Head", 1.0)]))
		.additive()
		.in_local_space()
		.id();
	let mut graph = builder.build(idle).expect("graph should build");
	let (mut player, mut pool) = layered_player(&graph);
	let frame = MediaTime::from_millis(100);

	player.set_layer(first.rotation(yaw(0.3))).unwrap();
	player
		.set_layer(second.rotation(yaw(0.2)).with_translation(math::Vector::new(0.0, 0.25, 0.0)))
		.unwrap();
	let pose = ready(player.advance(&mut graph, frame, idle.id(), &mut pool));
	math::assert_float_eq!(node_angles(&pose, 2).0, 0.5);
	math::assert_float_eq!(pose.global_pose[2].columns()[3][1], 1.75);
}

/// Builds a graph whose idle turns in place by `TURN` into a twin idle, through a one-shot whose hips turn by as
/// much. `interruptible` picks how the one-shot route is added.
fn turning_player(interruptible: bool) -> (AnimationGraph, [AnimationStateId; 3], AnimationGraphPlayer, AnimationPool) {
	let builder = AnimationGraph::builder();
	let idle = builder.state("idle").with(AnimationClip::looping("idle.animation"));
	let turned = builder.state("turned").with(AnimationClip::looping("idle.animation"));
	let route = idle.to(turned).with(AnimationClip::once("turn.animation")).turning(TURN);
	let turn = if interruptible {
		turned.to(idle).anytime(MediaTime::ZERO);
		route.anytime(MediaTime::ZERO)
	} else {
		route.when(MediaTime::ZERO)
	};
	let graph = builder.build(idle).expect("graph should build");
	let (player, mut pool) = layered_player(&graph);
	let skeleton = Skeleton {
		nodes: vec![
			test_node(Some("Hips"), None, LocalTransform::identity()),
			test_node(Some("Spine"), Some(0), LocalTransform::identity()),
			test_node(Some("Head"), Some(1), LocalTransform::identity()),
		],
		root_bone: None,
	};
	let turn_clip = Animation {
		name: Some("turn".into()),
		skeleton: Reference::in_memory("layered.skeleton", skeleton),
		duration: 1.0,
		frame_rate: None,
		tracks: vec![NodeTrack {
			node: 0,
			translation: None,
			rotation: Some(RotationCurve::Linear {
				times: vec![0.0, 1.0],
				values: vec![math::Orientation::identity(), yaw(TURN)],
			}),
			scale: None,
		}],
		root_displacement: None,
		events: Vec::new(),
	};
	pool.admit("turn.animation".into(), PackedAnimationData::from_resource(turn_clip));
	(graph, [idle.id(), turned.id(), turn.id()], player, pool)
}

/// The turn the one-shot of [`turning_player`] makes, in radians about +Y.
const TURN: f32 = 0.5;

fn yaw(angle: f32) -> math::Orientation {
	math::Orientation::try_from_rotation_vector(math::Vector::<resource_management::resources::ParentSpace>::new(
		0.0, angle, 0.0,
	))
	.expect("a finite angle is a valid rotation")
}

/// Returns the angle about +Y of a rotation about the vertical axis.
fn yaw_of(rotation: math::Orientation) -> f32 {
	let [_, y, _, w] = rotation.to_array();
	2.0 * y.atan2(w)
}

#[test]
fn completed_turns_hand_their_turn_to_root_motion() {
	let (mut graph, [_, turned, turn], mut player, mut pool) = turning_player(false);
	let frame = MediaTime::from_millis(100);
	let mut entity = 0.0;
	let mut hips = 0.0;
	let mut handed_over = false;
	for step in 0..16 {
		let pose = ready(player.advance(&mut graph, frame, turned, &mut pool));
		let rotation = yaw_of(pose.root_motion.rotation);
		// Only the step that hands over turns the entity, by the whole turn.
		if pose.state == Some(turned) && !handed_over {
			handed_over = true;
			math::assert_float_eq!(rotation, TURN);
		} else {
			math::assert_float_eq!(rotation, 0.0);
		}
		entity += rotation;
		// The body turns with the one-shot, then the entity takes over without a jump.
		let world_hips = entity + node_angles(&pose, 0).0;
		assert!(
			(world_hips - hips).abs() <= TURN * 0.12,
			"step {step}: hips jumped from {hips} to {world_hips}"
		);
		hips = world_hips;
		if step == 0 {
			assert_eq!(pose.state, Some(turn));
		}
	}
	assert!(handed_over, "the one-shot should hand over to its target");
}

#[test]
fn one_shots_cut_short_hand_over_no_turn() {
	let (mut graph, [idle, turned, turn], mut player, mut pool) = turning_player(true);
	let frame = MediaTime::from_millis(100);
	let pose = ready(player.advance(&mut graph, frame, turned, &mut pool));
	assert_eq!(pose.state, Some(turn));
	for _ in 0..4 {
		let pose = ready(player.advance(&mut graph, frame, idle, &mut pool));
		math::assert_float_eq!(yaw_of(pose.root_motion.rotation), 0.0);
	}
	assert_eq!(player.state(), Some(idle));
}

#[test]
fn pose_layer_validation_and_resolution_errors() {
	// Invalid mask weight at build time.
	let builder = AnimationGraph::builder();
	let idle = builder.state("idle").with(AnimationClip::looping("idle.animation"));
	builder.layer("bad").mask(BoneMask::weighted([("Head", 1.5)]));
	assert!(matches!(
		builder.build(idle),
		Err(AnimationGraphBuildError::InvalidLayerMask { layer: 0 })
	));

	// Missing node at canonical skeleton resolution time.
	let builder = AnimationGraph::builder();
	let idle = builder.state("idle").with(AnimationClip::looping("idle.animation"));
	builder.layer("missing").mask(BoneMask::weighted([("Pelvis", 1.0)]));
	let mut graph = builder.build(idle).expect("graph should build");
	let (mut player, mut pool) = layered_player(&graph);
	assert!(matches!(
		player.advance(&mut graph, MediaTime::from_millis(100), idle.id(), &mut pool),
		Err(AnimationGraphPlayerError::LayerNodeNotFound { name }) if name == "Pelvis"
	));

	// Layer from another graph and invalid weight at set_layer time.
	let builder_a = AnimationGraph::builder();
	let idle_a = builder_a.state("idle").with(AnimationClip::looping("idle.animation"));
	let layer_a = builder_a.layer("a").id();
	let graph_a = builder_a.build(idle_a).expect("graph should build");

	let builder_b = AnimationGraph::builder();
	let idle_b = builder_b.state("idle").with(AnimationClip::looping("idle.animation"));
	let layer_b = builder_b.layer("b").id();
	let _graph_b = builder_b.build(idle_b).expect("graph should build");

	let (mut player, _pool) = layered_player(&graph_a);
	assert_eq!(
		player.set_layer(layer_b.rotation(yaw(0.2))),
		Err(AnimationGraphPlayerError::LayerFromDifferentGraph)
	);
	assert_eq!(
		player.set_layer(layer_a.rotation(yaw(0.2)).weight(1.5)),
		Err(AnimationGraphPlayerError::InvalidLayerWeight)
	);
}

#[test]
fn player_waits_until_the_initial_clip_supplies_its_canonical_skeleton() {
	let builder = AnimationGraph::builder();
	let idle = builder.state("idle").with(AnimationClip::looping("idle.animation"));
	let mut graph = builder.build(idle).expect("graph should build");
	let animation = test_animation("idle", 0.0);
	let mut pool = AnimationPool::detached(animation.resident_bytes());
	let mut player = pool.create_player(&graph, None);

	assert!(matches!(
		player.advance(&mut graph, MediaTime::ZERO, idle.id(), &mut pool),
		Ok(None)
	));

	pool.admit("idle.animation".into(), animation);
	let pose = ready(player.advance(&mut graph, MediaTime::ZERO, idle.id(), &mut pool));
	assert!(pose.local_pose.len() == 1 && graph.bound().skeleton.nodes.len() == 1);
}

#[test]
fn player_selectively_extracts_object_space_root_motion_across_a_remapped_scaled_loop() {
	let root_rotation =
		math::Orientation::try_from_rotation_vector(Vector::<ParentSpace>::new(0.0, std::f32::consts::FRAC_PI_2, 0.0))
			.unwrap();
	let root_rest = LocalTransform {
		rotation: root_rotation,
		scale: math::Scale::from_array([0.01; 3]),
		..LocalTransform::identity()
	};
	let hips_rest = LocalTransform {
		translation: math::Vector::from_array([0.0, 100.0, 0.0]),
		..LocalTransform::identity()
	};
	let source = Skeleton {
		nodes: vec![
			test_node(Some("Root"), None, root_rest),
			test_node(Some("Hips"), Some(0), hips_rest),
		],
		root_bone: None,
	};
	// The target inserts helper nodes before Hips, matching FBX rigs whose
	// compatible named joints do not share source indices.
	let target = Skeleton {
		nodes: vec![
			test_node(None, None, LocalTransform::identity()),
			test_node(Some("Root"), Some(0), root_rest),
			test_node(Some("IK Helper"), Some(1), LocalTransform::identity()),
			test_node(Some("Hips"), Some(1), hips_rest),
		],
		root_bone: None,
	};
	let animation = Animation {
		name: Some("walk".into()),
		skeleton: Reference::in_memory("scaled.skeleton", source),
		duration: 1.0,
		frame_rate: None,
		tracks: vec![NodeTrack {
			node: 1,
			translation: Some(TranslationCurve::Linear {
				times: vec![0.0, 1.0],
				values: vec![math::Vector::new(0.0, 100.0, 0.0), math::Vector::new(20.0, 110.0, -100.0)],
			}),
			rotation: Some(RotationCurve::Linear {
				times: vec![0.0, 1.0],
				values: vec![
					math::Orientation::try_from_array([0.0, 0.0, 0.0, 1.0]).unwrap(),
					math::Orientation::try_from_array([0.0, 0.382_683_43, 0.0, 0.923_879_5]).unwrap(),
				],
			}),
			scale: None,
		}],
		root_displacement: None,
		events: Vec::new(),
	};
	let idle_animation = Animation {
		name: Some("idle".into()),
		skeleton: Reference::in_memory("canonical.skeleton", target),
		duration: 1.0,
		frame_rate: None,
		tracks: Vec::new(),
		root_displacement: None,
		events: Vec::new(),
	};
	let byte_budget = idle_animation.estimated_resident_bytes() + animation.estimated_resident_bytes();
	let mut pool = AnimationPool::detached(byte_budget);
	pool.admit("idle.animation".into(), PackedAnimationData::from_resource(idle_animation));
	pool.admit("walk.animation".into(), PackedAnimationData::from_resource(animation));
	let builder = AnimationGraph::builder();
	let idle = builder.state("idle").with(AnimationClip::looping("idle.animation"));
	let walk = builder.state("walk").with(AnimationClip::looping("walk.animation"));
	idle.to(walk).when(MediaTime::ZERO);
	let mut graph = builder.build(idle).expect("graph should build");
	let mut player = pool.create_player(
		&graph,
		Some(RootMotionSettings {
			node_name: "Hips",
			translation: RootMotionTranslation::Z,
			rotation: RootMotionRotation::None,
		}),
	);

	let initial = ready(player.advance(&mut graph, MediaTime::ZERO, idle.id(), &mut pool));
	assert_eq!(initial.root_motion.translation, math::Vector::zero());
	let switched = ready(player.advance(&mut graph, MediaTime::ZERO, walk.id(), &mut pool));
	assert_eq!(switched.root_motion.translation, math::Vector::zero());
	let first = ready(player.advance(&mut graph, MediaTime::from_millis(750), walk.id(), &mut pool));
	math::assert_float_eq!(first.root_motion.translation.x(), -0.75);
	math::assert_float_eq!(first.root_motion.translation.y(), 0.0);
	math::assert_float_eq!(first.root_motion.translation.z(), 0.0);

	assert_eq!(first.local_pose[3].translation, math::Vector::new(15.0, 107.5, 0.0));
	assert_ne!(first.local_pose[3].rotation, LocalTransform::identity().rotation);

	let wrapped = ready(player.advance(&mut graph, MediaTime::from_millis(500), walk.id(), &mut pool));
	math::assert_float_eq!(wrapped.root_motion.translation.x(), -0.5);
	math::assert_float_eq!(wrapped.root_motion.translation.y(), 0.0);
	math::assert_float_eq!(wrapped.root_motion.translation.z(), 0.0);

	assert_eq!(wrapped.local_pose[3].translation, math::Vector::new(5.0, 102.5, 0.0));
	assert_ne!(wrapped.local_pose[3].rotation, LocalTransform::identity().rotation);
}

/// Packs a one-second clip at [`TEST_FRAME_RATE`] that moves its root from the origin to `end` along
/// x, with each of `events` at its time in seconds.
fn clip_with_events(name: &str, end: f32, events: &[(&str, f32)]) -> PackedAnimationData {
	PackedAnimationData::from_resource(Animation {
		name: Some(name.into()),
		skeleton: Reference::in_memory(
			"test.skeleton",
			Skeleton {
				nodes: vec![test_node(Some("root"), None, LocalTransform::identity())],
				root_bone: None,
			},
		),
		duration: 1.0,
		frame_rate: Some(TEST_FRAME_RATE),
		tracks: vec![NodeTrack {
			node: 0,
			translation: Some(TranslationCurve::Linear {
				times: vec![0.0, 1.0],
				values: vec![math::Vector::new(0.0, 0.0, 0.0), math::Vector::new(end, 0.0, 0.0)],
			}),
			rotation: None,
			scale: None,
		}],
		root_displacement: None,
		events: events
			.iter()
			.map(|&(name, time)| ClipEvent { name: name.into(), time })
			.collect(),
	})
}

#[test]
fn event_routes_wait_for_the_next_occurrence_of_their_event() {
	let mut pool = pool_with(vec![
		(
			"idle.animation",
			clip_with_events("idle", 1.0, &[("foot.left", 0.3), ("foot.right", 0.7)]),
		),
		("walk.animation", test_animation("walk", 4.0)),
	]);
	let builder = AnimationGraph::builder();
	let idle = builder.state("idle").with(AnimationClip::looping("idle.animation"));
	let walk = builder.state("walk").with(AnimationClip::looping("walk.animation"));
	let run = builder.state("run").with(AnimationClip::looping("walk.animation"));
	idle.to(walk).at_event("foot.right").anytime(MediaTime::ZERO);
	idle.to(run).at_event("foot.none").anytime(MediaTime::ZERO);
	let mut graph = builder.build(idle).expect("graph should build");
	let mut player = pool.create_player(&graph, None);
	let millis = |time: Option<MediaTime>| time.map(|time| (time.as_seconds_f32() * 1000.0).round() as i64);

	ready(player.advance(&mut graph, MediaTime::ZERO, idle.id(), &mut pool));
	ready(player.advance(&mut graph, MediaTime::from_millis(400), idle.id(), &mut pool));
	assert_eq!(millis(player.time_until_route(&graph, walk.id())), Some(300));
	assert_eq!(
		player.time_until_route(&graph, run.id()),
		None,
		"a clip without the event never reaches it"
	);

	// Past the event, the loop's next cycle has it again.
	ready(player.advance(&mut graph, MediaTime::from_millis(400), idle.id(), &mut pool));
	assert_eq!(millis(player.time_until_route(&graph, walk.id())), Some(900));
	ready(player.advance(&mut graph, MediaTime::from_millis(800), walk.id(), &mut pool));
	assert_eq!(player.state(), Some(idle.id()), "the route must wait for the event");
	assert_eq!(player.waiting_for(), Some(walk.id()));
	ready(player.advance(&mut graph, MediaTime::from_millis(200), walk.id(), &mut pool));
	assert_eq!(player.state(), Some(walk.id()));
}

#[test]
fn synced_routes_enter_their_target_where_the_source_stands_between_its_events() {
	let left_right = [("foot.left", 0.2), ("foot.right", 0.6)];
	let mut pool = pool_with(vec![
		("walk.animation", clip_with_events("walk", 1.0, &left_right)),
		(
			"paired.animation",
			clip_with_events("paired", 4.0, &[("foot.left", 0.1), ("foot.right", 0.3)]),
		),
		("lefty.animation", clip_with_events("lefty", 4.0, &[("foot.left", 0.5)])),
		("plain.animation", test_animation("plain", 4.0)),
		("bare.animation", test_animation("bare", 4.0)),
	]);
	let builder = AnimationGraph::builder();
	let walk = builder.state("walk").with(AnimationClip::looping("walk.animation"));
	let paired = builder.state("paired").with(AnimationClip::looping("paired.animation"));
	let lefty = builder.state("lefty").with(AnimationClip::looping("lefty.animation"));
	let plain = builder.state("plain").with(AnimationClip::looping("plain.animation"));
	let bare = builder.state("bare").with(AnimationClip::looping("bare.animation"));
	walk.to(paired).entering_synced().anytime(MediaTime::ZERO);
	walk.to(lefty).entering_synced().anytime(MediaTime::ZERO);
	walk.to(plain)
		.entering_synced()
		.entering_at_frame("plain.animation", 5)
		.anytime(MediaTime::ZERO);
	walk.to(bare).entering_synced().anytime(MediaTime::ZERO);
	let mut graph = builder.build(walk).expect("graph should build");

	// Each clip moves its root linearly, so where the target starts shows as its root's x: 4 at its end.
	for (played, target, expected, why) in [
		(
			400,
			paired.id(),
			0.8,
			"halfway from the left foot to the right one: 0.1 + 0.5 × 0.2",
		),
		(
			800,
			paired.id(),
			4.0 * (0.3 + 0.8 / 3.0),
			"a third of the way from the right foot to the next left one, wrapping the loop",
		),
		(
			400,
			lefty.id(),
			2.8,
			"without the pair, as long after the left foot: 0.5 + 0.2",
		),
		(400, plain.id(), 2.0, "without the events, at the entry frame"),
		(400, bare.id(), 0.0, "without the events or an entry frame, at the start"),
	] {
		let mut player = pool.create_player(&graph, None);
		ready(player.advance(&mut graph, MediaTime::ZERO, walk.id(), &mut pool));
		ready(player.advance(&mut graph, MediaTime::from_millis(played), walk.id(), &mut pool));
		let entered = ready(player.advance(&mut graph, MediaTime::ZERO, target, &mut pool)).local_pose[0];
		assert_eq!(player.state(), Some(target), "{why}");
		assert!(
			(entered.translation.x() - expected).abs() < 1.0e-3,
			"{why}: {} instead of {expected}",
			entered.translation.x()
		);
	}
}

#[test]
fn synced_one_shots_keep_as_much_of_their_lead_in_as_the_source_allows() {
	// The walk stands 0.2 s past its left foot and 0.2 s before its right one when the stop starts.
	for (synced, stop_events, expected, why) in [
		(
			true,
			[("foot.left", 0.1), ("foot.right", 0.5)],
			0.3,
			"0.2 s before the stop's right foot",
		),
		(
			true,
			[("foot.right", 0.1), ("foot.left", 0.5)],
			0.0,
			"the stop's right foot comes sooner than the walk's, so it starts at its start",
		),
		(
			false,
			[("foot.left", 0.1), ("foot.right", 0.5)],
			0.0,
			"unsynced, at its start",
		),
	] {
		let mut pool = pool_with(vec![
			(
				"walk.animation",
				clip_with_events("walk", 1.0, &[("foot.left", 0.2), ("foot.right", 0.6)]),
			),
			("stop.animation", clip_with_events("stop", 1.0, &stop_events)),
			("idle.animation", test_animation("idle", 0.0)),
		]);
		let builder = AnimationGraph::builder();
		let walk = builder.state("walk").with(AnimationClip::looping("walk.animation"));
		let idle = builder.state("idle").with(AnimationClip::looping("idle.animation"));
		let stop = walk.to(idle).with(AnimationClip::once("stop.animation"));
		let stop = if synced { stop.playing_synced() } else { stop }.anytime(MediaTime::ZERO);
		let mut graph = builder.build(walk).expect("graph should build");
		let mut player = pool.create_player(&graph, None);

		ready(player.advance(&mut graph, MediaTime::ZERO, walk.id(), &mut pool));
		ready(player.advance(&mut graph, MediaTime::from_millis(400), walk.id(), &mut pool));
		let entered = ready(player.advance(&mut graph, MediaTime::ZERO, idle.id(), &mut pool)).local_pose[0];
		assert_eq!(player.state(), Some(stop.id()));
		// The stop moves its root 1 over its second, so where it starts shows as its root's x.
		assert!(
			(entered.translation.x() - expected).abs() < 1.0e-3,
			"{why}: {} instead of {expected}",
			entered.translation.x()
		);
	}
}

#[test]
fn matching_routes_on_events_fit_only_the_clips_that_have_them() {
	let mut pool = pool_with(vec![
		(
			"stepping.animation",
			clip_with_events("stepping", 1.0, &[("foot.left", 0.3), ("foot.right", 0.8)]),
		),
		("gliding.animation", test_animation("gliding", 1.0)),
		("idle.animation", test_animation("idle", 0.0)),
		("stop.animation", test_animation("stop", 1.0)),
	]);
	let builder = AnimationGraph::builder();
	let walk = builder.state("walk").linear(
		AnimationBlend::new()
			.sample(0.0, AnimationClip::looping("stepping.animation"))
			.sample(1.0, AnimationClip::looping("gliding.animation")),
	);
	let idle = builder.state("idle").with(AnimationClip::looping("idle.animation"));
	let left = walk
		.to(idle)
		.matching()
		.at_event("foot.left")
		.with(AnimationClip::once("stop.animation"))
		.anytime(MediaTime::ZERO);
	let right = walk
		.to(idle)
		.matching()
		.at_event("foot.right")
		.with(AnimationClip::once("stop.animation"))
		.anytime(MediaTime::ZERO);
	let mut graph = builder.build(walk).expect("graph should build");

	// The gliding clip weighs the most but has no events, so it neither constrains the choice nor places the waits.
	for (played, expected, wait) in [(500, right.id(), 300), (100, left.id(), 200)] {
		let mut player = pool.create_player(&graph, None);
		ready(player.advance(&mut graph, MediaTime::ZERO, walk.id().at(0.75), &mut pool));
		ready(player.advance(&mut graph, MediaTime::from_millis(played), walk.id().at(0.75), &mut pool));
		let millis = player
			.time_until_route(&graph, idle.id())
			.map(|time| (time.as_seconds_f32() * 1000.0).round() as i64);
		assert_eq!(millis, Some(wait), "after {played} ms");
		ready(player.advance(&mut graph, MediaTime::from_millis(wait + 50), idle.id(), &mut pool));
		assert_eq!(player.state(), Some(expected), "after {played} ms");
	}
}
