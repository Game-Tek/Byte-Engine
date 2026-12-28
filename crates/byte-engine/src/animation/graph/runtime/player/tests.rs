use resource_management::{
	Link,
	resources::{
		geometry::animation::{Animation, ClipEvent, NodeTrack, RotationCurve, TranslationCurve},
		geometry::skeleton::{LocalTransform, Skeleton},
	},
};

use super::super::tests::{TEST_FRAME_RATE, packed_test_animation_bytes, test_animation, test_motion, test_motion_from};
use super::*;
use crate::{MediaTime, animation::test_node};

const TURN: f32 = 0.5;

fn ms(millis: i64) -> MediaTime { MediaTime::from_millis(millis) }
fn anim_id(name: &str) -> String { format!("{name}.animation") }
fn looping(name: &str) -> AnimationClip { AnimationClip::looping(anim_id(name)) }
fn once(name: &str) -> AnimationClip { AnimationClip::once(anim_id(name)) }

trait BuilderExt {
	fn loop_state(&self, name: &str) -> AnimationGraphState<'_>;
	fn once_state(&self, name: &str) -> AnimationGraphState<'_>;
}

impl BuilderExt for AnimationGraphBuilder {
	fn loop_state(&self, name: &str) -> AnimationGraphState<'_> { self.state(name).with(looping(name)) }
	fn once_state(&self, name: &str) -> AnimationGraphState<'_> { self.state(name).with(once(name)) }
}

trait SpaceExt<'b> {
	fn loop_state(self, name: &str) -> AnimationGraphState<'b>;
}

impl<'b> SpaceExt<'b> for AnimationGraphSpace<'b> {
	fn loop_state(self, name: &str) -> AnimationGraphState<'b> { self.state(name).with(looping(name)) }
}

fn ready(result: Result<Option<AnimationGraphPose<'_>>, AnimationGraphPlayerError>) -> AnimationGraphPose<'_> {
	result.expect("advance should succeed").expect("resident clip should produce a pose")
}

fn pool_with(clips: impl IntoIterator<Item = (impl Into<String>, PackedAnimationData)>) -> AnimationPool {
	let clips: Vec<(String, PackedAnimationData)> = clips.into_iter().map(|(id, c)| (id.into(), c)).collect();
	let mut pool = AnimationPool::detached(clips.iter().map(|(_, c)| c.resident_bytes()).sum());
	for (id, clip) in clips {
		pool.admit(id.into(), clip);
	}
	pool
}

fn named_clips(specs: &[(&str, f32)]) -> Vec<(String, PackedAnimationData)> {
	specs.iter().map(|&(name, end)| (anim_id(name), test_animation(name, end))).collect()
}

fn motion_clips(specs: &[(&str, [f32; 3], f32)]) -> Vec<(String, PackedAnimationData)> {
	specs.iter().map(|&(name, delta, dur)| (anim_id(name), test_motion(name, delta, dur))).collect()
}

fn linear_blend(samples: &[(f32, &str)], pb: fn(&str) -> AnimationClip) -> AnimationBlend<f32> {
	samples.iter().fold(AnimationBlend::new(), |b, &(pos, name)| b.sample(pos, pb(name)))
}

fn planar_blend(samples: &[([f32; 2], &str)], pb: fn(&str) -> AnimationClip) -> AnimationBlend<[f32; 2]> {
	samples.iter().fold(AnimationBlend::new(), |b, &(pos, name)| b.sample(pos, pb(name)))
}

fn cardinal_clips() -> Vec<(String, PackedAnimationData)> {
	motion_clips(&[
		("forward", [0.0, 0.0, 1.0], 1.0),
		("right", [1.0, 0.0, 0.0], 1.0),
		("backward", [0.0, 0.0, -1.0], 1.0),
		("left", [-1.0, 0.0, 0.0], 1.0),
	])
}

fn cardinal_blend(pb: fn(&str) -> AnimationClip) -> AnimationBlend<[f32; 2]> {
	planar_blend(&[([0.0, 1.0], "forward"), ([1.0, 0.0], "right"), ([0.0, -1.0], "backward"), ([-1.0, 0.0], "left")], pb)
}

fn clip_resource(
	name: &str,
	skeleton_name: &str,
	skeleton: Skeleton,
	tracks: Vec<NodeTrack>,
	events: &[(&str, f32)],
	frame_rate: Option<f32>,
) -> PackedAnimationData {
	let animation = Animation {
		name: Some(name.into()),
		skeleton: Link::new(skeleton_name),
		duration: 1.0,
		frame_rate,
		tracks,
		root_displacement: None,
		events: events.iter().map(|&(name, time)| ClipEvent { name: name.into(), time }).collect(),
	};
	PackedAnimationData::from_resource(animation, Some(skeleton))
}

fn clip_with_events(name: &str, end: f32, events: &[(&str, f32)]) -> PackedAnimationData {
	let skeleton = Skeleton { nodes: vec![test_node(Some("root"), None, LocalTransform::identity())], root_bone: None };
	let track = NodeTrack {
		node: 0,
		translation: Some(TranslationCurve::Linear {
			times: Box::from([0.0, 1.0]),
			values: Box::from([math::Vector::new(0.0, 0.0, 0.0), math::Vector::new(end, 0.0, 0.0)]),
		}),
		rotation: None,
		scale: None,
	};
	clip_resource(name, "test.skeleton", skeleton, vec![track], events, Some(TEST_FRAME_RATE))
}

fn yaw(angle: f32) -> math::Orientation {
	math::Orientation::try_from_rotation_vector(math::Vector::<ParentSpace>::new(0.0, angle, 0.0)).unwrap()
}

fn yaw_of(rotation: math::Orientation) -> f32 {
	let [_, y, _, w] = rotation.to_array();
	2.0 * y.atan2(w)
}

fn node_yaw(pose: &AnimationGraphPose, node: usize) -> f32 {
	let forward = pose.global_pose[node].columns()[2];
	forward[0].atan2(forward[2])
}

fn assert_yaws(pose: &AnimationGraphPose, expected: &[f32]) {
	for (node, &angle) in expected.iter().enumerate() {
		math::assert_float_eq!(node_yaw(pose, node), angle);
	}
}

fn assert_xz(v: math::Vector<ParentSpace>, x: f32, z: f32) {
	math::assert_float_eq!(v.x(), x);
	math::assert_float_eq!(v.z(), z);
}

struct PlayerHarness {
	graph: AnimationGraph,
	pool: AnimationPool,
	player: AnimationGraphPlayer,
}

impl PlayerHarness {
	fn new(graph: AnimationGraph, mut pool: AnimationPool, root_motion: Option<RootMotionSettings<'static>>) -> Self {
		let player = pool.create_player(&graph, root_motion);
		Self { graph, pool, player }
	}

	fn with_clips(
		clips: impl IntoIterator<Item = (impl Into<String>, PackedAnimationData)>,
		graph: AnimationGraph,
		root_motion: Option<RootMotionSettings<'static>>,
	) -> Self {
		Self::new(graph, pool_with(clips), root_motion)
	}

	fn with_root_motion(
		clips: impl IntoIterator<Item = (impl Into<String>, PackedAnimationData)>,
		graph: AnimationGraph,
	) -> Self {
		Self::with_clips(clips, graph, Some(RootMotionSettings::full("root")))
	}

	fn reset_player(&mut self, root_motion: Option<RootMotionSettings<'static>>) {
		self.player = self.pool.create_player(&self.graph, root_motion);
	}

	fn advance(&mut self, delta: MediaTime, req: impl Into<AnimationRequest>) -> AnimationGraphPose<'_> {
		ready(self.player.advance(&mut self.graph, delta, req, &mut self.pool))
	}

	fn advance_ms(&mut self, millis: i64, req: impl Into<AnimationRequest>) -> AnimationGraphPose<'_> {
		self.advance(ms(millis), req)
	}

	fn pose_x(&mut self, millis: i64, req: impl Into<AnimationRequest>) -> f32 {
		self.advance_ms(millis, req).local_pose[0].translation.x()
	}

	fn rm_ms(&mut self, millis: i64, req: impl Into<AnimationRequest>) -> math::Vector<ParentSpace> {
		self.advance_ms(millis, req).root_motion.translation
	}

	fn try_advance(
		&mut self,
		delta: MediaTime,
		req: impl Into<AnimationRequest>,
	) -> Result<Option<AnimationGraphPose<'_>>, AnimationGraphPlayerError> {
		self.player.advance(&mut self.graph, delta, req, &mut self.pool)
	}

	fn state(&self) -> Option<AnimationStateId> { self.player.state() }
	fn waiting_for(&self) -> Option<AnimationStateId> { self.player.waiting_for() }
	fn time_until_route(&self, target: AnimationStateId) -> Option<MediaTime> { self.player.time_until_route(&self.graph, target) }
	fn time_until_route_ms(&self, target: AnimationStateId) -> Option<i64> {
		self.time_until_route(target).map(|t| (t.as_seconds_f32() * 1000.0).round() as i64)
	}
}

fn harness(clips: &[(&str, f32)], graph: AnimationGraph) -> PlayerHarness {
	PlayerHarness::with_clips(named_clips(clips), graph, None)
}

fn rm_harness(clips: &[(&str, f32)], graph: AnimationGraph) -> PlayerHarness {
	PlayerHarness::with_root_motion(named_clips(clips), graph)
}

fn layered_harness(graph: AnimationGraph) -> PlayerHarness {
	let ty = |y| LocalTransform { translation: math::Vector::new(0.0, y, 0.0), ..LocalTransform::identity() };
	let skeleton = Skeleton {
		nodes: vec![
			test_node(Some("Hips"), None, LocalTransform::identity()),
			test_node(Some("Spine"), Some(0), ty(1.0)),
			test_node(Some("Head"), Some(1), ty(0.5)),
		],
		root_bone: None,
	};
	let idle = clip_resource("idle", "layered.skeleton", skeleton, Vec::new(), &[], None);
	// Room for the idle clip and the clips a test admits later.
	let mut pool = AnimationPool::detached(64 * 1024);
	pool.admit("idle.animation".into(), idle);
	PlayerHarness::new(graph, pool, None)
}

fn turning_player(interruptible: bool) -> (PlayerHarness, [AnimationStateId; 3]) {
	let b = AnimationGraph::builder();
	let idle = b.loop_state("idle");
	let turned = b.state("turned").with(looping("idle"));
	let route = idle.to(turned).with(once("turn")).turning("Hips", TURN);
	let turn = if interruptible {
		turned.to(idle).anytime(MediaTime::ZERO);
		route.anytime(MediaTime::ZERO)
	} else {
		route.when(MediaTime::ZERO)
	};
	let mut h = layered_harness(b.build(idle).unwrap());
	let skeleton = Skeleton {
		nodes: vec![
			test_node(Some("Hips"), None, LocalTransform::identity()),
			test_node(Some("Spine"), Some(0), LocalTransform::identity()),
			test_node(Some("Head"), Some(1), LocalTransform::identity()),
		],
		root_bone: None,
	};
	let track = NodeTrack {
		node: 0,
		translation: None,
		rotation: Some(RotationCurve::Linear {
			times: Box::from([0.0, 1.0]),
			values: Box::from([math::Orientation::identity(), yaw(TURN)]),
		}),
		scale: None,
	};
	// The turn's skeleton rests differently from the idle's, so it has its own ID: clips that name one ID share one
	// skeleton in the pool.
	let turn_clip = clip_resource("turn", "turning.skeleton", skeleton, vec![track], &[], None);
	h.pool.admit("turn.animation".into(), turn_clip);
	(h, [idle.id(), turned.id(), turn.id()])
}

#[test]
fn player_prefetches_direct_neighbors_as_it_enters_graph_states() {
	let budget = packed_test_animation_bytes("idle", 0.0)
		+ packed_test_animation_bytes("start", 1.0)
		+ packed_test_animation_bytes("walk", 2.0)
		+ packed_test_animation_bytes("backward", -1.0);
	let mut pool = AnimationPool::detached(budget);
	pool.admit("idle.animation".into(), test_animation("idle", 0.0));
	let b = AnimationGraph::builder();
	let (idle, walk, backward, _) = (b.loop_state("idle"), b.loop_state("walk"), b.loop_state("backward"), b.loop_state("unrelated"));
	let start_walk = idle.to(walk).with(once("start")).when(MediaTime::ZERO);
	idle.to(backward).when(MediaTime::ZERO);
	let mut h = PlayerHarness::new(b.build(idle).unwrap(), pool, None);

	assert!(!h.pool.entries.contains_key("start.animation"));
	h.try_advance(MediaTime::ZERO, idle.id()).unwrap();
	assert!(h.pool.entries.contains_key("start.animation") && h.pool.entries.contains_key("backward.animation"));
	assert!(!h.pool.entries.contains_key("walk.animation") && !h.pool.entries.contains_key("unrelated.animation"));

	h.pool.admit("start.animation".into(), test_animation("start", 1.0));
	h.try_advance(MediaTime::ZERO, walk.id()).unwrap();
	assert_eq!(h.state(), Some(start_walk.id()));
	assert!(h.pool.entries.contains_key("walk.animation") && !h.pool.entries.contains_key("unrelated.animation"));
}

#[test]
fn player_returns_root_motion_and_removes_it_from_the_visual_pose() {
	let b = AnimationGraph::builder();
	let (idle, run) = (b.loop_state("idle"), b.loop_state("run"));
	idle.to(run).when(MediaTime::ZERO);
	let mut h = rm_harness(&[("idle", 1.0), ("run", 3.0)], b.build(idle).unwrap());

	assert_eq!(h.advance_ms(0, idle.id()).local_pose[0], LocalTransform::identity());
	assert_eq!(h.rm_ms(500, idle.id()), math::Vector::new(0.5, 0.0, 0.0));
	assert_eq!(h.advance_ms(0, idle.id()).local_pose[0].translation, math::Vector::zero());

	assert_eq!(h.rm_ms(0, run.id()), math::Vector::zero());
	assert_eq!(h.state(), Some(run.id()));
	assert_eq!(h.rm_ms(500, run.id()), math::Vector::new(1.5, 0.0, 0.0));
	assert_eq!(h.rm_ms(750, run.id()), math::Vector::new(2.25, 0.0, 0.0));
}

#[test]
fn players_sharing_a_graph_play_as_each_would_alone() {
	let make = || {
		let b = AnimationGraph::builder();
		let (idle, run) = (b.loop_state("idle"), b.loop_state("run"));
		idle.to(run).when(ms(200));
		run.to(idle).when(ms(200));
		(rm_harness(&[("idle", 1.0), ("run", 3.0)], b.build(idle).unwrap()), idle.id(), run.id())
	};
	let (mut shared, idle, run) = make();
	let (mut solo, solo_idle, solo_run) = make();
	for (delta, state) in [(0, run), (300, run), (100, idle), (300, idle)] {
		shared.advance_ms(delta, state);
	}
	let mut second = shared.pool.create_player(&shared.graph, Some(RootMotionSettings::full("root")));

	for (delta, to_run) in [(0, false), (300, false), (100, true), (150, true), (250, true), (100, false)] {
		let (state, solo_state) = if to_run { (run, solo_run) } else { (idle, solo_idle) };
		shared.advance_ms(70, run);
		let s = ready(second.advance(&mut shared.graph, ms(delta), state, &mut shared.pool));
		let a = solo.advance_ms(delta, solo_state);
		assert_eq!((s.local_pose, s.global_pose, s.root_motion), (a.local_pose, a.global_pose, a.root_motion));
	}
}

#[test]
fn round_robins_play_their_next_clip_each_time_a_player_enters_them() {
	let b = AnimationGraph::builder();
	let idle = b.loop_state("idle");
	let dead = b.state("dead").round_robin([once("first"), once("second"), once("third")]);
	b.any_state_to(dead, MediaTime::ZERO);
	dead.to(idle).anytime(MediaTime::ZERO);
	let mut h = harness(&[("idle", 0.0), ("first", 1.0), ("second", 2.0), ("third", 3.0)], b.build(idle).unwrap());
	let fall = |h: &mut PlayerHarness| {
		h.advance_ms(0, idle.id());
		h.advance_ms(0, dead.id());
		h.pose_x(1000, dead.id())
	};

	let falls: Vec<f32> = (0..4).map(|_| fall(&mut h)).collect();
	assert_eq!(falls, [1.0, 2.0, 3.0, 1.0]);
	h.reset_player(None);
	math::assert_float_eq!(fall(&mut h), 1.0);
}

#[test]
fn players_advanced_together_match_each_player_advanced_alone() {
	let mut pool = pool_with(named_clips(&[("idle", 1.0), ("run", 3.0)]));
	let b = AnimationGraph::builder();
	let (idle, run) = (b.loop_state("idle"), b.loop_state("run"));
	idle.to(run).anytime(ms(200));
	run.to(idle).anytime(ms(200));
	let mut graph = b.build(idle).unwrap();
	let count = 3 * PLAYERS_PER_LANE;
	let mut crowd: Vec<_> = (0..count).map(|_| pool.create_player(&graph, Some(RootMotionSettings::full("root")))).collect();
	let mut alone: Vec<_> = (0..count).map(|_| pool.create_player(&graph, Some(RootMotionSettings::full("root")))).collect();
	let mut alley = crate::core::execution::alley::Alley::with_parallelism(4);

	for (frame, delta) in [0, 16, 16, 33, 8, 16, 50, 16, 16, 16].into_iter().enumerate() {
		let delta = ms(delta);
		let req = |p: usize| if (frame + p) % 5 < 2 { run.id() } else { idle.id() };
		for (p, player) in crowd.iter_mut().enumerate() {
			player.request(req(p)).unwrap();
		}
		pool.advance_players(&mut crowd, std::slice::from_mut(&mut graph), delta, &mut alley).unwrap();
		for (p, (c, a)) in crowd.iter().zip(&mut alone).enumerate() {
			let a = ready(a.advance(&mut graph, delta, req(p), &mut pool));
			let c = c.pose().unwrap();
			assert_eq!((c.local_pose, c.global_pose, c.root_motion, c.state), (a.local_pose, a.global_pose, a.root_motion, a.state), "player {p} frame {frame}");
		}
	}
}

#[test]
fn player_cancels_loading_transition_states_and_completes_loaded_ones() {
	let budget = packed_test_animation_bytes("idle", 0.0)
		+ packed_test_animation_bytes("start", 1.0)
		+ packed_test_animation_bytes("walk", 2.0);
	let mut pool = AnimationPool::detached(budget);
	pool.admit("idle.animation".into(), test_animation("idle", 0.0));
	let b = AnimationGraph::builder();
	let (idle, walk) = (b.loop_state("idle"), b.loop_state("walk"));
	let start_walk = idle.to(walk).with(once("start")).when(MediaTime::ZERO);
	let mut h = PlayerHarness::new(b.build(idle).unwrap(), pool, None);

	h.try_advance(MediaTime::ZERO, idle.id()).unwrap();
	h.try_advance(MediaTime::ZERO, walk.id()).unwrap();
	assert_eq!(h.state(), Some(idle.id()));
	h.try_advance(MediaTime::ZERO, idle.id()).unwrap();
	assert_eq!(h.state(), Some(idle.id()));

	h.pool.admit("start.animation".into(), test_animation("start", 1.0));
	h.pool.admit("walk.animation".into(), test_animation("walk", 2.0));
	h.try_advance(MediaTime::ZERO, walk.id()).unwrap();
	assert_eq!(h.state(), Some(start_walk.id()));
	h.try_advance(MediaTime::from_seconds(1), idle.id()).unwrap();
	assert_eq!(h.state(), Some(walk.id()));
}

#[test]
fn player_enters_completion_states_in_the_frame_a_one_shot_ends() {
	let b = AnimationGraph::builder();
	let (idle, walk) = (b.loop_state("idle"), b.loop_state("walk"));
	let start_walk = idle.to(walk).with(once("start")).anytime(MediaTime::ZERO);
	let mut h = rm_harness(&[("idle", 0.0), ("start", 1.0), ("walk", 2.0)], b.build(idle).unwrap());

	h.advance_ms(0, idle.id());
	h.advance_ms(0, walk.id());
	assert_eq!(h.state(), Some(start_walk.id()));
	h.advance_ms(750, walk.id());
	// Last 250 ms of start (0.25) + leftover 250 ms of walk (0.5).
	math::assert_float_eq!(h.rm_ms(500, walk.id()).x(), 0.75);
	assert_eq!(h.state(), Some(walk.id()));
	math::assert_float_eq!(h.rm_ms(250, walk.id()).x(), 0.5);
}

#[test]
fn waiting_routes_start_in_the_frame_their_source_reaches_a_wait_frame() {
	let b = AnimationGraph::builder();
	let (idle, walk) = (b.loop_state("idle"), b.loop_state("walk"));
	idle.to(walk).at_frame(5).anytime(MediaTime::ZERO);
	let mut h = rm_harness(&[("idle", 1.0), ("walk", 4.0)], b.build(idle).unwrap());

	h.advance_ms(0, idle.id());
	h.advance_ms(200, idle.id());
	h.advance_ms(200, walk.id());
	assert_eq!((h.state(), h.waiting_for()), (Some(idle.id()), Some(walk.id())));

	h.advance_ms(0, idle.id());
	assert_eq!(h.waiting_for(), None);

	// 100 ms of idle up to frame 5 (0.1) + 100 ms of walk (0.4).
	math::assert_float_eq!(h.rm_ms(200, walk.id()).x(), 0.5);
	assert_eq!((h.state(), h.waiting_for()), (Some(walk.id()), None));
}

#[test]
fn time_until_route_reports_the_nearest_wait_point_of_each_route() {
	let b = AnimationGraph::builder();
	let (idle, walk, run) = (b.loop_state("idle"), b.loop_state("walk"), b.loop_state("run"));
	let crouch = b.state("crouch").with(looping("idle"));
	idle.to(walk).at_frame(5).anytime(MediaTime::ZERO);
	idle.to(run).at_frames("idle.animation", [2, 8]).anytime(MediaTime::ZERO);
	idle.to(crouch).anytime(MediaTime::ZERO);
	let mut h = rm_harness(&[("idle", 1.0), ("walk", 4.0), ("run", 4.0)], b.build(idle).unwrap());
	assert_eq!(h.time_until_route(walk.id()), None);

	h.advance_ms(0, idle.id());
	h.advance_ms(300, idle.id());
	assert_eq!(h.time_until_route_ms(walk.id()), Some(200));
	assert_eq!(h.time_until_route_ms(run.id()), Some(500));
	assert_eq!(h.time_until_route(crouch.id()), Some(MediaTime::ZERO));
	assert_eq!(h.time_until_route(idle.id()), None);

	h.advance_ms(600, idle.id());
	assert_eq!(h.time_until_route_ms(run.id()), Some(300));
}

#[test]
fn matching_routes_choose_the_earliest_supported_stop_and_keep_the_blend_position() {
	let b = AnimationGraph::builder();
	let space = b.planar_space("locomotion");
	let walk = space.state("walk").planar(planar_blend(&[([0.0, 0.0], "idle"), ([1.0, 0.0], "forward"), ([0.0, 1.0], "side")], looping));
	let idle = space.loop_state("idle");
	let forward_only = walk.to(idle).matching().at_frames("forward.animation", [4]).with(once("stop")).anytime(MediaTime::ZERO);
	let _late = walk.to(idle).matching().at_frames("forward.animation", [8]).at_frames("side.animation", [8]).with(once("stop")).anytime(MediaTime::ZERO);
	let early = walk.to(idle).matching().at_frames("forward.animation", [5]).at_frames("side.animation", [5]).with(once("stop")).anytime(MediaTime::ZERO);
	let _tie = walk.to(idle).matching().at_frames("forward.animation", [5]).at_frames("side.animation", [5]).with(once("stop")).anytime(MediaTime::ZERO);
	let mut h = harness(&[("forward", 1.0), ("side", 1.0), ("idle", 1.0), ("stop", 1.0)], b.build(walk).unwrap());

	h.advance_ms(0, walk.id().at([0.3, 0.3]));
	h.advance_ms(300, walk.id().at([0.3, 0.3]));
	assert_eq!(h.time_until_route_ms(idle.id()), Some(200));
	h.advance_ms(250, idle.id());
	assert_eq!(h.state(), Some(early.id()));
	h.advance_ms(1100, idle.id());
	assert_eq!(h.state(), Some(idle.id()));

	h.reset_player(None);
	h.advance_ms(0, walk.id().at([1.0, 0.0]));
	h.advance_ms(300, walk.id().at([1.0, 0.0]));
	h.advance_ms(150, idle.id());
	assert_eq!(h.state(), Some(forward_only.id()));
}

#[test]
fn routes_enter_their_target_at_an_entry_frame() {
	let b = AnimationGraph::builder();
	let (idle, walk) = (b.loop_state("idle"), b.loop_state("walk"));
	idle.to(walk).entering_at_frame("walk.animation", 5).anytime(MediaTime::ZERO);
	walk.to(idle).entering_at_frame("idle.animation", 2).with(once("stop")).anytime(MediaTime::ZERO);
	let mut h = harness(&[("idle", 1.0), ("stop", 1.0), ("walk", 4.0)], b.build(idle).unwrap());

	h.advance_ms(0, idle.id());
	math::assert_float_eq!(h.pose_x(0, walk.id()), 2.0);
	assert_eq!(h.state(), Some(walk.id()));

	h.advance_ms(0, idle.id());
	math::assert_float_eq!(h.pose_x(1100, idle.id()), 0.3);
	assert_eq!(h.state(), Some(idle.id()));
}

#[test]
fn one_shot_routes_start_from_the_pose_and_pace_of_their_source() {
	let frame = MediaTime::from_seconds_f32(1.0 / 30.0);
	for (stop_end, max_jolt) in [(3.0, 1e-3), (2.0, 0.06)] {
		for waits in [true, false] {
			let b = AnimationGraph::builder();
			let (idle, walk) = (b.loop_state("idle"), b.loop_state("walk"));
			let route = walk.to(idle);
			let route = if waits { route.at_frame(5) } else { route };
			route.with(once("stop")).exit(ms(250)).anytime(ms(250));
			let mut h = PlayerHarness::with_clips(
				vec![
					("idle.animation", test_animation("idle", 0.0)),
					("walk.animation", test_animation("walk", 3.0)),
					("stop.animation", test_motion_from("stop", [1.5, 0.0, 0.0], [stop_end, 0.0, 0.0], 0.5)),
				],
				b.build(walk).unwrap(),
				None,
			);
			h.advance_ms(0, walk.id());
			let (lead, request_at) = if waits { (ms(380), 2) } else { (ms(500), 3) };
			h.advance(lead - frame * 3, walk.id());
			let pos: Vec<f32> = (0..12)
				.map(|i| h.advance(frame, if i >= request_at { idle.id() } else { walk.id() }).local_pose[0].translation.x())
				.collect();
			let jolt = pos.windows(3).map(|w| (w[2] - 2.0 * w[1] + w[0]).abs()).fold(0.0, f32::max);
			assert!(jolt < max_jolt, "waits={waits} stop_end={stop_end} jolt={jolt}: {pos:?}");
		}
	}
}

#[test]
fn hand_over_near_a_frame_boundary_keeps_a_changing_blend_bounded() {
	let b = AnimationGraph::builder();
	let space = b.linear_space("speed");
	let idle = space.loop_state("idle");
	let walk = space.state("walk").linear(linear_blend(&[(0.0, "idle"), (1.0, "idle")], looping));
	idle.to(walk).with(linear_blend(&[(0.0, "slow"), (1.0, "fast")], once)).exit(ms(150)).anytime(MediaTime::ZERO);
	let mut h = PlayerHarness::with_clips(
		motion_clips(&[("slow", [1.0, 0.0, 0.0], 1.0), ("fast", [3.0, 0.0, 0.0], 1.0), ("idle", [0.0, 0.0, 0.0], 1.0)]),
		b.build(idle).unwrap(),
		None,
	);
	h.advance_ms(0, idle.id());
	h.advance_ms(0, walk.id().at(1.0));
	h.advance(MediaTime::from_seconds_f32(0.999994), walk.id().at(1.0));
	let x = h.advance(MediaTime::from_seconds_f32(1.0 / 60.0), walk.id().at(0.99)).local_pose[0].translation.x();
	assert!((0.0..=3.1).contains(&x), "handover outside authored poses: {x}");
}

#[test]
fn hand_over_blends_across_a_loop_wrap_without_a_lurch() {
	let b = AnimationGraph::builder();
	let (idle, walk) = (b.loop_state("idle"), b.loop_state("walk"));
	idle.to(walk).entering_at_frame("walk.animation", 10).with(once("stop")).exit(ms(1000)).anytime(MediaTime::ZERO);
	let mut h = harness(&[("idle", 0.0), ("stop", 1.0), ("walk", 4.0)], b.build(idle).unwrap());

	h.advance_ms(0, idle.id());
	h.advance_ms(0, walk.id());
	let before = h.pose_x(900, walk.id());
	math::assert_float_eq!(before, 0.9);
	let after = h.pose_x(120, walk.id());
	assert_eq!(h.state(), Some(walk.id()));
	assert!((after - before).abs() < 0.12 * 4.0, "hand-over lurch from {before} to {after}");
}

#[test]
fn player_inertializes_one_shot_exits_and_keeps_their_root_motion() {
	let b = AnimationGraph::builder();
	let (idle, walk) = (b.loop_state("idle"), b.loop_state("walk"));
	idle.to(walk).with(once("start")).exit(ms(500)).anytime(MediaTime::ZERO);
	let mut h = harness(&[("idle", 0.0), ("start", 1.0), ("walk", 2.0)], b.build(idle).unwrap());
	let prime = |h: &mut PlayerHarness| {
		h.advance_ms(0, idle.id());
		h.advance_ms(0, walk.id());
		h.advance_ms(750, walk.id());
	};

	prime(&mut h);
	let crossing = h.pose_x(500, walk.id());
	assert!(crossing > 0.5 && crossing < 1.0, "got {crossing}");
	assert_eq!(h.state(), Some(walk.id()));
	math::assert_float_eq!(h.pose_x(500, walk.id()), 1.5);

	h.reset_player(Some(RootMotionSettings::full("root")));
	prime(&mut h);
	math::assert_float_eq!(h.rm_ms(500, walk.id()).x(), 0.75);
	math::assert_float_eq!(h.rm_ms(100, walk.id()).x(), 0.2);
}

#[test]
fn linear_blends_mix_pose_and_root_motion_by_position() {
	let b = AnimationGraph::builder();
	let speed = b.state("speed").linear(linear_blend(&[(1.0, "fast"), (0.0, "slow")], looping));
	let mut h = harness(&[("slow", 1.0), ("fast", 3.0)], b.build(speed).unwrap());

	h.advance_ms(0, speed.id().at(0.25));
	math::assert_float_eq!(h.pose_x(500, speed.id().at(0.25)), 0.75);
	h.reset_player(Some(RootMotionSettings::full("root")));
	h.advance_ms(0, speed.id().at(0.25));
	math::assert_float_eq!(h.rm_ms(500, speed.id().at(0.25)).x(), 0.75);
}

#[test]
fn blended_clips_share_one_phase_over_a_weighted_duration() {
	let b = AnimationGraph::builder();
	let cycle = b.state("cycle").linear(linear_blend(&[(0.0, "short"), (1.0, "long")], looping));
	let mut h = PlayerHarness::with_clips(
		motion_clips(&[("short", [1.0, 0.0, 0.0], 1.0), ("long", [1.0, 0.0, 0.0], 3.0)]),
		b.build(cycle).unwrap(),
		None,
	);
	h.advance_ms(0, cycle.id().at(0.5));
	math::assert_float_eq!(h.pose_x(1000, cycle.id().at(0.5)), 0.5);
}

#[test]
fn planar_blends_move_toward_the_requested_direction() {
	let b = AnimationGraph::builder();
	let walk = b.state("walk").planar(cardinal_blend(looping));
	let mut h = PlayerHarness::with_root_motion(cardinal_clips(), b.build(walk).unwrap());

	h.advance_ms(0, walk.id().at([0.5, 0.5]));
	for req in [walk.id().at([0.5, 0.5]), walk.id().into()] {
		assert_xz(h.rm_ms(500, req), 0.25, 0.25);
	}
}

#[test]
fn blends_entered_on_their_own_continue_at_their_space_position() {
	let mut clips = cardinal_clips();
	clips.push(("jump.animation".into(), test_motion("jump", [0.0, 0.0, 0.0], 0.5)));
	let b = AnimationGraph::builder();
	let moving = b.planar_space("moving");
	let walk = moving.state("walk").planar(cardinal_blend(looping));
	let landed = moving.state("landed").planar(cardinal_blend(looping));
	walk.to(landed).with(once("jump")).when(MediaTime::ZERO);
	let mut h = PlayerHarness::with_root_motion(clips, b.build(walk).unwrap());

	h.advance_ms(0, walk.id().at([1.0, 0.0]));
	h.advance_ms(0, landed.id());
	assert_xz(h.rm_ms(750, landed.id()), 0.25, 0.0);
}

#[test]
fn one_shot_blends_follow_their_space_position_until_they_finish() {
	let mut clips = cardinal_clips();
	clips.push(("idle.animation".into(), test_motion("idle", [0.0, 0.0, 0.0], 1.0)));
	let b = AnimationGraph::builder();
	let moving = b.planar_space("moving");
	let walk = moving.state("walk").planar(cardinal_blend(looping));
	let idle = moving.loop_state("idle");
	let stop = walk.to(idle).with(cardinal_blend(once)).when(MediaTime::ZERO);
	idle.to(walk).when(MediaTime::ZERO);
	let mut h = PlayerHarness::with_root_motion(clips, b.build(walk).unwrap());

	h.advance_ms(0, walk.id().at([1.0, 0.0]));
	h.advance_ms(0, idle.id());
	for req in [walk.id().at([0.0, 1.0]), idle.id().into()] {
		let rm = h.rm_ms(250, req);
		assert_eq!(h.state(), Some(stop.id()));
		assert_xz(rm, 0.0, 0.25);
	}
}

#[test]
fn position_blends_keep_their_source_weights_under_later_requests() {
	let b = AnimationGraph::builder();
	let moving = b.planar_space("moving");
	let walk = moving.state("walk").planar(planar_blend(&[([0.0, 1.0], "forward"), ([1.0, 0.0], "right"), ([-1.0, 0.0], "left")], looping));
	let mut h = PlayerHarness::with_root_motion(cardinal_clips(), b.build(walk).unwrap());

	h.advance_ms(0, walk.id().at([-1.0, 0.0]));
	h.advance_ms(100, walk.id().at([-1.0, 0.0]));
	math::assert_float_eq!(h.rm_ms(100, walk.id().at([1.0, 0.0]).inertialized(ms(300))).x(), -0.1 / 3.0);
	math::assert_float_eq!(h.rm_ms(100, walk.id().at([1.0, 0.0])).x(), 0.1 / 3.0);
	math::assert_float_eq!(h.rm_ms(100, walk.id().at([1.0, 0.0])).x(), 0.1);
}

#[test]
fn one_shot_blends_inertialize_to_a_new_position_while_they_have_time_left() {
	let dirs = |pb| planar_blend(&[([0.0, 1.0], "forward"), ([1.0, 0.0], "right"), ([0.0, -1.0], "backward")], pb);
	let mut clips = cardinal_clips();
	clips.push(("idle.animation".into(), test_motion("idle", [0.0, 0.0, 0.0], 1.0)));
	let b = AnimationGraph::builder();
	let moving = b.planar_space("moving");
	let walk = moving.state("walk").planar(dirs(looping));
	let idle = moving.loop_state("idle");
	let stop = walk.to(idle).with(dirs(once)).when(MediaTime::ZERO);
	idle.to(walk).when(MediaTime::ZERO);
	let mut h = PlayerHarness::with_root_motion(clips, b.build(walk).unwrap());

	h.advance_ms(0, walk.id().at([1.0, 0.0]));
	h.advance_ms(0, idle.id());
	h.advance_ms(100, idle.id());

	// 900 ms left: inertializes right -> forward over 200 ms.
	let request = walk.id().at([0.0, 1.0]).inertialized(ms(200));
	assert_xz(h.rm_ms(100, request), 0.05, 0.05);
	assert_eq!(h.state(), Some(stop.id()));
	h.advance_ms(100, request);
	assert_xz(h.rm_ms(100, idle.id()), 0.0, 0.1);

	// 100 ms left (< blend): snaps weights so the stop ends on time.
	h.advance_ms(500, idle.id());
	assert_xz(h.rm_ms(50, walk.id().at([1.0, 0.0]).inertialized(ms(200))), 0.05, 0.0);
	assert_eq!(h.state(), Some(stop.id()));
	h.advance_ms(100, idle.id());
	assert_eq!(h.state(), Some(idle.id()));
}

#[test]
fn one_shot_blends_to_a_new_position_start_routes_whose_target_loaded_meanwhile() {
	let runs = motion_clips(&[
		("run-forward", [0.0, 0.0, 3.0], 1.0),
		("run-right", [3.0, 0.0, 0.0], 1.0),
		("run-backward", [0.0, 0.0, -3.0], 1.0),
	]);
	let mut clips = cardinal_clips();
	clips.push(("idle.animation".into(), test_motion("idle", [0.0, 0.0, 0.0], 1.0)));
	let mut pool = AnimationPool::detached(clips.iter().chain(&runs).map(|(_, c)| c.resident_bytes()).sum());
	for (id, clip) in clips {
		pool.admit(id.into(), clip);
	}
	let dirs = |prefix: &str, pb: fn(&str) -> AnimationClip| {
		AnimationBlend::new()
			.sample([0.0, 1.0], pb(&format!("{prefix}forward")))
			.sample([1.0, 0.0], pb(&format!("{prefix}right")))
			.sample([0.0, -1.0], pb(&format!("{prefix}backward")))
	};
	let b = AnimationGraph::builder();
	let moving = b.planar_space("moving");
	let idle = moving.loop_state("idle");
	let walk = moving.state("walk").planar(dirs("", looping));
	let run = moving.state("run").planar(dirs("run-", looping));
	let start = idle.to(walk).with(dirs("", once)).anytime(MediaTime::ZERO);
	walk.to(run).anytime(ms(200));
	let mut h = PlayerHarness::new(b.build(idle).unwrap(), pool, None);

	h.advance_ms(0, idle.id());
	h.advance_ms(0, walk.id().at([1.0, 0.0]));
	h.advance_ms(100, walk.id().at([1.0, 0.0]));
	assert_eq!(h.state(), Some(start.id()));

	let request = run.id().at([0.0, 1.0]).inertialized(ms(200));
	h.advance_ms(100, request);
	assert_eq!(h.state(), Some(start.id()));
	for (id, clip) in runs {
		h.pool.admit(id.into(), clip);
	}
	for _ in 0..8 {
		h.advance_ms(100, request);
	}
	assert_eq!(h.state(), Some(run.id().into()));
}

#[test]
fn routes_wait_for_the_frames_of_the_heaviest_named_clip() {
	let b = AnimationGraph::builder();
	let speed = b.state("speed").linear(linear_blend(&[(0.0, "slow"), (1.0, "fast")], looping));
	let idle = b.loop_state("idle");
	speed.to(idle).at_frames("slow.animation", [2]).at_frames("fast.animation", [7]).anytime(MediaTime::ZERO);
	let mut h = harness(&[("slow", 1.0), ("fast", 2.0), ("idle", 0.0)], b.build(speed).unwrap());

	for (pos, expected) in [(0.25, 200), (0.75, 700), (0.5, 200)] {
		h.advance_ms(0, speed.id().at(pos));
		assert_eq!(h.time_until_route_ms(idle.id()), Some(expected), "pos {pos}");
	}
}

#[test]
fn anytime_direct_routes_cut_short_one_shot_clips_and_when_routes_wait() {
	for interruptible in [true, false] {
		let b = AnimationGraph::builder();
		let (idle, walk) = (b.loop_state("idle"), b.loop_state("walk"));
		let start = idle.to(walk).with(once("start")).anytime(MediaTime::ZERO);
		let stop = walk.to(idle);
		if interruptible { stop.anytime(MediaTime::ZERO); } else { stop.when(MediaTime::ZERO); }
		let mut h = harness(&[("idle", 0.0), ("start", 1.0), ("walk", 2.0)], b.build(idle).unwrap());

		h.advance_ms(0, idle.id());
		h.advance_ms(0, walk.id());
		h.advance_ms(100, walk.id());
		assert_eq!(h.state(), Some(start.id()));
		h.advance_ms(100, idle.id());
		assert_eq!(h.state(), Some(if interruptible { idle.id() } else { start.id() }));
	}
}

#[test]
fn one_shots_take_their_completions_matching_routes_without_waiting() {
	let b = AnimationGraph::builder();
	let (idle, walk) = (b.loop_state("idle"), b.loop_state("walk"));
	let start = idle.to(walk).with(once("start")).anytime(MediaTime::ZERO);
	walk.to(idle).matching().at_frames("walk.animation", [9]).anytime(MediaTime::ZERO);
	let mut h = harness(&[("idle", 0.0), ("start", 1.0), ("walk", 2.0)], b.build(idle).unwrap());

	h.advance_ms(0, idle.id());
	h.advance_ms(0, walk.id());
	h.advance_ms(100, walk.id());
	assert_eq!(h.state(), Some(start.id()));
	assert_eq!(h.time_until_route(idle.id()), Some(MediaTime::ZERO));
	h.advance_ms(100, idle.id());
	assert_eq!(h.state(), Some(idle.id()));
}

#[test]
fn anytime_routes_redirect_a_blend_in_progress_from_the_pose_on_screen_and_root_motion() {
	let frame = ms(16);
	let fastest = 4.0 * frame.as_seconds_f32() + 1.0e-4;
	for interruptible in [true, false] {
		let b = AnimationGraph::builder();
		let (idle, walk, run) = (b.loop_state("idle"), b.loop_state("walk"), b.loop_state("run"));
		idle.to(walk).anytime(MediaTime::from_seconds(1));
		let onward = walk.to(run);
		if interruptible { onward.anytime(MediaTime::from_seconds(1)); } else { onward.when(MediaTime::from_seconds(1)); }
		let mut h = harness(&[("idle", 0.0), ("walk", 2.0), ("run", 4.0)], b.build(idle).unwrap());
		let requests = || std::iter::repeat_n(walk.id(), 10).chain(std::iter::repeat_n(run.id(), 5));

		h.advance_ms(0, idle.id());
		let mut shown = 0.0;
		for (i, req) in requests().enumerate() {
			let x = h.advance(frame, req).local_pose[0].translation.x();
			if i == 10 {
				if interruptible {
					assert_eq!(h.state(), Some(run.id()));
					assert!((x - shown).abs() < 4.0 * frame.as_seconds_f32() * 3.0, "pose jumped {shown} -> {x}");
				} else {
					assert_eq!(h.state(), Some(walk.id()));
				}
			}
			shown = x;
		}

		h.reset_player(Some(RootMotionSettings::full("root")));
		h.advance_ms(0, idle.id());
		for req in requests() {
			let travel = h.advance(frame, req).root_motion.translation.x();
			assert!(travel.abs() <= fastest, "root motion jumped {travel}");
		}
	}
}

#[test]
fn rings_with_a_centre_sample_cross_the_middle_without_side_clips() {
	let b = AnimationGraph::builder();
	let walk = b.state("walk").planar(cardinal_blend(looping).sample([0.0, 0.0], looping("still")));
	let mut h = PlayerHarness::with_clips(
		motion_clips(&[
			("still", [0.0, 0.0, 0.0], 1.0),
			("forward", [0.0, 0.0, 1.0], 1.0),
			("right", [1.0, 1.0, 0.0], 1.0),
			("backward", [0.0, 0.0, -1.0], 1.0),
			("left", [-1.0, 1.0, 0.0], 1.0),
		]),
		b.build(walk).unwrap(),
		None,
	);
	h.advance_ms(0, walk.id().at([0.0, -0.5]));
	let pos = h.advance_ms(500, walk.id().at([0.0, -0.5])).local_pose[0].translation;
	math::assert_float_eq!(pos.y(), 0.0);
	math::assert_float_eq!(pos.z(), -0.25);
}

#[test]
fn inertialized_requests_blend_a_position_jump_and_plain_ones_switch_at_once() {
	let frame = ms(16);
	for inertialized in [true, false] {
		let b = AnimationGraph::builder();
		let walk = b.state("walk").linear(linear_blend(&[(-1.0, "backward"), (1.0, "forward")], looping));
		let mut h = PlayerHarness::with_clips(
			motion_clips(&[("forward", [0.0, 0.0, 1.0], 1.0), ("backward", [0.0, 0.0, -1.0], 1.0)]),
			b.build(walk).unwrap(),
			None,
		);
		h.advance_ms(0, walk.id().at(1.0));
		let mut shown = 0.0;
		for _ in 0..20 {
			shown = h.advance(frame, walk.id().at(1.0)).local_pose[0].translation.z();
		}
		let req = if inertialized { walk.id().at(-1.0).inertialized(ms(200)) } else { walk.id().at(-1.0) };
		let jumped = h.advance(frame, req).local_pose[0].translation.z();
		if inertialized {
			assert!((jumped - shown).abs() < 0.2, "pose jumped {shown} -> {jumped}");
		} else {
			assert!(jumped < -0.3, "plain request should switch at once, got {jumped}");
		}
		let mut settled = 0.0;
		for _ in 0..15 {
			settled = h.advance(frame, walk.id().at(-1.0)).local_pose[0].translation.z();
		}
		let expected = -(36.0 * frame.as_seconds_f32());
		assert!((settled - expected).abs() < 1.0e-3, "settled {settled} != {expected}");
		assert_eq!(h.state(), Some(walk.id().into()));
	}
}

#[test]
fn blend_and_round_robin_states_reject_overlapping_positions_empty_clip_lists_and_mixed_playback() {
	let b = AnimationGraph::builder();
	let s = b.state("empty").round_robin([]);
	assert_eq!(b.build(s).err(), Some(AnimationGraphBuildError::EmptyRoundRobin { state: 0 }));

	let b = AnimationGraph::builder();
	let s = b.state("mixed").round_robin([looping("loop"), once("once")]);
	assert_eq!(b.build(s).err(), Some(AnimationGraphBuildError::MixedBlendPlayback { state: 0 }));

	let b = AnimationGraph::builder();
	let s = b.state("overlapping").linear(linear_blend(&[(0.0, "first"), (0.0, "second")], looping));
	assert!(matches!(b.build(s), Err(AnimationGraphBuildError::InvalidBlend { state: 0, .. })));

	let b = AnimationGraph::builder();
	let s = b.state("mixed").linear(AnimationBlend::new().sample(0.0, looping("loop")).sample(1.0, once("once")));
	assert_eq!(b.build(s).err(), Some(AnimationGraphBuildError::MixedBlendPlayback { state: 0 }));
}

#[test]
fn player_interrupts_active_anytime_transition_states() {
	let b = AnimationGraph::builder();
	let (idle, walk) = (b.loop_state("idle"), b.loop_state("walk"));
	let start_walk = idle.to(walk).with(once("start")).anytime(MediaTime::ZERO);
	let stop_walk = walk.to(idle).with(once("stop")).anytime(MediaTime::ZERO);
	let mut h = harness(&[("idle", 0.0), ("start", 1.0), ("stop", 1.0), ("walk", 2.0)], b.build(idle).unwrap());

	h.advance_ms(0, idle.id());
	h.advance_ms(0, walk.id());
	assert_eq!(h.state(), Some(start_walk.id()));
	h.advance_ms(0, idle.id());
	assert_eq!(h.state(), Some(stop_walk.id()));
	h.advance_ms(1000, idle.id());
	h.advance_ms(0, idle.id());
	assert_eq!(h.state(), Some(idle.id()));
}

#[test]
fn must_complete_one_shots_hold_other_requests_until_they_end() {
	let b = AnimationGraph::builder();
	let (idle, walk, dead) = (b.loop_state("idle"), b.loop_state("walk"), b.once_state("dead"));
	let start = idle.to(walk).with(once("start")).when(MediaTime::ZERO);
	walk.to(idle).anytime(MediaTime::ZERO);
	b.any_state_to(dead, MediaTime::ZERO);
	let mut h = harness(&[("idle", 0.0), ("start", 1.0), ("walk", 2.0), ("dead", 3.0)], b.build(idle).unwrap());

	h.advance_ms(0, idle.id());
	h.advance_ms(0, walk.id());
	assert_eq!(h.state(), Some(start.id()));
	h.advance_ms(100, idle.id());
	assert_eq!(h.state(), Some(start.id()));
	h.advance_ms(1000, idle.id());
	h.advance_ms(0, idle.id());
	assert_eq!(h.state(), Some(idle.id()));

	// Any-state route still cuts a must-complete one-shot short.
	h.advance_ms(0, walk.id());
	assert_eq!(h.state(), Some(start.id()));
	h.advance_ms(100, dead.id());
	assert_eq!(h.state(), Some(dead.id()));
}

#[test]
fn additive_object_space_layer_distributes_rotation_by_mask_weights() {
	let b = AnimationGraph::builder();
	let idle = b.loop_state("idle");
	let aim = b.layer("aim").mask(BoneMask::weighted([("Spine", 0.4), ("Head", 0.6)])).additive().in_object_space().id();
	let mut h = layered_harness(b.build(idle).unwrap());

	math::assert_float_eq!(node_yaw(&h.advance_ms(100, idle.id()), 2), 0.0);

	h.player.set_layer(aim.rotation(yaw(0.5))).unwrap();
	assert_yaws(&h.advance_ms(100, idle.id()), &[0.0, 0.2, 0.5]);

	h.player.set_layer(aim.rotation(yaw(0.5)).weight(0.5)).unwrap();
	assert_yaws(&h.advance_ms(100, idle.id()), &[0.0, 0.1, 0.25]);

	h.player.set_layer(aim.clear()).unwrap();
	assert_yaws(&h.advance_ms(100, idle.id()), &[0.0, 0.0, 0.0]);
}

#[test]
fn override_layer_preserves_untouched_channels_and_supports_subtree_masks() {
	let b = AnimationGraph::builder();
	let idle = b.loop_state("idle");
	let upper = b.layer("upper").mask(BoneMask::subtree("Spine", 1.0).with_node("Head", 0.5)).overriding().in_object_space().id();
	let mut h = layered_harness(b.build(idle).unwrap());

	h.player.set_layer(upper.rotation(yaw(0.8))).unwrap();
	let pose = h.advance_ms(100, idle.id());
	assert_yaws(&pose, &[0.0, 0.8, 0.8]);
	math::assert_float_eq!(pose.global_pose[1].columns()[3][1], 1.0);
	math::assert_float_eq!(pose.global_pose[2].columns()[3][1], 1.5);
}

#[test]
fn additive_local_layer_stacks_in_authored_order() {
	let b = AnimationGraph::builder();
	let idle = b.loop_state("idle");
	let first = b.layer("first").mask(BoneMask::weighted([("Head", 1.0)])).additive().in_local_space().id();
	let second = b.layer("second").mask(BoneMask::weighted([("Head", 1.0)])).additive().in_local_space().id();
	let mut h = layered_harness(b.build(idle).unwrap());

	h.player.set_layer(first.rotation(yaw(0.3))).unwrap();
	h.player.set_layer(second.rotation(yaw(0.2)).with_translation(math::Vector::new(0.0, 0.25, 0.0))).unwrap();
	let pose = h.advance_ms(100, idle.id());
	math::assert_float_eq!(node_yaw(&pose, 2), 0.5);
	math::assert_float_eq!(pose.global_pose[2].columns()[3][1], 1.75);
}

#[test]
fn turns_in_place_hand_their_turn_to_root_motion_as_they_play() {
	let (mut h, [_, turned, turn]) = turning_player(false);
	let mut entity = 0.0;
	for step in 1..=16 {
		let pose = h.advance_ms(100, turned);
		if step < 10 {
			assert_eq!(pose.state, Some(turn));
		}
		entity += yaw_of(pose.root_motion.rotation);
		// The entity makes the clip's turn as it plays, so the pose keeps facing where the entity does.
		assert!((entity - TURN * (step as f32 / 10.0).min(1.0)).abs() < 1e-3, "step {step}: entity at {entity}");
		assert!(node_yaw(&pose, 0).abs() < 1e-3, "step {step}: hips at {}", node_yaw(&pose, 0));
	}
	assert_eq!(h.state(), Some(turned));
}

#[test]
fn turns_cut_short_keep_the_part_the_entity_made() {
	let (mut h, [idle, turned, turn]) = turning_player(true);
	assert_eq!(h.advance_ms(100, turned).state, Some(turn));
	let mut entity = TURN * 0.1;
	for _ in 0..4 {
		let pose = h.advance_ms(100, idle);
		entity += yaw_of(pose.root_motion.rotation);
		math::assert_float_eq!(node_yaw(&pose, 0), 0.0);
	}
	assert!((entity - TURN * 0.1).abs() < 1e-3, "entity at {entity}");
	assert_eq!(h.state(), Some(idle));
}

#[test]
fn a_turns_named_node_paces_the_entity_while_the_body_moves_as_authored() {
	const TRAVEL: f32 = 0.4;
	const REST: [f32; 3] = [0.1, 1.0, 0.2];
	let rest = |x, y, z| LocalTransform { translation: math::Vector::new(x, y, z), ..LocalTransform::identity() };
	let skeleton = || Skeleton {
		nodes: vec![
			test_node(Some("Hips"), None, rest(REST[0], REST[1], REST[2])),
			test_node(Some("Head"), Some(0), rest(0.0, 0.5, 0.0)),
		],
		root_bone: None,
	};
	// The head makes the whole turn in the first half of the clip, and the hips, which travel along X, in the second.
	let rotation = |values: [f32; 3]| {
		Some(RotationCurve::Linear { times: Box::from([0.0, 0.5, 1.0]), values: Box::from(values.map(yaw)) })
	};
	let tracks = vec![
		NodeTrack {
			node: 0,
			translation: Some(TranslationCurve::Linear {
				times: Box::from([0.0, 1.0]),
				values: Box::from([math::Vector::new(REST[0], REST[1], REST[2]), math::Vector::new(REST[0] + TRAVEL, REST[1], REST[2])]),
			}),
			rotation: rotation([0.0, 0.0, TURN]),
			scale: None,
		},
		NodeTrack { node: 1, translation: None, rotation: rotation([0.0, TURN, 0.0]), scale: None },
	];
	let clips = [
		("idle.animation", clip_resource("idle", "body.skeleton", skeleton(), Vec::new(), &[], None)),
		("turn.animation", clip_resource("turn", "body.skeleton", skeleton(), tracks, &[], None)),
	];
	let b = AnimationGraph::builder();
	let (idle, turned) = (b.loop_state("idle"), b.state("turned").with(looping("idle")));
	idle.to(turned).with(once("turn")).turning("Head", TURN).when(MediaTime::ZERO);
	let turned = turned.id();
	let root_motion = RootMotionSettings {
		node_name: "Hips",
		translation: RootMotionTranslation::X.union(RootMotionTranslation::Z),
		rotation: RootMotionRotation::None,
	};
	let mut h = PlayerHarness::with_clips(clips, b.build(idle).unwrap(), Some(root_motion));

	let (mut position, mut entity) = (math::Vector::<ParentSpace>::zero(), 0.0);
	for step in 1..=14 {
		let pose = h.advance_ms(100, turned);
		let time = (step as f32 / 10.0).min(1.0);
		// The entity applies its travel in the frame it had before the step, as a gameplay transform does.
		position += yaw(entity).rotate_vector(pose.root_motion.translation);
		entity += yaw_of(pose.root_motion.rotation);
		assert!((entity - TURN * (time * 2.0).min(1.0)).abs() < 2e-3, "step {step}: entity at {entity}");
		assert!(node_yaw(&pose, 1).abs() < 2e-3, "step {step}: the head strays {} from the entity", node_yaw(&pose, 1));
		let hips_yaw = entity + node_yaw(&pose, 0);
		assert!((hips_yaw - TURN * (time * 2.0 - 1.0).max(0.0)).abs() < 2e-3, "step {step}: hips face {hips_yaw}");
		let [x, y, z, ..] = pose.global_pose[0].columns()[3];
		let hips = position + yaw(entity).rotate_vector(math::Vector::new(x, y, z));
		assert!((hips.x() - REST[0] - TRAVEL * time).abs() < 2e-3, "step {step}: hips at {hips:?}");
		assert!((hips.z() - REST[2]).abs() < 2e-3, "step {step}: hips at {hips:?}");
	}
	assert_eq!(h.state(), Some(turned));
}

#[test]
fn a_turn_paced_by_a_missing_node_rejects_the_player() {
	let b = AnimationGraph::builder();
	let (idle, turned) = (b.loop_state("idle"), b.state("turned").with(looping("idle")));
	idle.to(turned).with(once("turn")).turning("Skull", TURN).when(MediaTime::ZERO);
	let mut h = layered_harness(b.build(idle).unwrap());
	assert!(matches!(
		h.try_advance(ms(100), idle.id()),
		Err(AnimationGraphPlayerError::TurnNodeNotFound { name }) if name == "Skull"
	));
}

/// Returns the world direction `yaw` about +Y and `pitch` upward from -Z.
fn heading(yaw_angle: f32, pitch: f32) -> math::UnitVector {
	let level = math::Vector::<math::WorldSpace>::new(0.0, pitch.sin(), -pitch.cos());
	yaw(yaw_angle).rotate_vector(level).normalized().unwrap()
}

/// Asserts that `node` of `pose`, which rests facing -Z, points along `direction` for an entity turned by `entity`, and
/// that it isn't tilted sideways.
fn assert_points(pose: &AnimationGraphPose<'_>, node: usize, entity: f32, direction: math::UnitVector) {
	let columns = pose.global_pose[node].columns();
	let world = |column: [f32; 3]| yaw(entity).rotate_vector(math::Vector::<math::WorldSpace>::new(column[0], column[1], column[2]));
	let forward = world(columns[2]) * -1.0;
	let off = (forward - direction.into_vector()).length();
	assert!(off < 1e-3, "the node points along {forward:?} instead of {direction:?}");
	assert!(world(columns[0]).y().abs() < 1e-3, "the node is tilted sideways");
}

#[test]
fn an_aim_points_its_last_node_along_a_world_direction_and_shares_the_turn() {
	let b = AnimationGraph::builder();
	let idle = b.loop_state("idle");
	let look = b.aim("look", [("Spine", 0.1), ("Head", 0.3)]);
	let mut h = layered_harness(b.build(idle).unwrap());

	h.player.set_layer(look.toward(heading(1.0, 0.0))).unwrap();
	assert_yaws(&h.advance_ms(100, idle.id()), &[0.0, 0.0, 0.0]);

	// The entity already faces 0.2 of the way, so the chain makes up the other 0.8 by its shares.
	h.player.set_transform(Transform::from_rotation(yaw(0.2)), false);
	assert_yaws(&h.advance_ms(100, idle.id()), &[0.0, 0.2, 0.8]);

	h.player.set_layer(look.toward(heading(1.0, 0.0)).weight(0.5)).unwrap();
	assert_yaws(&h.advance_ms(100, idle.id()), &[0.0, 0.1, 0.4]);

	h.player.set_layer(look.toward(heading(-0.9, 0.5))).unwrap();
	assert_points(&h.advance_ms(100, idle.id()), 2, 0.2, heading(-0.9, 0.5));

	h.player.set_layer(look.clear()).unwrap();
	assert_yaws(&h.advance_ms(100, idle.id()), &[0.0, 0.0, 0.0]);
}

#[test]
fn an_aim_holds_its_world_direction_through_a_turn_in_place() {
	let skeleton = || Skeleton {
		nodes: vec![
			test_node(Some("Hips"), None, LocalTransform::identity()),
			test_node(Some("Neck"), Some(0), LocalTransform::identity()),
			test_node(Some("Head"), Some(1), LocalTransform::identity()),
		],
		root_bone: None,
	};
	// The hips turn at an even pace while the head swings past them and back.
	let track = |node, values: [f32; 3]| NodeTrack {
		node,
		translation: None,
		rotation: Some(RotationCurve::Linear { times: Box::from([0.0, 0.5, 1.0]), values: Box::from(values.map(yaw)) }),
		scale: None,
	};
	let tracks = vec![track(0, [0.0, TURN * 0.5, TURN]), track(2, [0.0, 0.7, 0.0])];
	let clips = [
		("idle.animation", clip_resource("idle", "aim.skeleton", skeleton(), Vec::new(), &[], None)),
		("turn.animation", clip_resource("turn", "aim.skeleton", skeleton(), tracks, &[], None)),
	];
	let b = AnimationGraph::builder();
	let (idle, turned) = (b.loop_state("idle"), b.state("turned").with(looping("idle")));
	idle.to(turned).with(once("turn")).turning("Hips", TURN).when(ms(150));
	let look = b.aim("look", [("Neck", 0.4), ("Head", 0.6)]);
	let turned = turned.id();
	let mut h = PlayerHarness::with_clips(clips, b.build(idle).unwrap(), None);

	let direction = heading(0.9, 0.3);
	h.player.set_layer(look.toward(direction)).unwrap();
	let mut entity = 0.0;
	for _ in 0..16 {
		h.player.set_transform(Transform::from_rotation(yaw(entity)), true);
		let pose = h.advance_ms(100, turned);
		entity += yaw_of(pose.root_motion.rotation);
		assert_points(&pose, 2, entity, direction);
	}
	assert!((entity - TURN).abs() < 1e-3, "entity at {entity}");
	assert_eq!(h.state(), Some(turned));
}

/// An arm that hangs straight down from a shoulder at a height of 1.4, and folds forward, toward -Z.
fn arm() -> Skeleton {
	let below = |name, parent, y| {
		let rest = LocalTransform { translation: math::Vector::new(0.0, y, 0.0), ..LocalTransform::identity() };
		test_node(Some(name), parent, rest)
	};
	Skeleton {
		nodes: vec![below("Hips", None, 1.0), below("Arm", Some(0), 0.4), below("Forearm", Some(1), -0.3), below("Hand", Some(2), -0.25)],
		root_bone: None,
	}
}

/// Returns where the nodes of [`arm`] are in the world, for an entity that stands at `entity`.
fn arm_points(pose: &AnimationGraphPose<'_>, entity: &Transform) -> [math::Point; 3] {
	[1, 2, 3].map(|node| {
		let [x, y, z] = pose.global_pose[node].columns()[3];
		entity.get_position() + entity.get_orientation().rotate_vector(math::Vector::new(x, y, z))
	})
}

#[test]
fn a_reach_puts_the_hand_on_a_world_point_and_folds_the_elbow_its_way() {
	let clips = [("idle.animation", clip_resource("idle", "arm.skeleton", arm(), Vec::new(), &[], None))];
	let b = AnimationGraph::builder();
	let idle = b.loop_state("idle");
	let hand = b.reach("hand", ["Arm", "Forearm", "Hand"], math::UnitVector::x_axis());
	let mut h = PlayerHarness::with_clips(clips, b.build(idle).unwrap(), None);
	let entity = Transform::from_position(math::Point::new(3.0, 0.5, -2.0)).rotation(yaw(0.8));
	let in_front = |x, y, z| entity.get_position() + entity.get_orientation().rotate_vector(math::Vector::new(x, y, z));
	let rest = in_front(0.0, 0.85, 0.0);

	h.player.set_layer(hand.toward(in_front(0.1, 1.2, -0.3))).unwrap();
	let [_, _, at] = arm_points(&h.advance_ms(100, idle.id()), &entity);
	assert!(at.distance_to(rest) < 1e-3, "the arm reaches before it knows where its entity stands");

	h.player.set_transform(entity.clone(), false);
	for point in [in_front(0.1, 1.2, -0.3), in_front(-0.2, 1.5, -0.35), in_front(0.0, 1.3, -0.1), in_front(0.1, 0.95, 0.1)] {
		h.player.set_layer(hand.toward(point)).unwrap();
		let [shoulder, elbow, at] = arm_points(&h.advance_ms(100, idle.id()), &entity);
		assert!(at.distance_to(point) < 1e-3, "the hand is at {at:?} instead of {point:?}");
		assert!((shoulder.distance_to(elbow) - 0.3).abs() < 1e-4 && (elbow.distance_to(at) - 0.25).abs() < 1e-4);
		// The elbow stays below or behind the line to the hand, as one that folds forward does.
		let out = elbow - (shoulder + (at - shoulder) * 0.5);
		let [_, y, z] = entity.get_orientation().inverse().rotate_vector(out).to_array();
		assert!(y < 0.0 || z > 0.0, "the elbow folds the wrong way, {out:?} from the middle of the arm");
	}

	// A weight fades the reach in from the clips' pose without a jump.
	let point = in_front(0.1, 1.2, -0.3);
	let mut last = rest;
	for weight in 0..=100 {
		h.player.set_layer(hand.toward(point).weight(weight as f32 / 100.0)).unwrap();
		let [_, _, at] = arm_points(&h.advance_ms(100, idle.id()), &entity);
		assert!(at.distance_to(last) < 0.02, "the hand jumps from {last:?} to {at:?} at {weight} %");
		last = at;
	}
	assert!(last.distance_to(point) < 1e-3);
}

#[test]
fn a_reach_past_the_arm_stretches_toward_the_point_without_snapping_straight() {
	let clips = [("idle.animation", clip_resource("idle", "arm.skeleton", arm(), Vec::new(), &[], None))];
	let b = AnimationGraph::builder();
	let idle = b.loop_state("idle");
	let hand = b.reach("hand", ["Arm", "Forearm", "Hand"], math::UnitVector::x_axis());
	let mut h = PlayerHarness::with_clips(clips, b.build(idle).unwrap(), None);
	h.player.set_transform(Transform::identity(), false);

	let mut last: Option<f32> = None;
	for step in 0..200 {
		let distance = 0.4 + step as f32 * 0.002;
		h.player.set_layer(hand.toward(math::Point::new(0.0, 1.4, -distance))).unwrap();
		let [shoulder, elbow, at] = arm_points(&h.advance_ms(100, idle.id()), &Transform::identity());
		assert!((at.y() - 1.4).abs() < 1e-3 && at.x().abs() < 1e-3, "the arm points at {at:?}");
		assert!(at.distance_to(shoulder) < 0.55 + 1e-4);
		let fold = (elbow - shoulder).normalized().unwrap().dot(at - elbow) / 0.25;
		let fold = fold.clamp(-1.0, 1.0).acos();
		if let Some(last) = last {
			assert!((fold - last).abs() < 0.08, "the elbow snaps from {last} to {fold} at {distance}");
		}
		last = Some(fold);
	}
}

#[test]
fn a_reach_holds_its_world_point_while_root_motion_moves_the_body() {
	let track = NodeTrack {
		node: 0,
		translation: Some(TranslationCurve::Linear {
			times: Box::from([0.0, 1.0]),
			values: Box::from([math::Vector::new(0.0, 1.0, 0.0), math::Vector::new(0.0, 1.0, -0.3)]),
		}),
		rotation: Some(RotationCurve::Linear { times: Box::from([0.0, 1.0]), values: Box::from([yaw(0.0), yaw(0.5)]) }),
		scale: None,
	};
	let clips = [("walk.animation", clip_resource("walk", "arm.skeleton", arm(), vec![track], &[], None))];
	let b = AnimationGraph::builder();
	let walk = b.loop_state("walk");
	let hand = b.reach("hand", ["Arm", "Forearm", "Hand"], math::UnitVector::x_axis());
	let mut h = PlayerHarness::with_clips(clips, b.build(walk).unwrap(), Some(RootMotionSettings::full("Hips")));

	let point = math::Point::new(0.1, 1.3, -0.4);
	h.player.set_layer(hand.toward(point)).unwrap();
	let mut entity = Transform::identity();
	for _ in 0..8 {
		h.player.set_transform(entity.clone(), true);
		let pose = h.advance_ms(100, walk.id());
		let [x, y, z] = pose.root_motion.translation.to_array();
		let orientation = entity.get_orientation();
		entity = Transform::from_position(entity.get_position() + orientation.rotate_vector(math::Vector::new(x, y, z)))
			.rotation(orientation.compose(pose.root_motion.rotation));
		let [_, _, at] = arm_points(&pose, &entity);
		assert!(at.distance_to(point) < 1e-3, "the hand is at {at:?} with the entity at {entity:?}");
	}
	assert!(entity.get_position().z() < -0.1, "the body moves");
}

#[test]
fn a_reach_across_branches_or_with_a_repeated_node_rejects_the_player() {
	for (limb, wrong) in [(["Hips", "Head", "Hand"], "Hand"), (["Arm", "Hand", "Hand"], "Hand")] {
		let node = |name, parent| test_node(Some(name), parent, LocalTransform::identity());
		let nodes = vec![node("Hips", None), node("Head", Some(0)), node("Arm", Some(0)), node("Hand", Some(2))];
		let skeleton = Skeleton { nodes, root_bone: None };
		let clips = [("idle.animation", clip_resource("idle", "branches.skeleton", skeleton, Vec::new(), &[], None))];
		let b = AnimationGraph::builder();
		let idle = b.loop_state("idle");
		b.reach("hand", limb, math::UnitVector::x_axis());
		let mut h = PlayerHarness::with_clips(clips, b.build(idle).unwrap(), None);
		assert!(matches!(
			h.try_advance(ms(100), idle.id()),
			Err(AnimationGraphPlayerError::ChainNodeNotDescendant { name }) if name == wrong
		));
	}
}

#[test]
fn an_aim_across_branches_rejects_the_player() {
	let node = |name, parent| test_node(Some(name), parent, LocalTransform::identity());
	let skeleton = Skeleton { nodes: vec![node("Hips", None), node("Arm", Some(0)), node("Head", Some(0))], root_bone: None };
	let clips = [("idle.animation", clip_resource("idle", "branches.skeleton", skeleton, Vec::new(), &[], None))];
	let b = AnimationGraph::builder();
	let idle = b.loop_state("idle");
	b.aim("look", [("Arm", 0.5), ("Head", 0.5)]);
	let mut h = PlayerHarness::with_clips(clips, b.build(idle).unwrap(), None);
	assert!(matches!(
		h.try_advance(ms(100), idle.id()),
		Err(AnimationGraphPlayerError::ChainNodeNotDescendant { name }) if name == "Head"
	));

	let b = AnimationGraph::builder();
	let idle = b.loop_state("idle");
	b.aim("nothing", [("Head", 0.0)]);
	assert!(matches!(b.build(idle), Err(AnimationGraphBuildError::InvalidLayerMask { layer: 0 })));
}

#[test]
fn pose_layer_validation_and_resolution_errors() {
	let b = AnimationGraph::builder();
	let idle = b.loop_state("idle");
	b.layer("bad").mask(BoneMask::weighted([("Head", 1.5)]));
	assert!(matches!(b.build(idle), Err(AnimationGraphBuildError::InvalidLayerMask { layer: 0 })));

	let b = AnimationGraph::builder();
	let idle = b.loop_state("idle");
	b.layer("missing").mask(BoneMask::weighted([("Pelvis", 1.0)]));
	let mut h = layered_harness(b.build(idle).unwrap());
	assert!(matches!(
		h.try_advance(ms(100), idle.id()),
		Err(AnimationGraphPlayerError::LayerNodeNotFound { name }) if name == "Pelvis"
	));

	let (ba, bb) = (AnimationGraph::builder(), AnimationGraph::builder());
	let (idle_a, layer_a) = (ba.loop_state("idle"), ba.layer("a").id());
	let (idle_b, layer_b) = (bb.loop_state("idle"), bb.layer("b").id());
	let _graph_b = bb.build(idle_b).unwrap();
	let mut h = layered_harness(ba.build(idle_a).unwrap());
	assert_eq!(h.player.set_layer(layer_b.rotation(yaw(0.2))), Err(AnimationGraphPlayerError::LayerFromDifferentGraph));
	assert_eq!(h.player.set_layer(layer_a.rotation(yaw(0.2)).weight(1.5)), Err(AnimationGraphPlayerError::InvalidLayerWeight));
}

#[test]
fn player_waits_until_the_initial_clip_supplies_its_canonical_skeleton() {
	let b = AnimationGraph::builder();
	let idle = b.loop_state("idle");
	let anim = test_animation("idle", 0.0);
	let mut h = PlayerHarness::new(b.build(idle).unwrap(), AnimationPool::detached(anim.resident_bytes()), None);
	assert!(matches!(h.try_advance(MediaTime::ZERO, idle.id()), Ok(None)));
	h.pool.admit("idle.animation".into(), anim);
	assert!(h.advance_ms(0, idle.id()).local_pose.len() == 1 && h.graph.bound().skeleton.nodes.len() == 1);
}

#[test]
fn player_selectively_extracts_object_space_root_motion_across_a_remapped_scaled_loop() {
	let root_rest = LocalTransform { rotation: yaw(std::f32::consts::FRAC_PI_2), scale: math::Scale::from_array([0.01; 3]), ..LocalTransform::identity() };
	let hips_rest = LocalTransform { translation: math::Vector::from_array([0.0, 100.0, 0.0]), ..LocalTransform::identity() };
	let source = Skeleton { nodes: vec![test_node(Some("Root"), None, root_rest), test_node(Some("Hips"), Some(0), hips_rest)], root_bone: None };
	let target = Skeleton {
		nodes: vec![
			test_node(None, None, LocalTransform::identity()),
			test_node(Some("Root"), Some(0), root_rest),
			test_node(Some("IK Helper"), Some(1), LocalTransform::identity()),
			test_node(Some("Hips"), Some(1), hips_rest),
		],
		root_bone: None,
	};
	let walk_clip = clip_resource(
		"walk",
		"scaled.skeleton",
		source,
		vec![NodeTrack {
			node: 1,
			translation: Some(TranslationCurve::Linear {
				times: Box::from([0.0, 1.0]),
				values: Box::from([math::Vector::new(0.0, 100.0, 0.0), math::Vector::new(20.0, 110.0, -100.0)]),
			}),
			rotation: Some(RotationCurve::Linear {
				times: Box::from([0.0, 1.0]),
				values: Box::from([math::Orientation::try_from_array([0.0, 0.0, 0.0, 1.0]).unwrap(), math::Orientation::try_from_array([0.0, 0.382_683_43, 0.0, 0.923_879_5]).unwrap()]),
			}),
			scale: None,
		}],
		&[],
		None,
	);
	let idle_clip = clip_resource("idle", "canonical.skeleton", target, Vec::new(), &[], None);
	let b = AnimationGraph::builder();
	let (idle, walk) = (b.loop_state("idle"), b.loop_state("walk"));
	idle.to(walk).when(MediaTime::ZERO);
	let mut h = PlayerHarness::with_clips(
		vec![("idle.animation", idle_clip), ("walk.animation", walk_clip)],
		b.build(idle).unwrap(),
		Some(RootMotionSettings { node_name: "Hips", translation: RootMotionTranslation::Z, rotation: RootMotionRotation::None }),
	);

	assert_eq!(h.rm_ms(0, idle.id()), math::Vector::zero());
	assert_eq!(h.rm_ms(0, walk.id()), math::Vector::zero());
	for (step_ms, expected_x, expected_hips) in [(750, -0.75, math::Vector::new(15.0, 107.5, 0.0)), (500, -0.5, math::Vector::new(5.0, 102.5, 0.0))] {
		let pose = h.advance_ms(step_ms, walk.id());
		assert_xz(pose.root_motion.translation, expected_x, 0.0);
		math::assert_float_eq!(pose.root_motion.translation.y(), 0.0);
		assert_eq!(pose.local_pose[3].translation, expected_hips);
		assert_ne!(pose.local_pose[3].rotation, LocalTransform::identity().rotation);
	}
}

#[test]
fn event_routes_wait_for_the_next_occurrence_of_their_event() {
	let b = AnimationGraph::builder();
	let (idle, walk) = (b.loop_state("idle"), b.loop_state("walk"));
	let run = b.state("run").with(looping("walk"));
	idle.to(walk).at_event("foot.right").anytime(MediaTime::ZERO);
	idle.to(run).at_event("foot.none").anytime(MediaTime::ZERO);
	let mut h = PlayerHarness::with_clips(
		vec![
			("idle.animation", clip_with_events("idle", 1.0, &[("foot.left", 0.3), ("foot.right", 0.7)])),
			("walk.animation", test_animation("walk", 4.0)),
		],
		b.build(idle).unwrap(),
		None,
	);

	h.advance_ms(0, idle.id());
	h.advance_ms(400, idle.id());
	assert_eq!(h.time_until_route_ms(walk.id()), Some(300));
	assert_eq!(h.time_until_route(run.id()), None);
	h.advance_ms(400, idle.id());
	assert_eq!(h.time_until_route_ms(walk.id()), Some(900));
	h.advance_ms(800, walk.id());
	assert_eq!((h.state(), h.waiting_for()), (Some(idle.id()), Some(walk.id())));
	h.advance_ms(200, walk.id());
	assert_eq!(h.state(), Some(walk.id()));
}

#[test]
fn synced_routes_enter_their_target_where_the_source_stands_between_its_events() {
	let b = AnimationGraph::builder();
	let (walk, paired, lefty, plain, bare) = (b.loop_state("walk"), b.loop_state("paired"), b.loop_state("lefty"), b.loop_state("plain"), b.loop_state("bare"));
	walk.to(paired).entering_synced().anytime(MediaTime::ZERO);
	walk.to(lefty).entering_synced().anytime(MediaTime::ZERO);
	walk.to(plain).entering_synced().entering_at_frame("plain.animation", 5).anytime(MediaTime::ZERO);
	walk.to(bare).entering_synced().anytime(MediaTime::ZERO);
	let mut h = PlayerHarness::with_clips(
		vec![
			("walk.animation", clip_with_events("walk", 1.0, &[("foot.left", 0.2), ("foot.right", 0.6)])),
			("paired.animation", clip_with_events("paired", 4.0, &[("foot.left", 0.1), ("foot.right", 0.3)])),
			("lefty.animation", clip_with_events("lefty", 4.0, &[("foot.left", 0.5)])),
			("plain.animation", test_animation("plain", 4.0)),
			("bare.animation", test_animation("bare", 4.0)),
		],
		b.build(walk).unwrap(),
		None,
	);

	for (played, target, expected, why) in [
		(400, paired.id(), 0.8, "halfway left->right"),
		(800, paired.id(), 4.0 * (0.3 + 0.8 / 3.0), "third right->next left across wrap"),
		(400, lefty.id(), 2.8, "unpaired event offset"),
		(400, plain.id(), 2.0, "fallback to entry frame"),
		(400, bare.id(), 0.0, "fallback to start"),
	] {
		h.reset_player(None);
		h.advance_ms(0, walk.id());
		h.advance_ms(played, walk.id());
		let x = h.pose_x(0, target);
		assert_eq!(h.state(), Some(target), "{why}");
		assert!((x - expected).abs() < 1.0e-3, "{why}: {x} != {expected}");
	}
}

#[test]
fn synced_one_shots_keep_as_much_of_their_lead_in_as_the_source_allows() {
	for (synced, stop_events, expected, why) in [
		(true, [("foot.left", 0.1), ("foot.right", 0.5)], 0.3, "0.2 s before stop's right foot"),
		(true, [("foot.right", 0.1), ("foot.left", 0.5)], 0.0, "stop's right foot sooner than walk's"),
		(false, [("foot.left", 0.1), ("foot.right", 0.5)], 0.0, "unsynced starts at 0"),
	] {
		let b = AnimationGraph::builder();
		let (walk, idle) = (b.loop_state("walk"), b.loop_state("idle"));
		let stop = walk.to(idle).with(once("stop"));
		let stop = if synced { stop.playing_synced() } else { stop }.anytime(MediaTime::ZERO);
		let mut h = PlayerHarness::with_clips(
			vec![
				("walk.animation", clip_with_events("walk", 1.0, &[("foot.left", 0.2), ("foot.right", 0.6)])),
				("stop.animation", clip_with_events("stop", 1.0, &stop_events)),
				("idle.animation", test_animation("idle", 0.0)),
			],
			b.build(walk).unwrap(),
			None,
		);
		h.advance_ms(0, walk.id());
		h.advance_ms(400, walk.id());
		let x = h.pose_x(0, idle.id());
		assert_eq!(h.state(), Some(stop.id()));
		assert!((x - expected).abs() < 1.0e-3, "{why}: {x} != {expected}");
	}
}

#[test]
fn matching_routes_on_events_fit_only_the_clips_that_have_them() {
	let b = AnimationGraph::builder();
	let walk = b.state("walk").linear(linear_blend(&[(0.0, "stepping"), (1.0, "gliding")], looping));
	let idle = b.loop_state("idle");
	let left = walk.to(idle).matching().at_event("foot.left").with(once("stop")).anytime(MediaTime::ZERO);
	let right = walk.to(idle).matching().at_event("foot.right").with(once("stop")).anytime(MediaTime::ZERO);
	let mut h = PlayerHarness::with_clips(
		vec![
			("stepping.animation", clip_with_events("stepping", 1.0, &[("foot.left", 0.3), ("foot.right", 0.8)])),
			("gliding.animation", test_animation("gliding", 1.0)),
			("idle.animation", test_animation("idle", 0.0)),
			("stop.animation", test_animation("stop", 1.0)),
		],
		b.build(walk).unwrap(),
		None,
	);
	for (played, expected, wait) in [(500, right.id(), 300), (100, left.id(), 200)] {
		h.reset_player(None);
		h.advance_ms(0, walk.id().at(0.75));
		h.advance_ms(played, walk.id().at(0.75));
		assert_eq!(h.time_until_route_ms(idle.id()), Some(wait), "after {played} ms");
		h.advance_ms(wait + 50, idle.id());
		assert_eq!(h.state(), Some(expected), "after {played} ms");
	}
}

#[test]
fn player_lanes_handles_zero_fast_lanes_without_panicking() {
	assert_eq!(player_lanes(0, 0), 1);
	assert_eq!(player_lanes(100, 0), 1);
	assert_eq!(player_lanes(100, 4), 4);
}
