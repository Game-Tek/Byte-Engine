//! Run with `cargo bench -p byte-engine --bench animation_graph`.
//!
//! The `characters_*` benchmarks time a frame of many characters that share one graph and clip pool, the baseline the
//! pooled animation system must beat.

use byte_engine::{
	MediaTime,
	animation::graph::{
		AnimationBlend, AnimationClip, AnimationGraph, AnimationGraphPlayer, AnimationGraphPose, AnimationPool,
		AnimationRequest, AnimationStateId, MatchedStateId, PlanarStateId, RootMotionRotation, RootMotionSettings,
		RootMotionTranslation,
	},
	core::execution::alley::Alley,
};
use divan::{Bencher, counter::ItemsCount};
use resource_management::{
	Link,
	resources::{
		ParentSpace,
		geometry::{
			animation::{Animation, NodeTrack, RotationCurve, ScaleCurve, TranslationCurve},
			skeleton::{LocalTransform, Skeleton, SkeletonNode},
		},
	},
};

fn main() {
	divan::main();
}

const ACTIVE_CLIP_ID: &str = "benchmark-active.animation";
const DESTINATION_CLIP_ID: &str = "benchmark-destination.animation";
const CLIP_DURATION_SECONDS: f32 = 1.0;
// Keep the fixture on the transition path even for very fast, long-running samples.
const TRANSITION_DURATION_SECONDS: i64 = 31_536_000;

/// Selects one animation graph evaluation path.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
enum AnimationGraphBenchmark {
	ActivePose,
	ActiveRootMotion,
	InertializedTransition,
	/// Switches between two states along zero-length routes, so every frame enters a state.
	StateSwitching,
	/// Steers through a planar blend of five clips keyed at 30 frames per second, with root motion, the way a
	/// third-person character walks most frames.
	Locomotion,
	/// Steers a matched state through a motion database of the five locomotion directions, searching it every tenth
	/// of a second, the way a motion-matched character walks.
	Matching,
}

/// The clips of the locomotion blend: resource ID, blend position, and duration in seconds.
const LOCOMOTION_CLIPS: [(&str, [f32; 2], f32); 5] = [
	("benchmark-idle.animation", [0.0, 0.0], 2.0),
	("benchmark-forward.animation", [0.0, 1.0], 1.0),
	("benchmark-right.animation", [1.0, 0.0], 1.1),
	("benchmark-backward.animation", [0.0, -1.0], 0.9),
	("benchmark-left.animation", [-1.0, 0.0], 1.05),
];
const LOCOMOTION_FRAME_RATE: f32 = 30.0;
const MATCHING_DATABASE_ID: &str = "benchmark-locomotion.motion.bead";
const MATCHING_CLIP_SECONDS: f32 = 20.0;
const MATCHING_SETTINGS: &str = r#"{
	clips: ["benchmark"],
	root: { node: "joint-0" },
	nodes: { "joint-2": { position: 1, velocity: 1 }, "joint-3": { position: 1, velocity: 1 } },
}"#;

#[derive(Clone, Copy)]
enum Steering {
	None,
	Planar(PlanarStateId),
	Matched(MatchedStateId),
}

struct AnimationGraphBenchmarkFixture {
	graph: AnimationGraph,
	initial: AnimationStateId,
	destination: AnimationStateId,
	steering: Steering,
	pool: AnimationPool,
	benchmark: AnimationGraphBenchmark,
}

impl AnimationGraphBenchmarkFixture {
	fn new(benchmark: AnimationGraphBenchmark, node_count: usize) -> Self {
		assert!(node_count > 0, "Animation graph benchmarks need at least one skeleton node.");

		let (clips, database) = match benchmark {
			AnimationGraphBenchmark::Locomotion => (
				LOCOMOTION_CLIPS
					.iter()
					.map(|&(resource_id, direction, duration)| {
						(resource_id, locomotion_clip(resource_id, node_count, direction, duration))
					})
					.collect(),
				None,
			),
			AnimationGraphBenchmark::Matching => (
				LOCOMOTION_CLIPS
					.iter()
					.map(|&(resource_id, direction, _)| {
						(
							resource_id,
							locomotion_clip(resource_id, node_count, direction, MATCHING_CLIP_SECONDS),
						)
					})
					.collect(),
				Some((MATCHING_DATABASE_ID, MATCHING_SETTINGS)),
			),
			AnimationGraphBenchmark::ActivePose | AnimationGraphBenchmark::ActiveRootMotion => {
				(vec![(ACTIVE_CLIP_ID, benchmark_animation("active", node_count, 0.25))], None)
			}
			AnimationGraphBenchmark::InertializedTransition | AnimationGraphBenchmark::StateSwitching => (
				vec![
					(ACTIVE_CLIP_ID, benchmark_animation("active", node_count, 0.25)),
					(
						DESTINATION_CLIP_ID,
						benchmark_animation("destination", node_count, 0.75),
					),
				],
				None,
			),
		};
		let clips: Vec<(&str, (Animation, Skeleton))> = clips;
		let clips = clips
			.into_iter()
			.map(|(id, (clip, skeleton))| (id, clip, skeleton))
			.collect();
		let pool = AnimationPool::from_in_memory_clips(clips, database);
		let (graph, initial, destination, steering) = benchmark_graph(benchmark);
		Self {
			graph,
			initial,
			destination,
			steering,
			pool,
			benchmark,
		}
	}

	fn prepare(&mut self) -> AnimationGraphBenchmarkState<'_> {
		let player = ready_player(
			&mut self.graph,
			&mut self.pool,
			self.benchmark,
			self.initial,
			self.destination,
			MediaTime::ZERO,
		);
		AnimationGraphBenchmarkState {
			player,
			graph: &mut self.graph,
			pool: &mut self.pool,
			requested: self.destination,
		}
	}

	fn prepare_characters(&mut self, count: usize) -> AnimationGraphCharactersState<'_> {
		let players = (0..count)
			.map(|character| {
				let offset = MediaTime::from_frames((character % 60) as i64, 60)
					.expect("the engine timebase must represent 60 Hz exactly");
				ready_player(
					&mut self.graph,
					&mut self.pool,
					self.benchmark,
					self.initial,
					self.destination,
					offset,
				)
			})
			.collect();
		AnimationGraphCharactersState {
			players,
			graph: &mut self.graph,
			pool: &mut self.pool,
			alley: Alley::new(),
			requests: CharacterRequests {
				benchmark: self.benchmark,
				initial: self.initial,
				destination: self.destination,
				steering: self.steering,
				frame: 0,
			},
		}
	}
}

fn ready_player(
	graph: &mut AnimationGraph,
	pool: &mut AnimationPool,
	benchmark: AnimationGraphBenchmark,
	initial: AnimationStateId,
	destination: AnimationStateId,
	offset: MediaTime,
) -> AnimationGraphPlayer {
	let root_motion = match benchmark {
		AnimationGraphBenchmark::ActiveRootMotion | AnimationGraphBenchmark::Matching => {
			Some(RootMotionSettings::full("joint-0"))
		}
		AnimationGraphBenchmark::Locomotion => Some(RootMotionSettings {
			node_name: "joint-0",
			translation: RootMotionTranslation::X.union(RootMotionTranslation::Z),
			rotation: RootMotionRotation::None,
		}),
		_ => None,
	};
	let mut player = pool.create_player(graph, root_motion);

	player
		.advance(graph, offset, initial, pool)
		.expect("resident benchmark clip must initialize")
		.expect("resident benchmark clip must initialize immediately");
	if destination != initial {
		player
			.advance(graph, benchmark_frame_delta(), destination, pool)
			.expect("resident benchmark clips must start their transition")
			.expect("resident benchmark clips must remain ready");
	}
	player
}

struct AnimationGraphBenchmarkState<'fixture> {
	player: AnimationGraphPlayer,
	graph: &'fixture mut AnimationGraph,
	pool: &'fixture mut AnimationPool,
	requested: AnimationStateId,
}

impl AnimationGraphBenchmarkState<'_> {
	fn advance(&mut self) -> AnimationGraphPose<'_> {
		self.player
			.advance(self.graph, benchmark_frame_delta(), self.requested, self.pool)
			.expect("resident benchmark clips must advance")
			.expect("resident benchmark clips must remain ready")
	}
}

struct AnimationGraphCharactersState<'fixture> {
	players: Vec<AnimationGraphPlayer>,
	graph: &'fixture mut AnimationGraph,
	pool: &'fixture mut AnimationPool,
	requests: CharacterRequests,
	alley: Alley,
}

impl AnimationGraphCharactersState<'_> {
	fn advance(&mut self) {
		for (character, player) in self.players.iter_mut().enumerate() {
			player
				.request(self.requests.request(character))
				.expect("benchmark requests come from the benchmark graph");
		}
		self.pool
			.advance_players(
				&mut self.players,
				std::slice::from_mut(self.graph),
				benchmark_frame_delta(),
				&mut self.alley,
			)
			.expect("resident benchmark clips must advance");
		std::hint::black_box(&self.players);
		self.requests.frame += 1;
	}
}

struct CharacterRequests {
	benchmark: AnimationGraphBenchmark,
	initial: AnimationStateId,
	destination: AnimationStateId,
	steering: Steering,
	frame: usize,
}

impl CharacterRequests {
	fn request(&self, character: usize) -> AnimationRequest {
		let angle = self.frame as f32 * 0.02 + character as f32 * 0.37;
		match (self.benchmark, self.steering) {
			(AnimationGraphBenchmark::StateSwitching, _) if self.frame.is_multiple_of(2) => self.initial.into(),
			(_, Steering::Planar(locomotion)) => locomotion.at([0.8 * angle.cos(), 0.8 * angle.sin()]),
			(_, Steering::Matched(locomotion)) => locomotion.toward([1.4 * angle.cos(), 1.4 * angle.sin()], 0.0),
			_ => self.destination.into(),
		}
	}
}

fn benchmark_graph(benchmark: AnimationGraphBenchmark) -> (AnimationGraph, AnimationStateId, AnimationStateId, Steering) {
	let builder = AnimationGraph::builder();
	if benchmark == AnimationGraphBenchmark::Matching {
		let locomotion = builder.state("locomotion").matched(MATCHING_DATABASE_ID);
		let id = locomotion.id();
		let graph = builder.build(locomotion).expect("benchmark graph must be valid");
		return (graph, id.into(), id.into(), Steering::Matched(id));
	}
	if benchmark == AnimationGraphBenchmark::Locomotion {
		let blend = LOCOMOTION_CLIPS
			.iter()
			.fold(AnimationBlend::new(), |blend, &(resource_id, position, _)| {
				blend.sample(position, AnimationClip::looping(resource_id))
			});
		let locomotion = builder.state("locomotion").planar(blend);
		let id = locomotion.id();
		let graph = builder.build(locomotion).expect("benchmark graph must be valid");
		return (graph, id.into(), id.into(), Steering::Planar(id));
	}
	let active = builder.state("active").with(AnimationClip::looping(ACTIVE_CLIP_ID));
	let destination = match benchmark {
		AnimationGraphBenchmark::InertializedTransition => {
			let destination = builder.state("destination").with(AnimationClip::looping(DESTINATION_CLIP_ID));
			active
				.to(destination)
				.when(MediaTime::from_seconds(TRANSITION_DURATION_SECONDS))
		}
		AnimationGraphBenchmark::StateSwitching => {
			let destination = builder.state("destination").with(AnimationClip::looping(DESTINATION_CLIP_ID));
			destination.to(active).when(MediaTime::ZERO);
			active.to(destination).when(MediaTime::ZERO)
		}
		_ => active,
	};
	(
		builder.build(active).expect("benchmark graph must be valid"),
		active.id(),
		destination.id(),
		Steering::None,
	)
}

fn benchmark_skeleton(node_count: usize) -> Skeleton {
	let nodes = (0..node_count)
		.map(|node| SkeletonNode {
			name: Some(format!("joint-{node}")),
			parent: node.checked_sub(1).map(|parent| parent as u32),
			rest_local: LocalTransform::identity(),
		})
		.collect();
	Skeleton { nodes, root_bone: None }
}

fn benchmark_animation(name: &str, node_count: usize, motion_scale: f32) -> (Animation, Skeleton) {
	let tracks = (0..node_count)
		.map(|node| {
			let node_phase = node as f32 / node_count as f32;
			NodeTrack {
				node: node as u32,
				translation: Some(TranslationCurve::Linear {
					times: Box::from([0.0, CLIP_DURATION_SECONDS]),
					values: Box::from([
						math::Vector::zero(),
						math::Vector::new(motion_scale + node_phase * 0.1, 0.05, 0.0),
					]),
				}),
				rotation: Some(RotationCurve::Linear {
					times: Box::from([0.0, CLIP_DURATION_SECONDS]),
					values: Box::from([
						math::Orientation::identity(),
						math::Orientation::try_from_array([0.0, 0.099_833_42, 0.0, 0.995_004_2])
							.expect("benchmark rotation is a unit quaternion"),
					]),
				}),
				scale: Some(ScaleCurve::Linear {
					times: Box::from([0.0, CLIP_DURATION_SECONDS]),
					values: Box::from([math::Scale::identity(), math::Scale::from_array([1.0 + node_phase * 0.01; 3])]),
				}),
			}
		})
		.collect();
	clip(name, node_count, CLIP_DURATION_SECONDS, None, tracks)
}

fn locomotion_clip(name: &str, node_count: usize, direction: [f32; 2], duration: f32) -> (Animation, Skeleton) {
	let keys = (duration * LOCOMOTION_FRAME_RATE).round() as usize + 1;
	let times: Box<[f32]> = (0..keys).map(|key| key as f32 / LOCOMOTION_FRAME_RATE).collect();
	let sway = |time: f32, node: usize| (std::f32::consts::TAU * time / duration + node as f32 * 0.3).sin();
	let tracks = (0..node_count)
		.map(|node| {
			let translation = times
				.iter()
				.map(|&time| {
					if node == 0 {
						let bob = 0.02 * (2.0 * std::f32::consts::TAU * time / duration).sin();
						math::Vector::new(direction[0] * 1.4 * time, 0.9 + bob, direction[1] * 1.4 * time)
					} else {
						math::Vector::new(0.0, 0.1, 0.01 * sway(time, node))
					}
				})
				.collect();
			let rotation = times
				.iter()
				.map(|&time| {
					math::Orientation::try_from_rotation_vector(math::Vector::<ParentSpace>::new(
						0.2 * sway(time, node),
						0.1 * sway(time, node + 7),
						0.05,
					))
					.expect("a finite rotation vector is a valid rotation")
				})
				.collect();
			NodeTrack {
				node: node as u32,
				translation: Some(TranslationCurve::Linear {
					times: times.clone(),
					values: translation,
				}),
				rotation: Some(RotationCurve::Linear {
					times: times.clone(),
					values: rotation,
				}),
				scale: (node == 0).then(|| ScaleCurve::Linear {
					times: times.clone(),
					values: vec![math::Scale::identity(); keys].into_boxed_slice(),
				}),
			}
		})
		.collect();
	clip(name, node_count, duration, Some(LOCOMOTION_FRAME_RATE), tracks)
}

fn clip(
	name: &str,
	node_count: usize,
	duration: f32,
	frame_rate: Option<f32>,
	tracks: Vec<NodeTrack>,
) -> (Animation, Skeleton) {
	let animation = Animation {
		name: Some(name.into()),
		skeleton: Link::new(format!("{name}.skeleton")),
		duration,
		frame_rate,
		tracks,
		root_displacement: None,
		events: Vec::new(),
	};
	(animation, benchmark_skeleton(node_count))
}

fn benchmark_frame_delta() -> MediaTime {
	MediaTime::from_frames(1, 60).expect("the engine timebase must represent 60 Hz exactly")
}

fn benchmark(bencher: Bencher, benchmark: AnimationGraphBenchmark, node_count: usize) {
	let mut fixture = AnimationGraphBenchmarkFixture::new(benchmark, node_count);
	let mut state = fixture.prepare();
	bencher.counter(ItemsCount::new(node_count)).bench_local(|| {
		divan::black_box(state.advance());
	});
}

#[divan::bench(args = [1, 32, 128])]
fn active_pose(bencher: Bencher, node_count: usize) {
	benchmark(bencher, AnimationGraphBenchmark::ActivePose, node_count);
}

#[divan::bench(args = [1, 32, 128])]
fn active_root_motion(bencher: Bencher, node_count: usize) {
	benchmark(bencher, AnimationGraphBenchmark::ActiveRootMotion, node_count);
}

#[divan::bench(args = [1, 32, 128])]
fn inertialized_transition(bencher: Bencher, node_count: usize) {
	benchmark(bencher, AnimationGraphBenchmark::InertializedTransition, node_count);
}

/// Skeleton size for the character benchmarks, about a game humanoid's joint count.
const CHARACTER_NODE_COUNT: usize = 64;

/// Times one frame of `character_count` characters that play one graph from one clip pool.
fn characters(bencher: Bencher, benchmark: AnimationGraphBenchmark, character_count: usize) {
	let mut fixture = AnimationGraphBenchmarkFixture::new(benchmark, CHARACTER_NODE_COUNT);
	let mut state = fixture.prepare_characters(character_count);
	bencher
		.counter(ItemsCount::new(character_count))
		.bench_local(|| state.advance());
}

#[divan::bench(args = [1, 64, 1024])]
fn characters_root_motion(bencher: Bencher, character_count: usize) {
	characters(bencher, AnimationGraphBenchmark::ActiveRootMotion, character_count);
}

#[divan::bench(args = [1, 64, 1024])]
fn characters_transitioning(bencher: Bencher, character_count: usize) {
	characters(bencher, AnimationGraphBenchmark::InertializedTransition, character_count);
}

#[divan::bench(args = [1, 64, 1024])]
fn characters_switching(bencher: Bencher, character_count: usize) {
	characters(bencher, AnimationGraphBenchmark::StateSwitching, character_count);
}

#[divan::bench(args = [1, 64, 1024])]
fn characters_locomotion(bencher: Bencher, character_count: usize) {
	characters(bencher, AnimationGraphBenchmark::Locomotion, character_count);
}

#[divan::bench(args = [1, 64, 1024])]
fn characters_matching(bencher: Bencher, character_count: usize) {
	characters(bencher, AnimationGraphBenchmark::Matching, character_count);
}
