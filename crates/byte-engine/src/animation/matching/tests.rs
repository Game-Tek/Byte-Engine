use resource_management::{
	Link,
	resources::geometry::{
		animation::{Animation, NodeTrack, RotationCurve, TranslationCurve},
		motion_database::MotionDatabase,
		skeleton::{LocalTransform, Skeleton, SkeletonNode},
	},
};

use super::{
	MAX_DIMENSIONS, PredictedVelocity, database_from_clips,
	features::DatabaseError,
	search::{DatabaseInfo, Found, PackedDatabase, Playing, Query, RequestedMotion, TrajectorySample, build_query, pack_database, search},
};
use crate::{
	animation::{
		math::{yaw_of_direction, yaw_rotation},
		test_node,
	},
	math::Vector,
};

const KEY_RATE: f32 = 30.0;

fn node(name: &str, parent: Option<u32>, t: [f32; 3]) -> SkeletonNode {
	test_node(Some(name), parent, LocalTransform { translation: Vector::from_array(t), ..LocalTransform::identity() })
}

pub(crate) fn skeleton() -> Skeleton {
	Skeleton { nodes: vec![node("hips", None, [0.0, 1.0, 0.0]), node("foot", Some(0), [0.0, -1.0, 0.0])], root_bone: None }
}

fn rooted_skeleton() -> Skeleton {
	let mut nodes = vec![node("root", None, [0.0, 0.5, 0.0])];
	nodes.extend(skeleton().nodes.into_iter().map(|mut n| { n.parent = Some(n.parent.map_or(0, |p| p + 1)); n }));
	Skeleton { nodes, root_bone: None }
}

pub(crate) fn skeleton_of(animation: &Animation) -> Skeleton {
	match animation.skeleton.as_str() {
		"biped.skeleton" => skeleton(),
		"rooted.skeleton" => rooted_skeleton(),
		"duplicate.skeleton" => Skeleton { nodes: vec![node("hips", None, [0.0; 3]), node("hips", Some(0), [0.0; 3])], root_bone: None },
		other => panic!("no test skeleton is named '{other}'"),
	}
}

pub(crate) fn database_of(source: &str, clips: &[(&str, &Animation)]) -> Result<MotionDatabase, String> {
	let skeletons: Vec<_> = clips.iter().map(|(_, c)| skeleton_of(c)).collect();
	let clips: Vec<_> = clips.iter().zip(&skeletons).map(|((id, c), s)| (id.to_string(), *c, s)).collect();
	database_from_clips(source, &clips)
}

pub(crate) fn clip(duration: f32, hips: impl Fn(f32) -> ([f32; 3], f32), foot: impl Fn(f32) -> [f32; 3]) -> Animation {
	let keys = (duration * KEY_RATE).round() as usize + 1;
	let times: Box<[f32]> = (0..keys).map(|k| (k as f32 / KEY_RATE).min(duration)).collect();
	let trans = |pts| Some(TranslationCurve::Linear { times: times.clone(), values: pts });
	Animation {
		name: None,
		skeleton: Link::new("biped.skeleton"),
		duration,
		frame_rate: Some(KEY_RATE),
		tracks: vec![
			NodeTrack {
				node: 0,
				translation: trans(times.iter().map(|&t| Vector::from_array(hips(t).0)).collect()),
				rotation: Some(RotationCurve::Linear { times: times.clone(), values: times.iter().map(|&t| yaw_rotation(hips(t).1)).collect() }),
				scale: None,
			},
			NodeTrack { node: 1, translation: trans(times.iter().map(|&t| Vector::from_array(foot(t))).collect()), rotation: None, scale: None },
		],
		root_displacement: None,
		events: Vec::new(),
	}
}

pub(crate) fn walk(duration: f32, speed: f32) -> Animation {
	clip(duration, |t| ([0.0, 1.0, -speed * t], 0.0), |t| [0.0, -1.0, 0.3 * (std::f32::consts::TAU * t).sin()])
}

pub(crate) fn circle_walk(duration: f32, speed: f32, turn_rate: f32) -> Animation {
	let r = speed / turn_rate;
	clip(
		duration,
		|t| { let y = turn_rate * t; ([-r * (1.0 - y.cos()), 1.0, -r * y.sin()], y) },
		|t| [0.0, -1.0, 0.3 * (std::f32::consts::TAU * t).sin()],
	)
}

pub(crate) fn rooted(mut animation: Animation) -> Animation {
	animation.skeleton = Link::new("rooted.skeleton");
	for track in &mut animation.tracks { track.node += 1; }
	animation
}

pub(crate) fn idle(duration: f32) -> Animation {
	clip(duration, |_| ([0.0, 1.0, 0.0], 0.0), |_| [0.0, -1.0, 0.0])
}

fn settings(extra: &str) -> String {
	format!(r#"{{ clips: ["placeholder"], root: {{ node: "hips", position_smoothing: 0, facing_smoothing: 0 }}, {extra} }}"#)
}
fn database(extra: &str, clips: &[(&str, &Animation)]) -> Result<MotionDatabase, String> { database_of(&settings(extra), clips) }
fn assert_near(actual: f32, expected: f32, what: &str) { assert!((actual - expected).abs() < 1e-3, "{what}: expected {expected}, found {actual}"); }

fn raw_features(db: &MotionDatabase, frame: usize) -> Vec<f32> {
	let d = db.search.dimensions();
	db.features[frame * d..][..d].iter().zip(&db.search.mean).zip(&db.search.scale).map(|((v, m), s)| v / s + m).collect()
}

struct Packed { info: DatabaseInfo, words: Vec<u32>, features: Vec<f32>, dims: usize }
impl Packed {
	fn from(db: MotionDatabase) -> Self {
		let (dims, features) = (db.search.dimensions(), db.features.clone());
		let (info, words) = pack_database(db);
		Self { info, words: words.to_vec(), features, dims }
	}
	fn view(&self) -> PackedDatabase<'_> { PackedDatabase::new(&self.info, &self.words) }
	fn frame_query(&self, frame: usize) -> Query { query_of(&self.features[frame * self.dims..][..self.dims], 0) }
}

fn query_of(features: &[f32], first_dimension: usize) -> Query {
	let mut query = Query { features: [0.0; MAX_DIMENSIONS], first_dimension, trajectory: Default::default(), trajectory_len: 0 };
	query.features[..features.len()].copy_from_slice(features);
	query
}

fn frame_of(info: &DatabaseInfo, found: Found) -> usize {
	info.clips[found.clip].first + (found.time * info.search.sample_rate).round() as usize
}

fn trajectory_database() -> MotionDatabase {
	database("trajectory: { times: [0.5, 1.0] }", &[("walk.animation", &walk(3.0, 1.4))]).unwrap()
}

fn varied_database() -> MotionDatabase {
	let speeding = clip(4.0, |t| ([0.2 * t * t, 1.0, -0.5 * t * t], 0.3 * t), |t| [0.1 * t, -1.0, 0.4 * (3.0 * t).sin()]);
	database("nodes: { foot: { position: 1, velocity: 0.5 } }", &[("speeding.animation", &speeding), ("walk.animation", &walk(4.0, 1.4))]).unwrap()
}

fn walk_loop(extra: &str) -> MotionDatabase {
	database_of(&format!(r#"{{ clips: ["placeholder"], loops: ["*.animation"], root: {{ node: "hips" }}, {extra} }}"#), &[("walk.animation", &walk(1.0, 1.4))]).unwrap()
}

fn reference_cost(db: &MotionDatabase, query: &Query, frame: usize) -> f32 {
	let d = db.search.dimensions();
	db.features[frame * d..][query.first_dimension..d].iter().zip(&query.features[query.first_dimension..d]).map(|(v, q)| (v - q) * (v - q)).sum()
}

fn every_candidate(db: &MotionDatabase, query: &Query, playing: Option<Playing>, resident: &[bool]) -> (Option<(usize, f32)>, Option<f32>) {
	let cost = |frame| reference_cost(db, query, frame);
	let mut first = 0;
	let placed: Vec<_> = db.clips.iter().enumerate().map(|(i, c)| { let e = (i, first, c.frames as usize, c.pickable as usize); first += c.frames as usize; e }).collect();
	let bar = playing.and_then(|p| {
		let (_, first, frames, pickable) = placed[p.clip];
		let frame = ((p.time * db.search.sample_rate - 0.5).ceil().max(0.0) as usize).min(frames - 1);
		(frame < pickable).then(|| cost(first + frame))
	});
	let mut best: Option<(usize, f32)> = None;
	for &(i, first, _, pickable) in &placed {
		if !resident[i] { continue; }
		for frame in first..first + pickable {
			let time = (frame - first) as f32 / db.search.sample_rate;
			if playing.is_some_and(|p| p.clip == i && (time - p.time).abs() < db.search.exclusion) { continue; }
			let c = cost(frame);
			if bar.is_none_or(|b| c < b) && best.is_none_or(|(_, b)| c < b) { best = Some((frame, c)); }
		}
	}
	(best, bar)
}

#[test]
fn frames_are_numbered_across_clips_and_pickable_while_the_whole_trajectory_fits() {
	let (long, short) = (idle(2.0), walk(1.5, 1.0));
	let db = database("trajectory: { times: [0.5, 1.0] }", &[("long.animation", &long), ("short.animation", &short)]).unwrap();
	let clips: Vec<_> = db.clips.iter().map(|c| (c.id.as_str(), c.frames, c.pickable)).collect();
	assert_eq!(clips, [("long.animation", 61, 31), ("short.animation", 46, 16)]);
	assert_eq!((db.frame_count(), db.features.len()), (107, 107 * db.search.dimensions()));
}

#[test]
fn ground_roots_project_the_root_node_and_follow_its_yaw() {
	let db = database("", &[("turn.animation", &clip(2.0, |t| ([0.5 * t, 1.0, -t], 0.8 * t), |_| [0.0, -1.0, 0.0]))]).unwrap();
	for frame in [0, 15, 60] {
		let (t, [x, z, yaw]) = (frame as f32 / 30.0, db.ground[frame]);
		assert_near(x, 0.5 * t, "x");
		assert_near(z, -t, "z");
		assert_near(yaw, 0.8 * t, "yaw");
	}
}

#[test]
fn smoothing_keeps_steady_motion_and_pulls_the_clip_ends_inward() {
	let db = database_of(r#"{ clips: ["walk.animation"], root: { node: "hips", position_smoothing: 0.1 } }"#, &[("walk.animation", &walk(2.0, 1.0))]).unwrap();
	assert_near(db.ground[30][1], -1.0, "middle");
	assert!(db.ground[0][1] < -1e-3 && db.ground[60][1] > -2.0 + 1e-3);
}

#[test]
fn features_measure_nodes_and_the_trajectory_in_each_frames_root_frame() {
	let walking = clip(3.0, |t| ([-1.4 * t, 1.0, 0.0], std::f32::consts::FRAC_PI_2), |_| [0.0, -1.0, 0.0]);
	let db = database(r#"nodes: { foot: { position: 1, velocity: 1 } }, trajectory: { times: [0.5, 1.0] }"#, &[("walk.animation", &walking)]).unwrap();
	assert_eq!(db.search.dimensions(), 14);
	let expected = [0.0, 0.0, 0.0, 0.0, 0.0, -1.4, 0.0, -0.7, 0.0, -1.4, 0.0, -1.0, 0.0, -1.0];
	for (dim, (actual, expected)) in raw_features(&db, 30).into_iter().zip(expected).enumerate() {
		assert_near(actual, expected, &format!("dim {dim}"));
	}
}

#[test]
fn databases_that_cannot_be_searched_and_settings_out_of_their_range_are_rejected() {
	let walking = walk(2.0, 1.0);
	let duplicated = Animation { skeleton: Link::new("duplicate.skeleton"), tracks: Vec::new(), ..walk(2.0, 1.0) };
	let error = |extra: &str, clip: &Animation| {
		let skeleton = skeleton_of(clip);
		let bead = super::bead::MotionBead::parse(settings(extra).as_bytes()).unwrap();
		super::features::build_database(&bead, &[("clip.animation".into(), clip, &skeleton)]).unwrap_err()
	};
	let many_times: Vec<_> = (1..=17).map(|i| format!("{}", i as f32 * 0.05)).collect();
	for (extra, clip, expected) in [
		("nodes: { hand: { position: 1 } }".to_string(), &walking, DatabaseError::NodeNotFound { clip: "clip.animation".into(), node: "hand".into() }),
		("".to_string(), &duplicated, DatabaseError::DuplicateNode { clip: "clip.animation".into(), node: "hips".into() }),
		("trajectory: { position: 0, direction: 0 }".to_string(), &walking, DatabaseError::NoDimensions),
		(format!("trajectory: {{ times: [{}] }}", many_times.join(", ")), &walking, DatabaseError::TooManyDimensions(68)),
		("trajectory: { times: [2.5] }".to_string(), &walking, DatabaseError::NoPickableFrame),
	] {
		assert_eq!(error(&extra, clip), expected);
	}
	for extra in ["sample_rate: 0", "nodes: { foot: {} }", "trajectory: { times: [1.0, 0.5] }", "search: { interval: 0 }", "halflife: { velocity: -1 }", "unknown: 1"] {
		assert!(super::bead::MotionBead::parse(settings(extra).as_bytes()).is_err(), "{extra}");
	}
	assert!(super::bead::MotionBead::parse(br#"{ clips: [], root: { node: "hips" } }"#).is_err());
}

#[test]
fn a_query_that_starts_at_its_requested_velocity_predicts_a_straight_line() {
	let (info, _) = pack_database(trajectory_database());
	let query = build_query(&info, None, RequestedMotion {
		velocity: [0.6, -1.2],
		facing: 0.0,
		predicted: PredictedVelocity { velocity: [0.6, -1.2], acceleration: [0.0; 2] },
		start_turn_rate: 0.0,
	});
	let trajectory = &query.trajectory[..query.trajectory_len];
	assert_eq!((trajectory.len(), query.first_dimension), (2, 0));
	for s in trajectory {
		assert_near(s.position[0], 0.6 * s.time, "x");
		assert_near(s.position[1], -1.2 * s.time, "z");
		assert_near(s.direction[0], 0.0, "dir x");
		assert_near(s.direction[1], -1.0, "dir z");
	}
}

#[test]
fn a_query_turns_toward_its_facing_and_eases_into_its_velocity() {
	let (info, _) = pack_database(trajectory_database());
	let query = build_query(&info, None, RequestedMotion { velocity: [0.0, -1.4], facing: 1.0, predicted: PredictedVelocity::default(), start_turn_rate: 0.0 });
	let yaw = |s: &TrajectorySample| yaw_of_direction(s.direction[0], s.direction[1]);
	let [half, whole] = [query.trajectory[0], query.trajectory[1]];
	assert!(0.0 < yaw(&half) && yaw(&half) < yaw(&whole) && yaw(&whole) < 1.0);
	assert!(-1.4 * half.time < half.position[1] && half.position[1] < 0.0);
}

#[test]
fn searching_with_a_frames_features_finds_that_frame_at_no_cost() {
	let packed = Packed::from(varied_database());
	for frame in [0, 7, 40, 90] {
		let found = search(packed.view(), &packed.frame_query(frame), None, |_| true).found.unwrap();
		assert_eq!((frame_of(&packed.info, found), found.cost), (frame, 0.0));
	}
}

#[test]
fn the_search_finds_what_comparing_every_candidate_finds() {
	let reference = varied_database();
	let packed = Packed::from(reference.clone());
	let mut state = 0x2545_f491_u32;
	let mut random = || { state = state.wrapping_mul(1_664_525).wrapping_add(1_013_904_223); (state >> 8) as f32 / (1 << 24) as f32 * 4.0 - 2.0 };
	for case in 0..200 {
		let features: Vec<f32> = (0..packed.dims).map(|_| random()).collect();
		let query = query_of(&features, if case % 3 == 0 { packed.info.node_dimensions } else { 0 });
		let playing = (case % 2 == 0).then(|| Playing { clip: case % 4 / 2, time: (random() + 2.0) * 0.6 });
		let resident = [true, case % 5 != 0];
		let found = search(packed.view(), &query, playing, |c| resident[c]).found;
		let (expected, bar) = every_candidate(&reference, &query, playing, &resident);
		let ties_bar = |cost: f32| bar.is_some_and(|b| (b - cost).abs() <= cost * 1e-5);
		match (found, expected) {
			(None, Some((_, cost))) => assert!(ties_bar(cost), "case {case}: missed {cost}"),
			(Some(f), None) => assert!(ties_bar(f.cost), "case {case}: found {}", f.cost),
			(Some(f), Some((_, cost))) => for actual in [f.cost, reference_cost(&reference, &query, frame_of(&packed.info, f))] {
				assert!((actual - cost).abs() <= cost * 1e-5, "case {case}: {actual} vs {cost}");
			},
			(None, None) => {}
		}
	}
}

#[test]
fn the_playing_frame_sets_the_bar_and_frames_near_it_are_no_candidates() {
	let packed = Packed::from(varied_database());
	let (query, t) = (packed.frame_query(30), 1.0);
	let playing_it = search(packed.view(), &query, Some(Playing { clip: 0, time: t }), |_| true);
	assert_eq!((playing_it.bar, playing_it.found), (Some(0.0), None));
	let near = search(packed.view(), &query, Some(Playing { clip: 0, time: t + 0.1 }), |_| true);
	assert!(near.found.is_none_or(|f| f.clip != 0 || (f.time - (t + 0.1)).abs() >= 0.333));
}

#[test]
fn a_looping_clip_is_pickable_at_every_frame_and_its_trajectory_continues_past_its_end() {
	let db = walk_loop("trajectory: { times: [0.5] }");
	let clip = &db.clips[0];
	assert_eq!((clip.frames, clip.pickable), (30, 30));
	let [x, z, yaw] = clip.cycle.unwrap();
	assert_near(x, 0.0, "cycle x");
	assert_near(z, -1.4, "cycle z");
	assert_near(yaw, 0.0, "cycle yaw");
	let f = raw_features(&db, 29);
	assert_near(f[0], 0.0, "traj x");
	assert_near(f[1], -0.7, "traj z");
}

#[test]
fn a_looping_clip_smooths_its_ground_root_across_its_ends() {
	let db = walk_loop("");
	assert_near(db.ground[0][1], 0.0, "first");
	assert_near(db.ground[29][1], -1.4 * 29.0 / 30.0, "last");
}

#[test]
fn a_loops_entry_must_name_a_clip_of_the_database() {
	let err = database(r#"loops: ["run.animation"]"#, &[("walk.animation", &walk(1.0, 1.4))]).unwrap_err();
	assert!(err.contains("'run.animation'"), "{err}");
}

#[test]
fn a_looping_clip_excludes_and_bars_frames_around_its_wrap() {
	let packed = Packed::from(walk_loop(""));
	let first = packed.frame_query(0);
	let at_wrap = search(packed.view(), &first, Some(Playing { clip: 0, time: 0.99 }), |_| true);
	assert_eq!((at_wrap.bar, at_wrap.found), (Some(0.0), None));
	let before_wrap = search(packed.view(), &first, Some(Playing { clip: 0, time: 0.9 }), |_| true);
	assert!(before_wrap.found.is_none_or(|f| (f.time - 0.9).abs().min(1.0 - (f.time - 0.9).abs()) >= 0.333));
}

#[test]
fn a_prediction_stepped_toward_its_goal_travels_the_queried_trajectory() {
	let start = PredictedVelocity { velocity: [1.0, -0.5], acceleration: [-2.0, 3.0] };
	let (goal, damping, dt) = ([-1.4, 0.2], super::search::damping(0.27), 1.0 / 3000.0);
	let (mut pred, mut travelled) = (start, [0.0f32; 2]);
	for _ in 0..3000 {
		let next = pred.toward(goal, damping, dt);
		for i in 0..2 { travelled[i] += (pred.velocity[i] + next.velocity[i]) * 0.5 * dt; }
		pred = next;
	}
	let (trajectory, at_once) = (start.travel(goal, damping, 1.0), start.toward(goal, damping, 1.0));
	for i in 0..2 {
		assert_near(travelled[i], trajectory[i], "travel");
		assert_near(pred.velocity[i], at_once.velocity[i], "velocity");
		assert_near(pred.acceleration[i], at_once.acceleration[i], "acceleration");
	}
}

#[test]
fn ground_roots_face_where_the_facing_node_faces() {
	let turning = rooted(clip(2.0, |t| ([0.5 * t, 1.0, -t], 0.8 * t), |_| [0.0, -1.0, 0.0]));
	let db = database_of(r#"{ clips: ["placeholder"], root: { node: "hips", facing: "root", position_smoothing: 0, facing_smoothing: 0 } }"#, &[("turn.animation", &turning)]).unwrap();
	for frame in [0, 15, 60] {
		let (t, [x, z, yaw]) = (frame as f32 / 30.0, db.ground[frame]);
		assert_near(x, 0.5 * t, "x");
		assert_near(z, -t, "z");
		assert_near(yaw, 0.0, "yaw");
	}
}
