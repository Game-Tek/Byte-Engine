//! Per-skeleton graph playback, pose evaluation, and root-motion extraction.

#![expect(
	clippy::disallowed_types,
	reason = "Not given one owner yet; see \"Give the remaining shared state one owner\" in todo.md"
)]

use super::*;

mod binding;
pub(in super::super) use binding::GraphBinding;
use binding::{ClipBinding, GroundBinding, GroundPlacement, StateBinding, initial_clip};
mod matched;
mod stream;
mod turn;

use matched::{HeldMotion, MatchedPlay, Prediction, QueryPoses};
use turn::{TurnPath, TurnedBody, turned_delta};

use crate::animation::event::{FiredEvent, StepEvents, crossed_marks};
use crate::simulation::space::Transform;

/// Active playback state for one graph node; keeps blend clips synchronized on a shared phase without holding graph refs.
#[derive(Clone, Copy)]
struct RuntimeMotion {
	state: AnimationStateId,
	playback: AnimationPlayback,
	/// The samples that contribute and how much, summing to one.
	weights: BlendWeights,
	/// Progress through the clips, from 0 at their start to 1 at their end.
	phase: f32,
	/// The phase before the latest advance, which a blend's root motion measures from.
	previous_phase: f32,
	/// Seconds since start or last matched-state search (includes blends into matched states).
	since_search: f32,
	/// Whether the motion has advanced yet (controls inclusive event firing at the starting phase).
	started: bool,
}

impl RuntimeMotion {
	/// Plays a state's bound clips, weighed at `value`, which [`BlendPositions::recall`] gives for a blend.
	fn new(state: AnimationStateId, motion: &StateMotion, value: BlendValue) -> Self {
		let weights = motion.weights(value, BlendWeights::single(0));
		Self {
			state,
			playback: motion.playback(),
			weights,
			phase: 0.0,
			previous_phase: 0.0,
			since_search: 0.0,
			started: false,
		}
	}

	/// Returns the state as `graph`'s binding resolved it when its clips became resident.
	fn binding<'graph>(&self, graph: &'graph AnimationGraph) -> &'graph StateBinding {
		graph.bound().state(self.state.index)
	}

	/// Returns the state's clips as `graph`'s binding resolved them when they became resident.
	fn samples<'graph>(&self, graph: &'graph AnimationGraph) -> &'graph [ClipBinding] {
		&self.binding(graph).clips
	}

	/// Weighted cycle duration across active blend samples.
	fn duration(&self, samples: &[ClipBinding]) -> f32 {
		if let [sample] = samples {
			return sample.duration;
		}
		self.weights
			.iter()
			.map(|(sample, weight)| samples[sample].duration * weight)
			.sum()
	}

	/// Phase of `point` (first occurrence for events), or `None` if frame-rate/event is missing or `Synced`.
	fn phase_of(&self, samples: &[ClipBinding], point: ClipPoint) -> Option<f32> {
		let sample = &samples[point.clip];
		let seconds = match point.time {
			ClipTime::Seconds(seconds) => seconds,
			ClipTime::Frame(frame) => frame as f32 / sample.frame_rate.or_else(|| warn_no_frame_rate(sample))?,
			ClipTime::Event(event) => return sample.events.iter().find(|mark| mark.event == event).map(|mark| mark.phase),
			ClipTime::Synced => return None,
		};
		if seconds > sample.duration {
			warn_past_clip_end(sample, seconds);
		}
		Some(if sample.duration > 0.0 {
			(seconds / sample.duration).clamp(0.0, 1.0)
		} else {
			0.0
		})
	}

	/// Yields all phases matching `point` (every occurrence for events, or the single phase from [`Self::phase_of`]).
	fn phases_of<'s>(&self, samples: &'s [ClipBinding], point: ClipPoint) -> impl Iterator<Item = f32> + 's {
		let (single, event) = match point.time {
			ClipTime::Event(event) => (None, Some(event)),
			_ => (self.phase_of(samples, point), None),
		};
		let marks = event.map_or(&[][..], |_| &samples[point.clip].events[..]);
		single.into_iter().chain(
			marks
				.iter()
				.filter(move |mark| Some(mark.event) == event)
				.map(|mark| mark.phase),
		)
	}

	/// Returns whether `point`'s clip can reach `point` (events must exist; `Synced` is entry-only).
	fn reaches(samples: &[ClipBinding], point: &ClipPoint) -> bool {
		match point.time {
			ClipTime::Event(event) => samples[point.clip].events.iter().any(|mark| mark.event == event),
			ClipTime::Synced => false,
			ClipTime::Frame(_) | ClipTime::Seconds(_) => true,
		}
	}

	/// Points belonging to the heaviest reachable clip in `points` (first named on ties) so routes follow the dominant clip.
	fn points_of_heaviest<'points>(
		&self,
		samples: &'points [ClipBinding],
		points: &'points [ClipPoint],
	) -> impl Iterator<Item = &'points ClipPoint> {
		let heaviest = self.heaviest(samples, points);
		points
			.iter()
			.filter(move |point| Some(point.clip) == heaviest && Self::reaches(samples, point))
	}

	/// Heaviest reachable clip named in `points` (first named on ties).
	fn heaviest(&self, samples: &[ClipBinding], points: &[ClipPoint]) -> Option<usize> {
		let clips = points
			.iter()
			.filter(|point| Self::reaches(samples, point))
			.map(|point| (point.clip, ()));
		self.max_by_weight(clips).map(|(clip, ())| clip)
	}

	/// Picks the item whose clip has the greatest weight (first item on ties).
	fn max_by_weight<T>(&self, items: impl Iterator<Item = (usize, T)>) -> Option<(usize, T)> {
		items.reduce(|best, item| if self.weight_of(item.0) > self.weight_of(best.0) { item } else { best })
	}

	/// Sets both `phase` and `previous_phase` to `phase` when starting or jumping to a point.
	fn set_phase(&mut self, phase: f32) {
		self.phase = phase;
		self.previous_phase = phase;
	}

	/// Returns how much the clip at `clip` contributes, zero when it doesn't play.
	fn weight_of(&self, clip: usize) -> f32 {
		self.weights
			.iter()
			.find(|&(sample, _)| sample == clip)
			.map_or(0.0, |(_, weight)| weight)
	}

	/// Dominant clip and weight (first on ties), which drives events and sync position.
	fn leading_clip(&self) -> Option<(usize, f32)> {
		self.weights
			.iter()
			.reduce(|best, sample| if sample.1 > best.1 { sample } else { best })
	}

	/// Time until the earliest reachable point in `points`, or `None` if none remain (e.g. past one-shot points).
	fn time_until(&self, samples: &[ClipBinding], points: &[ClipPoint]) -> Option<(MediaTime, ClipPoint)> {
		let (ahead, point) = self
			.points_of_heaviest(samples, points)
			.flat_map(|point| self.phases_of(samples, *point).map(move |phase| (phase, *point)))
			.filter_map(|(phase, point)| {
				let ahead = phase - self.phase;
				let ahead = match self.playback {
					AnimationPlayback::Loop => Some(ahead.rem_euclid(1.0)),
					AnimationPlayback::Once => (ahead >= 0.0).then_some(ahead),
				}?;
				Some((ahead, point))
			})
			.min_by(|(left, _), (right, _)| left.total_cmp(right))?;
		Some((MediaTime::from_seconds_f32(ahead * self.duration(samples)), point))
	}

	/// Event-relative position on the [leading clip](Self::leading_clip) for synced transitions, or `None` if it has no events.
	fn sync_position(&self, samples: &[ClipBinding]) -> Option<SyncPosition> {
		let (clip, _) = self.leading_clip()?;
		let marks = &samples[clip].events;
		let (first, last) = (marks.first()?, marks.last()?);
		// A route that waited for an event starts at it, a rounding error either side of its phase.
		const AT: f32 = 1.0e-4;
		let previous = marks.iter().rev().find(|mark| mark.phase <= self.phase + AT);
		let next = marks.iter().find(|mark| mark.phase > self.phase + AT);
		// A loop's events wrap around its end, so they are always found, a cycle earlier or later.
		let (previous, next) = match self.playback {
			AnimationPlayback::Loop => (
				Some(previous.map_or((last, last.phase - 1.0), |mark| (mark, mark.phase))),
				Some(next.map_or((first, first.phase + 1.0), |mark| (mark, mark.phase))),
			),
			AnimationPlayback::Once => (previous.map(|mark| (mark, mark.phase)), next.map(|mark| (mark, mark.phase))),
		};
		let duration = self.duration(samples);
		let since = |start: f32| (self.phase - start).max(0.0) * duration;
		let until = |end: f32| (end - self.phase).max(0.0) * duration;
		Some(match (previous, next) {
			(Some((previous, start)), Some((next, end))) => SyncPosition::Between {
				previous: previous.event,
				next: next.event,
				fraction: if end > start {
					((self.phase - start) / (end - start)).clamp(0.0, 1.0)
				} else {
					0.0
				},
				since: since(start),
				until: until(end),
			},
			(Some((previous, start)), None) => SyncPosition::After {
				previous: previous.event,
				since: since(start),
			},
			(None, Some((next, end))) => SyncPosition::Before {
				next: next.event,
				until: until(end),
			},
			(None, None) => return None,
		})
	}

	/// Target phase on `clip` matching `position` between its events, or `None` if none of the events exist.
	fn synced_phase(&self, samples: &[ClipBinding], clip: usize, position: SyncPosition) -> Option<f32> {
		let marks = &samples[clip].events;
		let looping = self.playback == AnimationPlayback::Loop;
		let duration = self.duration(samples);
		let wrap = |phase: f32| if looping { phase.rem_euclid(1.0) } else { phase.clamp(0.0, 1.0) };
		// The phase `seconds` after (positive) or before (negative) the first occurrence of `event`.
		let offset = |event: AnimationEventId, seconds: f32| {
			let mark = marks.iter().find(|mark| mark.event == event)?;
			let delta = if duration > 0.0 { seconds / duration } else { 0.0 };
			Some(wrap(mark.phase + delta))
		};
		match position {
			// A one-shot keeps as much of its lead-in as it can: its first `next` comes when the source's would.
			SyncPosition::Between {
				previous,
				next,
				since,
				until,
				..
			} if !looping => offset(next, -until).or_else(|| offset(previous, since)),
			SyncPosition::Between {
				previous,
				next,
				fraction,
				since,
				until,
			} => {
				// The first `previous` whose next event is `next`, wrapping around the loop's end.
				let pair = marks.iter().enumerate().find_map(|(index, mark)| {
					let following = marks
						.get(index + 1)
						.map_or((&marks[0], marks[0].phase + 1.0), |following| (following, following.phase));
					(mark.event == previous && following.0.event == next).then_some((mark.phase, following.1))
				});
				match pair {
					Some((start, end)) => Some(wrap(start + fraction * (end - start))),
					None => offset(previous, since).or_else(|| offset(next, -until)),
				}
			}
			SyncPosition::After { previous, since } => offset(previous, since),
			SyncPosition::Before { next, until } => offset(next, -until),
		}
	}

	fn is_finished(&self) -> bool {
		self.playback == AnimationPlayback::Once && self.phase >= 1.0
	}

	/// Unused portion of `delta` after a one-shot finishes, or `None` if still playing.
	fn leftover_after(&self, samples: &[ClipBinding], delta: MediaTime) -> Option<MediaTime> {
		let duration = self.duration(samples);
		if self.playback != AnimationPlayback::Once || duration <= 0.0 {
			return None;
		}
		let remaining = f64::from((1.0 - self.phase) * duration);
		let delta = f64::from(delta.as_seconds_f32());
		(delta >= remaining).then(|| MediaTime::from_seconds_f64((delta - remaining).max(0.0)))
	}

	/// Records events crossed on the leading clip during the latest advance, weighted by `scale`.
	fn fire(&self, samples: &[ClipBinding], wraps: usize, first: bool, scale: f32, events: &mut StepEvents) {
		// The first clip among equals wins, as for route points.
		let Some((clip, weight)) = self.leading_clip() else {
			return;
		};
		// A matched state starts at a frame a search found, which fires nothing.
		let inclusive = first && !is_matched(samples);
		let marks = &samples[clip].events;
		crossed_marks(marks, self.previous_phase, self.phase, wraps, inclusive, |mark| {
			events.push(FiredEvent {
				event: mark.event,
				state: self.state,
				weight: weight * scale,
			});
		});
	}

	/// Moves playback forward by `delta` and returns how many times a looping motion wrapped.
	fn advance(&mut self, samples: &[ClipBinding], delta: MediaTime) -> usize {
		self.started = true;
		self.previous_phase = self.phase;
		self.since_search += delta.as_seconds_f32();
		let duration = self.duration(samples);
		if duration <= 0.0 {
			self.phase = 0.0;
			return 0;
		}

		let advanced = self.phase + delta.as_seconds_f32() / duration;
		match self.playback {
			AnimationPlayback::Loop => {
				self.phase = advanced.rem_euclid(1.0);
				advanced.floor().max(0.0) as usize
			}
			AnimationPlayback::Once => {
				self.phase = advanced.min(1.0);
				0
			}
		}
	}
}

/// Event-relative playback position used to enter a target clip in sync.
#[derive(Clone, Copy, Debug, PartialEq)]
enum SyncPosition {
	/// `fraction` between `previous` and `next` (`since` after `previous`, `until` before `next`).
	Between {
		previous: AnimationEventId,
		next: AnimationEventId,
		fraction: f32,
		since: f32,
		until: f32,
	},
	/// Past the last event of a clip played once.
	After { previous: AnimationEventId, since: f32 },
	/// Before the first event of a clip played once.
	Before { next: AnimationEventId, until: f32 },
}

/// Reports a frame point on a clip that does not record its frame rate, which the point then never reaches.
#[cold]
#[inline(never)]
fn warn_no_frame_rate(sample: &ClipBinding) -> Option<f32> {
	log::warn!(
		"Animation route point counts frames of a clip without a frame rate. The most likely cause is '{}' coming from a format that stores seconds only, like glTF; use `at_time` instead.",
		sample.resource_id
	);
	None
}

/// Returns a transform offset from `current` by the inverse of `earlier -> later` so velocity matches.
fn shifted_sample(earlier: LocalTransform, later: LocalTransform, current: &LocalTransform) -> LocalTransform {
	LocalTransform {
		translation: current.translation - (later.translation - earlier.translation),
		rotation: earlier.rotation.compose(later.rotation.inverse()).compose(current.rotation),
		scale: current.scale - (later.scale - earlier.scale),
	}
}

/// Reports a route point past the end of its clip, which the point then clamps to.
#[cold]
#[inline(never)]
fn warn_past_clip_end(sample: &ClipBinding, seconds: f32) {
	log::warn!(
		"Animation route point lies past the end of its clip. The most likely cause is a frame counted beyond '{}', which lasts {:.3} s, not {seconds:.3} s.",
		sample.resource_id,
		sample.duration
	);
}

/// Resolves a state's resident clips (and motion-database nodes/ground roots for matched states) against `target` for [`AnimationGraph::bind`].
///
/// `turn` is the node whose yaw paces the state's turn in place and the turn's radians, for a one-shot that makes one.
pub(super) fn bind_clips(
	motion: &StateMotion,
	turn: Option<(u32, f32)>,
	pool: &AnimationPool,
	target: &Skeleton,
) -> StateBinding {
	let bind = |resource_id: &Arc<str>, looping: bool, ground: Option<GroundBinding>| {
		let resident = pool.resident(resource_id).expect("a started motion's clips must be resident");
		let targets = TrackTargets::by_name(resident.packed, resident.skeleton, target);
		ClipBinding {
			resource_id: Arc::clone(resource_id),
			turn: turn.map(|(node, yaw)| TurnPath::new(resident.packed, &targets, target, node, yaw)),
			targets,
			duration: resident.packed.duration(),
			frame_rate: resident.packed.frame_rate(),
			events: crate::animation::event::playback_marks(resident.events, looping),
			ground,
		}
	};
	if let StateMotion::Matched { database } = motion {
		let resident = pool
			.resident_database(database.resource_id())
			.expect("a started matched state's database must be resident");
		let placement = unique_node(target, &resident.info.search.root)
			.ok()
			.map(|root| matched::ground_placement(target, root));
		let clips = resident.info.clips.iter().enumerate().map(|(clip, entry)| {
			let ground = GroundBinding {
				database: Arc::clone(database.shared_resource_id()),
				clip,
			};
			bind(&entry.id, entry.looping.is_some(), Some(ground))
		});
		return StateBinding {
			clips: clips.collect(),
			nodes: Some(matched::resolve_nodes(resident.info, target)),
			placement,
		};
	}
	StateBinding {
		clips: motion
			.clips()
			.iter()
			.map(|clip| bind(clip.shared_resource_id(), motion.playback() == AnimationPlayback::Loop, None))
			.collect(),
		nodes: None,
		placement: None,
	}
}

/// Returns whether a state's bound clips are a matched state's, whose poses follow their ground roots.
fn is_matched(samples: &[ClipBinding]) -> bool {
	samples.first().is_some_and(|sample| sample.ground.is_some())
}

/// Returns the clip a matched motion plays, the one it weighs.
fn playing_clip(motion: &RuntimeMotion) -> usize {
	motion.weights.iter().next().map_or(0, |(clip, _)| clip)
}

/// Starts a matched motion at `found`'s clip and time, looping iff the database marks the clip looping.
fn start_at_found(motion: &mut RuntimeMotion, samples: &[ClipBinding], found: Found, looping: bool) {
	motion.weights = BlendWeights::single(found.clip);
	motion.playback = if looping {
		AnimationPlayback::Loop
	} else {
		AnimationPlayback::Once
	};
	let point = ClipPoint {
		clip: found.clip,
		time: ClipTime::Seconds(found.time),
	};
	let phase = motion.phase_of(samples, point).expect("a time in seconds always has a phase");
	motion.set_phase(phase);
}

/// The `Entering` enum says which poses the search of an entered matched state measures.
#[derive(Clone, Copy)]
enum Entering {
	/// At a step's start, before the step plays: the two poses posted last, over the last step's root motion and delta.
	AtStepStart,
	/// At a hand-over within a step: the pose the step reached and the one posted last, over the part played.
	MidStep {
		root_motion: RootMotionDelta,
		interval: MediaTime,
	},
}

/// Index-based reference to a missing clip so parallel evaluation avoids copying IDs; resolved immediately by [`AnimationPool::settle`].
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(super) enum MissingClip {
	/// Clip `clip` of the state's motion. A matched state's only clip is its database.
	State { state: AnimationStateId, clip: usize },
	/// Clip `clip` of the database of the matched state `state`, which is resident.
	Database { state: AnimationStateId, clip: usize },
}

impl MissingClip {
	/// Resolves the clip's resource ID, or `None` if an earlier settle evicted its database (next eval re-lists it).
	fn resource_id<'a>(self, graph: &'a AnimationGraph, pool: &'a AnimationPool) -> Option<&'a str> {
		match self {
			Self::State { state, clip } => Some(graph.state(state).motion.clips()[clip].resource_id()),
			Self::Database { state, clip } => {
				let StateMotion::Matched { database } = &graph.state(state).motion else {
					unreachable!("A missing database clip names a state that isn't matched.");
				};
				let info = pool.resident_database(database.resource_id())?.info;
				Some(&info.clips[clip].id)
			}
		}
	}
}

/// Read-only pool view plus per-lane scratch and missing-clip list so players evaluate in parallel before [`AnimationPool::request`].
struct Evaluation<'pool, 'local> {
	/// The graph the player plays, whose binding holds the clips its motions sample.
	graph: &'pool AnimationGraph,
	pool: &'pool AnimationPool,
	missing: &'local mut Vec<MissingClip>,
	scratch: &'local mut PoseScratch,
}

/// Per-lane reusable pose scratch buffers owned by [`AnimationPool`]; grows monotonically to avoid per-frame allocations.
#[derive(Default)]
pub(super) struct PoseScratch {
	/// One pose per clip a blend samples this frame, mixed into the active or destination pose.
	blend_poses: [Vec<LocalTransform>; BlendWeights::MAX],
	loop_start: Vec<LocalTransform>,
	loop_end: Vec<LocalTransform>,
}

impl PoseScratch {
	/// Grows every pose to hold a skeleton of `node_count` nodes.
	fn fit(&mut self, node_count: usize) {
		for pose in self.blend_poses.iter_mut().chain([&mut self.loop_start, &mut self.loop_end]) {
			if pose.len() < node_count {
				pose.resize(node_count, LocalTransform::identity());
			}
		}
	}
}

impl Evaluation<'_, '_> {
	/// Returns whether the clip `resource_id` is resident, listing it as `clip` for the pool to request when it isn't.
	fn resident(&mut self, resource_id: &str, clip: MissingClip) -> bool {
		let resident = self.pool.is_resident(resource_id);
		if !resident {
			self.missing.push(clip);
		}
		resident
	}

	/// Returns whether all clips for `state` (plus database clips for matched states) are resident, listing any missing ones.
	fn motion_ready(&mut self, state: AnimationStateId) -> bool {
		let (graph, pool) = (self.graph, self.pool);
		let motion = &graph.state(state).motion;
		// Every clip is checked (bitwise `&` avoids short-circuiting), so one call lists every missing clip.
		let ready = motion
			.clips()
			.iter()
			.enumerate()
			.fold(true, |ready, (clip, entry)| {
				self.resident(entry.resource_id(), MissingClip::State { state, clip }) & ready
			});
		if !ready {
			return false;
		}
		let StateMotion::Matched { database } = motion else {
			return true;
		};
		let info = pool
			.resident_database(database.resource_id())
			.expect("the database was found resident above")
			.info;
		info.clips
			.iter()
			.enumerate()
			.fold(true, |ready, (clip, entry)| {
				self.resident(&entry.id, MissingClip::Database { state, clip }) & ready
			})
	}

	/// Returns whether an active motion can keep playing (for matched states, only its database and current clip are required).
	fn playing_ready(&mut self, graph: &AnimationGraph, motion: &RuntimeMotion) -> bool {
		let state = motion.state;
		let StateMotion::Matched { database } = &graph.state(state).motion else {
			return self.motion_ready(state);
		};
		let clip = playing_clip(motion);
		let clip_id = &motion.samples(graph)[clip].resource_id;
		// Both are checked, so one call lists both when both are missing.
		let database = self.resident(database.resource_id(), MissingClip::State { state, clip: 0 });
		self.resident(clip_id, MissingClip::Database { state, clip }) && database
	}

	/// Lists missing clips of states directly reachable from `state` (one hop only) for prefetching.
	fn prefetch_neighbors(&mut self, graph: &AnimationGraph, id: AnimationStateId) {
		let state = graph.state(id);
		let neighbors = state
			.transitions
			.iter()
			.chain(graph.space_routes(id))
			.map(|transition| transition.target)
			.chain(state.completion);
		for neighbor in neighbors {
			self.motion_ready(neighbor);
		}
	}
}

struct ActiveTransition {
	source: RuntimeMotion,
	destination: RuntimeMotion,
	duration: MediaTime,
	elapsed: MediaTime,
	begun: bool,
	/// Why the blend started, which the player's data stream reports.
	origin: RouteOrigin,
}

/// True when either side is a matched state, requiring display-pose inertialization since matched poses track ground roots.
fn is_visual(source: &[ClipBinding], destination: &[ClipBinding]) -> bool {
	is_matched(source) || is_matched(destination)
}

/// Pending route held while its target loads or the active motion plays to a wait point.
struct PendingPlayerTransition {
	/// The state the client requested, which [`AnimationGraphPlayer::waiting_for`] reports.
	requested: AnimationStateId,
	target: AnimationStateId,
	/// How long to blend from the source; zero cuts to the target.
	duration: MediaTime,
	/// The route's wait and entry points, which [`AnimationGraph::points`] resolves.
	wait: RoutePoints,
	entry: RoutePoints,
	/// Where the route came from, which the player's data stream reports.
	origin: RouteOrigin,
}

/// The `RootMotionTranslation` struct selects node-local translation axes for root motion.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub struct RootMotionTranslation(u8);

impl RootMotionTranslation {
	/// Keeps all translation in the visual pose.
	pub const NONE: Self = Self(0);
	/// Extracts translation along the node's local X axis.
	pub const X: Self = Self(1 << 0);
	/// Extracts translation along the node's local Y axis.
	pub const Y: Self = Self(1 << 1);
	/// Extracts translation along the node's local Z axis.
	pub const Z: Self = Self(1 << 2);
	/// Extracts translation along every node-local axis.
	pub const XYZ: Self = Self(Self::X.0 | Self::Y.0 | Self::Z.0);

	/// Combines translation axes for clips that move along more than one local axis.
	pub const fn union(self, other: Self) -> Self {
		Self(self.0 | other.0)
	}

	/// Takes `selected` along the axes this selection contains and `unselected` along the others.
	fn select(self, selected: Vector<ParentSpace>, unselected: Vector<ParentSpace>) -> Vector<ParentSpace> {
		let axis = |axis: Self, selected: f32, unselected: f32| if self.0 & axis.0 != 0 { selected } else { unselected };
		Vector::new(
			axis(Self::X, selected.x(), unselected.x()),
			axis(Self::Y, selected.y(), unselected.y()),
			axis(Self::Z, selected.z(), unselected.z()),
		)
	}
}

/// The `RootMotionRotation` enum selects whether node-local rotation drives the owning object.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub enum RootMotionRotation {
	/// Keeps rotation in the visual pose.
	None,
	/// Extracts the node's full rotation.
	Full,
}

/// The `RootMotionSettings` struct defines which motion a canonical-skeleton node contributes to its owning object.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub struct RootMotionSettings<'a> {
	/// Names the unique node that contains the authored motion.
	pub node_name: &'a str,
	/// Selects node-local translation axes to extract.
	pub translation: RootMotionTranslation,
	/// Selects whether to extract node-local rotation.
	pub rotation: RootMotionRotation,
}

impl<'a> RootMotionSettings<'a> {
	/// Selects all translation and rotation from a dedicated authored root node.
	pub const fn full(node_name: &'a str) -> Self {
		Self {
			node_name,
			translation: RootMotionTranslation::XYZ,
			rotation: RootMotionRotation::Full,
		}
	}
}

#[derive(Clone, Copy)]
struct RootMotionTarget {
	node: usize,
	reference: LocalTransform,
	translation: RootMotionTranslation,
	rotation: RootMotionRotation,
}

/// Borrowed pose and frame root motion in canonical-skeleton node order; apply [`Self::root_motion`] then submit [`Self::global_pose`].
pub struct AnimationGraphPose<'a> {
	/// Blendable local transforms with extracted root motion removed when configured.
	pub local_pose: &'a [LocalTransform],
	/// Renderer-facing global skeleton transforms, one affine matrix per node, as `UpdatePose` carries them.
	pub global_pose: &'a [AffineMatrix],
	/// This frame's root translation and rotation delta.
	pub root_motion: RootMotionDelta,
	/// Active state after this advance (mirrors [`AnimationGraphPlayer::state`]) for reacting to transitions while borrowing the pose.
	pub state: Option<AnimationStateId>,
}

/// Per-skeleton playback state created via [`AnimationPool::create_player`]; advance via [`Self::advance`] or [`AnimationPool::advance_players`] after [`AnimationPool::update`].
pub struct AnimationGraphPlayer {
	/// Owning graph's ID; graph is lent on evaluation to avoid refcount traffic across lanes.
	graph: std::num::NonZeroU64,
	/// Retained until the initial clip supplies the canonical skeleton that resolves the node name.
	root_motion: Option<RootMotionSettings<'static>>,
	/// Per-layer procedural inputs set via [`Self::set_layer`], indexed by the graph's authored layer order.
	layer_inputs: Box<[Option<LayerPose>]>,
	/// Where the entity stands, which aim and reach layers measure from; see [`Self::set_transform`].
	entity: Option<EntityPlacement>,
	runtime: PlayerRuntime,
	/// The latest request, which holds until another replaces it.
	requested: AnimationRequest,
	/// The velocity and facing the player's matched states head toward, which turn with the entity's root motion.
	held: HeldMotion,
	/// The clips the latest evaluation needed but the pool didn't hold, for the pool to request.
	missing: Vec<MissingClip>,
	/// Where the player reports its state after each advance; see [`Self::set_stream`].
	stream: Option<crate::inspector::DebugDataStreamWriter>,
}

/// The `EntityPlacement` struct tells a player where its entity stands, so aim and reach layers can turn world directions
/// and points into the pose's space.
#[derive(Clone)]
struct EntityPlacement {
	/// The entity's world transform before the step.
	transform: Transform,
	/// Whether the entity then moves by the step's root motion.
	takes_root_motion: bool,
}

/// The `PlayerRuntime` enum follows a player from waiting for its initial clip to playing, or to never playing.
enum PlayerRuntime {
	/// Waiting for the initial clip, whose skeleton becomes the canonical skeleton.
	Loading,
	Ready(ReadyAnimationGraphPlayer),
	/// The player's settings don't resolve against the canonical skeleton.
	Rejected {
		error: AnimationGraphPlayerError,
		/// Whether an advance returned the error yet; it returns it once.
		reported: bool,
	},
}

/// Most players a lane takes on: fewer players than this per lane don't pay for waking the lanes.
const PLAYERS_PER_LANE: usize = 16;

/// Lane count for `players`, capped at `fast_lanes` so slow cores don't bottleneck the step.
fn player_lanes(players: usize, fast_lanes: usize) -> usize {
	(players / PLAYERS_PER_LANE).clamp(1, fast_lanes.max(1))
}

impl AnimationPool {
	/// Creates a player and queues the initial clip supplying its canonical skeleton; call [`Self::update`] each tick before advancing.
	pub fn create_player(
		&mut self,
		graph: &AnimationGraph,
		root_motion: Option<RootMotionSettings<'static>>,
	) -> AnimationGraphPlayer {
		for clip in graph.state(graph.initial_state()).motion.clips() {
			self.request(clip.resource_id());
		}
		AnimationGraphPlayer {
			graph: graph.id(),
			root_motion,
			layer_inputs: vec![None; graph.layer_count()].into_boxed_slice(),
			entity: None,
			runtime: PlayerRuntime::Loading,
			requested: graph.initial_state().into(),
			held: HeldMotion::default(),
			missing: Vec::new(),
			stream: None,
		}
	}

	/// Binds newly resident clips, advances `players` in parallel across `alley`, then requests any missing clips.
	/// Returns the first newly rejected player's error after advancing all others; read results via [`AnimationGraphPlayer::pose`].
	pub fn advance_players(
		&mut self,
		players: &mut [AnimationGraphPlayer],
		graphs: &mut [AnimationGraph],
		delta: MediaTime,
		alley: &mut crate::core::execution::alley::Alley,
	) -> Result<(), AnimationGraphPlayerError> {
		if delta < MediaTime::ZERO {
			return Err(AnimationGraphPlayerError::NegativeDelta);
		}
		// Each graph binds the clips the pool made resident since the last advance, so its players only read it.
		for graph in graphs.iter_mut() {
			graph.bind(self);
		}
		let graphs = &*graphs;
		// Each lane takes its own scratch, so the lanes share the pool only to read it.
		self.scratch.lend(alley.id());
		self.scratch.grow(alley.parallelism());
		let pool = &*self;
		let unsettled = AtomicBool::new(false);
		alley.for_each_mut(players, player_lanes(players.len(), self.fast_lanes), |lane, players| {
			let mut scratch = pool.scratch.own(lane);
			let lane_unsettled = players
				.iter_mut()
				.fold(false, |unsettled, player| {
					let graph = graphs
						.iter()
						.find(|graph| graph.id() == player.graph)
						.expect("A player's graph is missing from the graphs it advances with. The most likely cause is advancing players created from a graph that was not passed in.");
					player.evaluate(graph, delta, pool, &mut scratch) | unsettled
				});
			if lane_unsettled {
				unsettled.store(true, Ordering::Relaxed);
			}
		});
		// Mutate the pool only after parallel reads finish; skip the second pass when nothing was unsettled.
		if !unsettled.into_inner() {
			return Ok(());
		}
		let mut first_error = None;
		for player in players {
			let graph = graphs
				.iter()
				.find(|graph| graph.id() == player.graph)
				.expect("a player's graph was found while it evaluated");
			if let Some(error) = self.settle(player, graph) {
				first_error.get_or_insert(error);
			}
		}
		first_error.map_or(Ok(()), Err)
	}

	/// Requests missing clips recorded during `player`'s evaluation and surfaces its rejection error once.
	fn settle(&mut self, player: &mut AnimationGraphPlayer, graph: &AnimationGraph) -> Option<AnimationGraphPlayerError> {
		for clip in player.missing.drain(..) {
			match clip {
				MissingClip::State { state, clip } => {
					self.request(graph.state(state).motion.clips()[clip].resource_id());
				}
				// Copy database clip ID into reusable scratch so `self.request` can mutably borrow `self`.
				MissingClip::Database { .. } => {
					let mut scratch = std::mem::take(&mut self.request_scratch);
					if let Some(resource_id) = clip.resource_id(graph, self) {
						scratch.clear();
						scratch.push_str(resource_id);
						self.request(&scratch);
					}
					self.request_scratch = scratch;
				}
			}
		}
		match &mut player.runtime {
			PlayerRuntime::Rejected { error, reported } if !*reported => {
				*reported = true;
				Some(error.clone())
			}
			_ => None,
		}
	}
}

impl AnimationGraphPlayer {
	/// Updates a pose layer until replaced or cleared via [`AnimationLayerId::clear`]; validates graph match and finite `0..=1` weight.
	pub fn set_layer(&mut self, request: AnimationLayerRequest) -> Result<(), AnimationGraphPlayerError> {
		if request.layer.graph != self.graph {
			return Err(AnimationGraphPlayerError::LayerFromDifferentGraph);
		}
		if !(request.pose.weight.is_finite() && (0.0..=1.0).contains(&request.pose.weight)) {
			return Err(AnimationGraphPlayerError::InvalidLayerWeight);
		}
		self.layer_inputs[request.layer.index] = request.pose.is_active().then_some(request.pose);
		Ok(())
	}

	/// Tells the player where its entity stands in the world before the next advance, for the graph's
	/// [aim](AnimationGraphBuilder::aim) and [reach](AnimationGraphBuilder::reach) layers, which do nothing until then.
	/// [`AnimationSystem`] does this for its animators.
	///
	/// Pass `takes_root_motion` when the entity moves by the root motion the advance returns, so the layers already count it.
	///
	/// [`AnimationSystem`]: crate::animation::system::AnimationSystem
	pub fn set_transform(&mut self, transform: Transform, takes_root_motion: bool) {
		self.entity = Some(EntityPlacement {
			transform,
			takes_root_motion,
		});
	}

	/// Returns the currently playing destination state after the initial clip has loaded.
	pub fn state(&self) -> Option<AnimationStateId> {
		self.ready().and_then(ReadyAnimationGraphPlayer::state)
	}

	/// Requested state waiting for the active state to reach a wait point (e.g. [`AnimationGraphTransitionBuilder::at_frame`]); canceled by a new request.
	pub fn waiting_for(&self) -> Option<AnimationStateId> {
		self.ready().and_then(ReadyAnimationGraphPlayer::waiting_for)
	}

	/// Time until the active state can start routing to `target` (zero if immediate), or `None` if unreachable, blending, or loading.
	pub fn time_until_route(&self, graph: &AnimationGraph, target: AnimationStateId) -> Option<MediaTime> {
		self.ready()?.time_until_route(self.lent(graph), target)
	}

	/// Sets the persistent target state/blend/matched motion; inertialized requests blend weight changes smoothly, and matched motion holds until replaced.
	pub fn request(&mut self, requested: impl Into<AnimationRequest>) -> Result<(), AnimationGraphPlayerError> {
		let requested = requested.into();
		// State IDs carry their graph's ID, so a request needs no graph to check it.
		if requested.state.graph != self.graph {
			return Err(AnimationGraphPlayerError::StateFromDifferentGraph);
		}
		self.held.hold(requested.value);
		self.requested = requested;
		Ok(())
	}

	/// Returns the clip events the latest advance fired, in playback order; none while the initial clip loads.
	pub(crate) fn events(&self) -> &[FiredEvent] {
		self.ready().map_or(&[], |ready| ready.pose.events())
	}

	/// Latest evaluated pose, or [`None`] while the initial clip loads (keep the existing renderable pose).
	pub fn pose(&self) -> Option<AnimationGraphPose<'_>> {
		self.ready().map(ReadyAnimationGraphPlayer::pose)
	}

	/// Single-player convenience combining [`Self::request`], graph binding, evaluation, settling, and [`Self::pose`]; returns [`None`] while loading.
	pub fn advance(
		&mut self,
		graph: &mut AnimationGraph,
		delta: MediaTime,
		requested: impl Into<AnimationRequest>,
		pool: &mut AnimationPool,
	) -> Result<Option<AnimationGraphPose<'_>>, AnimationGraphPlayerError> {
		if delta < MediaTime::ZERO {
			return Err(AnimationGraphPlayerError::NegativeDelta);
		}
		self.request(requested)?;
		self.lent(graph);
		// The graph binds the clips the pool made resident since the last advance, so the player only reads it.
		graph.bind(pool);
		let graph = &*graph;
		// Temporarily take scratch storage out of `pool` (zero alloc) so `evaluate` can read `pool` while mutating scratch.
		let mut scratches = std::mem::take(&mut pool.scratch);
		scratches.grow(1);
		let scratch = scratches
			.iter_mut()
			.next()
			.expect("the scratch grew a slot for the calling thread");
		self.evaluate(graph, delta, pool, scratch);
		pool.scratch = scratches;
		if let Some(error) = pool.settle(self, graph) {
			return Err(error);
		}
		Ok(self.pose())
	}

	/// Returns `graph` once it checks that it is the graph the player was created with.
	fn lent<'graph>(&self, graph: &'graph AnimationGraph) -> &'graph AnimationGraph {
		assert_eq!(
			graph.id(),
			self.graph,
			"An animation player was lent another graph than the one it plays. The most likely cause is passing the wrong graph to `advance` or `time_until_route`."
		);
		graph
	}

	/// Returns the player once it plays.
	fn ready(&self) -> Option<&ReadyAnimationGraphPlayer> {
		match &self.runtime {
			PlayerRuntime::Ready(ready) => Some(ready),
			PlayerRuntime::Loading | PlayerRuntime::Rejected { .. } => None,
		}
	}

	/// Evaluates playback using read-only `pool` (recording missing clips), updates debug stream, and returns whether settling is needed.
	fn evaluate(&mut self, graph: &AnimationGraph, delta: MediaTime, pool: &AnimationPool, scratch: &mut PoseScratch) -> bool {
		let unsettled = self.advance_runtime(graph, delta, pool, scratch);
		if self.stream.is_some() {
			self.write_stream(graph, pool);
		}
		unsettled
	}

	/// Starts or advances the player's runtime, and returns whether the pool has work to settle for it.
	fn advance_runtime(
		&mut self,
		graph: &AnimationGraph,
		delta: MediaTime,
		pool: &AnimationPool,
		scratch: &mut PoseScratch,
	) -> bool {
		if matches!(self.runtime, PlayerRuntime::Loading) {
			self.start(graph, pool);
		}
		match &mut self.runtime {
			PlayerRuntime::Ready(runtime) => {
				scratch.fit(runtime.pose.local_pose.len());
				let mut evaluation = Evaluation {
					graph,
					pool,
					missing: &mut self.missing,
					scratch,
				};
				runtime.advance(graph, delta, self.requested, self.held, &self.layer_inputs, self.entity.as_ref(), &mut evaluation);
				// The step turned the held motion with the entity's root motion.
				self.held = runtime.held;
				if let Some(error) = runtime.rejection.take() {
					self.runtime = PlayerRuntime::Rejected { error, reported: false };
					return true;
				}
			}
			PlayerRuntime::Rejected { reported, .. } => return !*reported,
			PlayerRuntime::Loading => {}
		}
		!self.missing.is_empty()
	}

	/// Transitions from `Loading` to `Ready` (or `Rejected`) once the initial clip supplies the canonical skeleton.
	fn start(&mut self, graph: &AnimationGraph, pool: &AnimationPool) {
		// Initial state's first clip (or database's first clip for matched states) provides the canonical skeleton.
		if let Err(missing) = initial_clip(graph, pool) {
			self.missing.push(missing);
			return;
		}
		let bound = graph.bound();
		let pose = bound
			.layers()
			.and(bound.turns())
			.and_then(|_| PlayerPose::new(&bound.skeleton, self.root_motion));
		self.runtime = match pose {
			// The canonical skeleton sizes every retained evaluation buffer, and the player starts in the initial state.
			Ok(pose) => PlayerRuntime::Ready(ReadyAnimationGraphPlayer {
				playback: Playback::AwaitingInitial,
				positions: BlendPositions::new(&graph.spaces),
				turns: RoundRobinTurns::new(graph.round_robins),
				last_delta: MediaTime::ZERO,
				root_motion: RootMotionDelta::IDENTITY,
				held: HeldMotion::default(),
				matched: None,
				posed: 0,
				rejection: None,
				pose,
			}),
			Err(error) => PlayerRuntime::Rejected { error, reported: false },
		};
	}
}

/// Active playback state after the canonical skeleton loads; borrows its graph per call to avoid refcount contention.
struct ReadyAnimationGraphPlayer {
	playback: Playback,
	/// Each space's position, which its looping blends follow and its blends start at.
	positions: BlendPositions,
	/// Which clip each round robin plays the next time this player enters it.
	turns: RoundRobinTurns,
	/// The latest frame's duration, which a redirected blend measures the on-screen pose's velocity over.
	last_delta: MediaTime,
	/// The root motion of the latest advance.
	root_motion: RootMotionDelta,
	/// The motion the player's matched states head toward in this advance, which the player lends.
	held: HeldMotion,
	/// Lazy-allocated matched-state tracking so non-matching players stay small.
	matched: Option<Box<MatchedPlay>>,
	/// How many poses the player has produced, up to two, which a query needs to measure node features.
	posed: u8,
	/// Why a matched state the player entered doesn't resolve against the canonical skeleton, which rejects the player.
	rejection: Option<AnimationGraphPlayerError>,
	pose: PlayerPose,
}

/// Exclusive playback phase: awaiting initial clips, playing one motion (with optional pending route), or blending two motions.
enum Playback {
	/// The initial state's clips load; the state cuts in once they are resident.
	AwaitingInitial,
	/// Playing one motion with an optional pending route waiting to load or reach a wait point.
	Playing(RuntimeMotion, Option<PendingPlayerTransition>),
	/// A blend from a source to a destination motion, which selects routes again once it completes.
	Transitioning(ActiveTransition),
}

/// Retained pose sampling and inertialization buffers sized to the lent graph's canonical skeleton.
struct PlayerPose {
	root_motion: Option<RootMotionTarget>,
	/// The node that carries the body, which a turn in place turns back: the root motion node, or the skeleton's first
	/// node without root motion. `None` when root motion extracts the node's rotation, and with it any turn.
	body: Option<u32>,
	/// Where the pose shows the root motion node on the axes root motion extracts, in object space; the origin without
	/// root motion.
	pivot: Vector<ParentSpace>,
	active_previous: Vec<LocalTransform>,
	active_current: Vec<LocalTransform>,
	destination_previous: Vec<LocalTransform>,
	destination_current: Vec<LocalTransform>,
	/// The nodes root motion measures and their transforms at the moments it measures between.
	root_chain: RootChain,
	local_pose: Vec<LocalTransform>,
	/// The pose shown the frame before `local_pose`, which a redirected blend takes its starting velocity from.
	local_previous: Vec<LocalTransform>,
	global_pose: Vec<AffineMatrix>,
	inertializer: PoseInertializer,
	/// Post-layer pose fed into global pose calculation, leaving `local_pose` clean for future blend velocities.
	layered_pose: Vec<LocalTransform>,
	/// True while inertializing a matched-state frame switch during solo playback.
	settling: bool,
	/// The clip events the frame's advances passed.
	events: StepEvents,
}

impl ReadyAnimationGraphPlayer {
	/// Returns the requested state whose route waits for the playing motion to reach a wait point.
	fn waiting_for(&self) -> Option<AnimationStateId> {
		match &self.playback {
			Playback::Playing(_, Some(route)) if route.wait != RoutePoints::None => Some(route.requested),
			_ => None,
		}
	}

	/// Returns how long the playing motion plays on before its route to `target` starts.
	fn time_until_route(&self, graph: &AnimationGraph, target: AnimationStateId) -> Option<MediaTime> {
		let Playback::Playing(active, _) = &self.playback else {
			return None;
		};
		let route = Self::playback_route(graph, active, target)?;
		if route.wait.is_empty() {
			Some(MediaTime::ZERO)
		} else {
			active.time_until(active.samples(graph), route.wait).map(|(time, _)| time)
		}
	}

	/// Returns the currently playing destination state.
	fn state(&self) -> Option<AnimationStateId> {
		match &self.playback {
			Playback::AwaitingInitial => None,
			Playback::Playing(active, _) => Some(active.state),
			Playback::Transitioning(transition) => Some(transition.destination.state),
		}
	}

	/// Advances playback toward `requested`, handling transitions, hand-overs, layers, and root motion; call after [`AnimationPool::update`].
	fn advance(
		&mut self,
		graph: &AnimationGraph,
		delta: MediaTime,
		requested: AnimationRequest,
		held: HeldMotion,
		layer_inputs: &[Option<LayerPose>],
		entity: Option<&EntityPlacement>,
		evaluation: &mut Evaluation<'_, '_>,
	) {
		self.held = held;
		if let Some(matched) = &mut self.matched {
			matched.search.searched = false;
		}
		self.positions.remember(graph.state(requested.state).space, requested.value);
		if let Playback::Playing(active, route @ Some(_)) = &mut self.playback {
			*route = Self::selected_transition(graph, active, requested.state);
		}
		self.start_pending(graph, evaluation);

		if let Playback::Playing(active, route @ None) = &mut self.playback {
			*route = Self::selected_transition(graph, active, requested.state);
			self.start_pending(graph, evaluation);
		}
		self.redirect_blend(graph, requested.state, evaluation);
		self.apply_blend_position(graph, requested, evaluation);

		self.pose.begin_frame();
		// The part of the frame left once the playing motion reaches a wait point or a one-shot's end.
		let mut leftover = None;
		let matched = matches!(&self.playback, Playback::Playing(active, _) if is_matched(active.samples(graph)));
		let root_motion = match &mut self.playback {
			Playback::AwaitingInitial => {
				self.pose.write_rest_pose(&graph.bound().skeleton);
				RootMotionDelta::IDENTITY
			}
			// A matched state reaches no wait point and hands over nothing: routes from it start at once.
			Playback::Playing(..) if matched => self.advance_matched(graph, delta, evaluation),
			Playback::Playing(active, route) => {
				if evaluation.playing_ready(graph, active) {
					let samples = active.samples(graph);
					// A route waiting for a moment of the clip starts there, so the motion plays only up to it.
					let waited = route
						.as_ref()
						.and_then(|route| active.time_until(samples, graph.points(route.wait)))
						.map(|(time, _)| time)
						.filter(|time| *time <= delta);
					let played = match waited {
						Some(time) => {
							leftover = Some(delta - time);
							time
						}
						None => {
							leftover = active.leftover_after(samples, delta);
							delta
						}
					};
					self.pose.advance_active(active, samples, played, evaluation)
				} else {
					self.pose.hold_frame();
					RootMotionDelta::IDENTITY
				}
			}
			Playback::Transitioning(transition) => {
				// Both sides are checked, so one evaluation lists every clip either lacks.
				let source_ready = evaluation.playing_ready(graph, &transition.source);
				if evaluation.playing_ready(graph, &transition.destination) && source_ready {
					let root_motion = self.pose.advance_transition(transition, delta, evaluation);
					if transition.elapsed == transition.duration {
						let destination = transition.destination;
						self.playback = Playback::Playing(destination, None);
					}
					root_motion
				} else {
					self.pose.hold_frame();
					RootMotionDelta::IDENTITY
				}
			}
		};

		// Hand leftover frame time to the next state so routes trigger on time and one-shots don't repeat their last pose.
		let root_motion = match leftover {
			Some(leftover) => root_motion.then(self.hand_over(graph, delta, leftover, root_motion, requested, evaluation)),
			None => root_motion,
		};
		// Pose layers apply once, on the frame's last pose, before the global pose is built.
		if !matches!(self.playback, Playback::AwaitingInitial) {
			let bound = graph.bound();
			let layers = bound.layers().expect("rejected players never advance");
			// Aim and reach layers measure from where the entity stands once it applied this step's root motion.
			let entity = entity.map(|entity| {
				let mut transform = entity.transform.clone();
				if entity.takes_root_motion {
					let orientation = transform.get_orientation();
					let [x, y, z] = root_motion.translation.to_array();
					transform.set_position(transform.get_position() + orientation.rotate_vector(Vector::new(x, y, z)));
					transform.set_orientation(orientation.compose(root_motion.rotation));
				}
				transform
			});
			self.pose.write_visual_pose(&bound.skeleton, layers, layer_inputs, entity.as_ref());
			self.posed = (self.posed + 1).min(2);
		}

		// A matched state playing on its own kept its motion before it searched.
		if !matched {
			self.keep_motion(graph, root_motion, delta, evaluation);
		}
		self.last_delta = delta;
		self.root_motion = root_motion;
	}

	/// Rotates `held` by step root-motion yaw and updates or resets matched-state velocity prediction.
	fn keep_motion(
		&mut self,
		graph: &AnimationGraph,
		root_motion: RootMotionDelta,
		delta: MediaTime,
		evaluation: &Evaluation<'_, '_>,
	) {
		let motion = match &self.playback {
			Playback::Playing(motion, _) => Some(motion),
			Playback::Transitioning(transition) => Some(&transition.destination),
			Playback::AwaitingInitial => None,
		};
		let matched = motion.and_then(|motion| match &graph.state(motion.state).motion {
			StateMotion::Matched { database } => Some((motion.state, database)),
			_ => None,
		});
		let Some((state, database)) = matched else {
			if let Some(play) = &mut self.matched {
				play.prediction = None;
			}
			// Most animators hold no motion and play no matched state, and nothing turns for them.
			if self.held != HeldMotion::default() {
				self.held = self.held.turned(matched::yaw_of(root_motion.rotation));
			}
			return;
		};
		// One yaw turns both the held motion and the prediction.
		let yaw = matched::yaw_of(root_motion.rotation);
		self.held = self.held.turned(yaw);
		// Entering the state searched, which made room for the prediction.
		let play = self.matched.get_or_insert_default();
		play.prediction = match play.prediction {
			Some(prediction) if prediction.state == state => Some(prediction.stepped(yaw, delta, self.held.velocity)),
			_ => evaluation
				.pool
				.resident_database(database.resource_id())
				.map(|database| Prediction {
					state,
					velocity: matched::starting_velocity(root_motion, delta),
					damping: crate::animation::matching::search::damping(database.info.search.velocity_halflife),
				}),
		};
	}

	/// Advances a solo matched state, then searches for a better frame to inertialize into starting next step.
	fn advance_matched(
		&mut self,
		graph: &AnimationGraph,
		delta: MediaTime,
		evaluation: &mut Evaluation<'_, '_>,
	) -> RootMotionDelta {
		let Playback::Playing(active, _) = &mut self.playback else {
			unreachable!("only a playing matched state advances on its own");
		};
		if !evaluation.playing_ready(graph, active) {
			self.pose.hold_frame();
			self.keep_motion(graph, RootMotionDelta::IDENTITY, delta, evaluation);
			return RootMotionDelta::IDENTITY;
		}
		let samples = active.samples(graph);
		let root_motion = self.pose.advance_active(active, samples, delta, evaluation);
		let mut motion = *active;
		// The search reads the held motion and the prediction as this step leaves them.
		self.keep_motion(graph, root_motion, delta, evaluation);
		let entering = Entering::MidStep {
			root_motion,
			interval: delta,
		};
		if let Some(blend) = self.search_matched(graph, &mut motion, entering, true, evaluation) {
			self.pose.begin_switch(&motion, delta, blend, evaluation);
		}
		// The state keeps playing, with the route it selected.
		let Playback::Playing(active, _) = &mut self.playback else {
			unreachable!("a matched state's search keeps it playing");
		};
		*active = motion;
		root_motion
	}

	/// Searches `motion`'s database (respecting search interval and pickable bounds when `playing`), switching `motion` to the match and returning its blend duration.
	fn search_matched(
		&mut self,
		graph: &AnimationGraph,
		motion: &mut RuntimeMotion,
		entering: Entering,
		playing: bool,
		evaluation: &mut Evaluation<'_, '_>,
	) -> Option<MediaTime> {
		let StateMotion::Matched { database } = &graph.state(motion.state).motion else {
			return None;
		};
		let binding = motion.binding(graph);
		let database = evaluation
			.pool
			.resident_database(database.resource_id())
			.expect("a matched state's database is resident while it plays");
		let info = database.info;
		let playing = playing.then(|| {
			let clip = playing_clip(motion);
			Playing {
				clip,
				time: motion.phase * binding.clips[clip].duration,
			}
		});
		if let Some(Playing { clip, time }) = playing {
			let last_pickable = (info.clips[clip].pickable as f32 - 1.0) / info.search.sample_rate;
			// A looping clip wraps rather than running out of pickable frames.
			let past_pickable = info.clips[clip].looping.is_none() && time > last_pickable;
			if motion.since_search < info.search.interval && !past_pickable {
				return None;
			}
		}
		let nodes = match binding.nodes.as_ref().expect("a matched state's binding resolves its nodes") {
			Ok(nodes) => nodes,
			Err(error) => {
				self.rejection = Some(error.clone());
				return None;
			}
		};
		let (root_motion, interval, produced) = match entering {
			Entering::AtStepStart => (self.root_motion, self.last_delta, self.posed >= 2),
			Entering::MidStep { root_motion, interval } => (root_motion, interval, self.posed >= 1),
		};
		let held = match (playing, entering) {
			// Mid-step hand-over: rotate `held` by the yaw already played this step.
			(None, Entering::MidStep { root_motion, .. }) => self.held.turned(matched::yaw_of(root_motion.rotation)),
			// A state playing on its own kept its motion for this step before it searched.
			_ => self.held,
		};
		// Solo search uses stepped prediction; entering clears prediction so end-of-step seeds it from root motion.
		let play = self.matched.get_or_insert_default();
		let predicted = match playing {
			Some(_) => play
				.prediction
				.filter(|prediction| prediction.state == motion.state)
				.map(|prediction| prediction.velocity),
			None => {
				play.prediction = None;
				None
			}
		};
		let poses = QueryPoses {
			current: &self.pose.local_pose,
			previous: &self.pose.local_previous,
			root_motion,
			interval,
			produced,
		};
		let query = matched::matched_query(info, nodes, &graph.bound().skeleton, poses, held, predicted);
		// Entering needs every clip resident, so only a playing state's search skips any.
		let state = motion.state;
		let result = search(database, &query, playing, |candidate| {
			evaluation.resident(&info.clips[candidate].id, MissingClip::Database { state, clip: candidate })
		});
		play.search.record(&query, result);
		motion.since_search = 0.0;
		let found = result.found?;
		start_at_found(motion, &binding.clips, found, info.clips[found.clip].looping.is_some());
		Some(MediaTime::from_seconds_f32(info.search.blend))
	}

	/// Borrows the latest advance's pose and root motion.
	fn pose(&self) -> AnimationGraphPose<'_> {
		AnimationGraphPose {
			state: self.state(),
			local_pose: &self.pose.local_pose,
			global_pose: &self.pose.global_pose,
			root_motion: self.root_motion,
		}
	}

	/// Redirects an active blend along an `.anytime` route from the displayed pose/velocity; the old destination becomes the new source.
	// Rare: kept out of line so it does not weigh on the every-frame path.
	#[cold]
	#[inline(never)]
	fn redirect_blend(&mut self, graph: &AnimationGraph, requested: AnimationStateId, evaluation: &mut Evaluation<'_, '_>) {
		let Playback::Transitioning(transition) = &self.playback else {
			return;
		};
		// The on-screen velocity needs one blended frame and a non-zero frame time.
		if !transition.begun || self.last_delta == MediaTime::ZERO {
			return;
		}
		let Some(route) = graph.select_interruption(transition.destination.state, requested) else {
			return;
		};
		// A route that waits for a moment of its source starts once the blend settles and the source plays on its own.
		if !route.wait.is_empty() || !evaluation.motion_ready(route.target) {
			return;
		}
		let (target, duration, origin) = (route.target, route.duration, route.origin);
		let source = transition.destination;
		let destination = self.start_motion(graph, target, route.entry, Some(&source), Entering::AtStepStart, evaluation);
		// Carry over destination's latest sample as the new source's so next frame's root motion measures from it.
		self.pose.active_current.copy_from_slice(&self.pose.destination_current);
		self.blend_from_display(source, destination, duration, origin, evaluation);
		evaluation.prefetch_neighbors(graph, target);
	}

	/// Updates active blend weights in `requested`'s space, or starts an inertialized position blend if requested.
	fn apply_blend_position(
		&mut self,
		graph: &AnimationGraph,
		requested: AnimationRequest,
		evaluation: &mut Evaluation<'_, '_>,
	) {
		// Clip states and blends requested without a position keep their weights.
		if requested.value == BlendValue::Unset {
			return;
		}
		if requested.inertialization > MediaTime::ZERO
			&& self.blend_to_position(graph, requested, requested.inertialization, evaluation)
		{
			return;
		}
		let Some(space) = graph.state(requested.state).space else {
			return;
		};
		let follow = |runtime: &mut RuntimeMotion| {
			let state = graph.state(runtime.state);
			// A finished one-shot holds its last pose, which new weights would move.
			if state.space == Some(space) && !runtime.is_finished() {
				runtime.weights = state.motion.weights(requested.value, runtime.weights);
			}
		};
		match &mut self.playback {
			Playback::AwaitingInitial => {}
			Playback::Playing(active, _) => follow(active),
			Playback::Transitioning(transition) => {
				// Keep a position-blend's source frozen at its starting weights so root motion still ramps across the blend.
				if transition.origin != RouteOrigin::Position {
					follow(&mut transition.source);
				}
				follow(&mut transition.destination);
			}
		}
	}

	/// Starts a self-blend from current weights to `requested`'s weights from the displayed pose; returns true if started.
	// Rare: kept out of line so it does not weigh on the every-frame path.
	#[cold]
	#[inline(never)]
	fn blend_to_position(
		&mut self,
		graph: &AnimationGraph,
		requested: AnimationRequest,
		duration: MediaTime,
		evaluation: &mut Evaluation<'_, '_>,
	) -> bool {
		let Playback::Playing(active, _) = &self.playback else {
			return false;
		};
		// Applies to the active state or an unfinished one-shot in the same space, requiring non-zero `last_delta` for velocity.
		let space = graph.state(requested.state).space;
		let one_shot_of_space =
			active.playback == AnimationPlayback::Once && space.is_some() && graph.state(active.state).space == space;
		if (active.state != requested.state && !one_shot_of_space) || active.is_finished() || self.last_delta == MediaTime::ZERO
		{
			return false;
		}
		// Snap weights instead of blending if the blend would outlast a one-shot and freeze its end pose.
		if active.playback == AnimationPlayback::Once
			&& MediaTime::from_seconds_f32((1.0 - active.phase) * active.duration(active.samples(graph))) < duration
		{
			return false;
		}
		let weights = graph.state(active.state).motion.weights(requested.value, active.weights);
		// A held request asks for the weights already playing, which need no blend.
		if weights == active.weights {
			return false;
		}
		let source = *active;
		let mut destination = source;
		destination.weights = weights;
		// The playing motion's latest sample is already the active pose, which the source's root motion measures from.
		self.blend_from_display(source, destination, duration, RouteOrigin::Position, evaluation);
		true
	}

	/// Starts an inertialized blend from the displayed pose (`active_current` must hold `source`'s latest sample).
	// Rare: kept out of line so it does not weigh on the every-frame path.
	#[cold]
	#[inline(never)]
	fn blend_from_display(
		&mut self,
		source: RuntimeMotion,
		destination: RuntimeMotion,
		duration: MediaTime,
		origin: RouteOrigin,
		evaluation: &mut Evaluation<'_, '_>,
	) {
		let graph = evaluation.graph;
		if is_visual(source.samples(graph), destination.samples(graph)) {
			self.pose.begin_visual_blend(
				&destination,
				destination.samples(graph),
				self.last_delta,
				duration,
				evaluation,
			);
		} else {
			self.pose.sample_initial(&destination, evaluation, Sampled::Destination);
			self.pose.begin_from_display(self.last_delta, duration);
		}
		self.playback = Playback::Transitioning(ActiveTransition {
			source,
			destination,
			duration,
			elapsed: MediaTime::ZERO,
			begun: true,
			origin,
		});
	}

	/// Initializes `target`'s motion at its synced/authored entry point (or matched-search frame for matched states).
	fn start_motion(
		&mut self,
		graph: &AnimationGraph,
		target: AnimationStateId,
		entry: &[ClipPoint],
		source: Option<&RuntimeMotion>,
		entering: Entering,
		evaluation: &mut Evaluation<'_, '_>,
	) -> RuntimeMotion {
		let state = graph.state(target);
		let mut runtime = RuntimeMotion::new(target, &state.motion, self.positions.recall(state.space));
		if let Some(clip) = self.turns.take(&state.motion) {
			runtime.weights = BlendWeights::single(clip);
		}
		let samples = runtime.samples(graph);
		let synced = || {
			let position = source?.sync_position(source?.samples(graph))?;
			// The heaviest clip that places the position, the first named among equals.
			let candidates = entry
				.iter()
				.filter(|point| point.time == ClipTime::Synced)
				.filter_map(|point| Some((point.clip, runtime.synced_phase(samples, point.clip, position)?)));
			runtime.max_by_weight(candidates).map(|(_, phase)| phase)
		};
		let authored = || {
			let entry = runtime.points_of_heaviest(samples, entry).next().copied()?;
			runtime.phase_of(samples, entry)
		};
		if let Some(phase) = synced().or_else(authored) {
			runtime.set_phase(phase);
		}
		self.search_matched(graph, &mut runtime, entering, false, evaluation);
		runtime
	}

	/// Executes a wait-point or completion transition mid-frame, playing `leftover` of the target (defers if loading or zero-delta blend).
	fn hand_over(
		&mut self,
		graph: &AnimationGraph,
		delta: MediaTime,
		leftover: MediaTime,
		played: RootMotionDelta,
		requested: AnimationRequest,
		evaluation: &mut Evaluation<'_, '_>,
	) -> RootMotionDelta {
		let Playback::Playing(active, selected) = &self.playback else {
			return RootMotionDelta::IDENTITY;
		};
		let route = match selected {
			Some(selected) if selected.wait != RoutePoints::None => Some((
				selected.target,
				selected.duration,
				graph.points(selected.entry),
				selected.origin,
			)),
			_ => graph
				.select_transition(active.state, requested.state, true)
				.map(|route| (route.target, route.duration, route.entry, route.origin)),
		};
		let Some((target, blend, entry, origin)) = route else {
			return RootMotionDelta::IDENTITY;
		};
		if blend != MediaTime::ZERO && delta == MediaTime::ZERO {
			return RootMotionDelta::IDENTITY;
		}
		if !evaluation.motion_ready(target) {
			return RootMotionDelta::IDENTITY;
		}
		let source = *active;
		// A matched target searches from the pose the source reached at the hand-over moment.
		let entering = Entering::MidStep {
			root_motion: played,
			interval: delta - leftover,
		};
		let mut destination = self.start_motion(graph, target, entry, Some(&source), entering, evaluation);

		let samples = destination.samples(graph);
		let root_motion = if blend == MediaTime::ZERO {
			// Start from the motion's first frame so root motion covers only the leftover time.
			self.pose.sample(&destination, destination.phase, evaluation, Sampled::Active);
			self.pose.advance_active(&mut destination, samples, leftover, evaluation)
		} else if is_matched(samples) {
			self.pose
				.begin_visual_handover(&mut destination, samples, delta - leftover, leftover, blend, evaluation)
		} else {
			self.pose
				.begin_handover_blend(&source, &mut destination, delta, leftover, blend, evaluation)
		};
		// The target travels in the frame the entity has once it made the source's turn in this step.
		let root_motion = if self.pose.hands_over_turn(source.samples(graph)) {
			RootMotionDelta {
				translation: played.rotation.rotate_vector(root_motion.translation),
				rotation: root_motion.rotation,
			}
		} else {
			root_motion
		};

		self.playback = if blend != MediaTime::ZERO {
			Playback::Transitioning(ActiveTransition {
				source,
				destination,
				duration: blend,
				elapsed: leftover.min(blend),
				begun: true,
				origin,
			})
		} else {
			Playback::Playing(destination, None)
		};
		evaluation.prefetch_neighbors(graph, target);
		root_motion
	}

	/// Starts the initial state or pending immediate route once all target clips are resident.
	fn start_pending(&mut self, graph: &AnimationGraph, evaluation: &mut Evaluation<'_, '_>) {
		// The initial state cuts in with nothing to blend from.
		let (source, target, wait, entry, duration, origin) = match &self.playback {
			Playback::AwaitingInitial => (
				None,
				graph.initial_state(),
				RoutePoints::None,
				RoutePoints::None,
				MediaTime::ZERO,
				RouteOrigin::Initial,
			),
			Playback::Playing(active, Some(route)) => (
				Some(*active),
				route.target,
				route.wait,
				route.entry,
				route.duration,
				route.origin,
			),
			Playback::Playing(_, None) | Playback::Transitioning(_) => return,
		};
		// A waiting route still loads its clips, but starts when the source reaches its wait point.
		if !evaluation.motion_ready(target) || wait != RoutePoints::None {
			return;
		}
		let destination = self.start_motion(
			graph,
			target,
			graph.points(entry),
			source.as_ref(),
			Entering::AtStepStart,
			evaluation,
		);

		// A route of zero length cuts to its target, so only the target plays this frame.
		if duration > MediaTime::ZERO {
			let source = source.expect("only a playing motion selects a route");
			// A blend into or out of a matched state starts from the pose posted last, as shown.
			if is_visual(source.samples(graph), destination.samples(graph)) {
				self.blend_from_display(source, destination, duration, origin, evaluation);
			} else {
				self.pose.sample_initial(&destination, evaluation, Sampled::Destination);
				self.playback = Playback::Transitioning(ActiveTransition {
					source,
					destination,
					duration,
					elapsed: MediaTime::ZERO,
					begun: false,
					origin,
				});
			}
		} else {
			self.pose.sample_initial(&destination, evaluation, Sampled::Active);
			self.playback = Playback::Playing(destination, None);
		}
		evaluation.prefetch_neighbors(graph, target);
	}

	/// Selects the active route toward `requested`, picking the soonest fitted alternative for matching blend routes.
	fn playback_route<'graph>(
		graph: &'graph AnimationGraph,
		active: &RuntimeMotion,
		requested: AnimationStateId,
	) -> Option<SelectedRoute<'graph>> {
		let route = graph.select_transition(active.state, requested, active.is_finished())?;
		let RouteOrigin::State(source) = route.origin else {
			return Some(route);
		};
		// Inherited routes (e.g. interruptible completion) already had their waits cleared since they reference another state.
		if source != active.state.index {
			return Some(route);
		}
		let routes = &graph.states[source].transitions;
		if !routes.iter().find(|edge| edge.destination == requested)?.matching {
			return Some(route);
		}
		let samples = active.samples(graph);
		// A route fits a clip it names a point on that the clip reaches, like an event the clip has.
		let fits = |edge: &StateTransition, clip: usize| {
			edge.wait
				.iter()
				.any(|point| point.clip == clip && RuntimeMotion::reaches(samples, point))
		};
		routes
			.iter()
			.enumerate()
			.filter(|(_, edge)| edge.destination == requested && edge.matching)
			.filter(|(_, edge)| {
				active.weights.iter().all(|(clip, weight)| {
					weight <= 1.0e-3
						|| fits(edge, clip)
						|| !routes
							.iter()
							.filter(|other| other.matching && other.destination == requested)
							.any(|other| fits(other, clip))
				})
			})
			.filter_map(|(index, edge)| {
				let (time, _) = active.time_until(samples, &edge.wait)?;
				Some((index, edge, time))
			})
			.min_by_key(|(_, _, time)| time.as_ticks())
			.map(|(index, edge, _)| {
				let route = u32::try_from(index).expect("a state has fewer routes than `u32::MAX`");
				SelectedRoute {
					target: edge.target,
					duration: edge.duration,
					wait: &edge.wait,
					entry: &edge.entry,
					wait_points: RoutePoints::Wait {
						origin: RouteOrigin::State(source),
						route,
					},
					entry_points: if edge.entry.is_empty() {
						RoutePoints::None
					} else {
						RoutePoints::Entry {
							origin: RouteOrigin::State(source),
							route,
						}
					},
					origin: RouteOrigin::State(source),
				}
			})
	}

	/// Resolves the active clip toward the persistent state requested by client code.
	fn selected_transition(
		graph: &AnimationGraph,
		active: &RuntimeMotion,
		requested: AnimationStateId,
	) -> Option<PendingPlayerTransition> {
		Self::playback_route(graph, active, requested).map(|route| PendingPlayerTransition {
			requested,
			target: route.target,
			duration: route.duration,
			wait: route.wait_points,
			entry: route.entry_points,
			origin: route.origin,
		})
	}
}

/// Names which retained pose buffer a sample writes.
#[derive(Clone, Copy)]
enum Sampled {
	Active,
	Destination,
}

impl PlayerPose {
	/// Samples `motion` at its starting phase and seeds the matching `*_previous` buffer from it.
	fn sample_initial(&mut self, motion: &RuntimeMotion, evaluation: &mut Evaluation<'_, '_>, target: Sampled) {
		self.sample(motion, motion.phase, evaluation, target);
		match target {
			Sampled::Active => self.active_previous.copy_from_slice(&self.active_current),
			Sampled::Destination => self.destination_previous.copy_from_slice(&self.destination_current),
		}
	}
}

/// The `AnimationGraphPlayerError` enum reports invalid player inputs.
#[derive(Clone, Debug, Eq, PartialEq)]
pub enum AnimationGraphPlayerError {
	/// Choose a root-motion node that exists in the canonical skeleton.
	RootMotionNodeNotFound {
		/// The requested root-motion node name.
		name: String,
	},
	/// Choose a root-motion node name that is unique in the canonical skeleton.
	DuplicateRootMotionNodeName {
		/// The ambiguous root-motion node name.
		name: String,
	},
	/// Request a state created by the same graph as this player.
	StateFromDifferentGraph,
	/// Pass a nonnegative frame duration to [`AnimationGraphPlayer::advance`].
	NegativeDelta,
	/// Name pose layer mask nodes that exist in the canonical skeleton.
	LayerNodeNotFound {
		/// The requested node name.
		name: String,
	},
	/// Name pose layer mask nodes that are unique in the canonical skeleton.
	DuplicateLayerNodeName {
		/// The ambiguous node name.
		name: String,
	},
	/// List an aim or reach layer's nodes from base to tip, each a descendant of the one before it.
	ChainNodeNotDescendant {
		/// The node that doesn't descend from the one before it.
		name: String,
	},
	/// Name a node that exists in the canonical skeleton to pace a turn in place.
	TurnNodeNotFound {
		/// The requested node name.
		name: String,
	},
	/// Name a node that is unique in the canonical skeleton to pace a turn in place.
	DuplicateTurnNodeName {
		/// The ambiguous node name.
		name: String,
	},
	/// Update a pose layer created by the same graph as this player.
	LayerFromDifferentGraph,
	/// Pass a finite pose layer weight in `0.0..=1.0`.
	InvalidLayerWeight,
	/// Name motion database root and feature nodes that exist in the canonical skeleton.
	MatchNodeNotFound {
		/// The node name the database uses.
		name: String,
	},
	/// Name motion database root and feature nodes that are unique in the canonical skeleton.
	DuplicateMatchNodeName {
		/// The ambiguous node name.
		name: String,
	},
}

impl fmt::Display for AnimationGraphPlayerError {
	fn fmt(&self, formatter: &mut fmt::Formatter<'_>) -> fmt::Result {
		match self {
			Self::RootMotionNodeNotFound { name } => write!(
				formatter,
				"Animation root-motion node was not found. The most likely cause is that the canonical skeleton has no node named '{name}'."
			),
			Self::DuplicateRootMotionNodeName { name } => write!(
				formatter,
				"Animation root-motion node name is ambiguous. The most likely cause is that the canonical skeleton has more than one node named '{name}'."
			),
			Self::StateFromDifferentGraph => write!(
				formatter,
				"Animation state belongs to another graph. The most likely cause is passing a state ID from a different graph definition."
			),
			Self::NegativeDelta => write!(
				formatter,
				"Animation graph advance delta is negative. The most likely cause is passing a timeline offset instead of a frame duration."
			),
			Self::LayerNodeNotFound { name } => write!(
				formatter,
				"Pose layer mask node was not found. The most likely cause is that the canonical skeleton has no node named '{name}'."
			),
			Self::DuplicateLayerNodeName { name } => write!(
				formatter,
				"Pose layer mask node name is ambiguous. The most likely cause is that the canonical skeleton has more than one node named '{name}'."
			),
			Self::ChainNodeNotDescendant { name } => write!(
				formatter,
				"Aim or reach layer nodes are not a chain. The most likely cause is that '{name}' sits on another branch of the canonical skeleton than the node before it; list only nodes on one path from the base to the tip, each once, in `aim` or `reach`."
			),
			Self::TurnNodeNotFound { name } => write!(
				formatter,
				"Animation turn node was not found. The most likely cause is that the canonical skeleton has no node named '{name}'; name one of its nodes in `turning`."
			),
			Self::DuplicateTurnNodeName { name } => write!(
				formatter,
				"Animation turn node name is ambiguous. The most likely cause is that the canonical skeleton has more than one node named '{name}'; name a unique node in `turning`."
			),
			Self::LayerFromDifferentGraph => write!(
				formatter,
				"Animation pose layer belongs to another graph. The most likely cause is passing a layer ID from a different graph definition."
			),
			Self::InvalidLayerWeight => write!(
				formatter,
				"Animation pose layer weight is out of range. The most likely cause is passing a weight that is non-finite or outside `0.0..=1.0`."
			),
			Self::MatchNodeNotFound { name } => write!(
				formatter,
				"Motion database node was not found. The most likely cause is that the canonical skeleton has no node named '{name}'; bake the database from clips of the graph's skeleton, or rename its node."
			),
			Self::DuplicateMatchNodeName { name } => write!(
				formatter,
				"Motion database node name is ambiguous. The most likely cause is that the canonical skeleton has more than one node named '{name}'; name a unique node in the `.motion.bead` file."
			),
		}
	}
}

impl std::error::Error for AnimationGraphPlayerError {}

/// Resolves the stable root-motion name once so steady-state sampling retains a numeric node index.
fn resolve_root_motion_target(
	target: &Skeleton,
	root_motion: Option<RootMotionSettings<'_>>,
) -> Result<Option<RootMotionTarget>, AnimationGraphPlayerError> {
	let Some(settings) = root_motion else {
		return Ok(None);
	};
	let name = settings.node_name;
	let node = unique_node(target, name).map_err(|lookup| match lookup {
		NodeLookup::Missing => AnimationGraphPlayerError::RootMotionNodeNotFound { name: name.into() },
		NodeLookup::Duplicate => AnimationGraphPlayerError::DuplicateRootMotionNodeName { name: name.into() },
	})?;
	Ok(Some(RootMotionTarget {
		node,
		reference: target.nodes[node].rest_local,
		translation: settings.translation,
		rotation: settings.rotation,
	}))
}

#[cfg(test)]
mod tests;

mod pose;
mod sampling;

use sampling::*;
