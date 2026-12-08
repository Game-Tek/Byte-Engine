//! Per-skeleton graph playback, pose evaluation, and root-motion extraction.

#![expect(
	clippy::disallowed_types,
	reason = "Not given one owner yet; see \"Give the remaining shared state one owner\" in todo.md"
)]

use super::*;

mod binding;
pub(in super::super) use binding::GraphBinding;
use binding::{ClipBinding, GroundBinding, GroundPlacement, StateBinding, initial_clip};
mod look;
mod matched;
mod stream;

use look::LookChain;
pub use look::{LookChainSettings, LookTarget};
use matched::{HeldMotion, MatchedPlay, Prediction, QueryPoses};

use crate::animation::event::{FiredEvent, StepEvents, crossed_marks};

/// The `RuntimeMotion` struct plays one graph state, keeping a blend's clips in step through one shared phase.
///
/// A clip state is a motion with one sample. A blend state weighs its samples by the requested blend position, and
/// plays for their durations weighed the same way, so a mix of a short and a long cycle lasts in between.
///
/// Its clips are the graph's: [`Self::samples`] reads them from the graph's binding, which every player of the graph
/// shares, so a motion holds no reference and starting one touches no shared count.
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
	/// Seconds played since the motion started, or since its matched state's latest search, which the next search
	/// waits for. A blend into a matched state counts.
	since_search: f32,
	/// Whether the motion has advanced since it started, which decides whether an advance fires the events at the
	/// phase it starts from.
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

	/// Returns how long one cycle lasts: the clips' durations weighed by how much each plays. `samples` are
	/// [`Self::samples`], which callers look up once per frame and lend to every call.
	fn duration(&self, samples: &[ClipBinding]) -> f32 {
		if let [sample] = samples {
			return sample.duration;
		}
		self.weights
			.iter()
			.map(|(sample, weight)| samples[sample].duration * weight)
			.sum()
	}

	/// Returns the phase at which a state's clip reaches `point`, or `None` when a frame point names a clip without a
	/// frame rate, an event point a clip without the event, or the point is [`ClipTime::Synced`], which only
	/// [`Self::synced_phase`] places. An event point reaches its first occurrence; see [`Self::phases_of`] for all.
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

	/// Returns every phase at which a state's clip reaches `point`: each occurrence of an event point's event, or the
	/// one phase [`Self::phase_of`] gives.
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

	/// Returns whether playback of `point`'s clip can reach `point`: a clip reaches an event point only when it has the
	/// event, and no clip reaches a synced point, which only places an entry.
	fn reaches(samples: &[ClipBinding], point: &ClipPoint) -> bool {
		match point.time {
			ClipTime::Event(event) => samples[point.clip].events.iter().any(|mark| mark.event == event),
			ClipTime::Synced => false,
			ClipTime::Frame(_) | ClipTime::Seconds(_) => true,
		}
	}

	/// Returns the points that the named clip weighing the most among those that can reach their points reaches, the
	/// first named among equals, so a route that names points on several clips of a blend follows the clip that plays
	/// the most.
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

	/// Returns the named clip of `points` that weighs the most among those that can reach their points, the first named
	/// among equals.
	fn heaviest(&self, samples: &[ClipBinding], points: &[ClipPoint]) -> Option<usize> {
		points
			.iter()
			.filter(|point| Self::reaches(samples, point))
			.map(|point| point.clip)
			.reduce(|best, clip| {
				if self.weight_of(clip) > self.weight_of(best) {
					clip
				} else {
					best
				}
			})
	}

	/// Returns how much the clip at `clip` contributes, zero when it doesn't play.
	fn weight_of(&self, clip: usize) -> f32 {
		self.weights
			.iter()
			.find(|&(sample, _)| sample == clip)
			.map_or(0.0, |(_, weight)| weight)
	}

	/// Returns the clip that weighs the most, the first among equals, with its weight: the clip that fires the motion's
	/// events and places its sync position.
	fn leading_clip(&self) -> Option<(usize, f32)> {
		self.weights
			.iter()
			.reduce(|best, sample| if sample.1 > best.1 { sample } else { best })
	}

	/// Returns how long playback takes from now to reach the earliest of `points`, with that point, or `None` when it
	/// reaches none, like a one-shot already past them.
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

	/// Returns where playback stands between the events of its [leading clip](Self::leading_clip), which a route
	/// entering [in sync](/docs/reference/animation#sync) places its target at, or `None` when that clip has no events.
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
		Some(match (previous, next) {
			(Some((previous, start)), Some((next, end))) => SyncPosition::Between {
				previous: previous.event,
				next: next.event,
				fraction: if end > start {
					((self.phase - start) / (end - start)).clamp(0.0, 1.0)
				} else {
					0.0
				},
				since: (self.phase - start).max(0.0) * duration,
				until: (end - self.phase).max(0.0) * duration,
			},
			(Some((previous, start)), None) => SyncPosition::After {
				previous: previous.event,
				since: (self.phase - start).max(0.0) * duration,
			},
			(None, Some((next, end))) => SyncPosition::Before {
				next: next.event,
				until: (end - self.phase).max(0.0) * duration,
			},
			(None, None) => return None,
		})
	}

	/// Returns the phase at which clip `clip` of this motion stands where `position` says, or `None` when the clip has
	/// none of the position's events. See the [animation reference](/docs/reference/animation#sync) for the rules.
	fn synced_phase(&self, samples: &[ClipBinding], clip: usize, position: SyncPosition) -> Option<f32> {
		let marks = &samples[clip].events;
		let looping = self.playback == AnimationPlayback::Loop;
		let duration = self.duration(samples);
		let wrap = |phase: f32| {
			if looping {
				phase.rem_euclid(1.0)
			} else {
				phase.clamp(0.0, 1.0)
			}
		};
		let to_phase = |seconds: f32| if duration > 0.0 { seconds / duration } else { 0.0 };
		// The phase `seconds` after the first occurrence of `event`.
		let after = |event: AnimationEventId, seconds: f32| {
			let mark = marks.iter().find(|mark| mark.event == event)?;
			Some(wrap(mark.phase + to_phase(seconds)))
		};
		// The phase `seconds` before the first occurrence of `event`, or a one-shot's start when that is earlier.
		let before = |event: AnimationEventId, seconds: f32| {
			let mark = marks.iter().find(|mark| mark.event == event)?;
			Some(wrap(mark.phase - to_phase(seconds)))
		};
		match position {
			// A one-shot keeps as much of its lead-in as it can: its first `next` comes when the source's would.
			SyncPosition::Between {
				previous,
				next,
				since,
				until,
				..
			} if !looping => before(next, until).or_else(|| after(previous, since)),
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
					None => after(previous, since).or_else(|| before(next, until)),
				}
			}
			SyncPosition::After { previous, since } => after(previous, since),
			SyncPosition::Before { next, until } => before(next, until),
		}
	}

	fn is_finished(&self) -> bool {
		self.playback == AnimationPlayback::Once && self.phase >= 1.0
	}

	/// Returns the part of `delta` a one-shot motion leaves unused once it reaches its end, or `None` while it keeps
	/// playing.
	fn leftover_after(&self, samples: &[ClipBinding], delta: MediaTime) -> Option<MediaTime> {
		let duration = self.duration(samples);
		if self.playback != AnimationPlayback::Once || duration <= 0.0 {
			return None;
		}
		let remaining = f64::from((1.0 - self.phase) * duration);
		let delta = f64::from(delta.as_seconds_f32());
		(delta >= remaining).then(|| MediaTime::from_seconds_f64((delta - remaining).max(0.0)))
	}

	/// Records in `events`, weighed by `scale`, the events of the clip that weighs the most that the latest advance
	/// passed. `wraps` is what that advance returned and `first` whether it was the motion's first.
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

/// The `SyncPosition` enum says where a motion stands between its events, so a route can start its target at the same
/// place between the same events; see the [animation reference](/docs/reference/animation#sync).
#[derive(Clone, Copy, Debug, PartialEq)]
enum SyncPosition {
	/// A `fraction` of the way from `previous` to `next`, `since` seconds after the one and `until` seconds before the
	/// other.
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

/// Returns the transform that moves to `current` as `earlier` moves to `later`, so a velocity measured from it to
/// `current` is the one measured between the other two.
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

/// Resolves a state's resident clips against the canonical skeleton `target`, for [`AnimationGraph::bind`].
///
/// A matched state binds its database's clips, in the database's order, each with where its ground roots are, and its
/// database's nodes.
pub(super) fn bind_clips(motion: &StateMotion, pool: &AnimationPool, target: &Skeleton) -> StateBinding {
	let bind = |resource_id: &Arc<str>, looping: bool, ground: Option<GroundBinding>| {
		let resident = pool.resident(resource_id).expect("a started motion's clips must be resident");
		ClipBinding {
			resource_id: Arc::clone(resource_id),
			targets: TrackTargets::by_name(resident.packed, resident.skeleton, target),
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

/// Starts a matched motion at a found frame: it plays the frame's clip from the frame's time, looping when the
/// database loops the clip.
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
	motion.phase = motion.phase_of(samples, point).expect("a time in seconds always has a phase");
	motion.previous_phase = motion.phase;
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

/// The `MissingClip` enum names a clip an evaluation needed but the pool lacked by where its ID lives, so listing it
/// copies two indices instead of the ID.
///
/// The graph owns its states' clip IDs and the pool owns a resident database's. Neither changes while players
/// evaluate, and [`AnimationPool::settle`] resolves the list right after, so the indices still name the same clips.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(super) enum MissingClip {
	/// Clip `clip` of the state's motion. A matched state's only clip is its database.
	State { state: AnimationStateId, clip: usize },
	/// Clip `clip` of the database of the matched state `state`, which is resident.
	Database { state: AnimationStateId, clip: usize },
}

impl MissingClip {
	/// Returns the clip's resource ID, or `None` for a database clip whose database is no longer resident: settling
	/// an earlier clip can evict it, and the next evaluation lists the clip again once it is back.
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

/// The `Evaluation` struct lends a player what one evaluation needs besides its own state, so players on several
/// lanes can share one pool: the pool to read resident clips from, the list of clips the player needs but the pool
/// doesn't hold yet, and the evaluating thread's scratch poses.
///
/// The pool requests the listed clips once evaluation ends, with [`AnimationPool::request`].
struct Evaluation<'pool, 'local> {
	/// The graph the player plays, whose binding holds the clips its motions sample.
	graph: &'pool AnimationGraph,
	pool: &'pool AnimationPool,
	missing: &'local mut Vec<MissingClip>,
	scratch: &'local mut PoseScratch,
}

/// The `PoseScratch` struct holds the poses one evaluation fills and reads within a frame and no player keeps
/// between frames: a blend's per-clip samples and a hand-over's spans.
///
/// The [`AnimationPool`] owns one for each lane of the alley that advances its players, and lends each lane its own,
/// which that lane lends to each player it evaluates in turn, so the buffers last across steps. They only grow, and
/// each use takes as many transforms as its skeleton has nodes, so a lane that plays skeletons of several sizes refills
/// nothing.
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

	/// Returns whether every clip `state` plays is resident, listing the ones that aren't. A matched state also needs
	/// every clip its database names, which are known once the database is resident.
	fn motion_ready(&mut self, state: AnimationStateId) -> bool {
		let (graph, pool) = (self.graph, self.pool);
		let motion = &graph.state(state).motion;
		// Every clip is checked, so one call lists every clip that is missing.
		let missing = motion
			.clips()
			.iter()
			.enumerate()
			.filter(|(clip, entry)| !self.resident(entry.resource_id(), MissingClip::State { state, clip: *clip }))
			.count();
		if missing > 0 {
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
			.filter(|(clip, entry)| !self.resident(&entry.id, MissingClip::Database { state, clip: *clip }))
			.count() == 0
	}

	/// Returns whether a playing motion can play on, listing what it lacks: every clip of most states, but only the
	/// database and the playing clip of a matched state, whose searches skip the clips the pool lacks.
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

	/// Lists the clips of the states directly reachable from `state`, through its own routes and its space's, that
	/// aren't resident, without traversing the graph further.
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

/// Returns whether a blend between motions of these clips inertializes poses as shown, from the pose posted last into
/// the destination with its root motion removed: a blend into or out of a matched state, whose poses follow a ground
/// root instead.
fn is_visual(source: &[ClipBinding], destination: &[ClipBinding]) -> bool {
	is_matched(source) || is_matched(destination)
}

/// The `PendingPlayerTransition` struct holds a route the playing motion selected while its target loads or the motion
/// plays on to a wait point.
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

/// The `AnimationGraphPose` struct borrows the latest player pose and frame root motion.
///
/// Apply [`Self::root_motion`] to the owning object, then submit [`Self::global_pose`] to rendering during the
/// current tick. Both poses hold one transform per node of the graph's canonical skeleton, the skeleton of its initial
/// state's first clip, in that skeleton's node order.
pub struct AnimationGraphPose<'a> {
	/// Blendable local transforms with extracted root motion removed when configured.
	pub local_pose: &'a [LocalTransform],
	/// Renderer-facing global skeleton transforms, one affine matrix per node, as `UpdatePose` carries them.
	pub global_pose: &'a [AffineMatrix],
	/// This frame's root translation and rotation delta.
	pub root_motion: RootMotionDelta,
	/// The state playing after this advance, as [`AnimationGraphPlayer::state`] reports it. Use it to react to a route
	/// taken this frame, like taking over a turn clip's rotation, while still holding the pose.
	pub state: Option<AnimationStateId>,
}

/// The `AnimationGraphPlayer` struct retains local playback while the pool resolves all graph data asynchronously.
///
/// Create players with [`AnimationPool::create_player`]. Call [`AnimationPool::update`] once per tick, then either
/// call [`Self::advance`] with the client-selected state, or set each player's state with [`Self::request`] and
/// advance them all together with [`AnimationPool::advance_players`]. The initial clip supplies the canonical
/// skeleton used by every graph clip.
pub struct AnimationGraphPlayer {
	/// The ID of the graph the player plays. The player keeps no graph: whoever owns it, usually the animation
	/// system, lends it to every call that evaluates.
	graph: std::num::NonZeroU64,
	/// Retained until the initial clip supplies the canonical skeleton that resolves the node name.
	root_motion: Option<RootMotionSettings<'static>>,
	/// Retained like `root_motion`, until the canonical skeleton resolves the chain's nodes.
	look_chain: Option<LookChainSettings<'static>>,
	/// Where the look chain turns toward; see [`Self::set_look`].
	look_target: Option<LookTarget>,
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

/// Returns how many lanes advancing `players` players runs on, never more than `fast_lanes`, the hardware threads of
/// the machine's fastest cores, because the step waits for its slowest lane.
fn player_lanes(players: usize, fast_lanes: usize) -> usize {
	(players / PLAYERS_PER_LANE).clamp(1, fast_lanes)
}

impl AnimationPool {
	/// Creates a local player and queues the initial clip that supplies its canonical skeleton.
	///
	/// Continue calling [`Self::update`] once per tick, then pass this pool to
	/// [`AnimationGraphPlayer::advance`] so requested clips can load through the
	/// same asynchronous worker.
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
			look_chain: None,
			look_target: None,
			runtime: PlayerRuntime::Loading,
			requested: graph.initial_state().into(),
			held: HeldMotion::default(),
			missing: Vec::new(),
			stream: None,
		}
	}

	/// Advances every player by `delta` toward its latest [request](AnimationGraphPlayer::request), then requests
	/// the clips they found missing. Each player plays the one of `graphs` it was created with, which first binds the
	/// clips the pool made resident since the last advance.
	///
	/// Players only read the pool while they evaluate, so large crowds spread over `alley`'s lanes, each lane taking
	/// a balanced share of the players; small ones stay on the calling thread. Read each player's result with
	/// [`AnimationGraphPlayer::pose`] next. Returns the error of the first player rejected in this advance, such as a
	/// root motion node its canonical skeleton lacks, after advancing the others.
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
		// Loads, admissions, and reports change the pool, so they wait until no player reads it. Most steps have none,
		// so the players aren't visited again.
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

	/// Requests the clips `player`'s latest evaluation listed as missing in `graph`, the graph it plays, and returns its
	/// rejection the first time.
	fn settle(&mut self, player: &mut AnimationGraphPlayer, graph: &AnimationGraph) -> Option<AnimationGraphPlayerError> {
		for clip in player.missing.drain(..) {
			match clip {
				MissingClip::State { state, clip } => {
					self.request(graph.state(state).motion.clips()[clip].resource_id());
				}
				// A database clip's ID lives in the pool, which the request changes, so it is copied into the pool's
				// scratch ID first, which keeps its capacity across requests.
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
	/// Gives the player a look chain, which turns toward the target [`Self::set_look`] sets on top of the graph's pose.
	///
	/// Call it right after [`AnimationPool::create_player`]; the chain resolves against the canonical skeleton once
	/// the initial clip is resident, and a chain that does not resolve rejects the player.
	pub fn with_look_chain(mut self, settings: LookChainSettings<'static>) -> Self {
		self.look_chain = Some(settings);
		self
	}

	/// Points the look chain at `target`, in the entity's object space, or releases it with `None`.
	///
	/// The target holds until another replaces it, so set it when the view changes or every frame. A target's
	/// [`turned`](LookTarget::turned) applies to the next advance only.
	pub fn set_look(&mut self, target: Option<LookTarget>) {
		self.look_target = target;
	}

	/// Returns the currently playing destination state after the initial clip has loaded.
	pub fn state(&self) -> Option<AnimationStateId> {
		self.ready().and_then(ReadyAnimationGraphPlayer::state)
	}

	/// Returns the requested state whose route waits for the playing state to reach one of its wait points, like
	/// [`AnimationGraphTransitionBuilder::at_frame`].
	///
	/// Use it to hold game logic tied to the route, like a jump's lift-off, until the animation takes the route.
	/// Requesting another state cancels the wait.
	pub fn waiting_for(&self) -> Option<AnimationStateId> {
		self.ready().and_then(ReadyAnimationGraphPlayer::waiting_for)
	}

	/// Returns how long the playing state plays on before its route to `target` starts: zero for a route that does not
	/// wait, and the time to the nearest of its wait points for one that does, like
	/// [`AnimationGraphTransitionBuilder::at_frames`].
	///
	/// Use it to choose, among states that serve one purpose, the one whose route starts soonest, like a stop off
	/// either foot. Returns `None` when the playing state has no route to `target`, a one-shot has played past every
	/// wait point, the player is blending, or the initial clip has not loaded.
	pub fn time_until_route(&self, graph: &AnimationGraph, target: AnimationStateId) -> Option<MediaTime> {
		self.ready()?.time_until_route(self.lent(graph), target)
	}

	/// Replaces the state this player plays toward, which holds until the next request.
	///
	/// `requested` is a state ID, a blend state with its position from [`LinearStateId::at`] or
	/// [`PlanarStateId::at`], or a matched state with its motion from [`MatchedStateId::toward`]. An
	/// [inertialized](AnimationRequest::inertialized) request blends a playing blend state to a position that changes
	/// its weights; a request held after that blend changes nothing more. A matched state's velocity and facing hold
	/// until a request carries new ones, turning with the entity's root motion meanwhile.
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

	/// Returns the ID of the graph the player plays, so its owner can find the graph to lend it.
	pub(crate) const fn graph_id(&self) -> std::num::NonZeroU64 {
		self.graph
	}

	/// Returns the latest advance's pose, or [`None`] while the initial clip loads asynchronously.
	///
	/// Keep the renderable's existing pose until a pose arrives.
	pub fn pose(&self) -> Option<AnimationGraphPose<'_>> {
		self.ready().map(ReadyAnimationGraphPlayer::pose)
	}

	/// Requests `requested`, advances by `delta`, and returns the resulting pose, like [`Self::request`],
	/// [`AnimationPool::advance_players`] for this player alone, and [`Self::pose`]. `graph` first binds the clips the
	/// pool made resident since the last advance.
	///
	/// Returns [`None`] while the initial clip loads asynchronously. Keep the renderable's existing pose until a pose
	/// arrives. Returns the player's rejection, such as a root motion node its canonical skeleton lacks, in the advance
	/// that finds it.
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
		// The player reads the pool while it fills the scratch the pool owns, so the scratch leaves the pool meanwhile.
		// Taking it moves the slots' storage, which allocates nothing, and the first slot is the calling thread's.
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

	/// Starts playing once the initial clip is resident, then plays toward the latest request.
	///
	/// It only reads `pool`, listing the clips it needs but the pool lacks in [`Self::missing`], then writes a record
	/// to its stream when it has one. Returns whether the pool has work to settle for the player: clips to request, or
	/// a rejection to report.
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
				runtime.advance(graph, delta, self.requested, self.held, self.look_target, &mut evaluation);
				// A hand-over turned the held target with the entity, and it stays turned. The application's turn is applied
				// once; a held target does not keep turning the chain back.
				self.look_target = runtime.pose.look_target.map(|target| LookTarget { turned: 0.0, ..target });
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

	/// Leaves [`PlayerRuntime::Loading`] once the initial clip is resident: its skeleton becomes the canonical
	/// skeleton, which sizes the player's poses and resolves its root motion node.
	fn start(&mut self, graph: &AnimationGraph, pool: &AnimationPool) {
		// The initial state's first clip supplies the canonical skeleton, which the graph took once it was resident:
		// a matched state's is its database's first clip, known once the database is resident.
		if let Err(missing) = initial_clip(graph, pool) {
			self.missing.push(missing);
			return;
		}
		let skeleton = &graph.bound().skeleton;
		self.runtime = match PlayerPose::new(skeleton, self.root_motion, self.look_chain) {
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

/// The `ReadyAnimationGraphPlayer` struct retains playback after the initial clip supplies its skeleton.
///
/// It keeps no graph: the [`AnimationGraphPlayer`] that holds it lends its graph to every call, so players advancing
/// on several lanes never touch the graph's shared count.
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
	/// What the player keeps while it plays matched states. Boxed on the first search, so players that match nothing
	/// stay small.
	matched: Option<Box<MatchedPlay>>,
	/// How many poses the player has produced, up to two, which a query needs to measure node features.
	posed: u8,
	/// Why a matched state the player entered doesn't resolve against the canonical skeleton, which rejects the player.
	rejection: Option<AnimationGraphPlayerError>,
	pose: PlayerPose,
}

/// The `Playback` enum is the phase of a player's playback. It owns either one clip or both sides of a transition,
/// never both, and only a clip playing on its own holds a route it selected.
enum Playback {
	/// The initial state's clips load; the state cuts in once they are resident.
	AwaitingInitial,
	/// One motion plays on its own, with the route it selected toward the requested state while that route's target
	/// loads or the motion plays on to the route's wait point.
	Playing(RuntimeMotion, Option<PendingPlayerTransition>),
	/// A blend from a source to a destination motion, which selects routes again once it completes.
	Transitioning(ActiveTransition),
}

/// The `PlayerPose` struct retains sampling buffers independently of playback transitions.
///
/// It keeps no skeleton: its buffers follow the canonical skeleton of the graph that lends it to every call, through
/// [`AnimationGraph::bound`].
struct PlayerPose {
	root_motion: Option<RootMotionTarget>,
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
	/// The look chain, where it turns toward this frame, and the frame's duration it eases over.
	look: Option<LookChain>,
	look_target: Option<LookTarget>,
	frame_delta: MediaTime,
	/// The local pose with the look chain turned, which the global pose is built from; `local_pose` stays the
	/// graph's own pose, which later blends measure from.
	looked_pose: Vec<LocalTransform>,
	/// Whether the inertializer carries a matched state's switch to a found frame, which the playing motion settles
	/// into while it plays on its own.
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

	/// Reconciles playback toward `requested`, advances ready clips, and borrows the resulting pose.
	///
	/// Call [`AnimationPool::update`] once before advancing any players for the
	/// current tick. While a selected target loads, the player retains the source
	/// clip and the next request can cancel or retarget that pending route. Next,
	/// apply [`AnimationGraphPose::root_motion`] to the owning object and submit
	/// [`AnimationGraphPose::global_pose`] to the rendering system.
	fn advance(
		&mut self,
		graph: &AnimationGraph,
		delta: MediaTime,
		requested: AnimationRequest,
		held: HeldMotion,
		look: Option<LookTarget>,
		evaluation: &mut Evaluation<'_, '_>,
	) {
		self.pose.look_target = look;
		self.pose.frame_delta = delta;
		self.held = held;
		if let Some(matched) = &mut self.matched {
			matched.search.searched = false;
		}
		self.positions.remember(graph.state(requested.state).space, requested.value);
		self.refresh_pending_transition(graph, requested.state);
		self.start_pending(graph, evaluation);

		if let Playback::Playing(active, route) = &mut self.playback
			&& route.is_none()
		{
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
						// Move the destination into sole ownership only when the transition completes.
						let Playback::Transitioning(transition) =
							std::mem::replace(&mut self.playback, Playback::AwaitingInitial)
						else {
							unreachable!("Only a transition can complete playback blending");
						};
						self.playback = Playback::Playing(transition.destination, None);
					}
					root_motion
				} else {
					self.pose.hold_frame();
					RootMotionDelta::IDENTITY
				}
			}
		};

		// A motion that reaches a wait point or a one-shot's end hands the rest of the frame to the next state, so
		// the route starts exactly there and a one-shot's last pose is never shown twice.
		let root_motion = match leftover {
			Some(leftover) => root_motion.then(self.hand_over(graph, delta, leftover, root_motion, requested, evaluation)),
			None => root_motion,
		};
		// The look chain turns once, on the frame's last pose, after any hand-over turned the entity under it.
		if !matches!(self.playback, Playback::AwaitingInitial) {
			self.pose.write_visual_pose(&graph.bound().skeleton);
			self.posed = (self.posed + 1).min(2);
		}

		// A matched state playing on its own kept its motion before it searched.
		if !matched {
			self.keep_motion(graph, root_motion, delta, evaluation);
		}
		self.last_delta = delta;
		self.root_motion = root_motion;
	}

	/// Turns the held motion by the step's root motion, so it keeps its direction in the world, and keeps the predicted
	/// velocity of the matched state the step played, on its own or as a blend's destination: the step that entered
	/// it sets it from the step's root motion, and later steps move it toward the held velocity. Any other step drops
	/// it.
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

	/// Plays a matched state on its own: advances its clip, then searches, and switches to a found frame from the end
	/// of the step.
	///
	/// The step's pose and root motion are the playing clip's; a found frame plays from the next step, inertialized
	/// from the pose this step posts.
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

	/// Searches the database of the matched state `motion` plays, measuring the latest poses as `entering` says, and
	/// starts `motion` at the frame it finds. Returns how long the switch to that frame blends.
	///
	/// While the state plays on its own (`playing`), it searches only once the search interval elapsed or the clip
	/// passed its last pickable frame, the playing frame sets the bar, and clips the pool lacks are no candidates. A
	/// database whose nodes don't resolve against the canonical skeleton rejects the player.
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
		let binding = graph.bound().state(motion.state.index);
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
			// A hand-over enters mid-step, once the entity has moved by the part of the step played, which the held
			// motion turns with.
			(None, Entering::MidStep { root_motion, .. }) => self.held.turned(matched::yaw_of(root_motion.rotation)),
			// A state playing on its own kept its motion for this step before it searched.
			_ => self.held,
		};
		// A playing state's search starts from the prediction as this step leaves it; entering starts from the poses'
		// velocity, and the step's end sets the prediction anew.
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

	/// Redirects a blend in progress toward the requested state along an `.anytime` route.
	///
	/// The new blend starts from the pose on screen, with its velocity, so nothing pops. The interrupted blend's
	/// destination keeps playing as the new source, which carries root motion while the new destination fades in.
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
		// A copy, since starting the motion borrows the player.
		let source = transition.destination;
		let destination = self.start_motion(graph, target, route.entry, Some(&source), Entering::AtStepStart, evaluation);
		let Playback::Transitioning(transition) = std::mem::replace(&mut self.playback, Playback::AwaitingInitial) else {
			unreachable!("only a blend in progress can be redirected");
		};
		// The interrupted blend's destination becomes the source, so its latest sample becomes the source's, which
		// its root motion measures from; otherwise the next frame would measure from the old source's pose.
		self.pose.active_current.copy_from_slice(&self.pose.destination_current);
		self.blend_from_display(transition.destination, destination, duration, origin, evaluation);
		evaluation.prefetch_neighbors(graph, target);
	}

	/// Moves every blend of the requested state's space, wherever it plays, to the requested blend position.
	///
	/// A request that asks to be [inertialized](AnimationRequest::inertialized) blends a playing blend state to its
	/// new position from the pose on screen instead. A blend played once follows the position like a loop until it
	/// finishes; the application holds a stop's direction by requesting it without a position.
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
				// A blend to a new position keeps its source at the weights it left, so the plain requests that follow
				// the inertialized one move only where it is heading and the root motion still ramps across the blend.
				if transition.origin != RouteOrigin::Position {
					follow(&mut transition.source);
				}
				follow(&mut transition.destination);
			}
		}
	}

	/// Turns the playing blend state into a blend from itself at its current weights to itself at the requested
	/// position, starting from the pose on screen so the pose does not pop. Returns whether it started one.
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
		// The playing state itself, or a one-shot blend of the requested state's space, such as a start on the way to
		// the walk. The on-screen velocity needs a non-zero frame time, and a finished one-shot holds its last pose.
		let space = graph.state(requested.state).space;
		let one_shot_of_space =
			active.playback == AnimationPlayback::Once && space.is_some() && graph.state(active.state).space == space;
		if (active.state != requested.state && !one_shot_of_space) || active.is_finished() || self.last_delta == MediaTime::ZERO
		{
			return false;
		}
		// A one-shot's end is only noticed once it plays on its own, so a blend that outlasts the clip would hold its
		// last pose until the blend ends. With less than the blend's duration left, the weights move at once instead.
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
		let mut destination = *active;
		destination.weights = weights;
		// The blend drops the route the motion selected; once the blend completes, the motion selects one again.
		let Playback::Playing(source, _) = std::mem::replace(&mut self.playback, Playback::AwaitingInitial) else {
			unreachable!("the playing motion was checked above");
		};
		// The playing motion's latest sample is already the active pose, which the source's root motion measures from.
		self.blend_from_display(source, destination, duration, RouteOrigin::Position, evaluation);
		true
	}

	/// Blends from `source` to `destination` over `duration`, starting from the pose on screen and its velocity.
	///
	/// The active pose must hold `source`'s latest sample.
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
			self.pose
				.sample(&destination, destination.phase, evaluation, Sampled::Destination);
			self.pose.destination_previous.copy_from_slice(&self.pose.destination_current);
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

	/// Starts the motion of `target`, a blend at its space's position or a round robin at its next clip, at the `entry`
	/// point of its heaviest named clip or at its beginning. Synced entry points place it where `source`, the motion the
	/// route leaves, stands between its events, before any other point. A matched state starts at the frame its search
	/// finds, measuring the latest poses as `entering` says.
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
			entry
				.iter()
				.filter(|point| point.time == ClipTime::Synced)
				.filter_map(|point| Some((point.clip, runtime.synced_phase(samples, point.clip, position)?)))
				.reduce(|best, candidate| {
					if runtime.weight_of(candidate.0) > runtime.weight_of(best.0) {
						candidate
					} else {
						best
					}
				})
				.map(|(_, phase)| phase)
		};
		let authored = || {
			let entry = runtime.points_of_heaviest(samples, entry).next().copied()?;
			runtime.phase_of(samples, entry)
		};
		if let Some(phase) = synced().or_else(authored) {
			runtime.phase = phase;
			runtime.previous_phase = phase;
		}
		self.search_matched(graph, &mut runtime, entering, false, evaluation);
		runtime
	}

	/// Takes the route the playing motion reached this frame, a waiting route at its wait point or a finished
	/// one-shot's completion, and plays `leftover` of the next state within the same frame.
	///
	/// A zero-length route cuts to the new clip; otherwise the frame begins inertializing from the motion's last
	/// pose. A clip still loading, or a zero-time frame that gives no velocities, starts on the next advance instead.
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

		let root_motion = if blend == MediaTime::ZERO {
			let samples = destination.samples(graph);
			// Start from the motion's first frame so root motion covers only the leftover time.
			self.pose.sample(&destination, destination.phase, evaluation, Sampled::Active);
			self.pose.advance_active(&mut destination, samples, leftover, evaluation)
		} else if is_matched(destination.samples(graph)) {
			let samples = destination.samples(graph);
			self.pose
				.begin_visual_handover(&mut destination, samples, delta - leftover, leftover, blend, evaluation)
		} else {
			self.pose
				.begin_handover_blend(&source, &mut destination, delta, leftover, blend, evaluation)
		};
		// A one-shot that turned the body in its pose hands the turn to the entity at the hand-over moment, so what
		// the next state plays after it is in the turned frame.
		let root_motion = match origin {
			RouteOrigin::Completion(state) if graph.states[state].completion_turn != 0.0 => {
				let turn = graph.states[state].completion_turn;
				self.pose.turn_entity(turn);
				let rotation = yaw_rotation(turn);
				RootMotionDelta {
					translation: rotation.rotate_vector(root_motion.translation),
					rotation: root_motion.rotation.compose(rotation),
				}
			}
			_ => root_motion,
		};

		self.playback = match std::mem::replace(&mut self.playback, Playback::AwaitingInitial) {
			Playback::Playing(source, _) if blend != MediaTime::ZERO => Playback::Transitioning(ActiveTransition {
				source,
				destination,
				duration: blend,
				elapsed: leftover.min(blend),
				begun: true,
				origin,
			}),
			_ => Playback::Playing(destination, None),
		};
		evaluation.prefetch_neighbors(graph, target);
		root_motion
	}

	/// Starts the initial state, or the playing motion's selected route, once all of the target's clips are resident,
	/// preserving playback while they load.
	fn start_pending(&mut self, graph: &AnimationGraph, evaluation: &mut Evaluation<'_, '_>) {
		// The initial state cuts in with nothing to blend from.
		let (target, wait, entry, duration, origin) = match &self.playback {
			Playback::AwaitingInitial => (
				graph.initial_state(),
				RoutePoints::None,
				RoutePoints::None,
				MediaTime::ZERO,
				RouteOrigin::Initial,
			),
			Playback::Playing(_, Some(route)) => (route.target, route.wait, route.entry, route.duration, route.origin),
			Playback::Playing(_, None) | Playback::Transitioning(_) => return,
		};
		// A waiting route still loads its clips, but starts when the source reaches its wait point.
		if !evaluation.motion_ready(target) || wait != RoutePoints::None {
			return;
		}
		let source = match &self.playback {
			Playback::Playing(active, _) => Some(*active),
			_ => None,
		};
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
			let Playback::Playing(source, _) = std::mem::replace(&mut self.playback, Playback::AwaitingInitial) else {
				unreachable!("only a playing motion selects a route");
			};
			// A blend into or out of a matched state starts from the pose posted last, as shown.
			if is_visual(source.samples(graph), destination.samples(graph)) {
				self.blend_from_display(source, destination, duration, origin, evaluation);
			} else {
				self.pose
					.sample(&destination, destination.phase, evaluation, Sampled::Destination);
				self.pose.destination_previous.copy_from_slice(&self.pose.destination_current);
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
			self.pose.sample(&destination, destination.phase, evaluation, Sampled::Active);
			self.pose.active_previous.copy_from_slice(&self.pose.active_current);
			self.playback = Playback::Playing(destination, None);
		}
		evaluation.prefetch_neighbors(graph, target);
	}

	/// Cancels or retargets a loading state when its source's selected edge changes.
	fn refresh_pending_transition(&mut self, graph: &AnimationGraph, requested: AnimationStateId) {
		if let Playback::Playing(active, route) = &mut self.playback
			&& route.is_some()
		{
			*route = Self::selected_transition(graph, active, requested);
		}
	}

	/// Resolves fitted alternatives using the playing blend's retained weights and phase, keeping clip choices inside
	/// the graph. Ordinary routes keep their authored ordering and state routes still precede space routes.
	fn playback_route<'graph>(
		graph: &'graph AnimationGraph,
		active: &RuntimeMotion,
		requested: AnimationStateId,
	) -> Option<SelectedRoute<'graph>> {
		let route = graph.select_transition(active.state, requested, active.is_finished())?;
		let RouteOrigin::State(source) = route.origin else {
			return Some(route);
		};
		// A route of another state, like an interruptible one-shot's completion route, keeps the waits
		// `select_transition` cleared: its frames name moments of a state that is not playing.
		if source != active.state.index {
			return Some(route);
		}
		let routes = &graph.states[source].transitions;
		let first = routes.iter().find(|edge| edge.destination == requested)?;
		if !first.matching {
			return Some(route);
		}
		routes
			.iter()
			.enumerate()
			.filter(|(_, edge)| edge.destination == requested && edge.matching)
			.filter(|(_, edge)| {
				let samples = active.samples(graph);
				// A route fits a clip it names a point on that the clip reaches, like an event the clip has.
				let fits = |route: &StateTransition, clip: usize| {
					route
						.wait
						.iter()
						.any(|point| point.clip == clip && RuntimeMotion::reaches(samples, point))
				};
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
				let (time, _) = active.time_until(active.samples(graph), &edge.wait)?;
				Some((index, time))
			})
			.min_by_key(|(_, time)| time.as_ticks())
			.map(|(index, _)| {
				let edge = &routes[index];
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
	/// Name look chain and body nodes that exist in the canonical skeleton.
	LookChainNodeNotFound {
		/// The requested node name.
		name: String,
	},
	/// Name look chain and body nodes that are unique in the canonical skeleton.
	DuplicateLookChainNodeName {
		/// The ambiguous node name.
		name: String,
	},
	/// List the look chain's nodes from its base to its end, each a descendant of the one before.
	LookChainNodeNotDescendant {
		/// The node that does not descend from the one listed before it.
		name: String,
	},
	/// Give the look chain positive shares, limits within their range, and a positive response.
	LookChainSettingOutOfRange {
		/// The setting that is out of range.
		setting: &'static str,
	},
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
			Self::LookChainNodeNotFound { name } => write!(
				formatter,
				"Look chain node was not found. The most likely cause is that the canonical skeleton has no node named '{name}'."
			),
			Self::DuplicateLookChainNodeName { name } => write!(
				formatter,
				"Look chain node name is ambiguous. The most likely cause is that the canonical skeleton has more than one node named '{name}'."
			),
			Self::LookChainNodeNotDescendant { name } => write!(
				formatter,
				"Look chain node '{name}' does not descend from the node before it. The most likely cause is listing the chain out of order; list it from its base to its end."
			),
			Self::LookChainSettingOutOfRange { setting } => write!(
				formatter,
				"Look chain setting '{setting}' is out of range. The most likely cause is a share or response that is not positive, a yaw limit above π, or a pitch limit above π/2."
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

mod sampling;
mod pose;

pub(super) use sampling::*;
