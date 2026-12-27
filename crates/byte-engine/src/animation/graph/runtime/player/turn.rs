//! One-shots that turn the body in place: how far each clip has turned at any moment, and how that turn moves from
//! the pose to the entity while the clip plays.

use super::*;
use crate::animation::math::{animated_yaw, model_rotation, wrap_angle};

/// How many times a second a [`TurnPath`] measures its clip. Clips are keyed at 30 frames per second, so it follows
/// every key.
const TURN_SAMPLE_RATE: f32 = 30.0;

/// The `TurnPath` struct keeps how far a turning one-shot's clip has turned the body at each moment, so the entity can
/// take the turn over while the clip plays instead of all at once when it ends.
pub(in super::super::super) struct TurnPath {
	/// Radians about +Y at evenly spaced phases, from 0 at the clip's start to the route's turn at its end.
	yaws: Box<[f32]>,
}

impl TurnPath {
	/// Measures how `clip` yaws `node` of `skeleton` from its first pose, and spreads what is missing from `turn`
	/// evenly over the clip, so the path always ends at `turn`.
	pub(super) fn new(clip: PackedAnimation<'_>, targets: &TrackTargets, skeleton: &Skeleton, node: u32, turn: f32) -> Self {
		let steps = (clip.duration() * TURN_SAMPLE_RATE).ceil().max(1.0) as usize;
		let mut pose: Vec<LocalTransform> = skeleton.nodes.iter().map(|node| node.rest_local).collect();
		let mut start = None;
		let mut previous = 0.0;
		let mut yaws: Box<[f32]> = (0..=steps)
			.map(|step| {
				clip.sample_pose(step as f32 / steps as f32 * clip.duration(), targets, &mut pose);
				let rotation = model_rotation(skeleton, |node| pose[node].rotation, Some(node));
				let yaw = animated_yaw(rotation, *start.get_or_insert(rotation));
				// Each step continues the last one, so a turn past half a circle keeps growing instead of wrapping.
				previous += wrap_angle(yaw - previous);
				previous
			})
			.collect();
		let missing = turn - previous;
		for (step, yaw) in yaws.iter_mut().enumerate() {
			*yaw += missing * step as f32 / steps as f32;
		}
		Self { yaws }
	}

	/// Returns how far the clip has turned at `phase`, in radians about +Y.
	pub(super) fn at(&self, phase: f32) -> f32 {
		let last = self.yaws.len() - 1;
		let position = phase.clamp(0.0, 1.0) * last as f32;
		let step = (position as usize).min(last - 1);
		let (from, to) = (self.yaws[step], self.yaws[step + 1]);
		from + (to - from) * (position - step as f32)
	}
}

/// The `TurnedBody` struct pairs a clip's turn with the node that carries the body, so sampling the clip can take out
/// the turn the entity has made.
#[derive(Clone, Copy)]
pub(super) struct TurnedBody<'a> {
	pub(super) path: &'a TurnPath,
	pub(super) skeleton: &'a Skeleton,
	pub(super) node: u32,
}

impl TurnedBody<'_> {
	/// Turns the body of `pose`, the clip's pose at `phase`, back by the clip's turn there.
	///
	/// The body turns about its own node, which keeps its translation for root motion to measure.
	pub(super) fn turn_back(self, phase: f32, pose: &mut [LocalTransform]) {
		let back = yaw_rotation(-self.path.at(phase));
		let parent = model_rotation(
			self.skeleton,
			|node| pose[node].rotation,
			self.skeleton.nodes[self.node as usize].parent,
		);
		let body = &mut pose[self.node as usize];
		body.rotation = parent.inverse().compose(back).compose(parent).compose(body.rotation);
	}
}

/// Returns `delta`, the travel of a turning motion's clips, as the entity makes it while it takes over the turn since
/// the motion's previous phase.
///
/// The clips travel in the frame the entity had before the turn, so the travel turns back by what the entity has
/// already turned. The entity turns about its origin and the body about `pivot`, where the pose shows its node; the
/// entity's travel makes up the difference.
pub(super) fn turned_delta(
	delta: RootMotionDelta,
	motion: &RuntimeMotion,
	samples: &[ClipBinding],
	pivot: math::Vector<ParentSpace>,
) -> RootMotionDelta {
	let at = |phase: f32| -> f32 {
		let clips = motion.weights.iter();
		clips
			.filter_map(|(clip, weight)| Some(samples[clip].turn.as_ref()?.at(phase) * weight))
			.sum()
	};
	let before = at(motion.previous_phase);
	let turn = yaw_rotation(at(motion.phase) - before);
	RootMotionDelta {
		translation: yaw_rotation(-before).rotate_vector(delta.translation) + pivot - turn.rotate_vector(pivot),
		rotation: turn.compose(delta.rotation),
	}
}
