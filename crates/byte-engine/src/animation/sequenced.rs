//! Sequenced poses: a clip played at a time someone else owns, over an animator's graph, such as a cutscene's bow on
//! a character that keeps its gameplay graph.
//!
//! See [sequenced poses](/docs/reference/animation/animators#sequenced-poses).

use std::borrow::Cow;

use math::AffineMatrix;
use resource_management::resources::geometry::skeleton::{LocalTransform, Skeleton};

use crate::{
	animation::{blend::blend_local_poses, graph::AnimationPool, packed::TrackTargets, skeletal::write_global_pose},
	core::factory::CreateMessage,
	core::messaging::{message_bus::MessageScope, publisher::Publisher, targeted_message::TargetedMessagePublisher},
};

/// The `AnimationSequence` enum plays one clip at a time the sender owns over an animator's graph, so a sequence can
/// pose a character without a graph state for every cutscene clip.
///
/// Send it to the animator's entity with `world.set(message).on(handle)`: [`Self::Play`] when a clip starts posing the
/// animator, [`Self::At`] at every later change of time or weight, and [`Self::Release`] to hand the pose back. Only
/// `Play` carries the clip's ID, so a sequence posing every step allocates nothing. Sequence players send it for their
/// `animation` tracks.
#[derive(Clone, Debug, PartialEq)]
pub enum AnimationSequence {
	/// Poses the animator with `clip`, a clip of its skeleton by resource ID, sampled at `time` seconds and weighing
	/// `weight`, from 0 for the graph's pose alone through 1 for the clip's alone. The animator clamps the weight to
	/// that range.
	Play {
		clip: Cow<'static, str>,
		time: f32,
		weight: f32,
	},
	/// Moves the clip the last [`Self::Play`] sent to `time` seconds and `weight`. An animator no clip poses ignores
	/// it.
	At { time: f32, weight: f32 },
	/// Hands the animator back to its graph.
	Release,
}

impl Publisher<CreateMessage<AnimationSequence>> for MessageScope {
	fn publish(&self, message: CreateMessage<AnimationSequence>) {
		use crate::core::messaging::channel::Channel as _;
		self.channel().send(message);
	}
}

impl TargetedMessagePublisher<AnimationSequence> for MessageScope {
	type Message = CreateMessage<AnimationSequence>;
}

/// The `SequencedPose` struct is one animator's sequenced clip and the scratch its pose blends in, kept across steps
/// so posing allocates nothing once warm.
pub(crate) struct SequencedPose {
	/// The clip's resource ID, replaced only when another clip plays.
	clip: String,
	time: f32,
	pub(crate) weight: f32,
	/// The clip's tracks mapped onto the canonical skeleton of the graph named, built when the clip first samples.
	targets: Option<(std::num::NonZeroU64, TrackTargets)>,
	clip_pose: Vec<LocalTransform>,
	pub(crate) blended: Vec<LocalTransform>,
	pub(crate) global: Vec<AffineMatrix>,
}

impl SequencedPose {
	/// Starts posing with the clip of an [`AnimationSequence::Play`] at `time` and `weight`.
	pub(crate) fn new(clip: &str, time: f32, weight: f32) -> Self {
		Self {
			clip: clip.to_string(),
			time,
			weight: sanitize_weight(weight),
			targets: None,
			clip_pose: Vec::new(),
			blended: Vec::new(),
			global: Vec::new(),
		}
	}

	/// Takes a later [`AnimationSequence::Play`]'s clip; another clip maps its tracks again when it first samples.
	pub(crate) fn play(&mut self, clip: &str) {
		if self.clip != clip {
			self.clip.clear();
			self.clip.push_str(clip);
			self.targets = None;
		}
	}

	/// Moves the clip to `time` seconds and `weight`, clamped to 0 through 1.
	pub(crate) fn at(&mut self, time: f32, weight: f32) {
		(self.time, self.weight) = (time, sanitize_weight(weight));
	}

	/// Blends the sequenced clip over `graph_pose`, the graph's local pose for `skeleton`, into [`Self::global`].
	///
	/// Returns `false` while the clip isn't resident, after asking `pool` for it, so the caller posts the graph's pose
	/// unchanged until it is.
	pub(crate) fn pose(
		&mut self,
		pool: &mut AnimationPool,
		graph: std::num::NonZeroU64,
		skeleton: &Skeleton,
		graph_pose: &[LocalTransform],
	) -> bool {
		let Some(resident) = pool.resident(&self.clip) else {
			pool.request(&self.clip);
			return false;
		};
		// The mapping depends on the clip and the graph's skeleton; another clip clears it, another graph maps again.
		if self.targets.as_ref().is_none_or(|(mapped_graph, _)| *mapped_graph != graph) {
			self.targets = Some((graph, TrackTargets::by_name(resident.packed, resident.skeleton, skeleton)));
		}
		let (_, targets) = self.targets.as_ref().expect("the mapping was just built");

		let nodes = skeleton.nodes.len();
		self.clip_pose.resize(nodes, LocalTransform::identity());
		self.blended.resize(nodes, LocalTransform::identity());
		let duration = resident.packed.duration();
		let time = if duration.is_finite() && duration > 0.0 && self.time.is_finite() {
			self.time.clamp(0.0, duration)
		} else {
			0.0
		};
		resident.packed.sample_pose(time, targets, &mut self.clip_pose);

		let weight = sanitize_weight(self.weight);
		if weight >= 1.0 || graph_pose.len() != nodes {
			self.blended.copy_from_slice(&self.clip_pose);
		} else {
			blend_local_poses(&[graph_pose, &self.clip_pose], &[1.0 - weight, weight], &mut self.blended);
		}
		write_global_pose(skeleton, &self.blended, &mut self.global);
		true
	}
}

/// Clamps a blend weight to `[0, 1]`, turning non-finite weights into `0.0`.
fn sanitize_weight(weight: f32) -> f32 {
	if weight.is_finite() { weight.clamp(0.0, 1.0) } else { 0.0 }
}

#[cfg(test)]
mod tests {
	use super::{SequencedPose, sanitize_weight};

	#[test]
	fn sequenced_pose_sanitizes_non_finite_weights() {
		assert_eq!(sanitize_weight(f32::NAN), 0.0);
		assert_eq!(sanitize_weight(f32::INFINITY), 0.0);
		assert_eq!(sanitize_weight(-0.5), 0.0);
		assert_eq!(sanitize_weight(2.0), 1.0);

		let mut pose = SequencedPose::new("clip.animation", f32::NAN, f32::NAN);
		assert_eq!(pose.weight, 0.0);
		pose.at(f32::INFINITY, f32::NEG_INFINITY);
		assert_eq!(pose.weight, 0.0);
	}
}
