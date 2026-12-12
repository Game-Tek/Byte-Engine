//! Sequenced poses: a clip played at a time someone else owns, over an animator's graph, such as a cutscene's bow on
//! a character that keeps its gameplay graph.
//!
//! See [sequenced poses](/docs/reference/animation#sequenced-poses).

use std::borrow::Cow;

use math::AffineMatrix;
use resource_management::resources::geometry::skeleton::{LocalTransform, Skeleton};

use crate::{
	animation::{blend::blend_local_poses, graph::AnimationPool, packed::TrackTargets, skeletal::write_global_pose},
	core::factory::CreateMessage,
	core::messaging::{message_bus::MessageScope, publisher::Publisher, targeted_message::TargetedMessagePublisher},
};

/// The `AnimationSequence` struct plays one clip at a time the sender owns over an animator's graph, so a sequence
/// can pose a character without a graph state for every cutscene clip.
///
/// Send it to the animator's entity with `world.set(message).on(handle)`: [`AnimationSequence::play`] when a clip
/// starts posing the animator, [`AnimationSequence::at`] at every later change of time or weight, and
/// [`AnimationSequence::release`] to hand the pose back. Only `play` carries the clip's ID, so a sequence posing every
/// step allocates nothing. Sequence players send it for their `animation` tracks.
#[derive(Clone, Debug, PartialEq)]
pub struct AnimationSequence {
	request: Request,
}

/// The `Request` enum is what an [`AnimationSequence`] asks of the animator.
#[derive(Clone, Debug, PartialEq)]
enum Request {
	Play {
		clip: Cow<'static, str>,
		time: f32,
		weight: f32,
	},
	At {
		time: f32,
		weight: f32,
	},
	Release,
}

impl AnimationSequence {
	/// Poses the animator with `clip`, a clip of its skeleton by resource ID, sampled at `time` seconds and weighing
	/// `weight`, from 0 for the graph's pose alone through 1 for the clip's alone.
	pub fn play(clip: impl Into<Cow<'static, str>>, time: f32, weight: f32) -> Self {
		Self {
			request: Request::Play {
				clip: clip.into(),
				time,
				weight: weight.clamp(0.0, 1.0),
			},
		}
	}

	/// Moves the clip the last [`Self::play`] sent to `time` seconds and `weight`. An animator no clip poses ignores
	/// it.
	pub fn at(time: f32, weight: f32) -> Self {
		Self {
			request: Request::At {
				time,
				weight: weight.clamp(0.0, 1.0),
			},
		}
	}

	/// Hands the animator back to its graph.
	pub fn release() -> Self {
		Self {
			request: Request::Release,
		}
	}

	/// Returns the clip's resource ID when the message starts a clip.
	pub fn clip(&self) -> Option<&str> {
		match &self.request {
			Request::Play { clip, .. } => Some(clip),
			_ => None,
		}
	}

	/// Returns the seconds into the clip, or `None` for a release.
	pub fn time(&self) -> Option<f32> {
		match self.request {
			Request::Play { time, .. } | Request::At { time, .. } => Some(time),
			Request::Release => None,
		}
	}

	/// Returns the clip's weight over the graph's pose, or `None` for a release.
	pub fn weight(&self) -> Option<f32> {
		match self.request {
			Request::Play { weight, .. } | Request::At { weight, .. } => Some(weight),
			Request::Release => None,
		}
	}

	/// Whether the message hands the animator back to its graph.
	pub fn is_release(&self) -> bool {
		self.request == Request::Release
	}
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
	blended: Vec<LocalTransform>,
	pub(crate) global: Vec<AffineMatrix>,
}

impl SequencedPose {
	/// Starts posing with the clip of a [`AnimationSequence::play`]; `None` for any other message.
	pub(crate) fn new(request: &AnimationSequence) -> Option<Self> {
		let Request::Play { clip, time, weight } = &request.request else {
			return None;
		};
		Some(Self {
			clip: clip.to_string(),
			time: *time,
			weight: *weight,
			targets: None,
			clip_pose: Vec::new(),
			blended: Vec::new(),
			global: Vec::new(),
		})
	}

	/// Takes a later message's clip, time, and weight.
	pub(crate) fn update(&mut self, request: &AnimationSequence) {
		match &request.request {
			Request::Play { clip, time, weight } => {
				if self.clip != **clip {
					self.clip.clear();
					self.clip.push_str(clip);
					self.targets = None;
				}
				(self.time, self.weight) = (*time, *weight);
			}
			Request::At { time, weight } => (self.time, self.weight) = (*time, *weight),
			Request::Release => {}
		}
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
		if !pool.is_resident(&self.clip) {
			pool.request(&self.clip);
			return false;
		}
		let resident = pool.resident(&self.clip).expect("the clip is resident");
		// The mapping depends on the clip and the graph's skeleton; another clip clears it, another graph maps again.
		if self.targets.as_ref().is_none_or(|(mapped_graph, _)| *mapped_graph != graph) {
			self.targets = Some((graph, TrackTargets::by_name(resident.packed, resident.skeleton, skeleton)));
		}
		let (_, targets) = self.targets.as_ref().expect("the mapping was just built");

		let nodes = skeleton.nodes.len();
		self.clip_pose.resize(nodes, LocalTransform::identity());
		self.blended.resize(nodes, LocalTransform::identity());
		let time = self.time.clamp(0.0, resident.packed.duration());
		resident.packed.sample_pose(time, targets, &mut self.clip_pose);

		let weight = self.weight;
		if weight >= 1.0 || graph_pose.len() != nodes {
			self.blended.copy_from_slice(&self.clip_pose);
		} else {
			blend_local_poses(&[graph_pose, &self.clip_pose], &[1.0 - weight, weight], &mut self.blended);
		}
		write_global_pose(skeleton, &self.blended, &mut self.global);
		true
	}
}
