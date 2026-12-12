//! Flipbook playback, skeletal animation sampling, and pose blending.
//!
//! Use [`flipbook::Flipbook`] to select images from a timed sequence.
//!
//! Use [`sample_local_pose`] to sample clips before applying [`blend`] or
//! [`inertialization`]. Build the renderer-facing affine transforms with
//! [`write_global_pose`], then send them through the renderer's `UpdatePose`
//! message.

pub mod blend;
/// Named moments of clips that the animation system fires as playback passes them.
pub mod event;
pub mod flipbook;
pub mod foot_contacts;
pub mod graph;
pub mod inertialization;
pub mod matching;
pub(crate) mod math;
/// Packed animation storage and allocation-free pose sampling.
pub mod packed;
pub mod sequenced;
/// Local-pose sampling and global-pose construction.
pub mod skeletal;
pub mod system;

pub use event::AnimationEventId;
pub use foot_contacts::{Foot, FootContacts};
/// The root bone's travel, which the graph player reports each frame and clips store over their whole length.
pub use resource_management::resources::geometry::animation::RootMotionDelta;
pub use sequenced::AnimationSequence;
pub use skeletal::{sample_local_pose, write_global_pose};

/// Builds a skeleton node for tests that author small hierarchies.
#[cfg(test)]
fn test_node(
	name: Option<&str>,
	parent: Option<u32>,
	rest_local: resource_management::resources::geometry::skeleton::LocalTransform,
) -> resource_management::resources::geometry::skeleton::SkeletonNode {
	resource_management::resources::geometry::skeleton::SkeletonNode {
		name: name.map(Into::into),
		parent,
		rest_local,
	}
}
