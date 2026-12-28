//! Two-bone inverse kinematics: how far a limb bends and swings so that its end reaches a point.
//!
//! The solve is split in two, as [Kiaran Ritchie] describes: first bend the middle joint until the end is as far from the
//! base as the target is, then swing the whole limb at the target. The base joint makes most of the motion, like a
//! shoulder or a hip does. The bend turns about the middle joint's own axis and the distance is clamped softly, both
//! after [Daniel Holden], so a limb that is nearly straight neither flips nor snaps.
//!
//! [Kiaran Ritchie]: https://x.com/kiaran_ritchie/status/2069135923108008009
//! [Daniel Holden]: https://theorangeduck.com/page/inverse-kinematics-foot-locking

use math::{Orientation, Vector};
use resource_management::resources::ParentSpace;

use crate::animation::math::scaled_rotation;

/// How far short of straight a limb starts to slow down, as a share of its length: Holden's 5 mm on a limb of half a meter.
const SOFTENING: f32 = 0.01;

/// Returns how the limb through `base`, `middle`, and `end` turns so that its end reaches `target`, by `weight`: the bend
/// of the lower bone about the middle joint, then the swing of the whole limb about its base.
///
/// `axis` is the unit axis the middle joint folds the limb about. Points out of reach stretch the limb almost straight
/// toward them. A limb without length turns by nothing.
pub(super) fn reach(
	[base, middle, end]: [Vector<ParentSpace>; 3],
	axis: Vector<ParentSpace>,
	target: Vector<ParentSpace>,
	weight: f32,
) -> [Orientation; 2] {
	let (upper, lower, wanted) = (middle - base, end - middle, target - base);

	// Turning about the axis leaves both bones' parts along it alone, so only the parts across it set the length.
	let along = (upper + lower).dot(axis);
	let across_upper = upper - axis * upper.dot(axis);
	let across_lower = lower - axis * lower.dot(axis);
	let (a, b) = (across_upper.length(), across_lower.length());
	let bend = if a * b > f32::EPSILON * upper.length() * lower.length() {
		let longest = (a + b).hypot(along);
		let length = soft_length(wanted.length(), longest);
		// The law of cosines, for the angle the lower bone is folded by: zero is straight.
		let cosine = (length * length - along * along - a * a - b * b) / (2.0 * a * b);
		let folded = axis.dot(across_upper.cross(across_lower)).atan2(across_upper.dot(across_lower));
		scaled_rotation(axis, (cosine.clamp(-1.0, 1.0).acos() - folded) * weight)
	} else {
		Orientation::identity()
	};

	let reached = upper + bend.rotate_vector(lower);
	let normal = reached.cross(wanted);
	let angle = normal.length().atan2(reached.dot(wanted));
	// A target straight behind the limb has no shortest way around, so the limb turns about the joint's axis.
	let normal = normal.normalized().map_or(axis, |normal| normal.into_vector());
	[bend, scaled_rotation(normal, angle * weight)]
}

/// Returns `length` while it's short of `longest`, and eases it below `longest` from there on.
///
/// The last degrees before a joint is straight change the length very little, so a limb that follows a target out of
/// reach without this snaps straight.
fn soft_length(length: f32, longest: f32) -> f32 {
	let softening = longest * SOFTENING;
	let over = length - (longest - softening);
	if over > 0.0 {
		longest - softening * (-over / softening).exp()
	} else {
		length
	}
}
