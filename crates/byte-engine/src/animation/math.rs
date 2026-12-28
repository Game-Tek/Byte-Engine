//! Curve sampling shared by resource and packed animation clips, and the transform and yaw measures that pose
//! layers, root motion, and motion matching share.

use std::f32::consts::PI;

use math::{Orientation, Scale, Vector};
use resource_management::resources::{
	ParentSpace,
	geometry::animation::CurveComponents,
	geometry::skeleton::{LocalTransform, Skeleton},
};

/// Evaluates one cubic Hermite span, scaling the tangents by the span duration.
///
/// [`interpolate`] uses this to interpolate a cubic keyframe pair for both packed and unpacked clips.
fn hermite<const N: usize>(
	start: [f32; N],
	start_tangent: [f32; N],
	end: [f32; N],
	end_tangent: [f32; N],
	factor: f32,
	span: f32,
) -> [f32; N] {
	let mut out = [0.0; N];
	hermite_into(&start, &start_tangent, &end, &end_tangent, factor, span, &mut out);
	out
}

/// Evaluates one cubic Hermite span component by component into `out`, scaling the tangents by the span duration.
///
/// It serves values whose width is only known at run time, like a sequence curve's; [`hermite`] wraps it for
/// fixed-width values. Every slice holds as many components as `out`.
pub(crate) fn hermite_into(
	start: &[f32],
	start_tangent: &[f32],
	end: &[f32],
	end_tangent: &[f32],
	factor: f32,
	span: f32,
	out: &mut [f32],
) {
	let factor_squared = factor * factor;
	let factor_cubed = factor_squared * factor;
	let start_value_weight = 2.0 * factor_cubed - 3.0 * factor_squared + 1.0;
	let start_tangent_weight = factor_cubed - 2.0 * factor_squared + factor;
	let end_value_weight = -2.0 * factor_cubed + 3.0 * factor_squared;
	let end_tangent_weight = factor_cubed - factor_squared;
	for (component, out) in out.iter_mut().enumerate() {
		*out = start[component] * start_value_weight
			+ start_tangent[component] * span * start_tangent_weight
			+ end[component] * end_value_weight
			+ end_tangent[component] * span * end_tangent_weight;
	}
}

/// The `CurveInterpolation` enum names how a curve moves between keys, for both resource and packed curves.
///
/// The discriminants are the packed encoding, so [`super::packed`] writes them as-is.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub(crate) enum CurveInterpolation {
	Step = 0,
	Linear = 1,
	CubicSpline = 2,
}

/// The `CurveValue` trait lets [`interpolate`] blend translations and scales component by component and
/// rotations as unit quaternions.
pub(crate) trait CurveValue<const N: usize>: CurveComponents<N> {
	/// Builds a value from interpolated or stored components, which is how rotations stay unit length.
	fn from_components(components: [f32; N]) -> Self;
	/// Rebuilds a stored key whose components already passed through [`Self::from_components`].
	fn from_key(components: [f32; N]) -> Self {
		Self::from_components(components)
	}
	/// Blends two linear keys.
	fn lerp(self, other: Self, factor: f32) -> Self;
}

impl CurveValue<3> for Vector<ParentSpace> {
	fn from_components(components: [f32; 3]) -> Self {
		Self::from_array(components)
	}

	fn lerp(self, other: Self, factor: f32) -> Self {
		Vector::lerp(self, other, factor)
	}
}

impl CurveValue<3> for Scale {
	fn from_components(components: [f32; 3]) -> Self {
		Self::from_array(components)
	}

	fn lerp(self, other: Self, factor: f32) -> Self {
		Scale::lerp(self, other, factor)
	}
}

impl CurveValue<4> for Orientation {
	/// A cubic blend can pass through zero length only for degenerate tangents, which fall back to identity.
	fn from_components(components: [f32; 4]) -> Self {
		Self::try_from_array(components).unwrap_or_default()
	}

	/// Packed keys are stored normalized, so reading one back skips a second normalization.
	fn from_key(components: [f32; 4]) -> Self {
		Self::from_unit_array_unchecked(components)
	}

	fn lerp(self, other: Self, factor: f32) -> Self {
		self.nlerp(other, factor)
	}
}

/// The `KeySpan` struct places a time among a curve's keys: the key a step curve holds and the pair a linear or cubic
/// curve interpolates between.
///
/// [`KeySpan::find`] defines the search once, so resource curves and packed timelines place a time the same way. The
/// keys are indices into the curve's keys, or wherever the caller's key data starts, like a packed timeline's rows.
#[derive(Clone, Copy, Debug, Default, PartialEq)]
pub(crate) struct KeySpan {
	/// The last key at or before the time, or the first key before every key.
	pub(crate) step: usize,
	pub(crate) lower: usize,
	pub(crate) upper: usize,
	/// How far the time lies from `lower` toward `upper`, in `[0, 1]`.
	pub(crate) factor: f32,
	/// The seconds between `lower` and `upper`, which scale cubic tangents.
	pub(crate) span: f32,
}

/// The `KeyTime` trait lets [`KeySpan::find`] place times of the width each curve keeps: seconds as `f32` for clips,
/// and as `f64` for sequence curves, which can run for hours.
pub(crate) trait KeyTime: Copy + PartialOrd {
	/// Returns how far `time` lies from `lower` toward `upper`, in `[0, 1]`, and the seconds between them.
	fn factor_and_span(time: Self, lower: Self, upper: Self) -> (f32, f32);
}

impl KeyTime for f32 {
	fn factor_and_span(time: Self, lower: Self, upper: Self) -> (f32, f32) {
		let span = upper - lower;
		if !span.is_finite() || span <= 0.0 {
			return (0.0, 0.0);
		}
		let factor = if time.is_finite() {
			((time - lower) / span).clamp(0.0, 1.0)
		} else {
			0.0
		};
		(factor, span)
	}
}

impl KeyTime for f64 {
	fn factor_and_span(time: Self, lower: Self, upper: Self) -> (f32, f32) {
		// The difference is taken at full width, so a late key's factor keeps its precision.
		let span = upper - lower;
		if !span.is_finite() || span <= 0.0 {
			return (0.0, 0.0);
		}
		let factor = if time.is_finite() {
			((time - lower) / span).clamp(0.0, 1.0)
		} else {
			0.0
		};
		(factor as f32, span as f32)
	}
}

impl KeySpan {
	/// Finds where `time` lies among `keys`, whose times `seconds` reads, or `None` when `keys` is empty.
	/// Keys must ascend.
	///
	/// Times before the first key or after the last one hold that key.
	pub(crate) fn find<K, T: KeyTime>(keys: &[K], time: T, seconds: impl Fn(&K) -> T) -> Option<Self> {
		if keys.is_empty() {
			return None;
		}
		let first_after = keys.partition_point(|key| seconds(key) <= time);
		let upper = first_after.min(keys.len() - 1);
		let lower = upper.saturating_sub(1);
		let (factor, span) = T::factor_and_span(time, seconds(&keys[lower]), seconds(&keys[upper]));
		Some(Self {
			step: first_after.saturating_sub(1),
			lower,
			upper,
			factor,
			span,
		})
	}
}

/// Interpolates between the keys a [`KeySpan`] selected, so resource and packed curves share one interpolation
/// path.
///
/// `value_at` reads a key's value and `tangents_at` its `(in, out)` tangents, which only cubic curves read.
pub(crate) fn interpolate<V: CurveValue<N>, const N: usize>(
	interpolation: CurveInterpolation,
	keys: KeySpan,
	value_at: impl Fn(usize) -> V,
	tangents_at: impl Fn(usize) -> ([f32; N], [f32; N]),
) -> V {
	match interpolation {
		CurveInterpolation::Step => value_at(keys.step),
		CurveInterpolation::Linear => value_at(keys.lower).lerp(value_at(keys.upper), keys.factor),
		CurveInterpolation::CubicSpline => {
			let (_, start_tangent) = tangents_at(keys.lower);
			let (end_tangent, _) = tangents_at(keys.upper);
			V::from_components(hermite(
				value_at(keys.lower).components(),
				start_tangent,
				value_at(keys.upper).components(),
				end_tangent,
				keys.factor,
				keys.span,
			))
		}
	}
}

/// Returns the local transform that [`LocalTransform::compose`] places under `parent` as `object`: the inverse of
/// composing.
pub(crate) fn relative_local_transform(parent: LocalTransform, object: LocalTransform) -> LocalTransform {
	let unrotate = parent.rotation.inverse();
	let unscale = Scale::from_array(parent.scale.to_array().map(f32::recip));
	LocalTransform {
		translation: unscale * unrotate.rotate_vector(object.translation - parent.translation),
		rotation: unrotate.compose(object.rotation),
		scale: unscale * object.scale,
	}
}

/// Tracks visited skeleton nodes on the stack (exact up to 512 nodes, bounded by total node count above that) so
/// ancestor walks terminate on cyclic or corrupted hierarchies without allocating.
struct AncestorGuard {
	visited: [u64; 8],
	remaining: usize,
}

impl AncestorGuard {
	fn new(node_count: usize) -> Self {
		Self {
			visited: [0; 8],
			remaining: node_count,
		}
	}

	/// Records `node` and returns `false` if it was already visited or the step limit was reached.
	fn visit(&mut self, node: usize) -> bool {
		if self.remaining == 0 {
			return false;
		}
		self.remaining -= 1;
		let word = node / 64;
		if word < self.visited.len() {
			let mask = 1u64 << (node % 64);
			if (self.visited[word] & mask) != 0 {
				return false;
			}
			self.visited[word] |= mask;
		}
		true
	}
}

/// Returns `node`'s transform in the object space of `pose`, composed with its ancestors' local transforms.
pub(crate) fn object_transform(skeleton: &Skeleton, pose: &[LocalTransform], node: usize) -> LocalTransform {
	let (Some(&initial), Some(skeleton_node)) = (pose.get(node), skeleton.nodes.get(node)) else {
		return LocalTransform::identity();
	};
	let mut guard = AncestorGuard::new(skeleton.nodes.len());
	guard.visit(node);
	let mut transform = initial;
	let mut ancestor = skeleton_node.parent;
	while let Some(parent) = ancestor {
		let parent = parent as usize;
		if !guard.visit(parent) {
			break;
		}
		let (Some(&parent_pose), Some(parent_node)) = (pose.get(parent), skeleton.nodes.get(parent)) else {
			break;
		};
		transform = parent_pose.compose(transform);
		ancestor = parent_node.parent;
	}
	transform
}

/// The `NodeLookup` enum says why [`unique_node`] found no single node, so each caller can report it in its own
/// error.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum NodeLookup {
	Missing,
	Duplicate,
}

/// Returns the one node of `skeleton` named `name`, for settings that name nodes, like root motion, look chains, and
/// motion databases.
pub(crate) fn unique_node(skeleton: &Skeleton, name: &str) -> Result<usize, NodeLookup> {
	let mut matches = skeleton
		.nodes
		.iter()
		.enumerate()
		.filter(|(_, node)| node.name.as_deref() == Some(name))
		.map(|(index, _)| index);
	let node = matches.next().ok_or(NodeLookup::Missing)?;
	match matches.next() {
		Some(_) => Err(NodeLookup::Duplicate),
		None => Ok(node),
	}
}

/// Scales an axis-angle rotation vector by `weight` into a unit orientation.
pub(crate) fn scaled_rotation(vector: Vector<ParentSpace>, weight: f32) -> Orientation {
	Orientation::try_from_rotation_vector(vector * weight).expect("a scaled finite rotation vector is a valid orientation")
}

/// Returns the rotation of `yaw` radians about +Y.
pub(crate) fn yaw_rotation(yaw: f32) -> Orientation {
	let (sin, cos) = (yaw * 0.5).sin_cos();
	Orientation::from_unit_array_unchecked([0.0, sin, 0.0, cos])
}

/// Returns the object-space rotation of `node`, composed from its own and its ancestors' local rotations, or the
/// identity for no node.
pub(crate) fn model_rotation(
	skeleton: &Skeleton,
	local_rotation: impl Fn(usize) -> Orientation,
	node: Option<u32>,
) -> Orientation {
	let mut rotation = Orientation::identity();
	let mut guard = AncestorGuard::new(skeleton.nodes.len());
	let mut ancestor = node;
	while let Some(node) = ancestor {
		let node = node as usize;
		if !guard.visit(node) {
			break;
		}
		let Some(skeleton_node) = skeleton.nodes.get(node) else {
			break;
		};
		rotation = local_rotation(node).compose(rotation);
		ancestor = skeleton_node.parent;
	}
	rotation
}

/// Returns how far `posed` turns about +Y from `rest`, in radians, measured as the angle from -Z to -Z turned by the
/// difference and projected onto the XZ plane.
pub(crate) fn animated_yaw(posed: Orientation, rest: Orientation) -> f32 {
	let forward: Vector<ParentSpace> = posed.compose(rest.inverse()).rotate_vector(Vector::new(0.0, 0.0, -1.0));
	yaw_of_direction(forward.x(), forward.z())
}

/// Returns the yaw about +Y that turns -Z toward the direction `(x, z)` on the XZ plane.
pub(crate) fn yaw_of_direction(x: f32, z: f32) -> f32 {
	wrap_angle(x.atan2(z) - PI)
}

/// Wraps an angle in radians into -π..π.
pub(crate) fn wrap_angle(angle: f32) -> f32 {
	(angle + PI).rem_euclid(2.0 * PI) - PI
}

#[cfg(test)]
mod tests {
	use math::{Orientation, Vector};
	use resource_management::resources::geometry::skeleton::{LocalTransform, Skeleton};

	use super::{KeySpan, model_rotation, object_transform};
	use crate::animation::test_node;

	#[test]
	fn key_span_returns_none_for_empty_keys_and_guards_non_finite_time() {
		assert_eq!(KeySpan::find::<f32, f32>(&[], 0.0, |t| *t), None);
		let span = KeySpan::find(&[0.0f32, 1.0], f32::NAN, |t| *t).expect("non-empty keys");
		assert!(span.factor.is_finite() && span.span.is_finite());
	}

	#[test]
	fn object_transform_and_model_rotation_terminate_on_cyclic_and_out_of_bounds_skeletons() {
		// 2-node cycle: 0 -> 1 -> 0, plus a node with an out-of-bounds parent.
		let skeleton = Skeleton {
			nodes: vec![
				test_node(Some("a"), Some(1), LocalTransform::identity()),
				test_node(Some("b"), Some(0), LocalTransform::identity()),
				test_node(Some("c"), Some(99), LocalTransform::identity()),
			],
			root_bone: None,
		};
		let pose = [
			LocalTransform {
				translation: Vector::new(1.0, 0.0, 0.0),
				..LocalTransform::identity()
			},
			LocalTransform {
				translation: Vector::new(2.0, 0.0, 0.0),
				..LocalTransform::identity()
			},
			LocalTransform {
				translation: Vector::new(3.0, 0.0, 0.0),
				..LocalTransform::identity()
			},
		];

		let cyclic = object_transform(&skeleton, &pose, 0);
		assert_eq!(cyclic.translation, Vector::new(3.0, 0.0, 0.0));
		let oob = object_transform(&skeleton, &pose, 2);
		assert_eq!(oob.translation, Vector::new(3.0, 0.0, 0.0));
		assert_eq!(object_transform(&skeleton, &pose, 99), LocalTransform::identity());

		assert_eq!(model_rotation(&skeleton, |_| Orientation::identity(), Some(0)), Orientation::identity());
		assert_eq!(model_rotation(&skeleton, |_| Orientation::identity(), Some(2)), Orientation::identity());
		assert_eq!(model_rotation(&skeleton, |_| Orientation::identity(), Some(99)), Orientation::identity());
	}
}
