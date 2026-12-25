use math::AffineMatrix;
use resource_management::resources::{
	geometry::animation::{Animation, Curve, CurveComponents, NodeTrack},
	geometry::skeleton::{LocalTransform, Skeleton, SkeletonNode},
};

use super::math::{CurveInterpolation, CurveValue, KeySpan, interpolate};

/// Samples one clip into a complete local pose of `skeleton`, the skeleton the clip names.
///
/// A clip stores its skeleton's ID only, so request the skeleton once and pass it to every sample.
/// Missing curves retain their node's rest-local component. The caller owns
/// the output so retained animation state can reuse its capacity each frame.
/// Next, blend or inertialize the local pose before calling
/// [`write_global_pose`].
pub fn sample_local_pose(skeleton: &Skeleton, animation: &Animation, time: f32, output: &mut Vec<LocalTransform>) {
	sample_tracks(&skeleton.nodes, &animation.tracks, time, output);
}

/// Samples `tracks` at `time` into a complete local pose of the skeleton `nodes` form, as [`sample_local_pose`]
/// does for a clip.
pub(crate) fn sample_tracks(nodes: &[SkeletonNode], tracks: &[NodeTrack], time: f32, output: &mut Vec<LocalTransform>) {
	output.clear();
	output.extend(nodes.iter().map(|node| node.rest_local));

	for track in tracks {
		let Some(local) = output.get_mut(track.node as usize) else {
			continue;
		};
		if let Some(curve) = &track.translation
			&& let Some(value) = sample_resource_curve(curve, time)
		{
			local.translation = value;
		}
		if let Some(curve) = &track.rotation
			&& let Some(value) = sample_resource_curve(curve, time)
		{
			local.rotation = value;
		}
		if let Some(curve) = &track.scale
			&& let Some(value) = sample_resource_curve(curve, time)
		{
			local.scale = value;
		}
	}
}

/// Samples one node's local transform at `time`, starting from `rest` and applying any curves present in `track`.
pub(crate) fn sample_node(rest: LocalTransform, track: Option<&NodeTrack>, time: f32) -> LocalTransform {
	let mut local = rest;
	if let Some(track) = track {
		if let Some(curve) = &track.translation
			&& let Some(value) = sample_resource_curve(curve, time)
		{
			local.translation = value;
		}
		if let Some(curve) = &track.rotation
			&& let Some(value) = sample_resource_curve(curve, time)
		{
			local.rotation = value;
		}
		if let Some(curve) = &track.scale
			&& let Some(value) = sample_resource_curve(curve, time)
		{
			local.scale = value;
		}
	}
	local
}

/// Builds global skeleton transforms from a complete local pose, one transform for each of `skeleton`'s nodes.
///
/// Skeleton validation guarantees that every parent transform precedes its
/// children. The transforms are affine, as rendering stores skinned poses, so a
/// pose update carries them as they are. The output retains capacity across calls.
///
/// # Panics
///
/// Panics when `local_pose` has another node count than `skeleton`.
pub fn write_global_pose(skeleton: &Skeleton, local_pose: &[LocalTransform], output: &mut Vec<AffineMatrix>) {
	assert_eq!(
		local_pose.len(),
		skeleton.nodes.len(),
		"Local pose has the wrong node count. The most likely cause is a pose sampled for another skeleton. Sample the pose with this skeleton's clips."
	);
	output.clear();
	for (index, node) in skeleton.nodes.iter().enumerate() {
		let local = local_pose[index];
		let local = AffineMatrix::from_scale_rotation_translation(local.scale, local.rotation, local.translation);
		let global = match node.parent {
			Some(parent) if (parent as usize) < index => output[parent as usize] * local,
			_ => local,
		};
		output.push(global);
	}
}

/// Samples one resource curve at `time`, returning `None` if the curve has no keys or mismatched key arrays.
fn sample_resource_curve<V: CurveValue<N>, T: CurveComponents<N>, const N: usize>(
	curve: &Curve<V, T>,
	time: f32,
) -> Option<V> {
	let (interpolation, tangents) = match curve {
		Curve::Step { .. } => (CurveInterpolation::Step, None),
		Curve::Linear { .. } => (CurveInterpolation::Linear, None),
		Curve::CubicSpline { tangents, .. } => (CurveInterpolation::CubicSpline, Some(tangents.as_ref())),
	};
	let (times, values) = (curve.times(), curve.values());
	if times.is_empty() || values.len() < times.len() {
		return None;
	}
	if let Some(tangents) = tangents
		&& (tangents.in_tangents.len() < times.len() || tangents.out_tangents.len() < times.len())
	{
		return None;
	}
	let span = KeySpan::find(times, time, |key| *key)?;
	Some(interpolate(
		interpolation,
		span,
		|key| values[key],
		|key| {
			let tangents = tangents.expect("Only cubic curves read tangents.");
			(tangents.in_tangents[key].components(), tangents.out_tangents[key].components())
		},
	))
}

#[cfg(test)]
mod tests {
	use resource_management::resources::geometry::animation::{CubicTangents, RotationCurve, TranslationCurve};

	use super::sample_resource_curve;

	#[test]
	fn linear_vector_sampling_clamps_and_interpolates() {
		let curve = TranslationCurve::Linear {
			times: Box::from([1.0, 3.0]),
			values: Box::from([math::Vector::new(2.0, 4.0, 6.0), math::Vector::new(6.0, 8.0, 10.0)]),
		};

		assert_eq!(sample_resource_curve(&curve, 0.0), Some(math::Vector::new(2.0, 4.0, 6.0)));
		assert_eq!(sample_resource_curve(&curve, 2.0), Some(math::Vector::new(4.0, 6.0, 8.0)));
		assert_eq!(sample_resource_curve(&curve, 4.0), Some(math::Vector::new(6.0, 8.0, 10.0)));
	}

	#[test]
	fn rotation_sampling_uses_the_shortest_quaternion_path() {
		let curve = RotationCurve::Linear {
			times: Box::from([0.0, 1.0]),
			values: Box::from([
				math::Orientation::identity(),
				math::Orientation::try_from_array([0.0, 0.0, 0.0, -1.0]).unwrap(),
			]),
		};

		assert_eq!(sample_resource_curve(&curve, 0.5), Some(math::Orientation::identity()));
	}

	#[test]
	fn cubic_vector_sampling_applies_time_scaled_tangents() {
		let curve = TranslationCurve::CubicSpline {
			times: Box::from([0.0, 2.0]),
			values: Box::from([math::Vector::zero(), math::Vector::new(2.0, 0.0, 0.0)]),
			tangents: Box::new(CubicTangents {
				in_tangents: Box::from([math::Vector::zero(), math::Vector::new(1.0, 0.0, 0.0)]),
				out_tangents: Box::from([math::Vector::new(1.0, 0.0, 0.0), math::Vector::zero()]),
			}),
		};

		assert_eq!(sample_resource_curve(&curve, 1.0), Some(math::Vector::new(1.0, 0.0, 0.0)));
	}

	#[test]
	fn empty_curves_preserve_rest_pose_and_unsorted_parents_fall_back_to_local() {
		use resource_management::resources::geometry::{
			animation::NodeTrack,
			skeleton::{LocalTransform, Skeleton},
		};

		let rest = LocalTransform {
			translation: math::Vector::new(1.0, 2.0, 3.0),
			..LocalTransform::identity()
		};
		let empty_track = NodeTrack {
			node: 0,
			translation: Some(TranslationCurve::Linear {
				times: Box::from([]),
				values: Box::from([]),
			}),
			rotation: Some(RotationCurve::Step {
				times: Box::from([]),
				values: Box::from([]),
			}),
			scale: None,
		};
		assert_eq!(super::sample_node(rest, Some(&empty_track), 0.5), rest);

		// Forward parent (0 -> 1), self-parent (1 -> 1), and out-of-bounds parent (2 -> 99) must not panic.
		let skeleton = Skeleton {
			nodes: vec![
				crate::animation::test_node(Some("a"), Some(1), rest),
				crate::animation::test_node(Some("b"), Some(1), rest),
				crate::animation::test_node(Some("c"), Some(99), rest),
			],
			root_bone: None,
		};
		let local_pose = [rest, rest, rest];
		let mut globals = Vec::new();
		super::write_global_pose(&skeleton, &local_pose, &mut globals);
		assert_eq!(globals.len(), 3);
	}
}
