//! Allocation-free local-pose and blend-space utilities.

use math::{Orientation, Quaternion, Scale, Vector};
use resource_management::resources::geometry::skeleton::LocalTransform;

/// Blends complete local poses, one weight for each, into `output`.
///
/// Every pose has `output`'s node count, and the weights are finite, not negative, and not all zero, as a blend
/// space's [`BlendWeights`] are. Quaternion components use the first positively weighted pose as their hemisphere
/// reference. This keeps antipodal representations from cancelling.
pub fn blend_local_poses(poses: &[&[LocalTransform]], weights: &[f32], output: &mut [LocalTransform]) {
	let count = poses.len().min(weights.len());
	let poses = &poses[..count];
	let weights = &weights[..count];
	if count == 0 || poses.iter().any(|pose| pose.len() != output.len()) {
		output.fill(LocalTransform::identity());
		return;
	}

	// Accumulate positive finite weights in f64 so large weights like f32::MAX do not overflow their sum to infinity.
	let mut weight_sum = 0.0f64;
	let mut reference = None;
	for (index, &weight) in weights.iter().enumerate() {
		if weight.is_finite() && weight > 0.0 {
			weight_sum += f64::from(weight);
			if reference.is_none() {
				reference = Some(index);
			}
		}
	}
	let Some(reference) = reference.filter(|_| weight_sum.is_finite() && weight_sum > f64::from(f32::EPSILON)) else {
		output.fill(LocalTransform::identity());
		return;
	};
	// Each pose's share is the same for every node, so it's divided out once. A blend weighs at most a triangle of
	// clips, so the shares stay on the stack.
	let normalized_weights: smallvec::SmallVec<[f32; 4]> = weights
		.iter()
		.map(|&weight| {
			if weight.is_finite() && weight > 0.0 {
				(f64::from(weight) / weight_sum) as f32
			} else {
				0.0
			}
		})
		.collect();
	for node in 0..output.len() {
		let reference_rotation = poses[reference][node].rotation;
		let mut translation = Vector::zero();
		let mut rotation = Quaternion::new(0.0, 0.0, 0.0, 0.0);
		let mut scale = Scale::new(0.0, 0.0, 0.0);
		for (pose, &normalized_weight) in poses.iter().zip(&normalized_weights) {
			let transform = pose[node];
			translation += transform.translation * normalized_weight;
			scale = scale + transform.scale * normalized_weight;
			let sign = if reference_rotation.dot(transform.rotation) < 0.0 {
				-1.0
			} else {
				1.0
			};
			rotation += transform.rotation.into_maths() * (sign * normalized_weight);
		}
		output[node] = LocalTransform {
			translation,
			// Weights are positive in the reference hemisphere, so only rounding could leave a zero sum.
			rotation: Orientation::try_from_maths(rotation).unwrap_or_default(),
			scale,
		};
	}
}

/// The `BlendSpace1D` struct stores validated scalar sample positions for allocation-free weight evaluation.
#[derive(Clone, Debug, PartialEq)]
pub struct BlendSpace1D {
	// Positions are validated once and never grow during playback.
	positions: Box<[f32]>,
}

impl BlendSpace1D {
	/// Creates a blend space with finite, strictly ascending sample positions.
	///
	/// Next, call [`Self::weights`] during evaluation and blend the weighted
	/// samples' poses with [`blend_local_poses`].
	pub fn new(positions: impl Into<Vec<f32>>) -> Result<Self, BlendSpaceError> {
		let positions = positions.into();
		if positions.is_empty() {
			return Err(BlendSpaceError::NotEnoughSamples { minimum: 1 });
		}
		if positions.iter().any(|position| !position.is_finite()) {
			return Err(BlendSpaceError::NonFiniteSample);
		}
		if positions.windows(2).any(|pair| pair[0] >= pair[1]) {
			return Err(BlendSpaceError::SamplesNotStrictlyAscending);
		}
		Ok(Self {
			positions: positions.into_boxed_slice(),
		})
	}

	/// Returns the normalized weights for a scalar parameter, clamping outside the sample range, or `None` for a
	/// parameter that isn't finite.
	///
	/// At most the two samples around the parameter weigh above zero.
	pub fn weights(&self, value: f32) -> Option<BlendWeights> {
		if !value.is_finite() {
			return None;
		}
		let upper = self.positions.partition_point(|position| *position <= value);
		Some(match upper {
			0 => BlendWeights::single(0),
			upper if upper == self.positions.len() => BlendWeights::single(upper - 1),
			upper => {
				let lower = upper - 1;
				let span = f64::from(self.positions[upper]) - f64::from(self.positions[lower]);
				let factor = if span.is_finite() && span > 0.0 {
					((f64::from(value) - f64::from(self.positions[lower])) / span).clamp(0.0, 1.0) as f32
				} else {
					0.0
				};
				BlendWeights::from_samples([(lower, 1.0 - factor), (upper, factor)])
			}
		})
	}
}

/// The `BlendSpace2D` struct stores validated points and triangles for allocation-free directional blending.
#[derive(Clone, Debug, PartialEq)]
pub struct BlendSpace2D {
	positions: Box<[[f32; 2]]>,
	/// Sample indices ordered around each non-degenerate triangle.
	triangles: Box<[[usize; 3]]>,
}

impl BlendSpace2D {
	/// Creates a triangulated blend space.
	///
	/// Each triangle lists three sample indices in order around it. Triangles may
	/// share edges but must not be degenerate. Next, call [`Self::weights`]
	/// to find the containing triangle or the closest point on the triangulated
	/// boundary.
	pub fn new(positions: impl Into<Vec<[f32; 2]>>, triangles: impl Into<Vec<[usize; 3]>>) -> Result<Self, BlendSpaceError> {
		let positions = positions.into();
		let triangles = triangles.into();
		if positions.len() < 3 {
			return Err(BlendSpaceError::NotEnoughSamples { minimum: 3 });
		}
		if positions.iter().flatten().any(|component| !component.is_finite()) {
			return Err(BlendSpaceError::NonFiniteSample);
		}
		if triangles.is_empty() {
			return Err(BlendSpaceError::NoTriangles);
		}
		for (triangle_index, indices) in triangles.iter().enumerate() {
			if indices.iter().any(|index| *index >= positions.len()) {
				return Err(BlendSpaceError::TriangleSampleOutOfRange {
					triangle: triangle_index,
				});
			}
			let [first, second, third] = indices.map(|index| positions[index]);
			if barycentric_coordinates(first, second, third, first).is_none() {
				return Err(BlendSpaceError::DegenerateTriangle {
					triangle: triangle_index,
				});
			}
		}
		Ok(Self {
			positions: positions.into_boxed_slice(),
			triangles: triangles.into_boxed_slice(),
		})
	}

	/// Returns the normalized weights for a 2D parameter without allocating, or `None` for a parameter that isn't
	/// finite.
	///
	/// At most the three samples of one triangle weigh above zero. Values outside the triangulated region clamp to
	/// the closest point on any triangle, which provides stable behavior at directional blend-space edges.
	pub fn weights(&self, value: [f32; 2]) -> Option<BlendWeights> {
		if value.iter().any(|component| !component.is_finite()) {
			return None;
		}

		let mut closest = None;
		for indices in &self.triangles {
			let points = indices.map(|index| self.positions[index]);
			if let Some(weights) = barycentric_coordinates(points[0], points[1], points[2], value)
				&& weights.iter().all(|weight| weight.is_finite() && *weight >= -1.0e-5)
			{
				return Some(triangle_weights(*indices, weights));
			}

			let (clamped, distance_squared) = closest_triangle_weights(points, value);
			if distance_squared.is_finite() && closest.is_none_or(|(_, closest_distance)| distance_squared < closest_distance) {
				closest = Some(((*indices, clamped), distance_squared));
			}
		}

		match closest {
			Some(((indices, weights), _)) => Some(triangle_weights(indices, weights)),
			None => self.triangles.first().map(|indices| BlendWeights::single(indices[0])),
		}
	}
}

/// The `BlendWeights` struct holds the samples a blend space weighs above zero for one parameter, at most three, in
/// ascending sample order, so a blend samples only those and mixes them in a stable order.
///
/// Get it from [`BlendSpace1D::weights`] or [`BlendSpace2D::weights`], then sample each weighted clip and mix the
/// poses with [`blend_local_poses`] in the order [`Self::iter`] gives.
#[derive(Clone, Copy, Debug, Default, PartialEq)]
pub struct BlendWeights {
	samples: [(u32, f32); Self::MAX],
	len: u8,
}

impl BlendWeights {
	/// The most samples a blend weighs at once: the corners of one triangle of a planar blend space.
	pub const MAX: usize = 3;

	/// Returns the weights of a blend that plays one sample alone.
	pub fn single(sample: usize) -> Self {
		Self::from_samples([(sample, 1.0)])
	}

	/// Collects the samples with a weight above zero, in ascending sample order. Samples must not repeat.
	fn from_samples<const N: usize>(samples: [(usize, f32); N]) -> Self {
		debug_assert!(N <= Self::MAX, "a blend weighs at most a triangle of samples");
		let mut weights = Self::default();
		for (sample, weight) in samples {
			if weight > 0.0 {
				weights.samples[usize::from(weights.len)] = (sample as u32, weight);
				weights.len += 1;
			}
		}
		weights.samples[..usize::from(weights.len)].sort_unstable_by_key(|(sample, _)| *sample);
		weights
	}

	/// Returns each weighted sample and its weight, in ascending sample order.
	pub fn iter(&self) -> impl ExactSizeIterator<Item = (usize, f32)> + '_ {
		self.samples[..usize::from(self.len)]
			.iter()
			.map(|&(sample, weight)| (sample as usize, weight))
	}
}

/// Errors returned when constructing or evaluating a blend space.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub enum BlendSpaceError {
	/// The blend space has fewer samples than its topology requires.
	NotEnoughSamples {
		/// Minimum supported sample count.
		minimum: usize,
	},
	/// A sample position contains a non-finite component.
	NonFiniteSample,
	/// One-dimensional sample positions are unsorted or duplicated.
	SamplesNotStrictlyAscending,
	/// A two-dimensional blend space has no triangles.
	NoTriangles,
	/// A triangle references a sample outside the position list.
	TriangleSampleOutOfRange {
		/// Index of the invalid triangle.
		triangle: usize,
	},
	/// A triangle uses repeated or collinear sample positions.
	DegenerateTriangle {
		/// Index of the degenerate triangle.
		triangle: usize,
	},
}

impl std::fmt::Display for BlendSpaceError {
	fn fmt(&self, formatter: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
		match self {
			Self::NotEnoughSamples { minimum } => write!(
				formatter,
				"Blend space has too few samples. The most likely cause is providing fewer than {minimum} sample positions."
			),
			Self::NonFiniteSample => write!(
				formatter,
				"Blend-space sample is invalid. The most likely cause is a position containing infinity or not-a-number."
			),
			Self::SamplesNotStrictlyAscending => write!(
				formatter,
				"One-dimensional blend samples are not strictly ascending. The most likely cause is an unsorted or duplicate position."
			),
			Self::NoTriangles => write!(
				formatter,
				"Two-dimensional blend space has no triangles. The most likely cause is omitting its sample topology."
			),
			Self::TriangleSampleOutOfRange { triangle } => write!(
				formatter,
				"Blend triangle references a missing sample. The most likely cause is an invalid index in triangle {triangle}."
			),
			Self::DegenerateTriangle { triangle } => write!(
				formatter,
				"Blend triangle has no area. The most likely cause is repeated or collinear points in triangle {triangle}."
			),
		}
	}
}

impl std::error::Error for BlendSpaceError {}

fn barycentric_coordinates(a: [f32; 2], b: [f32; 2], c: [f32; 2], point: [f32; 2]) -> Option<[f32; 3]> {
	let ab = subtract2(b, a);
	let ac = subtract2(c, a);
	let ap = subtract2(point, a);
	let denominator = cross2(ab, ac);
	if !denominator.is_finite() || denominator.abs() <= f64::from(f32::EPSILON) {
		return None;
	}
	let second = cross2(ap, ac) / denominator;
	let third = cross2(ab, ap) / denominator;
	let first = 1.0 - second - third;
	if !first.is_finite() || !second.is_finite() || !third.is_finite() {
		return None;
	}
	Some([first as f32, second as f32, third as f32])
}

/// Returns barycentric weights for the closest point on a triangle.
fn closest_triangle_weights(points: [[f32; 2]; 3], value: [f32; 2]) -> ([f32; 3], f64) {
	let mut closest_weights = [1.0, 0.0, 0.0];
	let mut closest_distance = distance_squared2(points[0], value);
	for (start, end, start_weights, end_weights) in [
		(points[0], points[1], [1.0, 0.0, 0.0], [0.0, 1.0, 0.0]),
		(points[1], points[2], [0.0, 1.0, 0.0], [0.0, 0.0, 1.0]),
		(points[2], points[0], [0.0, 0.0, 1.0], [1.0, 0.0, 0.0]),
	] {
		let edge = subtract2(end, start);
		let edge_length_squared = dot2(edge, edge);
		let factor = if edge_length_squared.is_finite() && edge_length_squared > 0.0 {
			(dot2(subtract2(value, start), edge) / edge_length_squared).clamp(0.0, 1.0)
		} else {
			0.0
		};
		let closest_point = [
			f64::from(start[0]) + edge[0] * factor,
			f64::from(start[1]) + edge[1] * factor,
		];
		let dx = closest_point[0] - f64::from(value[0]);
		let dy = closest_point[1] - f64::from(value[1]);
		let distance = dx * dx + dy * dy;
		if distance < closest_distance {
			closest_distance = distance;
			let factor = factor as f32;
			closest_weights =
				std::array::from_fn(|component| start_weights[component] * (1.0 - factor) + end_weights[component] * factor);
		}
	}
	(closest_weights, closest_distance)
}

/// Clamps a triangle's barycentric weights to `[0, 1]` and renormalizes them.
fn triangle_weights(indices: [usize; 3], weights: [f32; 3]) -> BlendWeights {
	let clamped = weights.map(|weight| if weight.is_finite() { weight.clamp(0.0, 1.0) } else { 0.0 });
	let sum = clamped.iter().sum::<f32>();
	if !sum.is_finite() || sum <= f32::EPSILON {
		return BlendWeights::single(indices[0]);
	}
	BlendWeights::from_samples(std::array::from_fn::<_, 3, _>(|corner| {
		(indices[corner], clamped[corner] / sum)
	}))
}

fn subtract2(left: [f32; 2], right: [f32; 2]) -> [f64; 2] {
	[f64::from(left[0]) - f64::from(right[0]), f64::from(left[1]) - f64::from(right[1])]
}

fn dot2(left: [f64; 2], right: [f64; 2]) -> f64 {
	left[0] * right[0] + left[1] * right[1]
}

fn cross2(left: [f64; 2], right: [f64; 2]) -> f64 {
	left[0] * right[1] - left[1] * right[0]
}

fn distance_squared2(left: [f32; 2], right: [f32; 2]) -> f64 {
	let difference = subtract2(left, right);
	dot2(difference, difference)
}

#[cfg(test)]
mod tests {
	use resource_management::resources::geometry::skeleton::LocalTransform;

	use super::{BlendSpace1D, BlendSpace2D, blend_local_poses};

	fn transform(translation: f32, rotation: [f32; 4]) -> LocalTransform {
		LocalTransform {
			translation: math::Vector::new(translation, 0.0, 0.0),
			rotation: math::Orientation::try_from_array(rotation).expect("test rotations are unit quaternions"),
			scale: math::Scale::new(1.0 + translation, 1.0, 1.0),
		}
	}

	#[test]
	fn weighted_pose_blend_normalizes_weights_along_the_shortest_rotation_path() {
		let first = [transform(0.0, [0.0, 0.0, 0.0, 1.0])];
		// The same rotation as the first, written as its antipode.
		let second = [transform(4.0, [0.0, 0.0, 0.0, -1.0])];
		let mut output = [LocalTransform::identity()];
		blend_local_poses(&[&first, &second], &[3.0, 1.0], &mut output);

		assert_eq!(output[0].translation, math::Vector::new(1.0, 0.0, 0.0));
		assert_eq!(output[0].rotation, math::Orientation::identity());
		assert_eq!(output[0].scale, math::Scale::new(2.0, 1.0, 1.0));
	}

	#[test]
	fn one_dimensional_weights_interpolate_and_clamp() {
		let space = BlendSpace1D::new(vec![0.0, 2.0, 6.0]).expect("expected test value");
		let weights = |value| space.weights(value).expect("expected test value").iter().collect::<Vec<_>>();

		assert_eq!(weights(4.0), [(1, 0.5), (2, 0.5)]);
		assert_eq!(weights(-1.0), [(0, 1.0)]);
		assert_eq!(weights(8.0), [(2, 1.0)]);
	}

	#[test]
	fn two_dimensional_weights_use_triangle_barycentrics() {
		let space = BlendSpace2D::new(vec![[0.0, 0.0], [1.0, 0.0], [0.0, 1.0]], vec![[0, 1, 2]]).expect("expected test value");
		let weights = space.weights([0.25, 0.25]).expect("expected test value");

		assert_eq!(weights.iter().collect::<Vec<_>>(), [(0, 0.5), (1, 0.25), (2, 0.25)]);
	}

	#[test]
	fn two_dimensional_weights_clamp_outside_to_closest_edge() {
		let space = BlendSpace2D::new(vec![[0.0, 0.0], [1.0, 0.0], [0.0, 1.0]], vec![[0, 1, 2]]).expect("expected test value");
		let weights = space.weights([0.75, 0.75]).expect("expected test value");
		let weight = |sample| {
			weights
				.iter()
				.find(|(weighted, _)| *weighted == sample)
				.map_or(0.0, |(_, weight)| weight)
		};

		assert!((weight(0) - 0.0).abs() < 1.0e-6);
		assert!((weight(1) - 0.5).abs() < 1.0e-6);
		assert!((weight(2) - 0.5).abs() < 1.0e-6);
	}

	#[test]
	fn blend_local_poses_and_spaces_handle_zero_non_finite_and_extreme_inputs() {
		let pose = [transform(4.0, [0.0, 0.0, 0.0, 1.0])];
		let mut output = [transform(9.0, [0.0, 0.0, 0.0, 1.0])];

		// Empty poses, all-zero weights, negative/NaN weights do not panic and reset to identity.
		blend_local_poses(&[], &[], &mut output);
		assert_eq!(output[0], LocalTransform::identity());
		blend_local_poses(&[&pose], &[0.0], &mut output);
		assert_eq!(output[0], LocalTransform::identity());
		blend_local_poses(&[&pose], &[f32::NAN], &mut output);
		assert_eq!(output[0], LocalTransform::identity());
		// Overflowing sum of finite positive weights normalizes cleanly via f64.
		blend_local_poses(&[&pose, &pose], &[f32::MAX, f32::MAX], &mut output);
		assert_eq!(output[0].translation, math::Vector::new(4.0, 0.0, 0.0));

		// Extreme 1D span [-f32::MAX, f32::MAX] does not overflow span to Infinity/NaN.
		let wide_1d = BlendSpace1D::new(vec![-f32::MAX, f32::MAX]).expect("valid 1D space");
		let weights = wide_1d.weights(0.0).expect("finite query");
		assert_eq!(weights.iter().count(), 2);
		for (_, w) in weights.iter() {
			assert!(w.is_finite() && (w - 0.5).abs() < 1e-5, "{w}");
		}

		// Huge 2D coordinates stay finite and normalized.
		let wide_2d = BlendSpace2D::new(
			vec![[0.0, 0.0], [1e20, 0.0], [0.0, 1e20]],
			vec![[0, 1, 2]],
		)
		.expect("valid 2D space");
		let w2 = wide_2d.weights([1e20, 1e20]).expect("finite query");
		let total: f32 = w2.iter().map(|(_, w)| w).sum();
		assert!((total - 1.0).abs() < 1e-4, "{total}");
	}
}
