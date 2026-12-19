//! Branded, allocation-free three-dimensional geometry for Byte-Engine.
//!
//! Use [`Point`] for locations, [`Vector`] for displacements, and [`UnitVector`] for normals and directions. Space brands prevent accidental operations across coordinate systems; game domains define their own brands and use them as the `Space` parameter.
//!
//! # Direction and rotation conversions
//!
//! Choose the path that matches the information you have:
//!
//! - [`Vector`] → [`UnitVector`]: call [`Vector::normalized`] when an arbitrary displacement must become a checked direction.
//! - [`UnitVector`] → [`Orientation`]: call [`orientation_from_direction`] or [`Orientation::from`]. The result turns the engine's +Z forward axis toward the direction and has no roll.
//! - [`Orientation`] → [`UnitVector`]: call [`direction_from_orientation`] to rotate the engine's +Z forward axis. This returns the facing direction and discards roll.
//! - [`Quaternion`] → [`Orientation`]: call [`Orientation::try_from_maths`] to validate and normalize quaternion data from an integration boundary.
//! - [`Orientation`] → [`Quaternion`]: call [`Orientation::into_maths`] when an integration requires the raw quaternion.
//! - [`Orientation`] → [`Matrix`]: call [`Orientation::into_matrix`] when rendering or physics requires a homogeneous rotation matrix.
//! - axis and angle → [`Orientation`]: call [`Orientation::try_from_axis_angle`]. Use [`from_rotation`] only when the destination specifically requires a matrix.
//! - [`Degrees`] ↔ [`Radians`]: call [`Degrees::to_radians`] or [`Radians::to_degrees`]. APIs use
//!   the unit they require, so construct the matching branded value at an input boundary.
//!
//! A direction does not contain roll, so converting an [`Orientation`] to a [`UnitVector`] and back cannot preserve the original orientation. Keep an [`Orientation`] when you need the complete rotation.
//!
//! ## One-way conversions
//!
//! The crate does not decompose a [`Matrix`] into an [`Orientation`], [`UnitVector`], or axis and
//! angle. A matrix can also contain projection state, so those conversions need validation and
//! choices that the current API does not make. Retain the source [`Orientation`], [`UnitVector`], or
//! axis and angle if you will need it after building a matrix. An [`AffineMatrix`] built from a
//! scale, rotation, and translation splits back into them with
//! [`AffineMatrix::to_scale_rotation_translation`], which drops any shear.
//! The crate also does not extract an axis and angle from an [`Orientation`].

mod affine;
mod angle;
mod geometry;
mod orientation;
mod scale;
mod serialization;

pub mod aabb;
pub mod capsule;
pub mod collision;
pub mod convex_hull;
pub mod oriented_box;
pub mod plane;
pub mod ray;
pub mod sphere;

pub use aabb::AABB;
pub use affine::AffineMatrix;
pub use angle::{Degrees, Radians};
pub use capsule::Capsule;
pub use geometry::{
	NormalizationError, Point, UnitVector, Vector, WorldSpace, barycentric_xz, closest_point_on_segment_xz, distance_xz,
	is_finite, line_fraction_xz, point_along_xz, point_on_segment_xz, polygon_area_xz, segments_crossing_xz,
	segments_intersect_xz, signed_area_xz, signed_distance_to_line_xz, split_convex_polygon_xz,
};
/// Raw 4-by-4 matrix storage for transforms and projection boundaries.
///
/// Use [`Orientation::into_matrix`] to convert a checked rotation, [`from_rotation`] to build a
/// rotation directly from an axis and angle, or [`from_normal`] to align the +Z basis with a
/// [`UnitVector`]. Prefer [`Orientation`] while composing rotations because it preserves the
/// rotation invariant without carrying translation, scale, or projection state.
///
/// There is no checked `Matrix` → [`Orientation`] or `Matrix` → [`UnitVector`] conversion. Retain
/// the source representation if you will need to recover it later.
pub use maths_rs::Mat4f as Matrix;
/// Raw quaternion storage for serialization and `maths-rs` integration boundaries.
///
/// Convert raw data to a checked [`Orientation`] with [`Orientation::try_from_maths`]. Convert an
/// orientation back with [`Orientation::into_maths`]. If you only have a facing [`UnitVector`], use
/// [`orientation_from_direction`] instead of constructing quaternion components directly.
pub use maths_rs::Quatf as Quaternion;
use maths_rs::mat::MatNew4;
pub use orientation::{Orientation, OrientationError};
pub use oriented_box::OrientedBox;
pub use plane::Plane;
pub use ray::Ray;
pub use scale::Scale;
pub use sphere::Sphere;

/// Asserts that two floating-point values differ by no more than an explicit epsilon.
///
/// The expressions are evaluated once. The assertion fails for non-finite values so tests do not silently accept `NaN`.
#[macro_export]
macro_rules! assert_float_eq_with_epsilon {
	(@check $left:expr, $right:expr, $epsilon:expr, $suffix:expr) => {
		match (&$left, &$right, &$epsilon) {
			(left, right, epsilon) => {
				let difference = (*left as f64 - *right as f64).abs();
				let epsilon = *epsilon as f64;
				if !difference.is_finite() || !epsilon.is_finite() || epsilon < 0.0 || difference > epsilon {
					panic!(
						"assertion failed: values are not within epsilon\n  left: `{:?}`,\n right: `{:?}`,\n difference: `{difference:?}`,\n epsilon: `{epsilon:?}`{}",
						*left, *right, $suffix,
					);
				}
			}
		}
	};
	($left:expr, $right:expr, $epsilon:expr $(,)?) => {
		$crate::assert_float_eq_with_epsilon!(@check $left, $right, $epsilon, "")
	};
	($left:expr, $right:expr, $epsilon:expr, $($arg:tt)+) => {
		$crate::assert_float_eq_with_epsilon!(@check $left, $right, $epsilon, format_args!("\n{}", format_args!($($arg)+)))
	};
}

/// Asserts that two floating-point values differ by no more than `0.001`.
#[macro_export]
macro_rules! assert_float_eq {
	($left:expr, $right:expr $(,)?) => {
		$crate::assert_float_eq_with_epsilon!($left, $right, 0.001)
	};
	($left:expr, $right:expr, $($arg:tt)+) => {
		$crate::assert_float_eq_with_epsilon!($left, $right, 0.001, $($arg)+)
	};
}

/// Asserts that two branded geometry values have near-equal x, y, and z components.
///
/// The values can be [`Point`], [`Vector`], or [`UnitVector`] values in the same space.
#[macro_export]
macro_rules! assert_geometry_near {
	($left:expr, $right:expr $(,)?) => {
		match (&$left, &$right) {
			(left, right) => {
				$crate::assert_float_eq!(left.x(), right.x(), "x component differs");
				$crate::assert_float_eq!(left.y(), right.y(), "y component differs");
				$crate::assert_float_eq!(left.z(), right.z(), "z component differs");
			}
		}
	};
	($left:expr, $right:expr, $($arg:tt)+) => {
		match (&$left, &$right) {
			(left, right) => {
				$crate::assert_float_eq!(left.x(), right.x(), $($arg)+);
				$crate::assert_float_eq!(left.y(), right.y(), $($arg)+);
				$crate::assert_float_eq!(left.z(), right.z(), $($arg)+);
			}
		}
	};
}

/// Returns whether two directions are nearly parallel or anti-parallel.
pub fn are_colinear<Space>(first: UnitVector<Space>, second: UnitVector<Space>) -> bool {
	first.dot(second.into_vector()).abs() > 0.99
}

/// Returns an orthonormal matrix whose +Z forward basis follows `normal`.
///
/// Use [`orientation_from_direction`] instead when you need an [`Orientation`]. Both conversions
/// choose a deterministic upright basis because a single direction does not contain roll.
/// There is no matching [`Matrix`] → [`UnitVector`] conversion, so retain `normal` if you will need
/// the direction later.
pub fn from_normal<Space>(normal: UnitVector<Space>) -> Matrix {
	let up = UnitVector::y_axis();
	let reference = if are_colinear(normal, up) { UnitVector::z_axis() } else { up };
	// `UnitVector` values are finite and unit length; the non-colinear reference makes both cross products nonzero.
	let x_basis = maths_rs::normalize(maths_rs::cross(normal.into_maths(), reference.into_maths()));
	let y_basis = maths_rs::normalize(maths_rs::cross(normal.into_maths(), x_basis));

	Matrix::from((
		maths_rs::Vec4f::from((x_basis, 0.0)),
		maths_rs::Vec4f::from((y_basis, 0.0)),
		maths_rs::Vec4f::from((normal.into_maths(), 0.0)),
		maths_rs::Vec4f::from((0.0, 0.0, 0.0, 1.0)),
	))
}

/// Builds a rotation matrix around a checked axis.
///
/// Use [`Orientation::try_from_axis_angle`] when you need to compose or retain the rotation. Call
/// this function when the destination specifically requires a [`Matrix`].
///
/// There is no matching matrix-to-axis-angle conversion. Retain `axis` and `angle` if you will
/// need them later.
pub fn from_rotation<Space>(axis: UnitVector<Space>, angle: Radians) -> Matrix {
	let c = angle.cos();
	let s = -angle.sin();
	let one_minus_c = 1.0 - c;
	let x = axis.x();
	let y = axis.y();
	let z = axis.z();

	Matrix::new(
		c + x * x * one_minus_c,
		x * y * one_minus_c - z * s,
		x * z * one_minus_c + y * s,
		0.0,
		y * x * one_minus_c + z * s,
		c + y * y * one_minus_c,
		y * z * one_minus_c - x * s,
		0.0,
		z * x * one_minus_c - y * s,
		z * y * one_minus_c + x * s,
		c + z * z * one_minus_c,
		0.0,
		0.0,
		0.0,
		0.0,
		1.0,
	)
}

/// Returns the shortest checked orientation from the engine +Z forward axis to `direction`.
///
/// The direction does not specify roll, so this conversion chooses the shortest rotation. Use
/// [`Orientation::try_from_axis_angle`] when you must control the rotation axis, or retain an
/// existing [`Orientation`] when roll must survive. Convert back with [`direction_from_orientation`].
pub fn orientation_from_direction<Space>(direction: UnitVector<Space>) -> Orientation {
	let forward = UnitVector::z_axis();
	let alignment = forward.dot(direction.into_vector()).clamp(-1.0, 1.0);

	// Opposite directions have no unique rotation axis, so use x for deterministic output.
	let quaternion = if alignment <= -1.0 + f32::EPSILON {
		Quaternion::from_axis_angle(UnitVector::<Space>::x_axis().into_maths(), std::f32::consts::PI)
	} else {
		let axis = forward.cross(direction.into_vector());
		maths_rs::normalize(Quaternion::new(axis.x(), axis.y(), axis.z(), 1.0 + alignment))
	};

	// Checked finite unit vectors always produce a finite, non-zero rotation.
	Orientation::try_from_maths(quaternion).expect("checked directions produce valid orientations")
}

/// Returns the checked world-space direction produced by rotating the engine +Z forward axis.
///
/// This extracts facing but not roll. Use [`Orientation::into_matrix`] or
/// [`Orientation::into_maths`] when the complete rotation must survive the conversion. Convert a
/// facing direction back with [`orientation_from_direction`].
pub fn direction_from_orientation(orientation: Orientation) -> UnitVector {
	let rotated_forward = orientation.rotate_vector(UnitVector::<WorldSpace>::z_axis().into_vector());

	// A valid orientation preserves the finite, non-zero length of the forward unit vector.
	rotated_forward
		.normalized()
		.expect("valid orientations preserve unit directions")
}

/// Returns a left-handed perspective projection matrix from a vertical field of view in degrees.
///
/// The resulting matrix uses a zero-to-one depth range.
pub fn projection_matrix(fov: Degrees, aspect_ratio: f32, near_plane: f32, far_plane: f32) -> Matrix {
	let h = 1.0 / (fov.to_radians() * 0.5).tan();
	let w = h / aspect_ratio;
	let range = far_plane - near_plane;
	let a = -near_plane / range;
	let b = near_plane * far_plane / range;

	Matrix::from((
		maths_rs::Vec4f::from((w, 0.0, 0.0, 0.0)),
		maths_rs::Vec4f::from((0.0, h, 0.0, 0.0)),
		maths_rs::Vec4f::from((0.0, 0.0, a, b)),
		maths_rs::Vec4f::from((0.0, 0.0, 1.0, 0.0)),
	))
}

/// Returns a left-handed perspective projection matrix whose frustum is bounded by four field-of-view tangents.
///
/// Use it for views whose frustum isn't centered on the view direction, such as the eyes of an XR display. `tan_left`
/// and `tan_down` are negative for a frustum that contains the view direction. A point at depth `d` maps to clip x of
/// −1 at `d * tan_left` and 1 at `d * tan_right`, and to clip y of −1 at `d * tan_down` and 1 at `d * tan_up`. Depth
/// is reversed as in [`projection_matrix`], which this function equals when the tangents are symmetric.
pub fn asymmetric_projection_matrix(
	tan_left: f32,
	tan_right: f32,
	tan_up: f32,
	tan_down: f32,
	near_plane: f32,
	far_plane: f32,
) -> Matrix {
	let width = tan_right - tan_left;
	let height = tan_up - tan_down;
	let range = far_plane - near_plane;
	let a = -near_plane / range;
	let b = near_plane * far_plane / range;

	// The w row copies z, so the z column shears the frustum's center off the view direction after the divide.
	Matrix::from((
		maths_rs::Vec4f::from((2.0 / width, 0.0, -(tan_right + tan_left) / width, 0.0)),
		maths_rs::Vec4f::from((0.0, 2.0 / height, -(tan_up + tan_down) / height, 0.0)),
		maths_rs::Vec4f::from((0.0, 0.0, a, b)),
		maths_rs::Vec4f::from((0.0, 0.0, 1.0, 0.0)),
	))
}

/// Returns an orthographic projection matrix for the supplied extents.
pub fn orthographic_matrix(left: f32, right: f32, bottom: f32, top: f32, near_plane: f32, far_plane: f32) -> Matrix {
	let range = far_plane - near_plane;
	Matrix::from((
		maths_rs::Vec4f::from((2.0 / (right - left), 0.0, 0.0, -(right + left) / (right - left))),
		maths_rs::Vec4f::from((0.0, 2.0 / (top - bottom), 0.0, -(top + bottom) / (top - bottom))),
		maths_rs::Vec4f::from((0.0, 0.0, -1.0 / range, far_plane / range)),
		maths_rs::Vec4f::from((0.0, 0.0, 0.0, 1.0)),
	))
}

/// Returns the inverse of `matrix`.
pub fn inverse(matrix: Matrix) -> Matrix {
	use maths_rs::mat::MatInverse as _;

	matrix.inverse()
}

#[cfg(test)]
mod tests {
	use super::*;

	#[test]
	fn from_normal_builds_a_right_handed_orthonormal_basis() {
		for normal in [
			UnitVector::<WorldSpace>::z_axis(),
			UnitVector::<WorldSpace>::y_axis(),
			UnitVector::<WorldSpace>::x_axis(),
			-UnitVector::<WorldSpace>::x_axis(),
		] {
			let basis = from_normal(normal);
			let x = Vector::<WorldSpace>::new(basis[0], basis[1], basis[2]);
			let y = Vector::<WorldSpace>::new(basis[4], basis[5], basis[6]);
			let z = Vector::<WorldSpace>::new(basis[8], basis[9], basis[10]);

			crate::assert_float_eq_with_epsilon!(x.length(), 1.0, 0.0001);
			crate::assert_float_eq_with_epsilon!(y.length(), 1.0, 0.0001);
			crate::assert_float_eq_with_epsilon!(z.length(), 1.0, 0.0001);
			crate::assert_float_eq_with_epsilon!(x.dot(y), 0.0, 0.0001);
			crate::assert_float_eq_with_epsilon!(x.cross(y).dot(z), 1.0, 0.0001);
			crate::assert_geometry_near!(z, normal.into_vector());
		}
	}

	#[test]
	fn orientation_round_trip_preserves_representative_checked_directions() {
		for direction in [
			UnitVector::<WorldSpace>::z_axis(),
			-UnitVector::<WorldSpace>::z_axis(),
			UnitVector::<WorldSpace>::x_axis(),
			UnitVector::<WorldSpace>::y_axis(),
			Vector::<WorldSpace>::new(0.3, -0.4, 0.5).normalized().unwrap(),
		] {
			let resolved = direction_from_orientation(orientation_from_direction(direction));
			crate::assert_geometry_near!(resolved, direction, "orientation round trip must preserve direction");
		}
	}

	#[test]
	fn orientation_from_near_forward_direction_preserves_small_mouse_motion() {
		let yaw = (2.0 / 1024.0) * std::f32::consts::PI;
		let direction = Vector::<WorldSpace>::new(yaw.sin(), 0.0, yaw.cos()).normalized().unwrap();
		let resolved = direction_from_orientation(orientation_from_direction(direction));

		crate::assert_geometry_near!(resolved, direction, "near-forward rotations must retain small input changes");
	}

	/// Projects a view-space point and returns its clip-space position after the perspective divide.
	fn project(matrix: Matrix, point: [f32; 3]) -> [f32; 3] {
		let clip = matrix * maths_rs::Vec4f::new(point[0], point[1], point[2], 1.0);
		[clip.x / clip.w, clip.y / clip.w, clip.z / clip.w]
	}

	#[test]
	fn asymmetric_projection_maps_each_tangent_edge_to_the_clip_edge() {
		let (left, right, up, down) = (-1.05, 0.85, 0.95, -1.15);
		let matrix = asymmetric_projection_matrix(left, right, up, down, 0.1, 100.0);

		for depth in [0.5, 3.0, 40.0] {
			crate::assert_float_eq_with_epsilon!(project(matrix, [depth * left, 0.0, depth])[0], -1.0, 0.0001);
			crate::assert_float_eq_with_epsilon!(project(matrix, [depth * right, 0.0, depth])[0], 1.0, 0.0001);
			crate::assert_float_eq_with_epsilon!(project(matrix, [0.0, depth * down, depth])[1], -1.0, 0.0001);
			crate::assert_float_eq_with_epsilon!(project(matrix, [0.0, depth * up, depth])[1], 1.0, 0.0001);
		}
	}

	#[test]
	fn asymmetric_projection_reverses_depth() {
		let matrix = asymmetric_projection_matrix(-1.0, 0.8, 0.9, -1.1, 0.1, 100.0);

		crate::assert_float_eq_with_epsilon!(project(matrix, [0.0, 0.0, 0.1])[2], 1.0, 0.0001);
		crate::assert_float_eq_with_epsilon!(project(matrix, [0.0, 0.0, 100.0])[2], 0.0, 0.0001);
	}

	#[test]
	fn asymmetric_projection_with_symmetric_tangents_equals_the_field_of_view_projection() {
		let fov = Degrees::new(70.0);
		let aspect_ratio = 0.9;
		let t = (fov.to_radians() * 0.5).tan();
		let asymmetric = asymmetric_projection_matrix(-t * aspect_ratio, t * aspect_ratio, t, -t, 0.1, 100.0);
		let symmetric = projection_matrix(fov, aspect_ratio, 0.1, 100.0);

		for row in 0..4 {
			for column in 0..4 {
				crate::assert_float_eq_with_epsilon!(asymmetric.at(row, column), symmetric.at(row, column), 0.00001);
			}
		}
	}
}
