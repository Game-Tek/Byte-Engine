use crate::serialization::serialize_as_array;
use crate::{Point, Vector, WorldSpace};

/// The `AABB` struct represents an axis-aligned volume in one coordinate space for broad-phase and contact queries.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct AABB<Space = WorldSpace> {
	min: Point<Space>,
	max: Point<Space>,
}

impl<Space> AABB<Space> {
	/// Creates an axis-aligned box from two opposite corners.
	///
	/// The constructor orders each coordinate, so callers can pass the corners in either order. Any `NaN` coordinate
	/// is preserved on that axis rather than silently discarded.
	pub fn new(first: Point<Space>, second: Point<Space>) -> Self {
		let (first, second) = (first.to_array(), second.to_array());
		Self {
			min: Point::from_array(std::array::from_fn(|axis| min_component(first[axis], second[axis]))),
			max: Point::from_array(std::array::from_fn(|axis| max_component(first[axis], second[axis]))),
		}
	}

	/// Creates an axis-aligned box from its center and non-negative half extents.
	pub fn from_center_and_half_extents(center: Point<Space>, half_extents: Vector<Space>) -> Self {
		Self::new(center - half_extents, center + half_extents)
	}

	/// Returns the smallest corner.
	pub fn min(&self) -> Point<Space> {
		self.min
	}

	/// Returns the largest corner.
	pub fn max(&self) -> Point<Space> {
		self.max
	}

	/// Returns the box center.
	pub fn center(&self) -> Point<Space> {
		self.min + (self.max - self.min) * 0.5
	}

	/// Returns the distance from the center to each face.
	pub fn half_extents(&self) -> Vector<Space> {
		(self.max - self.min) * 0.5
	}

	/// Returns the smallest box that holds both this box and `other`, such as to bound a model by its parts' boxes.
	pub fn union(&self, other: &Self) -> Self {
		let (a_min, a_max) = (self.min.to_array(), self.max.to_array());
		let (b_min, b_max) = (other.min.to_array(), other.max.to_array());
		Self {
			min: Point::from_array(std::array::from_fn(|axis| min_component(a_min[axis], b_min[axis]))),
			max: Point::from_array(std::array::from_fn(|axis| max_component(a_max[axis], b_max[axis]))),
		}
	}

	/// Returns whether every corner coordinate is finite and `min <= max` on every axis.
	pub(crate) fn is_valid(&self) -> bool {
		let (min, max) = (self.min.to_array(), self.max.to_array());
		(0..3).all(|axis| min[axis].is_finite() && max[axis].is_finite() && min[axis] <= max[axis])
	}

	/// Returns the smallest and largest corners as the arrays this box is stored as.
	fn to_array(&self) -> [[f32; 3]; 2] {
		[self.min.to_array(), self.max.to_array()]
	}

	/// Returns whether `point` is inside this box or on its boundary.
	pub fn contains_point(&self, point: Point<Space>) -> bool {
		self.is_valid()
			&& crate::is_finite(point)
			&& point.x() >= self.min.x()
			&& point.x() <= self.max.x()
			&& point.y() >= self.min.y()
			&& point.y() <= self.max.y()
			&& point.z() >= self.min.z()
			&& point.z() <= self.max.z()
	}
}

fn min_component(first: f32, second: f32) -> f32 {
	if first.is_nan() || second.is_nan() {
		f32::NAN
	} else {
		first.min(second)
	}
}

fn max_component(first: f32, second: f32) -> f32 {
	if first.is_nan() || second.is_nan() {
		f32::NAN
	} else {
		first.max(second)
	}
}

#[cfg(test)]
mod tests {
	use super::AABB;

	#[test]
	fn a_union_holds_both_boxes() {
		let a: AABB<WorldSpace> = AABB::new(Point::new(-1.0, 0.0, 0.0), Point::new(0.0, 1.0, 1.0));
		let b = AABB::new(Point::new(0.5, -2.0, 0.5), Point::new(2.0, 0.5, 0.75));
		let both = a.union(&b);
		assert_eq!(both.min(), Point::new(-1.0, -2.0, 0.0));
		assert_eq!(both.max(), Point::new(2.0, 1.0, 1.0));
		assert_eq!(both, b.union(&a));
	}
	use crate::{Point, Vector, WorldSpace};

	#[test]
	fn constructors_order_corners_and_preserve_center_and_extents() {
		let aabb: AABB<WorldSpace> = AABB::new(Point::new(3.0, -2.0, 4.0), Point::new(-1.0, 6.0, 2.0));

		assert_eq!(aabb.min(), Point::new(-1.0, -2.0, 2.0));
		assert_eq!(aabb.max(), Point::new(3.0, 6.0, 4.0));
		assert_eq!(aabb.half_extents(), Vector::new(2.0, 4.0, 1.0));
		let center = Point::new(-3.0, 4.0, 9.0);
		let half_extents = Vector::new(2.0, 5.0, 1.5);
		let centered: AABB<WorldSpace> = AABB::from_center_and_half_extents(center, half_extents);

		assert_eq!(centered.center(), center);
		assert_eq!(centered.half_extents(), half_extents);
	}

	#[test]
	fn containment_includes_faces_and_rejects_each_outside_axis() {
		let aabb: AABB<WorldSpace> = AABB::new(Point::new(-1.0, -2.0, -3.0), Point::new(4.0, 5.0, 6.0));

		assert!(aabb.contains_point(Point::new(-1.0, 5.0, 6.0)));
		assert!(aabb.contains_point(Point::new(4.0, -2.0, -3.0)));
		assert!(!aabb.contains_point(Point::new(-1.01, 0.0, 0.0)));
		assert!(!aabb.contains_point(Point::new(0.0, 5.01, 0.0)));
		assert!(!aabb.contains_point(Point::new(0.0, 0.0, 6.01)));
	}

	#[test]
	fn non_finite_boxes_and_points_never_report_containment() {
		let finite: AABB<WorldSpace> = AABB::new(Point::new(-1.0, -1.0, -1.0), Point::new(1.0, 1.0, 1.0));
		assert!(!finite.contains_point(Point::new(f32::NAN, 0.0, 0.0)));
		assert!(!finite.contains_point(Point::new(f32::INFINITY, 0.0, 0.0)));

		let nan_first: AABB<WorldSpace> = AABB::new(Point::new(f32::NAN, 0.0, 0.0), Point::new(1.0, 1.0, 1.0));
		let nan_second: AABB<WorldSpace> = AABB::new(Point::new(1.0, 1.0, 1.0), Point::new(f32::NAN, 0.0, 0.0));
		let inf_box: AABB<WorldSpace> = AABB::new(Point::new(f32::NEG_INFINITY, 0.0, 0.0), Point::new(f32::INFINITY, 1.0, 1.0));
		assert!(!nan_first.contains_point(Point::new(1.0, 0.5, 0.5)));
		assert!(!nan_second.contains_point(Point::new(1.0, 0.5, 0.5)));
		assert!(!inf_box.contains_point(Point::new(0.0, 0.5, 0.5)));
		assert!(!finite.union(&nan_first).contains_point(Point::origin()));
	}
}

serialize_as_array!(
	AABB<Space>,
	[[f32; 3]; 2],
	to_array,
	from: |[min, max]: [[f32; 3]; 2]| AABB::new(Point::from_array(min), Point::from_array(max)),
	Space
);
