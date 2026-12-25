use crate::{Point, WorldSpace};

/// The `Sphere` struct represents a spherical volume in one coordinate space for containment and collision queries.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct Sphere<Space = WorldSpace> {
	center: Point<Space>,
	radius: f32,
}

impl<Space> Sphere<Space> {
	/// Creates a sphere with `center` and `radius`.
	pub fn new(center: Point<Space>, radius: f32) -> Self {
		Self { center, radius }
	}

	/// Returns the center point.
	pub fn center(&self) -> Point<Space> {
		self.center
	}

	/// Returns the radius.
	pub fn radius(&self) -> f32 {
		self.radius
	}

	/// Returns whether `point` is inside this sphere or on its surface.
	pub fn contains_point(&self, point: Point<Space>) -> bool {
		self.radius.is_finite()
			&& self.radius >= 0.0
			&& crate::is_finite(self.center)
			&& crate::is_finite(point)
			&& (self.center - point).length_squared() <= self.radius * self.radius
	}

	/// Returns whether this sphere touches or overlaps `other`.
	pub fn intersects(&self, other: &Self) -> bool {
		if !self.radius.is_finite()
			|| self.radius < 0.0
			|| !other.radius.is_finite()
			|| other.radius < 0.0
			|| !crate::is_finite(self.center)
			|| !crate::is_finite(other.center)
		{
			return false;
		}
		let radius_sum = self.radius + other.radius;
		(self.center - other.center).length_squared() <= radius_sum * radius_sum
	}
}

#[cfg(test)]
mod tests {
	use super::Sphere;
	use crate::{Point, WorldSpace};

	#[test]
	fn intersection_is_symmetric_and_includes_tangency() {
		let sphere: Sphere<WorldSpace> = Sphere::new(Point::origin(), 2.0);
		let tangent = Sphere::new(Point::new(3.0, 0.0, 0.0), 1.0);
		let separated = Sphere::new(Point::new(3.001, 0.0, 0.0), 1.0);

		assert!(sphere.intersects(&tangent));
		assert!(!sphere.intersects(&separated));
		assert_eq!(sphere.intersects(&tangent), tangent.intersects(&sphere));
	}

	#[test]
	fn negative_and_non_finite_radii_or_positions_never_contain_or_intersect() {
		let negative: Sphere<WorldSpace> = Sphere::new(Point::origin(), -1.0);
		let valid = Sphere::new(Point::origin(), 2.0);
		let nan_radius = Sphere::new(Point::origin(), f32::NAN);
		let inf_radius = Sphere::new(Point::origin(), f32::INFINITY);
		let nan_center = Sphere::new(Point::new(f32::NAN, 0.0, 0.0), 1.0);

		assert!(!negative.contains_point(Point::origin()));
		assert!(!nan_radius.contains_point(Point::origin()));
		assert!(!inf_radius.contains_point(Point::origin()));
		assert!(!nan_center.contains_point(Point::origin()));
		assert!(!valid.contains_point(Point::new(f32::NAN, 0.0, 0.0)));
		assert!(!valid.contains_point(Point::new(f32::INFINITY, 0.0, 0.0)));

		assert!(!negative.intersects(&negative));
		assert!(!negative.intersects(&valid));
		assert!(!valid.intersects(&negative));
		assert!(!nan_radius.intersects(&valid));
		assert!(!inf_radius.intersects(&valid));
		assert!(!nan_center.intersects(&valid));

		// A zero-radius sphere still contains its exact center and touches a sphere covering it.
		let point_sphere: Sphere<WorldSpace> = Sphere::new(Point::origin(), 0.0);
		assert!(point_sphere.contains_point(Point::origin()));
		assert!(!point_sphere.contains_point(Point::new(0.001, 0.0, 0.0)));
		assert!(point_sphere.intersects(&valid));
	}
}
