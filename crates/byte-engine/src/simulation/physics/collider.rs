#![expect(
	clippy::disallowed_types,
	reason = "Not given one owner yet; see \"Give the remaining shared state one owner\" in todo.md"
)]
use std::sync::Arc;

use math::{AABB, Point, Vector};
use maths_rs::Vec3f;

use crate::simulation::physics::{ConvexHull, HullSet, LocalSpace};

/// The `Shapes` enum selects the local-space geometry used for collision detection.
#[derive(Debug, Clone)]
pub enum Shapes {
	/// A spherical collider centered on the local origin.
	Sphere { radius: f32 },
	/// A box represented by local half-extents along the local axes.
	Cube { size: Vector<LocalSpace> },
	/// A capsule: a cylinder along the local y-axis with a half sphere on each end, which suits a standing
	/// character.
	///
	/// On a body that does not rotate, a capsule stays upright whatever the body's orientation, so a character can
	/// face any way, and contacts never tip it over. See [`crate::simulation::physics::Body::with_rotation`].
	Capsule {
		/// The radius of the cylinder and of both caps.
		radius: f32,
		/// The distance from the bottom of the lower cap to the top of the upper one. A height under twice the
		/// radius gives a sphere.
		height: f32,
		/// The middle of the capsule, relative to the collider origin.
		center: Point<LocalSpace>,
	},
	/// A convex solid around the points of a mesh, for a body that should collide as its mesh does without the
	/// mesh's detail. Its corners and edges are rounded by the hull's [`ConvexHull::margin`].
	ConvexHull(Arc<ConvexHull>),
	/// Several convex hulls that move as one solid, for a body whose shape no single hull follows, such as a model
	/// with a notch or a doorway. Each piece is rounded as a lone hull is.
	HullSet(Arc<HullSet>),
	/// A right circular cone with its apex at `apex`, extending along the local +z-axis to a circular base of
	/// `radius` at `height` away.
	Cone {
		/// The radius of the circular base.
		radius: f32,
		/// The distance from the apex to the center of the base along the local +z-axis.
		height: f32,
		/// The tip of the cone, relative to the collider origin.
		apex: Point<LocalSpace>,
	},
}

impl Shapes {
	/// Creates a spherical collider with `radius`.
	pub fn sphere(radius: f32) -> Self {
		Self::Sphere { radius }
	}

	/// Creates a box collider with local half-extents.
	pub fn cube(size: Vector<LocalSpace>) -> Self {
		Self::Cube { size }
	}

	/// Creates an upright capsule collider that is `height` tall, caps included, around `center`.
	///
	/// A character's origin is usually at its feet. Pass a `center` half the height above the origin to stand such
	/// a character's capsule on its origin, then give the shape to [`crate::simulation::physics::Body::new`].
	pub fn capsule(radius: f32, height: f32, center: Point<LocalSpace>) -> Self {
		Self::Capsule { radius, height, center }
	}

	/// Creates a collider from a hull that [`crate::simulation::physics::build_convex_hull`] built from a mesh's vertices, then
	/// give the shape to [`crate::simulation::physics::Body::new`].
	///
	/// Bodies that collide as the same mesh can share one hull: build it once, keep it in an [`Arc`], and pass each
	/// body a clone of that.
	///
	/// The body collides as the hull with its corners and edges rounded by the hull's [`ConvexHull::margin`], which
	/// is two hundredths of a unit or less. Its flat sides are where the hull's are.
	pub fn convex_hull(hull: impl Into<Arc<ConvexHull>>) -> Self {
		Self::ConvexHull(hull.into())
	}

	/// Creates a collider from the pieces [`crate::simulation::physics::build_hull_set`] joined, then give the shape
	/// to [`crate::simulation::physics::Body::new`].
	///
	/// Bodies that collide as the same model can share one set: build it once, keep it in an [`Arc`], and pass each
	/// body a clone of that. A set with one piece costs more than the same hull given to [`Self::convex_hull`].
	pub fn hull_set(set: impl Into<Arc<HullSet>>) -> Self {
		Self::HullSet(set.into())
	}

	/// Returns the convex shapes the narrow phase tests one by one: the pieces of a [`Self::HullSet`], and the
	/// shape itself otherwise.
	#[inline]
	pub(crate) fn parts(&self) -> &[Shapes] {
		match self {
			Self::HullSet(set) => set.pieces(),
			whole => std::slice::from_ref(whole),
		}
	}

	/// Creates a right circular cone collider with its tip at `apex`, extending `height` along the local +z-axis to a
	/// circular base of `radius`.
	pub fn cone(radius: f32, height: f32, apex: Point<LocalSpace>) -> Self {
		Self::Cone { radius, height, apex }
	}

	/// Returns the unit-mass moments of inertia about the collider's local axes.
	///
	/// A sphere, a box, and a capsule are symmetric about the local axes through their middle, so these moments are
	/// the diagonal of their local inertia tensor and every other entry is zero. Bodies invert the tensor by taking
	/// reciprocals of these values. A hull can be off balance about those axes. Its products of inertia, which
	/// [`ConvexHull::inertia_tensor`] has, are left out here.
	// Marked for inlining because the contact solver asks for it in a loop that a call slows down. See
	// `PhysicsBody::inverse_moments`.
	#[inline]
	pub fn principal_inertia(&self) -> Vec3f {
		let half_extents = match self {
			Self::Sphere { radius } => {
				let inertia = sphere_moment(*radius);
				return Vec3f::new(inertia, inertia, inertia);
			}
			Self::Cube { size } => *size,
			Self::Capsule { radius, height, .. } => return capsule_principal_inertia(*radius, *height),
			Self::ConvexHull(hull) => {
				let tensor = hull.inertia_tensor();
				return Vec3f::new(tensor[0][0], tensor[1][1], tensor[2][2]);
			}
			Self::HullSet(set) => {
				let tensor = set.inertia_tensor();
				return Vec3f::new(tensor[0][0], tensor[1][1], tensor[2][2]);
			}
			Self::Cone { radius, height, .. } => {
				let around = 0.3 * radius * radius;
				let across = 0.15 * radius * radius + 0.0375 * height * height;
				return Vec3f::new(across, across, around);
			}
		};
		let x = 2.0 * half_extents.x().abs();
		let y = 2.0 * half_extents.y().abs();
		let z = 2.0 * half_extents.z().abs();
		Vec3f::new((y * y + z * z) / 12.0, (x * x + z * z) / 12.0, (x * x + y * y) / 12.0)
	}

	/// Returns local axis-aligned bounds for this shape.
	// Every step reads the bounds of every body, so this has to stay small enough for the compiler to inline. When
	// one arm called a helper it no longer was, and steps of piles were 5% to 7% slower on an Apple M4.
	pub fn bounds(&self) -> AABB<LocalSpace> {
		let (center, half_extents) = match self {
			Self::Sphere { radius } => (Point::origin(), Vector::new(*radius, *radius, *radius)),
			Self::Cube { size } => (Point::origin(), *size),
			Self::Capsule { radius, height, center } => (*center, Vector::new(*radius, (height * 0.5).max(*radius), *radius)),
			Self::ConvexHull(hull) => (hull.bounds().center(), hull.bounds().half_extents()),
			Self::HullSet(set) => (set.bounds().center(), set.bounds().half_extents()),
			Self::Cone { radius, height, apex } => (
				*apex + Vector::new(0.0, 0.0, height * 0.5),
				Vector::new(*radius, *radius, height * 0.5),
			),
		};
		AABB::from_center_and_half_extents(center, half_extents)
	}

	/// Returns how far the shape reaches from its middle where it is thinnest: the radius of a sphere and of a
	/// capsule, the smallest half size of a box and of the box around a hull, and the least of its pieces for a hull
	/// set.
	///
	/// A body that moves further than this in a step can end the step on the far side of a thin body without ever
	/// overlapping it. [`crate::simulation::physics::PhysicsBody::outruns_its_shape`] compares a step's travel with it.
	pub(crate) fn thinnest_reach(&self) -> f32 {
		let half_sizes = match self {
			Self::Sphere { radius } | Self::Capsule { radius, .. } => return *radius,
			Self::Cube { size } => *size,
			Self::ConvexHull(hull) => hull.bounds().half_extents(),
			// A fast body can pass through the thinnest piece, whatever the size of the set.
			Self::HullSet(set) => {
				return set.pieces().iter().map(Shapes::thinnest_reach).fold(f32::INFINITY, f32::min);
			}
			Self::Cone { radius, height, .. } => return radius.min(height * 0.5),
		};
		half_sizes.to_array().into_iter().map(f32::abs).fold(f32::INFINITY, f32::min)
	}
}

/// Returns the unit-mass moment of inertia of a solid sphere about any axis through its middle.
pub(crate) fn sphere_moment(radius: f32) -> f32 {
	0.4 * radius * radius
}

/// Returns how far the center of each cap of a capsule is from its middle, which is half the length of the cylinder
/// between the caps. A capsule no taller than it is wide has no cylinder, so its caps share one center.
pub(crate) fn capsule_reach(radius: f32, height: f32) -> f32 {
	(height * 0.5 - radius).max(0.0)
}

/// Returns the unit-mass moments of inertia of a solid capsule about the local axes through its middle.
#[inline]
fn capsule_principal_inertia(radius: f32, height: f32) -> Vec3f {
	if !radius.is_finite() || !height.is_finite() || radius < 0.0 || height < 0.0 {
		return Vec3f::new(0.0, 0.0, 0.0);
	}
	// A solid capsule is a cylinder between two half spheres. Each has the share of the mass that it has of the
	// volume, which is as `1.5 * length` to `2 * radius`.
	let length = 2.0 * capsule_reach(radius, height);
	let total = 1.5 * length + 2.0 * radius;
	if !total.is_finite() || total <= 0.0 {
		return Vec3f::new(0.0, 0.0, 0.0);
	}
	let cylinder = 1.5 * length / total;
	let caps = 1.0 - cylinder;
	let around = (0.5 * cylinder + 0.4 * caps) * radius * radius;
	// The caps sit half the cylinder's length from the middle, which adds to how much they resist turning end over
	// end.
	let across = cylinder * (length * length / 12.0 + radius * radius / 4.0)
		+ caps * (0.4 * radius * radius + length * length / 4.0 + 0.375 * length * radius);
	Vec3f::new(across, around, across)
}

#[cfg(test)]
mod tests {
	use super::*;
	use crate::simulation::physics::{Body, BodyTypes};

	#[test]
	fn a_capsule_reaches_its_height_and_radius_around_its_center_of_mass() {
		// A character 1.8 tall whose origin is at its feet.
		let center = Point::new(0.0, 0.9, 0.0);
		let bounds = Shapes::capsule(0.3, 1.8, center).bounds();
		assert!((bounds.min() - Point::new(-0.3, 0.0, -0.3)).length() <= 1e-6);
		assert!((bounds.max() - Point::new(0.3, 1.8, 0.3)).length() <= 1e-6);

		let body = Body::new(BodyTypes::Dynamic, Shapes::capsule(0.3, 1.8, center));
		assert!((body.center_of_mass() - center).length() <= 1e-6);
		assert_eq!(
			Body::new(BodyTypes::Dynamic, Shapes::sphere(1.0)).center_of_mass(),
			Point::origin()
		);
	}

	#[test]
	fn a_tall_capsule_is_harder_to_turn_end_over_end_than_around_its_length() {
		// A capsule no taller than it is wide is a sphere.
		let capsule = Shapes::capsule(0.5, 0.4, Point::origin());
		let sphere = Shapes::sphere(0.5);
		assert_eq!(capsule.bounds(), sphere.bounds());
		assert_eq!(capsule.principal_inertia(), sphere.principal_inertia());

		let moments = Shapes::capsule(0.3, 1.8, Point::origin()).principal_inertia();

		assert!(moments.x > moments.y);
		assert_eq!(moments.x, moments.z);
		// It is slimmer than a sphere as tall as it and no slimmer than a rod as tall as it, whose moment about its
		// middle is a twelfth of its length squared.
		assert!(moments.x < 0.4 * 0.9 * 0.9);
		assert!(moments.x > 1.8 * 1.8 / 12.0 * 0.5);
	}

	#[test]
	fn a_cone_reaches_its_radius_and_height_from_its_apex_along_positive_z() {
		let apex = Point::new(0.0, 1.6, 0.0);
		let cone = Shapes::cone(4.0, 10.0, apex);
		let bounds = cone.bounds();
		assert!((bounds.min() - Point::new(-4.0, -2.4, 0.0)).length() <= 1e-5);
		assert!((bounds.max() - Point::new(4.0, 5.6, 10.0)).length() <= 1e-5);

		let body = Body::new(BodyTypes::Dynamic, cone.clone());
		assert!((body.center_of_mass() - Point::new(0.0, 1.6, 7.5)).length() <= 1e-5);

		let moments = cone.principal_inertia();
		assert!((moments.z - 0.3 * 16.0).abs() <= 1e-5);
		assert_eq!(moments.x, moments.y);
		assert!((moments.x - (0.15 * 16.0 + 0.0375 * 100.0)).abs() <= 1e-5);
	}

	#[test]
	fn degenerate_and_zero_extent_shapes_produce_finite_principal_inertia() {
		let shapes = [
			Shapes::capsule(0.0, 0.0, Point::origin()),
			Shapes::capsule(0.0, 2.0, Point::origin()),
			Shapes::capsule(-1.0, 1.0, Point::origin()),
			Shapes::capsule(f32::NAN, 1.0, Point::origin()),
			Shapes::sphere(0.0),
			Shapes::cube(Vector::zero()),
			Shapes::cone(0.0, 0.0, Point::origin()),
		];
		for shape in shapes {
			let moments = shape.principal_inertia();
			assert!(
				moments.x.is_finite() && moments.y.is_finite() && moments.z.is_finite(),
				"non-finite moments {moments:?} for {shape:?}"
			);
			assert!(
				moments.x >= 0.0 && moments.y >= 0.0 && moments.z >= 0.0,
				"negative moments {moments:?} for {shape:?}"
			);
		}
	}
}
