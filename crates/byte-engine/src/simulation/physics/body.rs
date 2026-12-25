use math::{Point, Vector};

use crate::simulation::physics::{LocalSpace, collider::Shapes};

/// The `Body` struct describes the non-spatial properties used to create a physics body.
///
/// Send this payload through a physics body factory, then publish a
/// [`crate::simulation::space::transform::TransformationUpdate`] with the same handle to place it in the world.
#[derive(Debug, Clone)]
pub struct Body {
	pub(crate) body_type: BodyTypes,
	pub(crate) shape: Shapes,
	pub(crate) velocity: Vector,
	pub(crate) mass: f32,
	pub(crate) center_of_mass: Point<LocalSpace>,
	pub(crate) elasticity: f32,
	pub(crate) friction: f32,
	pub(crate) rotates: bool,
	pub(crate) gravity: bool,
}

impl Body {
	/// Creates a body payload with default material and motion properties.
	///
	/// The center of mass starts in the middle of `shape`: the `center` of a [`Shapes::Capsule`], the
	/// [`crate::simulation::physics::ConvexHull::center_of_mass`] of a [`Shapes::ConvexHull`], the
	/// [`crate::simulation::physics::HullSet::center_of_mass`] of a [`Shapes::HullSet`], and the collider origin for the
	/// other shapes.
	pub fn new(body_type: BodyTypes, shape: Shapes) -> Self {
		Self {
			body_type,
			velocity: Vector::zero(),
			mass: 1.0,
			center_of_mass: match &shape {
				Shapes::ConvexHull(hull) => hull.center_of_mass(),
				Shapes::HullSet(set) => set.center_of_mass(),
				Shapes::Cone { height, apex, .. } => *apex + Vector::new(0.0, 0.0, height * 0.75),
				_ => shape.bounds().center(),
			},
			shape,
			elasticity: 0.1,
			friction: 0.5,
			rotates: true,
			gravity: body_type == BodyTypes::Dynamic,
		}
	}

	/// Returns this payload with a replacement world-space linear velocity.
	pub fn with_velocity(self, velocity: Vector) -> Self {
		Self { velocity, ..self }
	}

	/// Returns this payload with a replacement mass in kilograms.
	pub fn with_mass(self, mass: f32) -> Self {
		Self { mass, ..self }
	}

	/// Returns this payload with replacement collision elasticity, clamped to `[0, 1]` (non-finite values become `0`).
	pub fn with_elasticity(self, elasticity: f32) -> Self {
		let elasticity = if elasticity.is_finite() {
			elasticity.clamp(0.0, 1.0)
		} else {
			0.0
		};
		Self { elasticity, ..self }
	}

	/// Returns this payload with replacement collision friction, clamped to finite non-negative values (invalid values become `0`).
	pub fn with_friction(self, friction: f32) -> Self {
		let friction = if friction.is_finite() && friction > 0.0 {
			friction
		} else {
			0.0
		};
		Self { friction, ..self }
	}

	/// Returns this payload with the body rotating or not.
	///
	/// A body that rotates is turned by its contacts, and its shape collides turned the way the body is. A body that
	/// does not is only ever moved by its contacts, and its shape collides as it was made whatever the body's
	/// orientation is. Turn rotation off for a character, so that its capsule stays upright when it is pushed and
	/// while an animation turns its transform.
	pub fn with_rotation(self, rotates: bool) -> Self {
		Self { rotates, ..self }
	}

	/// Returns this payload with gravity pulling the body or not. Gravity starts on for a
	/// [`BodyTypes::Dynamic`] body and off for the others.
	///
	/// Turn it on for a [`BodyTypes::Kinematic`] character so that it falls when nothing holds it up and keeps to
	/// the ground as it walks down. Turn it off for a dynamic body that floats.
	pub fn with_gravity(self, gravity: bool) -> Self {
		Self { gravity, ..self }
	}

	/// Returns how this body responds to simulation.
	pub fn body_type(&self) -> BodyTypes {
		self.body_type
	}

	/// Returns the center of mass relative to the collider origin.
	pub fn center_of_mass(&self) -> Point<LocalSpace> {
		self.center_of_mass
	}
}

/// The `BodyTypes` enum selects how a physics body responds to forces and collisions.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum BodyTypes {
	/// Ignores forces and collision resolution.
	Static,
	/// Moves where its author sends it, sliding along static and kinematic bodies in its way, and pushes dynamic
	/// bodies aside without being pushed back.
	///
	/// Use it for a character that animation or input moves: create the body with
	/// [`Body::with_rotation`] off and, for one that walks, [`Body::with_gravity`] on. The first
	/// [`crate::simulation::space::transform::TransformationUpdate`] places it; send each later one as the
	/// position it should move to, and read back the transform that the physics step publishes for it, which is
	/// where it got to.
	Kinematic,
	/// Responds to forces and collision resolution.
	Dynamic,
	/// Detects overlaps with non-sensor bodies without blocking movement, ray queries, or collision resolution.
	///
	/// Place and move it with [`crate::simulation::space::transform::TransformationUpdate`], and listen for
	/// [`crate::simulation::physics::OverlapEvent`] on the world scope to react when bodies enter or leave it.
	Sensor,
}
