//! Physics contracts and the built-in Dynabit simulation.
//!
//! Create a [`Physics`] system on the world scope and step it from the application loop.
//! Create [`Body`] payloads for entities that participate in simulation. Collider
//! geometry uses [`LocalSpace`], while simulated positions, velocities, and contacts
//! remain in the engine world space. Publish a transform under the same entity handle
//! to place the body in the world. Create a [`Constraint`] to hold two bodies to each
//! other. Create a [`RayQuery`] to learn which body a ray or a segment meets first, and
//! read the answer from a [`RayQueryResponse`].

pub mod body;
pub mod collider;
pub mod constraint;
mod contact_patch;
pub mod convex_hull;
#[cfg(feature = "headed")]
mod drawing;
pub mod dynabit;
mod epa;
pub mod gjk;
pub mod intersection;
mod minkowski;
pub mod overlap;
mod ray_query;
mod system;

/// The `LocalSpace` struct brands coordinates stored relative to a collider's origin.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Hash)]
pub struct LocalSpace;

pub use body::{Body, BodyTypes};
pub use collider::Shapes;
pub use constraint::{Constraint, Resistance};
pub use convex_hull::{ConvexHull, HullSet, build_convex_hull, build_hull_set};
pub use dynabit::World as DynabitWorld;
pub use dynabit::body::PhysicsBody;
pub use dynabit::contact::{Contact, Side};
pub use dynabit::step_lanes::{StepLanes, StepLanesError};
pub use epa::ContactScratch;
pub use gjk::{
	rounded_shape_ray_cast, rounded_shapes_contact, rounded_shapes_overlap, shapes_closest_points, shapes_contact,
	shapes_overlap,
};
pub use intersection::SweepBounds;
pub use minkowski::{MinkowskiPoint, minkowski_support};
pub use overlap::OverlapEvent;
pub use ray_query::{RayHit, RayQuery, RayQueryResponse};
pub use system::Physics;
