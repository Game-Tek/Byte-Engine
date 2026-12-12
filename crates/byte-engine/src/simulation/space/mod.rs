//! Small spatial capability traits shared by gameplay, physics, and rendering.
//!
//! Implement [`Positionable`], [`Orientable`], and [`Scalable`] on types that
//! expose individual transform components. Implement [`Transformable`] when a
//! system needs to consume or replace the complete transform. These traits are
//! used by physics bodies, cameras, lights, and renderable meshes.

pub mod driven;
pub mod orientable;
pub mod positionable;
pub mod scalable;
pub mod transform;
pub mod transformable;

pub use driven::Driven;
pub use orientable::Orientable;
pub use positionable::Positionable;
pub use scalable::Scalable;
pub use transform::{
	ParentedTransformationUpdate, PlaceTransformation, Transform, TransformationUpdate, UnparentTransformation,
};
pub use transformable::Transformable;
