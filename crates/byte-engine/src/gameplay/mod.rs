//! World-level gameplay objects and transform coordination.
//!
//! Applications create renderables, lights, cameras, and physics bodies through
//! the factories of their world scope, so rendering and physics receive the same
//! lifecycle messages on the routes each message type names.
//! [`crate::simulation::space::Transform`] places gameplay objects, and an [`Anchor`] attaches one to
//! something it follows. [`Scene`] and [`SceneNode`] group entities so a level can be
//! destroyed as a unit, which [`SceneGraph`] carries out. A [`Spawner`] spawns a
//! baked level's entities under one scene. A [`Segment`] stands in for a part of the world from afar, and a
//! [`SegmentSystem`] spawns its level up close.

pub mod anchor;
pub mod level;
pub mod name;
pub mod pathfinding;
pub mod scene;
pub mod segment;
pub mod tasks;
pub mod waypoint;

pub use anchor::{Anchor, AnchorSystem};
pub use level::{EntityRef, Level, Loaded, Placement, Prefab, ResourceRef, Spawner};
pub use name::{Name, NameUpdate};
pub use scene::{Scene, SceneGraph, SceneNode};
pub use segment::{Segment, SegmentLoadWorker, SegmentSystem};
pub use tasks::{Interval, Loop, Runtime, Tasks};
pub use waypoint::Waypoint;
