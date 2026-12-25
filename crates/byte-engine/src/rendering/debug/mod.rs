//! Retained wireframe geometry for renderer and gameplay diagnostics.
//!
//! Register the pass with
//! `crate::application::graphics::GraphicsApplication::setup_debug_mesh_render_pass`, then create
//! [`DebugMesh`] values through the returned factory. Derive a replacement under
//! the same handle to update a mesh, or delete its handle through the world.

pub mod debug_views;
pub(crate) mod helpers;
mod render_pass;
mod scene_manager;

pub use helpers::{HelperOverlayState, HelperSettings, SelectionBounds};
pub use render_pass::DebugMeshRenderPass;
pub use scene_manager::DebugSceneManager;

/// The `DebugDrawing` struct lets a system redraw a changing set of debug meshes every update without piling them up.
///
/// The system keeps one list of handles for each thing it draws, and passes it to [`Self::show`] whenever that thing
/// changes.
pub(crate) struct DebugDrawing {
	meshes: Factory<DebugMesh>,
	deletions: DefaultChannel<DeleteMessage>,
}

impl DebugDrawing {
	/// Creates a drawing whose meshes appear in `world`.
	pub(crate) fn new(world: &MessageScope) -> Self {
		Self {
			meshes: world.factory(),
			deletions: world.channel(),
		}
	}

	/// Shows `meshes` under `handles`, reusing them, creating the handles it lacks, and deleting the ones it no
	/// longer needs. Meshes without a size, such as a line between two equal points, are left out.
	pub(crate) fn show(&self, handles: &mut Vec<Handle>, meshes: impl Iterator<Item = DebugMesh>) {
		let mut count = 0;
		for mesh in meshes.filter(|mesh| scene_manager::valid_debug_mesh(*mesh)) {
			match handles.get(count) {
				Some(&handle) => self.meshes.derive(handle, mesh),
				None => handles.push(self.meshes.create(mesh)),
			}
			count += 1;
		}
		for handle in handles.drain(count..) {
			self.deletions.send(DeleteMessage::new(handle));
		}
	}
}

/// The `DebugShape` enum describes world-space geometry expanded by the debug scene manager.
#[derive(Clone, Copy, Debug, PartialEq)]
pub enum DebugShape {
	/// A sphere centered at `center` with a world-space `radius`.
	Sphere { center: Point, radius: f32 },
	/// An oriented box whose size extends by `half_extents` from `center`.
	Box {
		center: Point,
		half_extents: Vector,
		orientation: Orientation,
	},
	/// A capsule whose center line runs from `start` to `end`.
	Capsule { start: Point, end: Point, radius: f32 },
	/// A thin line segment between two world-space endpoints.
	Segment { start: Point, end: Point },
	/// A circle of `radius` around `center` in the plane `normal` is perpendicular to, such as a footprint on the floor.
	Circle { center: Point, radius: f32, normal: UnitVector },
}

/// The `DebugDepthMode` enum selects whether a debug shape is hidden by nearer scene geometry.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub enum DebugDepthMode {
	/// Tests against the depth image produced by the active scene pipeline without changing it.
	#[default]
	Scene,
	/// Draws after depth-aware debug geometry without a depth attachment.
	Ignore,
}

/// The `DebugMesh` struct describes retained diagnostic geometry shared by every render sink.
///
/// Create a message with [`Self::new`], optionally select [`Self::depth_mode`],
/// then publish it through the factory returned by
/// `crate::application::graphics::GraphicsApplication::setup_debug_mesh_render_pass`.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct DebugMesh {
	shape: DebugShape,
	color: RGBA,
	depth_mode: DebugDepthMode,
}

impl DebugMesh {
	/// Creates a retained, scene-depth-aware debug mesh.
	pub const fn new(shape: DebugShape, color: RGBA) -> Self {
		Self {
			shape,
			color,
			depth_mode: DebugDepthMode::Scene,
		}
	}

	/// Selects whether this shape tests against the scene depth image.
	pub const fn depth_mode(mut self, depth_mode: DebugDepthMode) -> Self {
		self.depth_mode = depth_mode;
		self
	}

	/// Returns the world-space shape carried by this message.
	pub const fn shape(self) -> DebugShape {
		self.shape
	}

	/// Returns the straight-alpha color written by the debug fragment shader.
	pub const fn color(self) -> RGBA {
		self.color
	}

	/// Returns the scene-depth behavior selected for this shape.
	pub const fn selected_depth_mode(self) -> DebugDepthMode {
		self.depth_mode
	}
}

use math::{Orientation, Point, UnitVector, Vector};
use utils::RGBA;

use crate::core::{
	factory::Factory,
	handle::Handle,
	messaging::{
		channel::{Channel as _, DefaultChannel},
		message::DeleteMessage,
		message_bus::MessageScope,
	},
};
