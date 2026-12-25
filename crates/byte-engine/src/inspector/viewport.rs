//! Viewport snapshot and debug camera override service for inspector clients (in-process overlay and HTTP).
//!
//! The graphics application updates [`ViewportService`] with the main window's active camera, view matrices, and
//! pixel extent each frame, and drains any pending [`DebugCameraCommand`] before preparing the renderer so tools
//! (such as an editor or a webpage) can inspect or fly a debug camera without touching world channels directly.

use serde::Serialize;
use utils::sync::Mutex;

use crate::{
	core::handle::Handle,
	rendering::{Camera, View},
	simulation::space::Transform,
};

/// Latest state of the main application viewport exposed to debug clients.
#[derive(Clone, Debug, Default)]
pub struct ViewportSnapshot {
	/// Main application window handle, once opened.
	pub window: Option<Handle>,
	/// Camera the game opened its main window with.
	pub game_camera: Option<Handle>,
	/// Camera currently driving the main window (the debug camera while active, otherwise the game camera).
	pub active_camera: Option<Handle>,
	/// Whether a debug camera override is currently attached to the main window.
	pub debug_camera_active: bool,
	/// Main window's pixel extent `[width, height]`, once known.
	pub extent: Option<[u32; 2]>,
	/// Last rendered camera [`View`] for the main window.
	pub view: Option<View>,
}

/// JSON-serializable view of [`ViewportSnapshot`] served by `GET /viewport`.
#[derive(Serialize)]
struct SerializedViewport<'a> {
	window: Option<u32>,
	game_camera: Option<u32>,
	active_camera: Option<u32>,
	debug_camera_active: bool,
	extent: Option<[u32; 2]>,
	camera: Option<SerializedView>,
	#[serde(skip)]
	_marker: std::marker::PhantomData<&'a ()>,
}

/// Serialized camera projection and eye metadata for external debug clients.
#[derive(Serialize)]
struct SerializedView {
	eye: [f32; 3],
	fov: f32,
	aspect_ratio: f32,
	near: f32,
	far: f32,
	view: [f32; 16],
	projection: [f32; 16],
}

impl Serialize for ViewportSnapshot {
	fn serialize<S: serde::Serializer>(&self, serializer: S) -> Result<S::Ok, S::Error> {
		let camera = self.view.map(|view| {
			let eye = view.eye();
			SerializedView {
				eye: [eye.x, eye.y, eye.z],
				fov: view.y_fov().value(),
				aspect_ratio: view.aspect_ratio(),
				near: view.near(),
				far: view.far(),
				view: view.view().m,
				projection: view.projection().m,
			}
		});
		SerializedViewport {
			window: self.window.map(Handle::id),
			game_camera: self.game_camera.map(Handle::id),
			active_camera: self.active_camera.map(Handle::id),
			debug_camera_active: self.debug_camera_active,
			extent: self.extent,
			camera,
			_marker: std::marker::PhantomData,
		}
		.serialize(serializer)
	}
}

/// One latest-wins debug camera command submitted by an editor or HTTP client.
#[derive(Clone, Debug)]
pub enum DebugCameraCommand {
	/// Attaches or updates the engine-managed debug camera on the main window.
	Set {
		/// Optional camera settings override; `None` inherits the game's camera settings.
		camera: Option<Camera>,
		/// World-space transform for the debug camera.
		transform: Transform,
	},
	/// Releases the debug camera and restores the game's original camera on the main window.
	Release,
}

/// Coordinates latest-wins viewport snapshots and debug camera overrides between the graphics loop and inspector clients.
#[derive(Default)]
pub(crate) struct ViewportService {
	snapshot: Mutex<ViewportSnapshot>,
	pending_camera: Mutex<Option<DebugCameraCommand>>,
}

impl ViewportService {
	/// Returns the latest published viewport snapshot without blocking the renderer.
	pub(crate) fn snapshot(&self) -> ViewportSnapshot {
		self.snapshot.lock().clone()
	}

	/// Replaces the published viewport snapshot (called by the graphics loop).
	pub(crate) fn publish(&self, snapshot: ViewportSnapshot) {
		*self.snapshot.lock() = snapshot;
	}

	/// Queues a latest-wins debug camera command without blocking.
	pub(crate) fn set_debug_camera(&self, command: DebugCameraCommand) {
		*self.pending_camera.lock() = Some(command);
	}

	/// Takes the latest queued debug camera command for the graphics loop to apply.
	pub(crate) fn take_debug_camera(&self) -> Option<DebugCameraCommand> {
		self.pending_camera.lock().take()
	}
}
