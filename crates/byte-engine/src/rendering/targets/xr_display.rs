//! XR displays: head-mounted displays the renderer draws a camera into, one sink per view.
//!
//! Create an [`XrDisplay`] through [`crate::application::graphics::GraphicsApplication::xr_display_factory`], change its
//! camera with [`SetXrCamera`], and close it with a [`crate::core::messaging::message::DeleteMessage`] on the
//! [`crate::application::graphics::GraphicsApplication::messages`] scope. Its head and hand input arrives as the
//! `Headset`, `LeftHand`, and `RightHand` device classes. See [XR](/docs/reference/xr).

use crate::core::{Entity, handle::Handle};

/// The `XrDisplay` struct asks the renderer to show the world on the connected headset, so an application can run in
/// VR with the same scene, camera, and passes it renders to a window.
///
/// The camera is the rig: its transform places the headset's tracking space in the world, so moving the camera moves
/// the player. The renderer opens the display before the next frame when the device was created with
/// `render.ghi.features.xr`; see [XR displays](/docs/reference/xr#xr-displays).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct XrDisplay {
	camera: Handle,
}

impl XrDisplay {
	/// Asks for the headset to show the world from `camera`, which places the tracking space in the world.
	pub fn new(camera: Handle) -> Self {
		Self { camera }
	}

	/// The camera the display shows.
	pub fn camera(&self) -> Handle {
		self.camera
	}
}

impl Entity for XrDisplay {}

/// The `SetXrCamera` struct changes the camera an open XR display shows, such as when the player switches vehicles.
///
/// Send it on the [`crate::application::graphics::GraphicsApplication::messages`] channel with the handle the display
/// was created with. Every view follows the new camera from the next frame on.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct SetXrCamera {
	display: Handle,
	camera: Handle,
}

impl SetXrCamera {
	/// Makes the XR display created with `display` show `camera`.
	pub fn new(display: Handle, camera: Handle) -> Self {
		Self { display, camera }
	}

	/// The handle the XR display was created with.
	pub fn display(&self) -> Handle {
		self.display
	}

	/// The camera the display shows from now on.
	pub fn camera(&self) -> Handle {
		self.camera
	}
}
