//! XR displays: head-mounted displays that a context draws into, one swapchain per view.
//!
//! An XR display is reached through an XR runtime, which this module never names: a backend talks to the runtime, and
//! applications see only the display, its views, its events, and the poses each acquired image must be rendered with.
//! Enable it with [`crate::device::Features::xr`], read it with [`crate::context::Context::xr_display`], bind each view
//! with [`crate::context::SwapchainTarget::XrView`], and drain its events with [`crate::context::Context::poll_xr`]. See
//! [XR](/docs/reference/xr).

use smallvec::SmallVec;
use utils::Extent;

/// The `Display` struct describes the XR display a context can show, so the caller can size one sink per view.
///
/// Read it with [`crate::context::Context::xr_display`], then bind each view with
/// [`crate::context::SwapchainTarget::XrView`].
#[derive(Clone, Debug, PartialEq)]
pub struct Display {
	/// The runtime's recommended pixel extent for each view, in the order the views are bound and posed.
	pub views: SmallVec<[Extent; 2]>,
}

/// The `ViewPose` struct carries the pose and frustum an acquired XR view image must be rendered with, so the frame the
/// display shows matches the head at the moment it's shown.
///
/// Read it from [`crate::submission::frame::SwapchainAcquisition::view_pose`]. Positions and orientations are in the tracking space,
/// in the engine's left-handed axes; see [Tracking space](/docs/reference/xr#tracking-space).
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct ViewPose {
	/// The view's position in meters.
	pub position: [f32; 3],
	/// The rotation from the tracking space's axes to the view's, which looks along its +Z.
	pub orientation: math::Quaternion,
	/// The tangent of the angle to the frustum's left edge; negative when the edge is left of the view direction.
	pub tan_left: f32,
	/// The tangent of the angle to the frustum's right edge.
	pub tan_right: f32,
	/// The tangent of the angle to the frustum's top edge.
	pub tan_up: f32,
	/// The tangent of the angle to the frustum's bottom edge; negative when the edge is below the view direction.
	pub tan_down: f32,
}

/// The `Device` enum names the tracked devices of an XR display, so input can be recorded per device class.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum Device {
	Headset,
	LeftHand,
	RightHand,
}

impl Device {
	/// Returns the input device class name this device records under, such as `LeftHand`.
	pub fn class_name(self) -> &'static str {
		match self {
			Device::Headset => "Headset",
			Device::LeftHand => "LeftHand",
			Device::RightHand => "RightHand",
		}
	}
}

/// The `ControlValue` enum carries one control's state, so input integrations can record it without knowing the runtime.
#[derive(Clone, Copy, Debug, PartialEq)]
pub enum ControlValue {
	Bool(bool),
	Float(f32),
	/// A two-channel value no longer than 1, such as a point on a round trackpad. An integration records it as a
	/// bounded value, which scales anything longer back to length 1.
	Circle([f32; 2]),
	Vector3([f32; 3]),
	Quaternion(math::Quaternion),
}

/// The `Control` struct describes one input a tracked device has, so an integration can register its trigger before
/// any value arrives.
///
/// List them with [`crate::context::Context::xr_controls`]. Names follow [Devices](/docs/reference/xr#devices).
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Control {
	pub device: Device,
	/// The input trigger path, such as `LeftHand.Trigger`: the device's class name, a dot, and the control's name.
	pub name: &'static str,
	/// The value the control reports while nothing is touched, which also fixes its type.
	pub default: ControlValue,
}

/// The `Event` enum reports what an XR display did since the last poll, so the application can follow its visibility
/// and focus and record its input.
///
/// Drain them with [`crate::context::Context::poll_xr`]. See [Events](/docs/reference/xr#events).
#[derive(Clone, Copy, Debug, PartialEq)]
pub enum Event {
	/// The runtime shows the application's frames.
	Visible,
	/// The runtime routes the controllers' input to the application.
	Focused,
	/// The runtime keeps showing frames but took the input, such as for its own menu.
	Unfocused,
	/// The runtime stopped showing the application's frames.
	Hidden,
	/// The runtime ended the application's session, or the headset was lost.
	Closed,
	/// A control changed, sampled at the display time of the frame acquired last. `control` is its input trigger path,
	/// such as `LeftHand.Trigger`.
	Input {
		device: Device,
		control: &'static str,
		value: ControlValue,
	},
}
