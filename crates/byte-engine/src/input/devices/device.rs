//! Input device layouts and the concrete devices created from them.
//!
//! A class describes the trigger layout one category of hardware shares, and a
//! device is one instance of that class with its own control values. Register
//! classes with [`InputCollector::register_device_class`](crate::input::InputCollector::register_device_class), using the
//! predefined layouts in [`utils`](crate::input::utils) where they fit, then
//! create devices with
//! [`InputCollector::create_device`](crate::input::InputCollector::create_device).

/// The [`DeviceClass`] struct groups the trigger layout shared by one category of
/// input devices.
pub(in super::super) struct DeviceClass<A: std::alloc::Allocator> {
	/// The name of the device class.
	pub(in super::super) name: Box<str, A>,
}

input_handle! {
	#[derive(Copy, Clone, PartialEq, Eq)]
	/// The [`DeviceClassHandle`] struct identifies a registered layout when adding
	/// triggers or creating concrete devices.
	DeviceClassHandle
}

/// The [`Device`] struct stores one concrete instance of a registered device
/// class.
///
/// A device carries its own control values, which is what lets several gamepads
/// share one class definition.
pub(in super::super) struct Device {
	pub(in super::super) device_class_handle: DeviceClassHandle,
}

input_handle! {
	#[derive(Clone, Copy, PartialEq, Eq, Hash, Debug, facet::Facet)]
	/// The [`DeviceHandle`] struct identifies the device whose trigger or action state
	/// is being read or updated.
	DeviceHandle
}

/// The `OutputTarget` enum names who receives a [`SetDeviceOutput`]: one device, or every device a player holds.
///
/// Address a seat when the feedback belongs to a player rather than to one piece of hardware, such as a rumble on
/// each shot. Take the seat from the [`ActionEvent`](crate::input::ActionEvent) that caused the feedback with
/// [`ActionEvent::seat_handle`](crate::input::ActionEvent::seat_handle). Address a device when the output belongs
/// to that controller, such as a team light.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum OutputTarget {
	/// One device, from [`InputCollector::devices_by_class_name`](crate::input::InputCollector::devices_by_class_name).
	Device(DeviceHandle),
	/// Every connected device in the seat whose class is the output name's class.
	Seat(super::seat::SeatHandle),
}

/// The `SetDeviceOutput` struct carries feedback an application sends to the controllers in a player's hands, such
/// as a rumble on each shot or a light color that shows a team.
///
/// Send it on the `GraphicsApplication::messages` channel. Output names follow trigger names, such as
/// `Gamepad.LowFrequencyRumble`. A value set with [`for_duration`](Self::for_duration) is a pulse that returns to
/// the held value when it lapses; any other value is held until it's set again. The last value set in a tick wins.
/// See [device outputs](/docs/reference/input#device-outputs) for every name, its value type, the controllers that
/// take it, and the pulse and seat rules.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct SetDeviceOutput {
	target: OutputTarget,
	output: &'static str,
	value: super::super::Value,
	duration: Option<std::time::Duration>,
}

impl SetDeviceOutput {
	/// Gives the output named `output` of `device` the value `value`, such as `Value::Float(0.5)` for
	/// `Gamepad.LowFrequencyRumble`.
	pub fn new(device: DeviceHandle, output: &'static str, value: impl Into<super::super::Value>) -> Self {
		Self::to(OutputTarget::Device(device), output, value)
	}

	/// Gives the output named `output` the value `value` on every connected device of the output's class in `seat`.
	///
	/// Use it for feedback that follows the player, without looking devices up or tracking which controllers are
	/// connected. Add [`for_duration`](Self::for_duration) for a pulse.
	pub fn seat(seat: super::seat::SeatHandle, output: &'static str, value: impl Into<super::super::Value>) -> Self {
		Self::to(OutputTarget::Seat(seat), output, value)
	}

	fn to(target: OutputTarget, output: &'static str, value: impl Into<super::super::Value>) -> Self {
		Self {
			target,
			output,
			value: value.into(),
			duration: None,
		}
	}

	/// Makes the value a pulse that lasts `duration` of wall-clock time, after which the output returns to its held
	/// value, such as an 80 ms rumble for a gunshot.
	pub fn for_duration(self, duration: std::time::Duration) -> Self {
		Self {
			duration: Some(duration),
			..self
		}
	}

	/// The device or seat the output goes to.
	pub fn target(&self) -> OutputTarget {
		self.target
	}

	/// The output's name, such as `Gamepad.Light`.
	pub fn output(&self) -> &'static str {
		self.output
	}

	/// The value the output takes.
	pub fn value(&self) -> super::super::Value {
		self.value
	}

	/// How long a pulse lasts, or `None` for a held value.
	pub fn duration(&self) -> Option<std::time::Duration> {
		self.duration
	}
}
