use crate::core::handle::Handle;

/// The `OverlapEvent` enum reports when a body enters or leaves a [`crate::simulation::physics::BodyTypes::Sensor`]
/// volume.
///
/// Listen on the world scope's channel for `OverlapEvent` to react when a sensor begins or stops overlapping another
/// body. Events are published at the end of each physics step for every transition since the previous step, including
/// when an overlapping body or sensor is removed.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum OverlapEvent {
	/// `other` began overlapping `sensor` in this step.
	Entered { sensor: Handle, other: Handle },
	/// `other` stopped overlapping `sensor` in this step, or one of the two was removed.
	Exited { sensor: Handle, other: Handle },
}

impl OverlapEvent {
	/// Returns the handle of the sensor body.
	pub fn sensor(&self) -> Handle {
		match *self {
			Self::Entered { sensor, .. } | Self::Exited { sensor, .. } => sensor,
		}
	}

	/// Returns the handle of the body that entered or left the sensor.
	pub fn other(&self) -> Handle {
		match *self {
			Self::Entered { other, .. } | Self::Exited { other, .. } => other,
		}
	}
}
