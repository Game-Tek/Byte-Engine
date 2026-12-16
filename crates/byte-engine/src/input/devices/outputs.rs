//! Which value each device output shows over time, once pulses are taken into account.
//!
//! This layer only decides values. Sending them to hardware belongs to the gamepad and XR layers, which receive what
//! [`DeviceOutputs::resolve`] emits. The rules it keeps are in
//! [device outputs](/docs/reference/input#device-outputs).

use std::time::{Duration, Instant};

use super::device::DeviceHandle;
use crate::input::Value;

/// The `DeviceOutputs` struct keeps the held value and the running pulse of every output an application set, so a
/// short rumble ends by itself and returns to what the application held.
///
/// Call [`set`](Self::set) for each output message, then [`resolve`](Self::resolve) once per tick to send the values
/// that changed. Wake the application by [`next_deadline`](Self::next_deadline) so a pulse ends on time while idle.
#[derive(Default)]
pub(crate) struct DeviceOutputs {
	/// One entry per device and output name ever set. Entries stay after a pulse so the value shown is remembered.
	entries: Vec<Entry>,
}

/// One output of one device.
struct Entry {
	device: DeviceHandle,
	output: &'static str,
	/// The last value set without a duration.
	held: Option<Value>,
	/// The running pulse's value and when it ends.
	pulse: Option<(Value, Instant)>,
	/// The value last emitted, so only changes reach the device.
	shown: Option<Value>,
}

impl DeviceOutputs {
	/// Records a value for `output` of `device`: held when `duration` is `None`, otherwise a pulse from `now`.
	///
	/// A pulse replaces the running one. A held value set during a pulse becomes the value the pulse returns to.
	pub(crate) fn set(
		&mut self,
		device: DeviceHandle,
		output: &'static str,
		value: Value,
		duration: Option<Duration>,
		now: Instant,
	) {
		let index = match self
			.entries
			.iter()
			.position(|entry| entry.device == device && entry.output == output)
		{
			Some(index) => index,
			None => {
				self.entries.push(Entry {
					device,
					output,
					held: None,
					pulse: None,
					shown: None,
				});
				self.entries.len() - 1
			}
		};
		let entry = &mut self.entries[index];
		match duration {
			Some(duration) => entry.pulse = Some((value, now + duration)),
			None => entry.held = Some(value),
		}
	}

	/// Ends the pulses due at `now`, then calls `emit` for every output whose value differs from the one last
	/// emitted.
	///
	/// A pulse that ends returns its output to the held value, or to zero when nothing is held.
	pub(crate) fn resolve(&mut self, now: Instant, mut emit: impl FnMut(DeviceHandle, &'static str, Value)) {
		for entry in &mut self.entries {
			let value = match entry.pulse {
				Some((value, ends_at)) if now < ends_at => value,
				Some((value, _)) => {
					entry.pulse = None;
					entry.held.unwrap_or(zero(value))
				}
				None => match entry.held {
					Some(value) => value,
					None => continue,
				},
			};
			if entry.shown != Some(value) {
				entry.shown = Some(value);
				emit(entry.device, entry.output, value);
			}
		}
	}

	/// Returns when the next running pulse ends, for the application to wake then.
	pub(crate) fn next_deadline(&self) -> Option<Instant> {
		self.entries
			.iter()
			.filter_map(|entry| entry.pulse.map(|(_, ends_at)| ends_at))
			.min()
	}

	/// Drops the outputs of every device `keep` rejects, such as a controller that disconnected, so a pulse that ends
	/// later never reaches it.
	pub(crate) fn retain(&mut self, mut keep: impl FnMut(DeviceHandle) -> bool) {
		self.entries.retain(|entry| keep(entry.device));
	}
}

/// Returns the value an output returns to after a pulse when nothing is held: 0, black, or off.
fn zero(value: Value) -> Value {
	match value {
		Value::Float(_) => Value::Float(0.0),
		Value::Int(_) => Value::Int(0),
		Value::Bool(_) => Value::Bool(false),
		Value::Rgba(color) => Value::Rgba(utils::RGBA {
			r: 0.0,
			g: 0.0,
			b: 0.0,
			a: color.a,
		}),
		// No output takes these types; a pulse of one keeps its value so nothing invents a zero for it.
		other => other,
	}
}

#[cfg(test)]
mod tests {
	use super::*;

	fn device() -> DeviceHandle {
		DeviceHandle::from_index(1)
	}

	const RUMBLE: &str = "Gamepad.LowFrequencyRumble";

	/// Collects what one resolve emits.
	fn resolve(outputs: &mut DeviceOutputs, now: Instant) -> Vec<Value> {
		let mut emitted = Vec::new();
		outputs.resolve(now, |_, _, value| emitted.push(value));
		emitted
	}

	#[test]
	fn pulse_without_held_value_returns_to_zero() {
		let start = Instant::now();
		let mut outputs = DeviceOutputs::default();
		outputs.set(device(), RUMBLE, Value::Float(0.7), Some(Duration::from_millis(80)), start);

		assert_eq!(resolve(&mut outputs, start), [Value::Float(0.7)]);
		assert_eq!(resolve(&mut outputs, start + Duration::from_millis(40)), []);
		assert_eq!(resolve(&mut outputs, start + Duration::from_millis(80)), [Value::Float(0.0)]);
		assert_eq!(outputs.next_deadline(), None);
	}

	#[test]
	fn pulse_returns_to_held_value() {
		let start = Instant::now();
		let mut outputs = DeviceOutputs::default();
		outputs.set(device(), RUMBLE, Value::Float(0.2), None, start);
		outputs.set(device(), RUMBLE, Value::Float(0.9), Some(Duration::from_millis(50)), start);

		assert_eq!(resolve(&mut outputs, start), [Value::Float(0.9)]);
		assert_eq!(resolve(&mut outputs, start + Duration::from_millis(60)), [Value::Float(0.2)]);
	}

	#[test]
	fn new_pulse_replaces_running_one() {
		let start = Instant::now();
		let mut outputs = DeviceOutputs::default();
		outputs.set(device(), RUMBLE, Value::Float(0.7), Some(Duration::from_millis(80)), start);
		resolve(&mut outputs, start);

		// A second shot 60 ms in restarts the pulse, so the first shot's end doesn't cut it off.
		let second = start + Duration::from_millis(60);
		outputs.set(device(), RUMBLE, Value::Float(0.7), Some(Duration::from_millis(80)), second);
		assert_eq!(outputs.next_deadline(), Some(second + Duration::from_millis(80)));
		assert_eq!(resolve(&mut outputs, start + Duration::from_millis(100)), []);
		assert_eq!(resolve(&mut outputs, second + Duration::from_millis(80)), [Value::Float(0.0)]);
	}

	#[test]
	fn held_value_set_during_pulse_waits_for_its_end() {
		let start = Instant::now();
		let mut outputs = DeviceOutputs::default();
		outputs.set(device(), RUMBLE, Value::Float(1.0), Some(Duration::from_millis(80)), start);
		resolve(&mut outputs, start);

		outputs.set(device(), RUMBLE, Value::Float(0.3), None, start + Duration::from_millis(10));
		assert_eq!(resolve(&mut outputs, start + Duration::from_millis(20)), []);
		assert_eq!(resolve(&mut outputs, start + Duration::from_millis(80)), [Value::Float(0.3)]);
	}

	#[test]
	fn held_values_emit_only_changes() {
		let start = Instant::now();
		let mut outputs = DeviceOutputs::default();
		outputs.set(device(), RUMBLE, Value::Float(0.5), None, start);
		assert_eq!(resolve(&mut outputs, start), [Value::Float(0.5)]);
		outputs.set(device(), RUMBLE, Value::Float(0.5), None, start);
		assert_eq!(resolve(&mut outputs, start), []);
	}

	#[test]
	fn retained_out_devices_receive_nothing() {
		let start = Instant::now();
		let mut outputs = DeviceOutputs::default();
		outputs.set(device(), RUMBLE, Value::Float(0.7), Some(Duration::from_millis(80)), start);
		resolve(&mut outputs, start);

		outputs.retain(|_| false);
		assert_eq!(resolve(&mut outputs, start + Duration::from_millis(80)), []);
		assert_eq!(outputs.next_deadline(), None);
	}
}
