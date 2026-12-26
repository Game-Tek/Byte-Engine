//! Adapters between the graphics application and external event protocols.
//!
//! [`process_default_window_input`] records into the device classes installed by
//! [`GraphicsApplication::setup_default_input`]. `GraphicsApplication::setup_default_dmx` is optional and should
//! only be installed by applications that publish color values to Art-Net.

#[cfg(feature = "dmx")]
use std::{
	net::{Ipv4Addr, UdpSocket},
	time::{Duration, Instant},
};

#[cfg(feature = "dmx")]
use artnet_protocol::{ArtCommand, ArtTalkToMe, Output, Poll};
#[cfg(feature = "dmx")]
use resource_management::parameters::{Parameter, Parameters as _};
#[cfg(feature = "dmx")]
use utils::RGBA;

#[cfg(feature = "dmx")]
use super::GraphicsApplication;
#[cfg(feature = "dmx")]
use crate::core::{
	execution::thread::{Events, Thread},
	messaging::listener::{DefaultListener, Listener as _},
};
use crate::input;

#[cfg(feature = "dmx")]
impl GraphicsApplication {
	/// Starts an Art-Net worker that publishes received [`RGBA`] values as DMX
	/// output.
	pub fn setup_default_dmx(&mut self, mut receiver: DefaultListener<RGBA>) {
		let parameters = self.parameters().scope("artnet");
		let bind_address = parse_artnet_ipv4_parameter(parameters.get_parameter("bind-address"), Ipv4Addr::UNSPECIFIED);
		let poll_target = parse_artnet_ipv4_parameter(parameters.get_parameter("poll-target"), Ipv4Addr::BROADCAST);

		self
			.threads
			.push(Thread::new(self.application.events().listener(), move |mut events| {
				const ARTNET_PORT: u16 = 6454;
				const POLL_INTERVAL: Duration = Duration::from_millis(500);
				const LOOP_SLEEP: Duration = Duration::from_millis(50);

				let socket = match UdpSocket::bind((bind_address, ARTNET_PORT)) {
					Ok(socket) => socket,
					Err(error) => {
						log::error!(
							"Art-Net worker could not bind {bind_address}:{ARTNET_PORT} and stopped. The most likely cause is that port {ARTNET_PORT} is already in use or the address is unavailable: {error}. Set `artnet.bind-address` to an available local IPv4 address or close the conflicting Art-Net application."
						);
						return;
					}
				};
				let target = (poll_target, ARTNET_PORT);
				if let Err(error) = socket.set_broadcast(true) {
					log::error!(
						"Art-Net worker could not enable UDP broadcast on {bind_address}:{ARTNET_PORT} and stopped. The most likely cause is an OS socket permission or interface restriction: {error}. Check network interface permissions or configure a unicast `artnet.poll-target`."
					);
					return;
				}
				let poll = match ArtCommand::Poll(Poll {
					talk_to_me: ArtTalkToMe::EMIT_CHANGES,
					diagnostics_priority: 0,
					..Poll::default()
				})
				.write_to_buffer()
				{
					Ok(bytes) => bytes,
					Err(error) => {
						log::error!(
							"Art-Net worker could not serialize its discovery poll packet and stopped. The most likely cause is an internal Art-Net protocol encoding error: {error}. Disable DMX output if the issue persists."
						);
						return;
					}
				};

				let mut last_poll: Option<Instant> = None;
				loop {
					if matches!(events.read(), Some(Events::Close)) {
						return;
					}

					if last_poll.is_none_or(|instant| instant.elapsed() >= POLL_INTERVAL) {
						if let Err(error) = socket.send_to(&poll, target) {
							log::warn!(
								"Failed to send an Art-Net discovery poll packet to {poll_target}:{ARTNET_PORT}. The most likely cause is that the target address or broadcast route is unreachable from this host: {error}. Set `artnet.poll-target` to a reachable IPv4 address."
							);
						}
						last_poll = Some(Instant::now());
					}

					while let Some(color) = receiver.read() {
						let to_u8 = |value: f32| (value * 255.0).clamp(0.0, 255.0) as u8;
						let data = [to_u8(color.r), to_u8(color.g), to_u8(color.b), 0, 0, 0, 0];
						let command = ArtCommand::Output(Output {
							data: data.to_vec().into(),
							port_address: 0.into(),
							..Output::default()
						});
						let bytes = match command.write_to_buffer() {
							Ok(bytes) => bytes,
							Err(error) => {
								log::warn!(
									"Failed to serialize an Art-Net output packet. The most likely cause is that the DMX payload or universe is invalid: {error}. Verify the configured Art-Net universe and channel values."
								);
								continue;
							}
						};

						if let Err(error) = socket.send_to(&bytes, target) {
							log::warn!(
								"Failed to send an Art-Net output packet. The most likely cause is that the node address is unreachable from this host: {error}. Set `artnet.poll-target` to a reachable IPv4 address."
							);
						}
					}

					std::thread::sleep(LOOP_SLEEP);
				}
			}));
	}
}

#[cfg(feature = "dmx")]
fn parse_artnet_ipv4_parameter(parameter: Option<&Parameter>, default: Ipv4Addr) -> Ipv4Addr {
	let Some(parameter) = parameter else {
		return default;
	};

	parameter.value().parse::<Ipv4Addr>().unwrap_or_else(|error| {
		log::warn!(
			"Invalid Art-Net IPv4 address parameter `{}`. The most likely cause is that the configured value is not a valid IPv4 address: {error}",
			parameter.name()
		);
		default
	})
}

impl crate::core::messaging::message::Message for ghi::platform::window::Event {}

/// Registers a device class for each tracked device of an XR display, with a trigger for each of its `controls`, and
/// creates one device per class, so XR input can be bound like any other.
///
/// Call it once, when the renderer opens the display. It returns the devices it created, which take the display's
/// [outputs](/docs/reference/xr#outputs). Next, record the display's events with [`process_default_xr_input`]. See
/// [Devices](/docs/reference/xr#devices).
pub fn register_xr_input<A: std::alloc::Allocator + Clone>(
	collector: &mut input::InputCollector<A>,
	controls: &[ghi::platform::xr::Control],
) -> smallvec::SmallVec<[input::DeviceHandle; 3]> {
	let mut classes = smallvec::SmallVec::<[(ghi::platform::xr::Device, input::devices::device::DeviceClassHandle); 3]>::new();
	for control in controls {
		let class = match classes.iter().find(|(device, _)| *device == control.device) {
			Some((_, class)) => *class,
			None => {
				let class = collector.register_device_class(control.device.class_name());
				classes.push((control.device, class));
				class
			}
		};
		// The trigger's name is the control's path without its class, such as `Trigger` for `LeftHand.Trigger`.
		let name = control.name.rsplit_once('.').map_or(control.name, |(_, name)| name);
		match control.default {
			ghi::platform::xr::ControlValue::Bool(value) => {
				collector.register_trigger(&class, name, input::mapping::trigger::TriggerDescription::new(value));
			}
			ghi::platform::xr::ControlValue::Float(value) => {
				collector.register_trigger(&class, name, input::mapping::trigger::TriggerDescription::new(value));
			}
			ghi::platform::xr::ControlValue::Circle([x, y]) => {
				collector.register_trigger(
					&class,
					name,
					input::mapping::trigger::TriggerDescription::new(input::Circle::new(x, y)),
				);
			}
			ghi::platform::xr::ControlValue::Vector3([x, y, z]) => {
				collector.register_trigger(
					&class,
					name,
					input::mapping::trigger::TriggerDescription::new(input::Axis3::new(x, y, z)),
				);
			}
			ghi::platform::xr::ControlValue::Quaternion(value) => {
				collector.register_trigger(&class, name, input::mapping::trigger::TriggerDescription::new(value));
			}
		}
	}
	classes.iter().map(|(_, class)| collector.create_device(class)).collect()
}

/// Converts an output value an application set to the value an XR display takes, or `None` for a type no XR control
/// has, such as a color.
pub fn xr_output_value(value: input::Value) -> Option<ghi::platform::xr::ControlValue> {
	match value {
		input::Value::Bool(value) => Some(ghi::platform::xr::ControlValue::Bool(value)),
		input::Value::Float(value) => Some(ghi::platform::xr::ControlValue::Float(value)),
		input::Value::Vector3(value) => Some(ghi::platform::xr::ControlValue::Vector3([value.x, value.y, value.z])),
		input::Value::Circle(value) => Some(ghi::platform::xr::ControlValue::Circle([value.x(), value.y()])),
		input::Value::Sphere(value) => Some(ghi::platform::xr::ControlValue::Vector3([value.x(), value.y(), value.z()])),
		input::Value::Quaternion(value) => Some(ghi::platform::xr::ControlValue::Quaternion(value)),
		_ => None,
	}
}

/// Records one XR display event into the devices [`register_xr_input`] created.
///
/// When the display takes focus away or stops being shown, the seat's queued and retained records are discarded and the
/// function returns `true`, as [`process_default_window_input`] does for a window that loses focus. Every
/// sink cancels its held actions at its next pull.
pub fn process_default_xr_input<A: std::alloc::Allocator + Clone>(
	collector: &mut input::InputCollector<A>,
	event: ghi::platform::xr::Event,
) -> bool {
	let seat = input::SeatHandle::stub();
	match event {
		ghi::platform::xr::Event::Input { device, control, value } => {
			let Some(device) = collector
				.devices_by_class_name(device.class_name())
				.and_then(|mut devices| devices.next())
			else {
				return false;
			};
			let value = match value {
				ghi::platform::xr::ControlValue::Bool(value) => input::Value::Bool(value),
				ghi::platform::xr::ControlValue::Float(value) => input::Value::Float(value),
				ghi::platform::xr::ControlValue::Circle([x, y]) => input::Value::Circle(input::Circle::new(x, y)),
				ghi::platform::xr::ControlValue::Vector3([x, y, z]) => input::Value::Vector3(input::Axis3::new(x, y, z)),
				ghi::platform::xr::ControlValue::Quaternion(value) => input::Value::Quaternion(value),
			};
			collector.record(seat, device, input::TriggerReference::Name(control), value, None);
			false
		}
		ghi::platform::xr::Event::Unfocused | ghi::platform::xr::Event::Hidden => {
			collector.reset_seat(seat);
			true
		}
		ghi::platform::xr::Event::Visible | ghi::platform::xr::Event::Focused | ghi::platform::xr::Event::Closed => false,
	}
}

/// Records a GHI window event into the standard pointer, mouse, and keyboard devices, as used in `window`, the handle
/// of the window the event came from, which the actions it resolves report.
///
/// Focus loss, minimizing, closing, and resizing interrupt the interaction, so
/// the seat's queued and retained records are discarded and the function
/// returns `true`. Every sink cancels its held actions at its next pull.
pub fn process_default_window_input<A: std::alloc::Allocator + Clone>(
	collector: &mut input::InputCollector<A>,
	event: ghi::platform::window::Events,
	window: Option<crate::core::handle::Handle>,
) -> bool {
	let seat = input::SeatHandle::stub();
	if let ghi::platform::window::Events::Character { character, key, .. } = event {
		if let Some(device) = collector
			.devices_by_class_name("Keyboard")
			.and_then(|mut devices| devices.next())
		{
			let key = key.map(|key| input::TriggerReference::Name(input::utils::keyboard_trigger(key)));
			let reference = input::TriggerReference::Name("Keyboard.Character");
			collector.record_text(seat, device, reference, character, key, window);
		}
		return false;
	}
	if let Some((device, trigger, value)) = translate(collector, event) {
		// A platform key repeat changes no control: sinks time held actions' repeats themselves, and the typed text a
		// repeat adds arrives as a character event of its own.
		if !matches!(event, ghi::platform::window::Events::Key { repeat: true, .. }) {
			collector.record(seat, device, input::TriggerReference::Name(trigger), value, window);
			// A modifier without its side stays down until both of its keys are up.
			for (either, other) in input::utils::either_side(trigger) {
				let down = input::Value::Bool(true);
				let other = collector.value(seat, device, input::TriggerReference::Name(other));
				let value = if other == Ok(down) { down } else { value };
				collector.record(seat, device, input::TriggerReference::Name(either), value, window);
			}
		}
		return false;
	}
	let interrupted = matches!(
		event,
		ghi::platform::window::Events::Resize { .. }
			| ghi::platform::window::Events::FocusChanged(false)
			| ghi::platform::window::Events::Minimize
			| ghi::platform::window::Events::Close
	);
	if interrupted {
		collector.reset_seat(seat);
	}
	interrupted
}

/// Names the device and control a window input event drives, with its value.
///
/// Returns `None` for events that drive no control, and for controls whose device class the application didn't
/// register.
fn translate<A: std::alloc::Allocator + Clone>(
	collector: &input::InputCollector<A>,
	event: ghi::platform::window::Events,
) -> Option<(input::DeviceHandle, &'static str, input::Value)> {
	use ghi::platform::window::{Events, PointingDevice, input::MouseKeys};

	// Each class names its controls with its own prefix.
	let pointing = |device: PointingDevice, pointer: &'static str, mouse: &'static str| match device {
		PointingDevice::Pointer => ("Pointer", pointer),
		PointingDevice::Mouse => ("Mouse", mouse),
	};
	let (class, trigger, value) = match event {
		Events::Button {
			device, pressed, button, ..
		} => {
			let (class, trigger) = match button {
				MouseKeys::Left => pointing(device, "Pointer.LeftButton", "Mouse.LeftButton"),
				MouseKeys::Right => pointing(device, "Pointer.RightButton", "Mouse.RightButton"),
				MouseKeys::Middle => pointing(device, "Pointer.MiddleButton", "Mouse.MiddleButton"),
			};
			(class, trigger, input::Value::Bool(pressed))
		}
		Events::PointerPosition { x, y, .. } => ("Pointer", "Pointer.Position", input::Value::Vector2(input::Axis2::new(x, y))),
		Events::MouseMove { device, dx, dy, .. } => {
			let (class, trigger) = pointing(device, "Pointer.Movement", "Mouse.Movement");
			(class, trigger, input::Value::Vector2(input::Axis2::new(dx, dy)))
		}
		Events::Scroll { device, dy, .. } => {
			let (class, trigger) = pointing(device, "Pointer.Scroll", "Mouse.Scroll");
			(class, trigger, input::Value::Float(dy))
		}
		Events::Key { pressed, key, .. } => ("Keyboard", input::utils::keyboard_trigger(key), input::Value::Bool(pressed)),
		_ => return None,
	};

	Some((collector.devices_by_class_name(class)?.next()?, trigger, value))
}

#[cfg(test)]
mod tests {
	use ghi::platform::window::{Events, PointingDevice, Seat, input::MouseKeys};

	use super::*;
	use crate::input::utils::{register_keyboard_device_class, register_mouse_device_class, register_pointer_device_class};

	/// The `Devices` struct holds the standard devices the translation expects.
	struct Devices {
		pointer: input::DeviceHandle,
		mouse: input::DeviceHandle,
		keyboard: input::DeviceHandle,
	}

	/// Builds the standard pointer, mouse, and keyboard devices the translation expects.
	fn window_input() -> (input::InputCollector, Devices) {
		let mut collector = input::InputCollector::new();
		let pointer = register_pointer_device_class(&mut collector);
		let mouse = register_mouse_device_class(&mut collector);
		let keyboard = register_keyboard_device_class(&mut collector);
		let devices = Devices {
			pointer: collector.create_device(&pointer),
			mouse: collector.create_device(&mouse),
			keyboard: collector.create_device(&keyboard),
		};
		(collector, devices)
	}

	/// Records one event and returns the queued value of a device's control.
	fn recorded(event: Events, device: impl Fn(&Devices) -> input::DeviceHandle, name: &'static str) -> input::Value {
		let (mut collector, devices) = window_input();
		assert!(!process_default_window_input(&mut collector, event, None));
		// A modifier key also reports without its side.
		let sideless = match event {
			Events::Key { key, .. } => input::utils::either_side(input::utils::keyboard_trigger(key)).count(),
			_ => 0,
		};
		assert_eq!(collector.source_events().len(), 1 + sideless);
		collector
			.value(
				input::SeatHandle::stub(),
				device(&devices),
				input::TriggerReference::Name(name),
			)
			.expect("registered control")
	}

	/// Picks the device a pointing device's events drive.
	fn pointing(device: PointingDevice) -> impl Fn(&Devices) -> input::DeviceHandle {
		move |devices| match device {
			PointingDevice::Pointer => devices.pointer,
			PointingDevice::Mouse => devices.mouse,
		}
	}

	#[test]
	fn every_window_key_drives_a_registered_keyboard_trigger() {
		for &key in input::utils::WINDOW_KEYS {
			let event = Events::Key {
				seat: Seat::stub(),
				pressed: true,
				repeat: false,
				key,
			};
			assert_eq!(
				recorded(event, |devices| devices.keyboard, input::utils::keyboard_trigger(key)),
				input::Value::Bool(true),
				"{key:?}"
			);
		}
	}

	/// Verifies a modifier's sideless trigger follows both keys, for each pair the input reference lists.
	#[test]
	fn a_modifier_without_its_side_is_down_while_either_key_is() {
		use ghi::platform::window::input::Keys;

		let shortcut = if cfg!(target_os = "macos") {
			(Keys::MetaLeft, Keys::MetaRight)
		} else {
			(Keys::ControlLeft, Keys::ControlRight)
		};
		for (left, right, name) in [
			(Keys::ShiftLeft, Keys::ShiftRight, "Keyboard.Shift"),
			(Keys::ControlLeft, Keys::ControlRight, "Keyboard.Control"),
			(Keys::AltLeft, Keys::AltRight, "Keyboard.Alt"),
			(Keys::MetaLeft, Keys::MetaRight, "Keyboard.Meta"),
			(shortcut.0, shortcut.1, "Keyboard.Shortcut"),
		] {
			let (mut collector, devices) = window_input();
			for (key, pressed, down) in [
				(left, true, true),
				(right, true, true),
				(left, false, true),
				(right, false, false),
			] {
				let event = Events::Key {
					seat: Seat::stub(),
					pressed,
					repeat: false,
					key,
				};
				process_default_window_input(&mut collector, event, None);
				let value = collector.value(
					input::SeatHandle::stub(),
					devices.keyboard,
					input::TriggerReference::Name(name),
				);
				assert_eq!(value, Ok(input::Value::Bool(down)), "{key:?} {pressed}");
			}
		}
	}

	#[test]
	fn a_window_character_belongs_to_the_press_of_the_key_that_typed_it() {
		use ghi::platform::window::input::Keys;

		use crate::input::{ActionBindingDescription, Capture, InputSink, TickPolicy, Types};

		let (mut collector, _) = window_input();
		let mut sink = InputSink::new(collector.add_sink(), crate::core::standalone::channel());
		for (name, kind) in [("Keyboard.K", Types::Boolean), ("Keyboard.Character", Types::Unicode)] {
			let bindings = [ActionBindingDescription::new(name)];
			sink.create_action(&collector, name, kind, &bindings, TickPolicy::OnChange);
		}
		let (seat, key) = (Seat::stub(), Keys::K);
		let down = |repeat| Events::Key {
			seat,
			pressed: true,
			repeat,
			key,
		};
		let typed = Events::Character {
			seat,
			character: 'k',
			key: Some(key),
		};
		// The key and its text, then a key repeat, which only types.
		for event in [down(false), typed, down(true), typed] {
			process_default_window_input(&mut collector, event, None);
		}
		let mut presses = Vec::new();
		sink.pull(&mut collector, |action| {
			presses.push(action.press);
			Capture::Passed
		});
		assert_eq!(presses.len(), 3);
		assert!(
			presses[0].is_some() && presses.iter().all(|press| *press == presses[0]),
			"{presses:?}"
		);
	}

	#[test]
	fn each_pointing_device_drives_its_own_device_class() {
		// Each device's movement, left, right, and middle button, and scroll controls.
		let controls = [
			(
				PointingDevice::Pointer,
				[
					"Pointer.Movement",
					"Pointer.LeftButton",
					"Pointer.RightButton",
					"Pointer.MiddleButton",
					"Pointer.Scroll",
				],
			),
			(
				PointingDevice::Mouse,
				[
					"Mouse.Movement",
					"Mouse.LeftButton",
					"Mouse.RightButton",
					"Mouse.MiddleButton",
					"Mouse.Scroll",
				],
			),
		];
		for (device, [movement_control, left, right, middle, scroll_control]) in controls {
			let movement = Events::MouseMove {
				seat: Seat::stub(),
				device,
				dx: 0.25,
				dy: -0.5,
				time: 1,
			};
			assert_eq!(
				recorded(movement, pointing(device), movement_control),
				input::Value::Vector2(input::Axis2::new(0.25, -0.5))
			);

			for (button, control) in [
				(MouseKeys::Left, left),
				(MouseKeys::Right, right),
				(MouseKeys::Middle, middle),
			] {
				let press = Events::Button {
					seat: Seat::stub(),
					device,
					pressed: true,
					button,
				};
				assert_eq!(recorded(press, pointing(device), control), input::Value::Bool(true));
			}

			let scroll = Events::Scroll {
				seat: Seat::stub(),
				device,
				dx: 0.0,
				dy: 2.0,
				time: 1,
			};
			assert_eq!(recorded(scroll, pointing(device), scroll_control), input::Value::Float(2.0));
		}

		let position = Events::PointerPosition {
			seat: Seat::stub(),
			x: 0.5,
			y: -1.0,
			time: 1,
		};
		assert_eq!(
			recorded(position, pointing(PointingDevice::Pointer), "Pointer.Position"),
			input::Value::Vector2(input::Axis2::new(0.5, -1.0))
		);
	}

	#[test]
	fn focus_loss_and_resize_discard_the_seat_and_report_the_interruption() {
		let (mut collector, ..) = window_input();
		let press = Events::Button {
			seat: Seat::stub(),
			device: PointingDevice::Pointer,
			pressed: true,
			button: MouseKeys::Left,
		};
		for interruption in [
			ghi::platform::window::Events::FocusChanged(false),
			ghi::platform::window::Events::Resize {
				width: 4,
				height: 4,
				scale: 1.0,
			},
			ghi::platform::window::Events::Minimize,
			ghi::platform::window::Events::Close,
		] {
			assert!(!process_default_window_input(&mut collector, press, None));
			assert!(process_default_window_input(&mut collector, interruption, None));
			assert_eq!(collector.source_events().len(), 0);
		}
		assert!(!process_default_window_input(
			&mut collector,
			ghi::platform::window::Events::FocusChanged(true),
			None
		));
		assert!(!process_default_window_input(
			&mut collector,
			ghi::platform::window::Events::Maximize,
			None
		));
	}
}
