//! Adapters between the graphics application and external event protocols.
//!
//! [`process_default_window_input`] records into the device classes installed by
//! [`GraphicsApplication::setup_default_input`]. `GraphicsApplication::setup_default_dmx` is optional and should
//! only be installed by applications that publish color values to Art-Net.

#[cfg(feature = "dmx")]
use std::{
	net::{Ipv4Addr, UdpSocket},
	time::Duration,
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

				let socket = UdpSocket::bind((bind_address, ARTNET_PORT)).unwrap();
				let target = (poll_target, ARTNET_PORT);
				socket.set_broadcast(true).unwrap();

				loop {
					if matches!(events.read(), Some(Events::Close)) {
						return;
					}

					let poll = ArtCommand::Poll(Poll {
						talk_to_me: ArtTalkToMe::EMIT_CHANGES,
						diagnostics_priority: 0,
						..Poll::default()
					})
					.write_to_buffer()
					.unwrap();
					socket.send_to(&poll, target).unwrap();
					socket.set_read_timeout(Some(Duration::from_millis(500))).unwrap();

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
									"Failed to serialize an Art-Net output packet. The most likely cause is that the DMX payload or universe is invalid: {error}"
								);
								continue;
							}
						};

						if let Err(error) = socket.send_to(&bytes, target) {
							log::warn!(
								"Failed to send an Art-Net output packet. The most likely cause is that the node address is unreachable from this host: {error}"
							);
						}
					}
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
/// function returns `true`, as [`process_default_window_input`] does for a window that loses focus. Cancel your sinks'
/// held actions when it does.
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
/// returns `true`. Cancel your sinks' held actions when it does.
pub fn process_default_window_input<A: std::alloc::Allocator + Clone>(
	collector: &mut input::InputCollector<A>,
	event: ghi::platform::window::Events,
	window: Option<crate::core::handle::Handle>,
) -> bool {
	let seat = input::SeatHandle::stub();
	if let Some((device, trigger, value)) = translate(collector, event) {
		// A platform key repeat changes no control: sinks time held actions' repeats themselves, and the typed text a
		// repeat adds arrives as a character event of its own.
		if !matches!(event, ghi::platform::window::Events::Key { repeat: true, .. }) {
			collector.record(seat, device, input::TriggerReference::Name(trigger), value, window);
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
		Events::Key { pressed, key, .. } => ("Keyboard", keyboard_trigger(key), input::Value::Bool(pressed)),
		Events::Character { character, .. } => ("Keyboard", "Keyboard.Character", input::Value::Unicode(character)),
		_ => return None,
	};

	Some((collector.devices_by_class_name(class)?.next()?, trigger, value))
}

/// Names the keyboard trigger a window key drives, from [`input::utils::KEYBOARD_KEYS`].
///
/// The match is exhaustive, so a key added to the window layer cannot be dropped silently.
fn keyboard_trigger(key: ghi::platform::window::input::Keys) -> &'static str {
	use ghi::platform::window::input::Keys;

	match key {
		Keys::A => "Keyboard.A",
		Keys::B => "Keyboard.B",
		Keys::C => "Keyboard.C",
		Keys::D => "Keyboard.D",
		Keys::E => "Keyboard.E",
		Keys::F => "Keyboard.F",
		Keys::G => "Keyboard.G",
		Keys::H => "Keyboard.H",
		Keys::I => "Keyboard.I",
		Keys::J => "Keyboard.J",
		Keys::K => "Keyboard.K",
		Keys::L => "Keyboard.L",
		Keys::M => "Keyboard.M",
		Keys::N => "Keyboard.N",
		Keys::O => "Keyboard.O",
		Keys::P => "Keyboard.P",
		Keys::Q => "Keyboard.Q",
		Keys::R => "Keyboard.R",
		Keys::S => "Keyboard.S",
		Keys::T => "Keyboard.T",
		Keys::U => "Keyboard.U",
		Keys::V => "Keyboard.V",
		Keys::W => "Keyboard.W",
		Keys::X => "Keyboard.X",
		Keys::Y => "Keyboard.Y",
		Keys::Z => "Keyboard.Z",
		Keys::Num0 => "Keyboard.Num0",
		Keys::Num1 => "Keyboard.Num1",
		Keys::Num2 => "Keyboard.Num2",
		Keys::Num3 => "Keyboard.Num3",
		Keys::Num4 => "Keyboard.Num4",
		Keys::Num5 => "Keyboard.Num5",
		Keys::Num6 => "Keyboard.Num6",
		Keys::Num7 => "Keyboard.Num7",
		Keys::Num8 => "Keyboard.Num8",
		Keys::Num9 => "Keyboard.Num9",
		Keys::NumPad0 => "Keyboard.NumPad0",
		Keys::NumPad1 => "Keyboard.NumPad1",
		Keys::NumPad2 => "Keyboard.NumPad2",
		Keys::NumPad3 => "Keyboard.NumPad3",
		Keys::NumPad4 => "Keyboard.NumPad4",
		Keys::NumPad5 => "Keyboard.NumPad5",
		Keys::NumPad6 => "Keyboard.NumPad6",
		Keys::NumPad7 => "Keyboard.NumPad7",
		Keys::NumPad8 => "Keyboard.NumPad8",
		Keys::NumPad9 => "Keyboard.NumPad9",
		Keys::NumPadAdd => "Keyboard.NumPadAdd",
		Keys::NumPadSubtract => "Keyboard.NumPadSubtract",
		Keys::NumPadMultiply => "Keyboard.NumPadMultiply",
		Keys::NumPadDivide => "Keyboard.NumPadDivide",
		Keys::NumPadDecimal => "Keyboard.NumPadDecimal",
		Keys::NumPadEnter => "Keyboard.NumPadEnter",
		Keys::Backspace => "Keyboard.Backspace",
		Keys::Tab => "Keyboard.Tab",
		Keys::Enter => "Keyboard.Enter",
		Keys::ShiftLeft => "Keyboard.LeftShift",
		Keys::ShiftRight => "Keyboard.RightShift",
		Keys::ControlLeft => "Keyboard.LeftControl",
		Keys::ControlRight => "Keyboard.RightControl",
		Keys::AltLeft => "Keyboard.LeftAlt",
		Keys::AltRight => "Keyboard.RightAlt",
		Keys::MetaLeft => "Keyboard.LeftMeta",
		Keys::MetaRight => "Keyboard.RightMeta",
		Keys::ShortcutLeft => "Keyboard.LeftShortcut",
		Keys::ShortcutRight => "Keyboard.RightShortcut",
		Keys::Menu => "Keyboard.Menu",
		Keys::Space => "Keyboard.Space",
		Keys::Period => "Keyboard.Period",
		Keys::Insert => "Keyboard.Insert",
		Keys::Delete => "Keyboard.Delete",
		Keys::Home => "Keyboard.Home",
		Keys::End => "Keyboard.End",
		Keys::PageUp => "Keyboard.PageUp",
		Keys::PageDown => "Keyboard.PageDown",
		Keys::ArrowUp => "Keyboard.Up",
		Keys::ArrowDown => "Keyboard.Down",
		Keys::ArrowLeft => "Keyboard.Left",
		Keys::ArrowRight => "Keyboard.Right",
		Keys::Escape => "Keyboard.Escape",
		Keys::F1 => "Keyboard.F1",
		Keys::F2 => "Keyboard.F2",
		Keys::F3 => "Keyboard.F3",
		Keys::F4 => "Keyboard.F4",
		Keys::F5 => "Keyboard.F5",
		Keys::F6 => "Keyboard.F6",
		Keys::F7 => "Keyboard.F7",
		Keys::F8 => "Keyboard.F8",
		Keys::F9 => "Keyboard.F9",
		Keys::F10 => "Keyboard.F10",
		Keys::F11 => "Keyboard.F11",
		Keys::F12 => "Keyboard.F12",
		Keys::NumLock => "Keyboard.NumLock",
		Keys::ScrollLock => "Keyboard.ScrollLock",
		Keys::CapsLock => "Keyboard.CapsLock",
		Keys::PrintScreen => "Keyboard.PrintScreen",
	}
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
		assert_eq!(collector.source_events().len(), 1);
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
		use ghi::platform::window::input::Keys;

		for key in [
			Keys::A,
			Keys::B,
			Keys::C,
			Keys::D,
			Keys::E,
			Keys::F,
			Keys::G,
			Keys::H,
			Keys::I,
			Keys::J,
			Keys::K,
			Keys::L,
			Keys::M,
			Keys::N,
			Keys::O,
			Keys::P,
			Keys::Q,
			Keys::R,
			Keys::S,
			Keys::T,
			Keys::U,
			Keys::V,
			Keys::W,
			Keys::X,
			Keys::Y,
			Keys::Z,
			Keys::Num0,
			Keys::Num1,
			Keys::Num2,
			Keys::Num3,
			Keys::Num4,
			Keys::Num5,
			Keys::Num6,
			Keys::Num7,
			Keys::Num8,
			Keys::Num9,
			Keys::NumPad0,
			Keys::NumPad1,
			Keys::NumPad2,
			Keys::NumPad3,
			Keys::NumPad4,
			Keys::NumPad5,
			Keys::NumPad6,
			Keys::NumPad7,
			Keys::NumPad8,
			Keys::NumPad9,
			Keys::NumPadAdd,
			Keys::NumPadSubtract,
			Keys::NumPadMultiply,
			Keys::NumPadDivide,
			Keys::NumPadDecimal,
			Keys::NumPadEnter,
			Keys::Backspace,
			Keys::Tab,
			Keys::Enter,
			Keys::ShiftLeft,
			Keys::ShiftRight,
			Keys::ControlLeft,
			Keys::ControlRight,
			Keys::AltLeft,
			Keys::AltRight,
			Keys::MetaLeft,
			Keys::MetaRight,
			Keys::ShortcutLeft,
			Keys::ShortcutRight,
			Keys::Menu,
			Keys::Space,
			Keys::Period,
			Keys::Insert,
			Keys::Delete,
			Keys::Home,
			Keys::End,
			Keys::PageUp,
			Keys::PageDown,
			Keys::ArrowUp,
			Keys::ArrowDown,
			Keys::ArrowLeft,
			Keys::ArrowRight,
			Keys::Escape,
			Keys::F1,
			Keys::F2,
			Keys::F3,
			Keys::F4,
			Keys::F5,
			Keys::F6,
			Keys::F7,
			Keys::F8,
			Keys::F9,
			Keys::F10,
			Keys::F11,
			Keys::F12,
			Keys::NumLock,
			Keys::ScrollLock,
			Keys::CapsLock,
			Keys::PrintScreen,
		] {
			let event = Events::Key {
				seat: Seat::stub(),
				pressed: true,
				repeat: false,
				key,
			};
			assert_eq!(
				recorded(event, |devices| devices.keyboard, keyboard_trigger(key)),
				input::Value::Bool(true),
				"{key:?}"
			);
		}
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
