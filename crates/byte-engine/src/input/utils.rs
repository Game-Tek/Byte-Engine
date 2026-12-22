/// Registers the standard Byte Engine pointer device class: the system cursor, as the platform moves it with
/// pointer acceleration. Bind it for interfaces and for anything the cursor points at; bind
/// [`register_mouse_device_class`]'s `Mouse` for camera control instead.
///
/// # Triggers
///
/// - `Position`: Absolute window-relative position as a 2D vector from -1 to 1.
/// - `Movement`: The cursor's movement after pointer acceleration, as a 2D vector with `y` growing upward. Each
///   record is one impulse. See [`ghi::platform::window::PointingDevice::Pointer`] for the units.
/// - `LeftButton`, `RightButton`, `MiddleButton`: Whether the button is held, as a Boolean value.
/// - `Scroll`: How far the content scrolls, in points, as a float; positive scrolls up. Each record is one impulse.
pub fn register_pointer_device_class<A: Allocator + Clone>(registry: &mut InputCollector<A>) -> DeviceClassHandle {
	let pointer_device_class_handle = registry.register_device_class("Pointer");
	registry.register_trigger(
		&pointer_device_class_handle,
		"Position",
		TriggerDescription::<Axis2>::default(),
	);
	register_mouse_triggers(registry, &pointer_device_class_handle);
	pointer_device_class_handle
}

/// Registers the standard Byte Engine mouse device class: the physical mouse before pointer acceleration, so a
/// movement always turns a camera by the same amount. Bind it for camera control and aiming; bind
/// [`register_pointer_device_class`]'s `Pointer` for interfaces instead.
///
/// # Triggers
///
/// - `Movement`: The mouse's movement before pointer acceleration, as a 2D vector with `y` growing upward. Each record
///   is one impulse. See [`ghi::platform::window::PointingDevice::Mouse`] for the units.
/// - `LeftButton`, `RightButton`, `MiddleButton`: Whether the button is held, as a Boolean value.
/// - `Scroll`: How far the content scrolls, in points, as a float; positive scrolls up. Each record is one impulse.
pub fn register_mouse_device_class<A: Allocator + Clone>(registry: &mut InputCollector<A>) -> DeviceClassHandle {
	let mouse_device_class_handle = registry.register_device_class("Mouse");
	register_mouse_triggers(registry, &mouse_device_class_handle);
	mouse_device_class_handle
}

/// Registers the movement, button, and wheel triggers the pointer and mouse classes share.
fn register_mouse_triggers<A: Allocator + Clone>(registry: &mut InputCollector<A>, class: &DeviceClassHandle) {
	registry.register_trigger(class, "Movement", TriggerDescription::<Axis2>::default().transient());
	for button in ["LeftButton", "RightButton", "MiddleButton"] {
		registry.register_trigger(class, button, TriggerDescription::<bool>::default());
	}
	registry.register_trigger(class, "Scroll", TriggerDescription::<f32>::default().transient());
}

/// Registers the standard Byte Engine keyboard device class.
///
/// # Triggers
///
/// The class exposes a Boolean trigger for every key in [`KEYBOARD_KEYS`]: letters (`A`), digits (`Num0`), numpad
/// keys (`NumPad0`, `NumPadAdd`), modifiers (`LeftShift`, `RightControl`), modifiers without a side, which are down while
/// either key is (`Shift`, and `Shortcut`, the key the platform's shortcuts start with: Command on macOS, Control
/// elsewhere), arrows (`Up`), function keys
/// (`F1`), and named keys such as `Space`, `Escape`, and `Backspace`. Bind them as `Keyboard.<name>`. The
/// `Character` trigger emits typed text as a `char`, one impulse per character.
pub fn register_keyboard_device_class<A: Allocator + Clone>(registry: &mut InputCollector<A>) -> DeviceClassHandle {
	let keyboard_device_class_handle = registry.register_device_class("Keyboard");

	for name in KEYBOARD_KEYS {
		registry.register_trigger(&keyboard_device_class_handle, name, TriggerDescription::<bool>::default());
	}

	for (name, _) in EITHER_SIDE {
		let name = name.trim_start_matches("Keyboard.");
		registry.register_trigger(&keyboard_device_class_handle, name, TriggerDescription::<bool>::default());
	}

	registry.register_trigger(
		&keyboard_device_class_handle,
		"Character",
		TriggerDescription::<char>::default().transient(),
	);

	keyboard_device_class_handle
}

/// Defines the canonical table of every window key and its standard `Keyboard` trigger name.
macro_rules! define_keyboard_keys {
	($($variant:ident => $name:literal,)+) => {
		/// Names every key the standard keyboard device class exposes as a Boolean trigger.
		///
		/// Window input drives each of these; bind one in an action as `Keyboard.<name>`.
		pub const KEYBOARD_KEYS: &[&str] = &[$($name),+];

		/// Names the keyboard trigger a window key drives, from [`KEYBOARD_KEYS`].
		///
		/// The match is exhaustive, so a key added to the window layer cannot be dropped silently.
		#[cfg(feature = "headed")]
		pub(crate) fn keyboard_trigger(key: ghi::platform::window::input::Keys) -> &'static str {
			use ghi::platform::window::input::Keys;

			match key {
				$(Keys::$variant => concat!("Keyboard.", $name),)+
			}
		}

		/// Every window key in [`KEYBOARD_KEYS`] order, for exhaustive input translation tests.
		#[cfg(all(test, feature = "headed"))]
		pub(crate) const WINDOW_KEYS: &[ghi::platform::window::input::Keys] = &[
			$(ghi::platform::window::input::Keys::$variant,)+
		];
	};
}

define_keyboard_keys! {
	A => "A",
	B => "B",
	C => "C",
	D => "D",
	E => "E",
	F => "F",
	G => "G",
	H => "H",
	I => "I",
	J => "J",
	K => "K",
	L => "L",
	M => "M",
	N => "N",
	O => "O",
	P => "P",
	Q => "Q",
	R => "R",
	S => "S",
	T => "T",
	U => "U",
	V => "V",
	W => "W",
	X => "X",
	Y => "Y",
	Z => "Z",
	Num0 => "Num0",
	Num1 => "Num1",
	Num2 => "Num2",
	Num3 => "Num3",
	Num4 => "Num4",
	Num5 => "Num5",
	Num6 => "Num6",
	Num7 => "Num7",
	Num8 => "Num8",
	Num9 => "Num9",
	NumPad0 => "NumPad0",
	NumPad1 => "NumPad1",
	NumPad2 => "NumPad2",
	NumPad3 => "NumPad3",
	NumPad4 => "NumPad4",
	NumPad5 => "NumPad5",
	NumPad6 => "NumPad6",
	NumPad7 => "NumPad7",
	NumPad8 => "NumPad8",
	NumPad9 => "NumPad9",
	NumPadAdd => "NumPadAdd",
	NumPadSubtract => "NumPadSubtract",
	NumPadMultiply => "NumPadMultiply",
	NumPadDivide => "NumPadDivide",
	NumPadDecimal => "NumPadDecimal",
	NumPadEnter => "NumPadEnter",
	Backspace => "Backspace",
	Tab => "Tab",
	Enter => "Enter",
	ShiftLeft => "LeftShift",
	ShiftRight => "RightShift",
	ControlLeft => "LeftControl",
	ControlRight => "RightControl",
	AltLeft => "LeftAlt",
	AltRight => "RightAlt",
	MetaLeft => "LeftMeta",
	MetaRight => "RightMeta",
	Menu => "Menu",
	Space => "Space",
	Period => "Period",
	Insert => "Insert",
	Delete => "Delete",
	Home => "Home",
	End => "End",
	PageUp => "PageUp",
	PageDown => "PageDown",
	ArrowUp => "Up",
	ArrowDown => "Down",
	ArrowLeft => "Left",
	ArrowRight => "Right",
	Escape => "Escape",
	F1 => "F1",
	F2 => "F2",
	F3 => "F3",
	F4 => "F4",
	F5 => "F5",
	F6 => "F6",
	F7 => "F7",
	F8 => "F8",
	F9 => "F9",
	F10 => "F10",
	F11 => "F11",
	F12 => "F12",
	NumLock => "NumLock",
	ScrollLock => "ScrollLock",
	CapsLock => "CapsLock",
	PrintScreen => "PrintScreen",
}

/// The keys that start the platform's shortcuts. Linux and Windows leave Super and the Windows key to the desktop.
const SHORTCUT_KEYS: [&str; 2] = if cfg!(target_os = "macos") {
	["Keyboard.LeftMeta", "Keyboard.RightMeta"]
} else {
	["Keyboard.LeftControl", "Keyboard.RightControl"]
};

/// Every modifier the keyboard device class also exposes without its side, and the triggers of the two keys that hold it.
const EITHER_SIDE: [(&str, [&str; 2]); 5] = [
	("Keyboard.Shift", ["Keyboard.LeftShift", "Keyboard.RightShift"]),
	("Keyboard.Control", ["Keyboard.LeftControl", "Keyboard.RightControl"]),
	("Keyboard.Alt", ["Keyboard.LeftAlt", "Keyboard.RightAlt"]),
	("Keyboard.Meta", ["Keyboard.LeftMeta", "Keyboard.RightMeta"]),
	("Keyboard.Shortcut", SHORTCUT_KEYS),
];

/// Returns every sideless trigger that `trigger` also drives, each with the trigger of the key on the other side, which
/// keeps it down. Keys that aren't modifiers with two sides drive none.
#[cfg(feature = "headed")]
pub(crate) fn either_side(trigger: &str) -> impl Iterator<Item = (&'static str, &'static str)> {
	EITHER_SIDE.iter().filter_map(move |&(name, [left, right])| match trigger {
		side if side == left => Some((name, right)),
		side if side == right => Some((name, left)),
		_ => None,
	})
}

/// Registers the standard Byte Engine gamepad device class.
///
/// # Triggers
///
/// - `LeftStick` and `RightStick`: [`Circle`] values, no longer than 1. Positive X is right and positive Y is up.
/// - `LeftTrigger` and `RightTrigger`: floats from 0 to 1.
/// - Face, bumper, stick, menu, and directional-pad buttons: Boolean values.
pub fn register_gamepad_device_class<A: Allocator + Clone>(registry: &mut InputCollector<A>) -> DeviceClassHandle {
	let gamepad_device_class_handle = registry.register_device_class("Gamepad");

	for stick in ["LeftStick", "RightStick"] {
		registry.register_trigger(&gamepad_device_class_handle, stick, TriggerDescription::<Circle>::default());
	}
	for trigger in ["LeftTrigger", "RightTrigger"] {
		registry.register_trigger(&gamepad_device_class_handle, trigger, TriggerDescription::<f32>::default());
	}

	for name in [
		"A",
		"B",
		"X",
		"Y",
		"LeftBumper",
		"RightBumper",
		"LeftStickButton",
		"RightStickButton",
		"Select",
		"Start",
		"Guide",
		"DPadUp",
		"DPadDown",
		"DPadLeft",
		"DPadRight",
	] {
		registry.register_trigger(&gamepad_device_class_handle, name, TriggerDescription::<bool>::default());
	}

	gamepad_device_class_handle
}

use std::alloc::Allocator;

use super::{Axis2, Circle, InputCollector, devices::device::DeviceClassHandle, mapping::trigger::TriggerDescription};
