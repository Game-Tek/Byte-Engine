#[derive(Debug, Clone, Copy, PartialEq, Eq)]
/// A physical keyboard key reported by a window.
pub enum Keys {
	/// The A key.
	A,
	/// The B key.
	B,
	/// The C key.
	C,
	/// The D key.
	D,
	/// The E key.
	E,
	/// The F key.
	F,
	/// The G key.
	G,
	/// The H key.
	H,
	/// The I key.
	I,
	/// The J key.
	J,
	/// The K key.
	K,
	/// The L key.
	L,
	/// The M key.
	M,
	/// The N key.
	N,
	/// The O key.
	O,
	/// The P key.
	P,
	/// The Q key.
	Q,
	/// The R key.
	R,
	/// The S key.
	S,
	/// The T key.
	T,
	/// The U key.
	U,
	/// The V key.
	V,
	/// The W key.
	W,
	/// The X key.
	X,
	/// The Y key.
	Y,
	/// The Z key.
	Z,

	/// The number 0 key.
	Num0,
	/// The number 1 key.
	Num1,
	/// The number 2 key.
	Num2,
	/// The number 3 key.
	Num3,
	/// The number 4 key.
	Num4,
	/// The number 5 key.
	Num5,
	/// The number 6 key.
	Num6,
	/// The number 7 key.
	Num7,
	/// The number 8 key.
	Num8,
	/// The number 9 key.
	Num9,

	/// The numpad 0 key.
	NumPad0,
	/// The numpad 1 key.
	NumPad1,
	/// The numpad 2 key.
	NumPad2,
	/// The numpad 3 key.
	NumPad3,
	/// The numpad 4 key.
	NumPad4,
	/// The numpad 5 key.
	NumPad5,
	/// The numpad 6 key.
	NumPad6,
	/// The numpad 7 key.
	NumPad7,
	/// The numpad 8 key.
	NumPad8,
	/// The numpad 9 key.
	NumPad9,

	/// The numpad add key.
	NumPadAdd,
	/// The numpad subtract key.
	NumPadSubtract,
	/// The numpad multiply key.
	NumPadMultiply,
	/// The numpad divide key.
	NumPadDivide,
	/// The numpad decimal key.
	NumPadDecimal,
	/// The numpad enter key.
	NumPadEnter,

	/// The backspace key.
	Backspace,
	/// The tab key.
	Tab,
	/// The enter key.
	Enter,
	/// The shift left key.
	ShiftLeft,
	/// The shift right key.
	ShiftRight,
	/// The control left key.
	ControlLeft,
	/// The control right key.
	ControlRight,
	/// The alt left key.
	AltLeft,
	/// The alt right key.
	AltRight,
	/// The left key the system keeps for its shortcuts: Command on macOS, the Windows key on Windows, and Super on
	/// Linux.
	MetaLeft,
	/// The right key the system keeps for its shortcuts; see [`Self::MetaLeft`].
	MetaRight,
	/// The left shortcut modifier: the key that starts the platform's shortcuts, Command on macOS and Control on
	/// Linux and Windows. Bind shortcuts to it, and users on every platform press the key they know.
	///
	/// It isn't a key of its own: [`App::poll`](crate::platform::window::App::poll) reports it after each event of the physical
	/// key it stands for, which also reports as itself; see [`Self::shortcut`].
	ShortcutLeft,
	/// The right shortcut modifier; see [`Self::ShortcutLeft`].
	ShortcutRight,
	/// The menu key.
	Menu,
	/// The spacebar key.
	Space,
	/// The period key, beside the comma on the main keyboard.
	Period,
	/// The insert key.
	Insert,
	/// The delete key.
	Delete,
	/// The home key.
	Home,
	/// The end key.
	End,
	/// The page up key.
	PageUp,
	/// The page down key.
	PageDown,
	/// The arrow up key.
	ArrowUp,
	/// The arrow down key.
	ArrowDown,
	/// The arrow left key.
	ArrowLeft,
	/// The arrow right key.
	ArrowRight,

	/// The escape key.
	Escape,
	/// The F1 key.
	F1,
	/// The F2 key.
	F2,
	/// The F3 key.
	F3,
	/// The F4 key.
	F4,
	/// The F5 key.
	F5,
	/// The F6 key.
	F6,
	/// The F7 key.
	F7,
	/// The F8 key.
	F8,
	/// The F9 key.
	F9,
	/// The F10 key.
	F10,
	/// The F11 key.
	F11,
	/// The F12 key.
	F12,

	/// The num lock key.
	NumLock,
	/// The scroll lock key.
	ScrollLock,
	/// The caps lock key.
	CapsLock,
	/// The print screen key.
	PrintScreen,
}

/// The `MouseKeys` enum names the mouse buttons [`crate::platform::window::Events::Button`] reports. Wheels report through
/// [`crate::platform::window::Events::Scroll`] instead.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum MouseKeys {
	Left,
	Middle,
	Right,
}

/// How the user's keyboard and the platform's menus name [`Keys::ShortcutLeft`], for showing a shortcut, such as
/// `Cmd` in "Cmd+K".
pub const SHORTCUT_NAME: &str = if cfg!(target_os = "macos") { "Cmd" } else { "Ctrl" };

impl Keys {
	/// Returns the shortcut modifier this physical key also reports as, or `None` for other keys.
	///
	/// The platform's convention decides: macOS starts shortcuts with Command, and Linux and Windows with Control,
	/// leaving Super and the Windows key to the desktop.
	pub fn shortcut(self) -> Option<Keys> {
		match (cfg!(target_os = "macos"), self) {
			(true, Keys::MetaLeft) | (false, Keys::ControlLeft) => Some(Keys::ShortcutLeft),
			(true, Keys::MetaRight) | (false, Keys::ControlRight) => Some(Keys::ShortcutRight),
			_ => None,
		}
	}
}
