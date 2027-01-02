//! Creates platform windows and reports their input events.
//!
//! Every supported platform delivers events through one process-wide queue, so
//! [`App`] owns the only pump and tags each event with the [`WindowId`] it
//! targets. Input is routed to the window holding focus.

pub mod app;
pub mod dialog;
pub mod input;
// Only the backends that make their own repeats use it.
#[cfg_attr(not(target_os = "linux"), allow(dead_code))]
pub(crate) mod key_repeat;
pub(crate) mod os;

pub use self::app::{App, AppWaker};
pub use accesskit;
pub use self::dialog::{Button, Buttons, Dialog, DialogError, DialogId, DialogResult, FileFilter, MessageLevel};
pub use self::os::Handles;

#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
/// The `WindowId` struct identifies the window an [`Event`] targets.
#[repr(transparent)]
pub struct WindowId(std::num::NonZeroU64);

const _: () = assert!(size_of::<Option<WindowId>>() == size_of::<u64>());

impl WindowId {
	pub(crate) fn from_raw(raw: u64) -> Self {
		Self(std::num::NonZeroU64::new(raw).expect(
			"Window identity is zero. The platform did not supply a valid window. Create a window before identifying it.",
		))
	}
}

/// How long [`App::poll`] may wait for the first event before draining the queue.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Wait {
	/// Drain what is already queued and return.
	Immediate,
	/// Wait until an event arrives, an [`AppWaker`] wakes the app, or the instant passes.
	Until(std::time::Instant),
	/// Wait until an event arrives or an [`AppWaker`] wakes the app.
	Forever,
}

/// An event reported by the application pump.
#[derive(Debug, Clone)]
pub enum Event {
	/// The event belongs to the application rather than to one window.
	App(AppEvents),
	/// The event targets one window. Input targets the window with focus.
	Window { window: WindowId, event: Events },
	/// Assistive technology, such as a screen reader, reached the window's accessibility tree. See
	/// [Accessibility](/docs/use/ghi/screen-readers).
	Accessibility { window: WindowId, event: AccessibilityEvents },
	/// The user drags files over a window with [`Features::FILE_DROPS`], or drops them on it. See
	/// [File drops](/docs/use/ghi/file-drops).
	Files { window: WindowId, event: FileEvents },
}

/// The `FileEvents` enum is what happens to files the user drags over a window from another application, so the window
/// can show where they go and take them. Read it from [`Event::Files`]; see [File drops](/docs/use/ghi/file-drops).
///
/// The paths may name folders. The files belong to the user, so copy what you keep.
#[derive(Debug, Clone, PartialEq)]
pub enum FileEvents {
	/// A drag of these files came over the window. A [`Self::Moved`] says where, and [`Self::Left`] or [`Self::Dropped`]
	/// ends it.
	Entered(Vec<std::path::PathBuf>),
	/// The drag is at this place in the window, in the coordinates of [`Events::PointerPosition`], which isn't sent during
	/// a drag. A drop lands on the last one.
	Moved { x: f32, y: f32 },
	/// The drag left the window, or the user cancelled it.
	Left,
	/// The user dropped these files on the window. On Wayland, a quick drop can arrive without [`Self::Entered`].
	Dropped(Vec<std::path::PathBuf>),
}

/// The `AccessibilityEvents` enum is what assistive technology asks of a window, so the application that owns the
/// window's interface can answer it. Read it from [`Event::Accessibility`]; see
/// [Accessibility](/docs/use/ghi/screen-readers).
#[derive(Debug, Clone, PartialEq)]
pub enum AccessibilityEvents {
	/// Assistive technology started reading the window. Answer with a full tree through [`App::update_accessibility`],
	/// then send each change after it.
	Activated,
	/// Assistive technology asked for an action, such as a click or a scroll, on a node of the window's tree.
	Action(accesskit::ActionRequest),
}

/// An event that belongs to the application as a whole.
#[derive(Debug, Clone, PartialEq)]
pub enum AppEvents {
	/// The platform asked the application to quit, e.g. from the dock or a session end.
	Quit,
	/// A dialog from [`App::open_dialog`] sent a result. See [`DialogResult`] for the order results arrive in.
	Dialog { id: DialogId, result: DialogResult },
	/// The operating system's presentation preferences: once in the first poll, then after each change. See
	/// [Presentation preferences](/docs/use/ghi/preferences).
	Preferences(Preferences),
}

/// The `Preferences` struct carries how the user asked the operating system to present applications, so a game can
/// follow the same accessibility settings as the rest of the desktop.
///
/// Read it from [`AppEvents::Preferences`]. Each field is `None` where the platform doesn't report it.
#[derive(Debug, Clone, Copy, Default, PartialEq)]
pub struct Preferences {
	/// Whether the user asked for less movement on screen.
	pub reduce_motion: Option<bool>,
	/// Whether the user asked for stronger contrast.
	pub increase_contrast: Option<bool>,
	/// How many times larger than the platform's default size the user wants text, such as 1.5.
	pub text_scale: Option<f32>,
	/// How the user asked held keys to repeat.
	pub key_repeat: Option<KeyboardRepeat>,
}

/// The `KeyboardRepeat` struct carries the delay and interval the user set for held keys to repeat at, so an
/// application can step through lists at the pace the rest of the desktop uses.
///
/// Read it from [`Preferences::key_repeat`]. See [Presentation preferences](/docs/use/ghi/preferences).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct KeyboardRepeat {
	/// How long a key is held before it first repeats.
	pub delay: std::time::Duration,
	/// The time between later repeats, or `None` when the user turned repeating off.
	pub interval: Option<std::time::Duration>,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
/// The `Seat` struct identifies the input seat associated with a window input event.
pub struct Seat(u32);

impl Seat {
	/// Returns the placeholder seat used until platform input seats are wired through.
	pub fn stub() -> Self {
		Self(0)
	}
}

/// An event reported by a window.
#[derive(Debug, Clone, Copy)]
pub enum Events {
	/// The window's drawable size changed, in pixels, or the display scale it draws at did.
	///
	/// `scale` is the display's pixels per point, such as 2 on a Retina display, which a UI divides the size by to
	/// keep its physical size; see [Scale](/docs/reference/gui#scale).
	Resize { width: u32, height: u32, scale: f32 },
	/// The window moved to another display, or its display changed mode. Carries the refresh interval of the display
	/// the window is on now, when the platform reports it.
	DisplayChanged { refresh_interval: Option<std::time::Duration> },
	/// Keyboard focus changed. Cancel held interactions when focus is lost.
	FocusChanged(bool),
	/// The window was minimized.
	Minimize,
	/// Whether any part of the window can be seen changed. Carries [`App::is_visible`] after the change.
	///
	/// Platforms that cannot tell never send it.
	VisibilityChanged(bool),
	/// The window was maximized.
	Maximize,
	/// The user asked to close the window, such as with its close button. The window stays open until
	/// [`App::destroy_window`] closes it.
	Close,
	/// A keyboard key changed state, or a held key repeated.
	///
	/// `repeat` marks another press of a key that is still held, at the delay and rate the platform's keyboard settings
	/// set; a repeat is always `pressed`. See [Key repeat](/docs/reference/input/actions#key-repeat).
	Key {
		seat: Seat,
		pressed: bool,
		repeat: bool,
		key: input::Keys,
	},
	/// The user entered a text character.
	Character {
		seat: Seat,
		character: char,
		/// The key that typed it, whose [`Events::Key`] comes first; `None` for a key [`input::Keys`] doesn't name, and
		/// for text no key typed.
		key: Option<input::Keys>,
	},
	/// A mouse button changed state, as `device` sees it. Each press and release is reported once for each
	/// [`PointingDevice`].
	Button {
		seat: Seat,
		device: PointingDevice,
		pressed: bool,
		button: input::MouseKeys,
	},
	/// The mouse moved, as `device` measures it. `dx` grows to the right and `dy` grows upward. The values don't
	/// depend on the window's size; see [`PointingDevice`] for the units.
	MouseMove {
		seat: Seat,
		device: PointingDevice,
		dx: f32,
		dy: f32,
		/// The time at which the event occurred.
		time: u64,
	},
	/// The cursor moved to an absolute position.
	/// Coordinates are normalized with window edges at `-1.0` and `1.0`.
	/// Captured pointer positions may extend beyond the window edges.
	PointerPosition {
		seat: Seat,
		x: f32,
		y: f32,
		/// The time at which the event occurred.
		time: u64,
	},
	/// A mouse wheel or touch surface scrolled, as `device` sees it.
	///
	/// Both axes are in points, the window's logical pixels, on every platform and device: a touch surface reports the
	/// distance it moved, and a wheel the distance its notches or lines scroll; see [`notch_points`]. A positive `dy`
	/// scrolls up, so content that follows it moves down.
	Scroll {
		seat: Seat,
		device: PointingDevice,
		dx: f32,
		dy: f32,
		/// The time at which the event occurred.
		time: u64,
	},
}

/// Points one line of wheel scrolling moves where a platform counts lines: Chromium's 100/3, so the Windows default of
/// three lines a notch scrolls 100 points.
pub const POINTS_PER_LINE: f32 = 100.0 / 3.0;
/// Lines one wheel notch scrolls where the system sets no other count: the Windows default.
pub const LINES_PER_NOTCH: f32 = 3.0;

/// Returns the points `notches` of a wheel turn scroll at `lines` lines a notch, for a platform that reports a wheel by
/// its notches, so a wheel and a touch surface report the same unit in [`Events::Scroll`].
pub fn notch_points(notches: f32, lines: f32) -> f32 {
	notches * lines * POINTS_PER_LINE
}

/// The `PointingDevice` enum tells apart the two views every platform reports of one mouse, so applications can use
/// the system cursor for interfaces and the physical mouse for camera control.
///
/// Map each to its own input device, as `byte_engine`'s window integration maps them to the `Pointer` and `Mouse`
/// device classes.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum PointingDevice {
	/// The system cursor, as the platform moves it with pointer acceleration: points on macOS, pixels on Windows, and
	/// relative-pointer units on Wayland.
	Pointer,
	/// The physical mouse before pointer acceleration: Game Controller mouse counts on macOS, raw input counts on
	/// Windows, and unaccelerated relative-pointer units on Wayland. On macOS, while no Game Controller mouse is
	/// connected, it repeats the [`PointingDevice::Pointer`] events.
	Mouse,
}

bitflags::bitflags! {
	#[derive(Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Hash, Debug, Default)]
	/// Optional features requested for a window.
	pub struct Features : u32 {
		/// A title bar and border decorate the window.
		const DECORATIONS = 0b0001;
		/// The window serves runs no one watches, such as an agent debugging an application: it opens without being
		/// shown and never takes focus from the desktop. Bind it with
		/// [`crate::PresentationModes::Inmediate`], since an unseen window has no display refresh to wait for, and
		/// pace frames on the CPU.
		const BACKGROUND = 0b0010;
		/// The window hides the cursor and holds it where it is while it has focus, so the mouse can move without
		/// end and [`Events::MouseMove`] keeps reporting motion; [`Events::PointerPosition`] isn't sent meanwhile. Use
		/// it for camera control in games. A [`Features::BACKGROUND`] window never captures the cursor.
		const CAPTURE_CURSOR = 0b0100;
		/// The window takes files dragged from other applications, which arrive as [`Event::Files`]. A window without it
		/// refuses them, so the desktop shows that a drop there does nothing.
		const FILE_DROPS = 0b1000;
	}
}

/// The `Pointer` enum names the system pointer shape a window shows while the pointer is over it, so an interface can
/// tell the user what a press there does, such as a hand over a link or a two-headed arrow over a splitter.
///
/// Every shape is one the platform draws itself. Windows has no grabbing hands, so it shows the pointing hand for
/// [`Pointer::Grab`] and the move arrow for [`Pointer::Grabbing`]. Set it with [`App::set_pointer`]. A window that captures the cursor
/// ([`Features::CAPTURE_CURSOR`]) hides it whatever its shape.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Default)]
pub enum Pointer {
	/// The platform's arrow.
	#[default]
	Default,
	/// A pointing hand, over something a press activates, such as a link.
	Hand,
	/// A text cursor (I-beam), over text the user can select or edit.
	Text,
	/// An open hand, over something the user can drag.
	Grab,
	/// A closed hand, while the user drags something.
	Grabbing,
	/// A crosshair, for precise picking.
	Crosshair,
	/// A sign that a press here does nothing, such as over a drop target that refuses the dragged item.
	NotAllowed,
	/// Hides the system pointer so custom UI drawn at the cursor can stand in for it.
	Hidden,
	/// A left-right arrow, over an edge or splitter that resizes horizontally, or a value that a sideways drag changes.
	ResizeColumn,
	/// An up-down arrow, over an edge or splitter that resizes vertically.
	ResizeRow,
}

#[cfg(test)]
mod scroll_tests {
	use super::*;

	/// A notch at the Windows default of three lines scrolls Chromium's 100 points.
	#[test]
	fn a_default_notch_scrolls_100_points() {
		assert!((notch_points(1.0, LINES_PER_NOTCH) - 100.0).abs() < 1e-4);
		assert!((notch_points(-0.5, 6.0) + 100.0).abs() < 1e-4);
	}
}
