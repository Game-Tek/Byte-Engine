use utils::Extent;

use crate::platform::window::{
	AppEvents, Dialog, DialogError, DialogId, Event, Features, Pointer, Preferences, Wait, WindowId, os,
};

/// The `App` struct exists because platforms deliver events for the whole process through one queue.
/// Keep one per process, create every window from it, and drain it once per frame with [`App::poll`].
///
/// The app owns its windows: name one by the [`WindowId`] [`App::create_window`] returns, and close it with
/// [`App::destroy_window`]. Dropping the app closes the windows still open.
pub struct App {
	os_app: os::App,
	/// The name each open window was created with, in creation order.
	names: Vec<(WindowId, String)>,
	/// The raw value of the last [`DialogId`] handed out. Identities start at one.
	last_dialog: u64,
	/// The last [`AppEvents::Preferences`] reported, so a backend's repeat of the same preferences isn't.
	preferences: Option<Preferences>,
}

impl App {
	/// Connects to the platform windowing system. `id_name` identifies the application to the OS.
	///
	/// Next, call [`App::create_window`].
	pub fn new(id_name: &str) -> Result<App, String> {
		Ok(App {
			os_app: os::App::try_new(id_name)?,
			names: Vec::new(),
			last_dialog: 0,
			preferences: None,
		})
	}

	/// Creates a window and shows it, unless `features` contains [`Features::BACKGROUND`].
	///
	/// `extent` is the size of the window's content in pixels. Next, pass [`Self::os_handles`] to
	/// [`crate::context::Context::bind`] and match the returned id against the events from [`App::poll`].
	///
	/// With `over`, the content opens centered over that open window's content, such as for a panel that turns into a
	/// window of its own; the two windows stay independent. Otherwise the platform picks the place. Wayland lets no
	/// application place a window: there it opens as a child of `over`, which the compositor may center, and stops being
	/// one once it shows.
	pub fn create_window(
		&mut self,
		name: &str,
		extent: Extent,
		features: Features,
		over: Option<WindowId>,
	) -> Result<WindowId, String> {
		let id = self.os_app.create_window(name, extent, features, over)?;
		self.names.push((id, name.to_owned()));
		if features.contains(Features::FILE_DROPS) {
			self.os_app.set_file_drops(id, true);
		}
		Ok(id)
	}

	/// Closes `window` and forgets it. Destroy the swapchain bound to it first, since destroying the swapchain's surface
	/// may still talk to the window. An id that names no open window does nothing.
	///
	/// Events the window sent before it closed may still come out of the next [`Self::poll`].
	pub fn destroy_window(&mut self, window: WindowId) {
		let Some(index) = self.names.iter().position(|(id, _)| *id == window) else {
			return;
		};
		self.names.swap_remove(index);
		self.os_app.destroy_window(window);
	}

	/// Returns the native handles a graphics context presents to `window` through, or `None` when it names no open
	/// window.
	pub fn os_handles(&self, window: WindowId) -> Option<os::Handles> {
		self.os_app.handles(window)
	}

	/// Returns the name `window` was created with, or `None` when it names no open window.
	pub fn name(&self, window: WindowId) -> Option<&str> {
		self.names
			.iter()
			.find_map(|(id, name)| (*id == window).then_some(name.as_str()))
	}

	/// Returns the size of `window`'s content in pixels as it is now, or `None` when it names no open window or the
	/// platform hasn't sized it yet.
	///
	/// [`crate::platform::window::Events::Resize`] reports each change.
	pub fn extent(&self, window: WindowId) -> Option<Extent> {
		self.os_app.extent(window)
	}

	/// Returns the refresh interval of the display `window` is on, when the platform reports it.
	///
	/// [`crate::platform::window::Events::DisplayChanged`] reports when this value may have changed.
	pub fn refresh_interval(&self, window: WindowId) -> Option<std::time::Duration> {
		self.os_app.refresh_interval(window)
	}

	/// Returns whether any part of `window` can be seen on a display, and `false` for an id that names no open window.
	///
	/// A minimized window cannot be seen, and on some platforms neither can one that other windows fully cover. Frames
	/// presented to a window that cannot be seen are never shown, so renderers skip it.
	/// [`crate::platform::window::Events::VisibilityChanged`] reports when this value changes. Platforms that cannot tell
	/// report `true` for every open window.
	pub fn is_visible(&self, window: WindowId) -> bool {
		self.os_app.is_visible(window)
	}

	/// Waits as `wait` allows for the first event, then drains every pending application and window event.
	///
	/// Pass [`Wait::Immediate`] to only drain. A waiting call also returns when an [`AppWaker`] from
	/// [`Self::waker`] wakes the app, which then yields no event.
	pub fn poll(&mut self, wait: Wait) -> impl Iterator<Item = Event> + '_ {
		// Backends report the preferences whenever the platform says a setting changed, which can be one they don't
		// read, so only a report that differs from the last goes out.
		let reported = &mut self.preferences;
		self.os_app.poll(wait).filter(move |event| is_news(reported, event))
	}

	/// Waits until `ready` returns `true`, an [`AppWaker`] wakes the app, or `deadline` passes, then returns
	/// immediately without draining subsequent OS events or running post-poll UI/accessibility work.
	///
	/// Use this when waiting for a macOS display-link drawable after scene submission so presentation starts as soon
	/// as the drawable arrives; drain remaining events on the next [`Self::poll`]. Any events translated before the
	/// wake are yielded.
	#[cfg(target_os = "macos")]
	pub fn wait_for_wake(
		&mut self,
		deadline: std::time::Instant,
		ready: impl FnMut() -> bool,
	) -> impl Iterator<Item = Event> + '_ {
		let reported = &mut self.preferences;
		self.os_app
			.wait_for_wake(deadline, ready)
			.filter(move |event| is_news(reported, event))
	}

	/// Opens an operating system dialog without waiting for the user. A `parent` window owns the dialog, which opens
	/// attached to it where the platform supports that.
	///
	/// Next, match [`crate::platform::window::AppEvents::Dialog`] events from [`Self::poll`] against the returned id; their
	/// [`crate::platform::window::DialogResult`] carries what the user chose.
	pub fn open_dialog(&mut self, dialog: &Dialog, parent: Option<WindowId>) -> Result<DialogId, DialogError> {
		let id = DialogId::from_raw(self.last_dialog + 1);
		self.os_app.open_dialog(id, dialog, parent)?;
		self.last_dialog += 1;
		Ok(id)
	}

	/// Puts `text` on the system clipboard as plain text, replacing what it held, so the user can paste it into another
	/// application.
	///
	/// macOS and Windows have a clipboard so far; on Wayland this returns an error that says so.
	pub fn set_clipboard_text(&mut self, text: &str) -> Result<(), String> {
		self.os_app.set_clipboard_text(text)
	}

	/// Makes `window` hold the cursor while it has focus, as [`Features::CAPTURE_CURSOR`] does when it's created, or
	/// gives the cursor back.
	///
	/// A window that stops capturing frees and shows the cursor at once, where it was held. One that starts capturing
	/// holds the cursor from the next [`Self::poll`] in which it has focus, even during a drag, so the drag has no end.
	pub fn set_cursor_capture(&mut self, window: WindowId, captures: bool) {
		self.os_app.set_cursor_capture(window, captures);
	}

	/// Makes `window` take files dragged from other applications, as [`Features::FILE_DROPS`] does when it's created, or
	/// refuse them.
	///
	/// Next, match [`Event::Files`] from [`Self::poll`].
	pub fn set_file_drops(&mut self, window: WindowId, accepts: bool) {
		self.os_app.set_file_drops(window, accepts);
	}

	/// Makes `window` show `pointer` while the pointer is over it, at once if it is over it now.
	///
	/// A window starts with [`Pointer::Default`]. A window that captures the cursor keeps it hidden whatever the
	/// shape; see [`Self::set_cursor_capture`].
	pub fn set_pointer(&mut self, window: WindowId, pointer: Pointer) {
		self.os_app.set_pointer(window, pointer);
	}

	/// Hands `update` to the assistive technology reading `window`, such as a screen reader. The first update after
	/// [`AccessibilityEvents::Activated`](super::AccessibilityEvents::Activated) must be a full tree; an update while
	/// nothing reads the window is dropped, so send updates only after that event. Only macOS has an adapter so far;
	/// elsewhere the update is dropped. See [Accessibility](/docs/use/ghi/screen-readers).
	pub fn update_accessibility(&mut self, window: WindowId, update: accesskit::TreeUpdate) {
		self.os_app.update_accessibility(window, update);
	}

	/// Makes a waiting [`Self::poll`] return when a HID device connects or disconnects, so the caller can check
	/// [`crate::platform::hid::Monitor::take_changed`] without polling on a timer.
	///
	/// Without it, changes are still seen on the next poll that another event ends.
	pub fn wake_on_hid_changes(&mut self, monitor: &crate::platform::hid::Monitor) -> Result<(), String> {
		// Linux has no callback for device changes, so the event loop watches the monitor's descriptor; other
		// platforms call back on their own threads and wake the loop through its waker.
		#[cfg(target_os = "linux")]
		return self.os_app.wake_on_hid_changes(monitor);
		#[cfg(not(target_os = "linux"))]
		{
			let waker = self.waker();
			monitor.os.signal().set_wake(move || waker.wake());
			Ok(())
		}
	}

	/// Returns a handle other threads use to interrupt a waiting [`Self::poll`].
	pub fn waker(&self) -> AppWaker {
		AppWaker(self.os_app.waker())
	}
}

/// The `AppWaker` struct interrupts a waiting [`App::poll`] from any thread.
///
/// Waking an app that is not waiting makes its next waiting poll return at once. Repeated wakes before a poll
/// coalesce into one.
#[derive(Clone)]
pub struct AppWaker(os::AppWaker);

impl AppWaker {
	/// Makes a waiting [`App::poll`] return.
	pub fn wake(&self) {
		self.0.wake();
	}
}

/// Returns whether `event` should reach the caller: any event but a preferences report equal to the one in `reported`,
/// which becomes the new last report.
fn is_news(reported: &mut Option<Preferences>, event: &Event) -> bool {
	match event {
		Event::App(AppEvents::Preferences(preferences)) => reported.replace(*preferences) != Some(*preferences),
		_ => true,
	}
}

#[cfg(test)]
mod tests {
	use super::*;

	#[test]
	fn a_preferences_report_goes_out_first_and_then_only_when_it_changes() {
		let report = |reduce_motion| {
			Event::App(AppEvents::Preferences(Preferences {
				reduce_motion: Some(reduce_motion),
				..Preferences::default()
			}))
		};
		let mut reported = None;

		assert!(is_news(&mut reported, &report(false)), "the first report");
		assert!(!is_news(&mut reported, &report(false)), "a repeat");
		assert!(is_news(&mut reported, &report(true)), "a change");
		assert!(is_news(&mut reported, &Event::App(AppEvents::Quit)), "another event");
	}
}
