//! Linux windowing backend: connects to Wayland when a compositor is available, or falls back to a headless backend
//! that serves [`Features::BACKGROUND`] windows over `VK_EXT_headless_surface`.

use std::{
	ffi::c_void,
	os::fd::{AsFd as _, OwnedFd},
	sync::Arc,
	time::Duration,
};

use utils::Extent;

use crate::platform::window::{Dialog, DialogError, DialogId, Event, Features, Pointer, Wait, WindowId, os::wayland};

pub use wayland::AppWaker;

/// The `Handles` enum carries what the Vulkan backend needs to create a surface on a Linux window: either a Wayland
/// display and surface, or a headless surface (`VK_EXT_headless_surface`).
pub enum Handles {
	Wayland { display: *mut c_void, surface: *mut c_void },
	Headless,
}

/// The `App` enum owns either a live Wayland connection or a headless fallback when no Wayland compositor is present.
pub enum App {
	Wayland(Box<wayland::App>),
	Headless(HeadlessApp),
}

/// The `HeadlessApp` struct tracks [`Features::BACKGROUND`] windows when Linux has no Wayland compositor.
pub struct HeadlessApp {
	/// Reason Wayland connection failed, reported if a caller requests a visible window.
	reason: String,
	next_window: u64,
	windows: Vec<(WindowId, Extent)>,
	#[expect(
		clippy::disallowed_types,
		reason = "AppWaker writes to the eventfd from any thread and may outlive HeadlessApp, matching wayland::App"
	)]
	wake: Arc<OwnedFd>,
	watched: Vec<OwnedFd>,
}

impl HeadlessApp {
	fn try_new(reason: String) -> Result<Self, String> {
		let wake = rustix::event::eventfd(0, rustix::event::EventfdFlags::NONBLOCK | rustix::event::EventfdFlags::CLOEXEC)
			.map_err(|error| format!("Failed to create headless wake eventfd: {error}."))?;
		Ok(Self {
			reason,
			next_window: 1,
			windows: Vec::new(),
			wake: Arc::new(wake),
			watched: Vec::new(),
		})
	}
}

impl App {
	/// Connects to Wayland when available, or falls back to [`HeadlessApp`] for [`Features::BACKGROUND`] windows.
	pub(crate) fn try_new(id_name: &str) -> Result<Self, String> {
		match wayland::App::try_new(id_name) {
			Ok(app) => Ok(Self::Wayland(Box::new(app))),
			Err(reason) => Ok(Self::Headless(HeadlessApp::try_new(reason)?)),
		}
	}

	pub(crate) fn create_window(
		&mut self,
		name: &str,
		extent: Extent,
		features: Features,
		over: Option<WindowId>,
	) -> Result<WindowId, String> {
		match self {
			Self::Wayland(app) => app.create_window(name, extent, features, over),
			Self::Headless(app) => {
				if !features.contains(Features::BACKGROUND) {
					return Err(format!(
						"Failed to create window '{name}' without a Wayland compositor ({}). The most likely cause is running on a headless Linux machine without a display server. Start a Wayland compositor or pass `--unattended=<fps>` for headless rendering.",
						app.reason
					));
				}
				let id = WindowId::from_raw(app.next_window);
				app.next_window = app
					.next_window
					.checked_add(1)
					.expect("Window identities are exhausted. The application created u64::MAX windows. Restart the application.");
				app.windows.push((id, extent));
				Ok(id)
			}
		}
	}

	pub(crate) fn destroy_window(&mut self, id: WindowId) {
		match self {
			Self::Wayland(app) => app.destroy_window(id),
			Self::Headless(app) => app.windows.retain(|(window, _)| *window != id),
		}
	}

	pub(crate) fn handles(&self, id: WindowId) -> Option<Handles> {
		match self {
			Self::Wayland(app) => app.handles(id).map(|handles| Handles::Wayland {
				display: handles.display,
				surface: handles.surface,
			}),
			Self::Headless(app) => app.windows.iter().any(|(window, _)| *window == id).then_some(Handles::Headless),
		}
	}

	pub(crate) fn extent(&self, id: WindowId) -> Option<Extent> {
		match self {
			Self::Wayland(app) => app.extent(id),
			Self::Headless(app) => app.windows.iter().find_map(|(window, extent)| (*window == id).then_some(*extent)),
		}
	}

	pub(crate) fn refresh_interval(&self, id: WindowId) -> Option<Duration> {
		match self {
			Self::Wayland(app) => app.refresh_interval(id),
			Self::Headless(_) => None,
		}
	}

	pub(crate) fn is_visible(&self, id: WindowId) -> bool {
		match self {
			Self::Wayland(app) => app.is_visible(id),
			Self::Headless(app) => app.windows.iter().any(|(window, _)| *window == id),
		}
	}

	pub(crate) fn poll(&mut self, wait: Wait) -> Box<dyn Iterator<Item = Event> + '_> {
		match self {
			Self::Wayland(app) => Box::new(app.poll(wait)),
			Self::Headless(app) => {
				let timeout = match wait {
					Wait::Immediate => Some(Duration::ZERO),
					Wait::Timeout(duration) => Some(duration),
					Wait::Forever => None,
				};
				if timeout != Some(Duration::ZERO) {
					let timeout = timeout.map(|timeout| rustix::event::Timespec {
						tv_sec: timeout.as_secs() as _,
						tv_nsec: timeout.subsec_nanos() as _,
					});
					let mut fds = std::iter::once(app.wake.as_fd())
						.chain(app.watched.iter().map(|fd| fd.as_fd()))
						.map(|fd| rustix::event::PollFd::from_borrowed_fd(fd, rustix::event::PollFlags::IN))
						.collect::<smallvec::SmallVec<[_; 4]>>();
					let _ = rustix::event::poll(&mut fds, timeout.as_ref());
					let _ = rustix::io::read(&*app.wake, &mut [0u8; 8]);
				}
				Box::new(std::iter::empty())
			}
		}
	}

	pub(crate) fn open_dialog(
		&mut self,
		id: DialogId,
		dialog: &Dialog,
		parent: Option<WindowId>,
	) -> Result<(), DialogError> {
		match self {
			Self::Wayland(app) => app.open_dialog(id, dialog, parent),
			Self::Headless(_) => Err(DialogError::Unavailable(
				"Dialogs are unavailable in headless mode without a Wayland session.".to_owned(),
			)),
		}
	}

	pub(crate) fn set_clipboard_text(&mut self, text: &str) -> Result<(), String> {
		match self {
			Self::Wayland(app) => app.set_clipboard_text(text),
			Self::Headless(_) => Err(
				"The clipboard was not set. No desktop session is available in headless mode.".to_owned(),
			),
		}
	}

	pub(crate) fn set_cursor_capture(&mut self, window: WindowId, captures: bool) {
		if let Self::Wayland(app) = self {
			app.set_cursor_capture(window, captures);
		}
	}

	pub(crate) fn set_file_drops(&mut self, window: WindowId, accepts: bool) {
		if let Self::Wayland(app) = self {
			app.set_file_drops(window, accepts);
		}
	}

	pub(crate) fn set_pointer(&mut self, window: WindowId, pointer: Pointer) {
		if let Self::Wayland(app) = self {
			app.set_pointer(window, pointer);
		}
	}

	pub(crate) fn update_accessibility(&mut self, window: WindowId, update: accesskit::TreeUpdate) {
		if let Self::Wayland(app) = self {
			app.update_accessibility(window, update);
		}
	}

	pub(crate) fn wake_on_hid_changes(&mut self, monitor: &crate::platform::hid::Monitor) -> Result<(), String> {
		match self {
			Self::Wayland(app) => app.wake_on_hid_changes(monitor),
			Self::Headless(app) => {
				let fd = rustix::io::fcntl_dupfd_cloexec(monitor.os.fd(), 0)
					.map_err(|error| format!("Failed to duplicate HID monitor descriptor: {error}."))?;
				app.watched.push(fd);
				Ok(())
			}
		}
	}

	pub(crate) fn waker(&self) -> AppWaker {
		match self {
			Self::Wayland(app) => app.waker(),
			Self::Headless(app) => AppWaker::from_fd(Arc::clone(&app.wake)),
		}
	}
}
