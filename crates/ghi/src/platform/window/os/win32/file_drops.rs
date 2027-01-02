//! Reports files dragged over windows, for [`crate::platform::window::App::set_file_drops`].
//!
//! `WM_DROPFILES` only reports the drop, so each window that takes files registers an OLE drop target, which also hears
//! the drag arrive, move, and leave. OLE calls the target on the thread that registered it, while the pump dispatches messages.

use std::{os::windows::ffi::OsStringExt as _, path::PathBuf};

use windows::Win32::{
	Foundation::{POINT, POINTL},
	Graphics::Gdi::ScreenToClient,
	System::{
		Com::{DVASPECT_CONTENT, FORMATETC, IDataObject, TYMED_HGLOBAL},
		Ole::{
			CF_HDROP, DROPEFFECT, DROPEFFECT_COPY, DROPEFFECT_NONE, IDropTarget, IDropTarget_Impl, OleInitialize,
			OleUninitialize, RegisterDragDrop, ReleaseStgMedium, RevokeDragDrop,
		},
		SystemServices::MODIFIERKEYS_FLAGS,
	},
	UI::{
		Shell::{DragQueryFileW, HDROP},
		WindowsAndMessaging::SetForegroundWindow,
	},
};
use windows_core::{Ref, implement};

use super::{State, normalize_client_position, window_handle};
use crate::platform::window::{Event, FileEvents, WindowId};

/// The `Ole` struct keeps OLE running on the window thread for as long as its windows can take drops.
///
/// OLE needs the thread in a single-threaded apartment, so the [`super::App`] starts it before anything else on the
/// thread can pick another.
pub(super) struct Ole {
	running: bool,
}

impl Ole {
	pub(super) fn start() -> Self {
		Self {
			// SAFETY: Balanced by `Drop` on this thread, which the app never leaves.
			running: unsafe { OleInitialize(None) }.is_ok(),
		}
	}

	/// Starts or stops reporting files dragged over `window`, an open one. `state` must outlive the registration.
	pub(super) fn set_file_drops(&self, state: State, window: WindowId, accepts: bool) {
		if !self.running {
			if accepts {
				log::warn!(
					"The window doesn't take dropped files. The most likely cause is a library that entered a multithreaded COM apartment on the window thread first. Create the window before starting that library, or start it on a thread of its own."
				);
			}
			return;
		}
		let hwnd = window_handle(window);
		// Revoking a window that isn't registered only fails, so the state needs no record of which are.
		// SAFETY: `hwnd` is an open window of this thread.
		let _ = unsafe { RevokeDragDrop(hwnd) };
		if !accepts {
			return;
		}
		let target: IDropTarget = DropTarget { state, window }.into();
		// SAFETY: `hwnd` is an open window of this thread, and OLE keeps its own reference to the target.
		if let Err(error) = unsafe { RegisterDragDrop(hwnd, &target) } {
			log::warn!(
				"The window doesn't take dropped files ({error}). The most likely cause is that Windows ran out of memory for the drop target. Close other applications, then create the window again."
			);
		}
	}
}

impl Drop for Ole {
	fn drop(&mut self) {
		if self.running {
			// SAFETY: Balances the successful `OleInitialize` of `Self::start`.
			unsafe { OleUninitialize() };
		}
	}
}

/// The `DropTarget` struct is what OLE tells about the drags over one window.
#[implement(IDropTarget)]
struct DropTarget {
	state: State,
	window: WindowId,
}

impl DropTarget {
	/// Reports `event`, and that no drag over the window carries files anymore.
	fn end(&self, event: Option<FileEvents>) {
		let window = self.window;
		self.state.with(|state| {
			if let Some(slot) = state.slot(window) {
				slot.file_drag = None;
			}
			state.events.extend(event.map(|event| Event::Files { window, event }));
		});
	}

	/// Reports that a drag which carries files is at `point` on the screen, after `event`. OLE also tells of one that
	/// rests, which reports nothing.
	fn move_to(&self, point: &POINTL, event: Option<FileEvents>) {
		let (window, at) = (self.window, (point.x, point.y));
		let hwnd = window_handle(window);
		let mut client = POINT { x: point.x, y: point.y };
		// SAFETY: The window is open while OLE calls its drop target, and `client` outlives the call.
		let place = unsafe { ScreenToClient(hwnd, &mut client) }.as_bool();
		let place = place
			.then(|| normalize_client_position(hwnd, client.x as f32, client.y as f32))
			.flatten();
		self.state.with(|state| {
			let moved = state.slot(window).is_some_and(|slot| slot.file_drag.replace(at) != Some(at));
			let place = place.filter(|_| moved).map(|(x, y)| FileEvents::Moved { x, y });
			let events = event.into_iter().chain(place);
			state.events.extend(events.map(|event| Event::Files { window, event }));
		});
	}

	fn carries_files(&self) -> bool {
		let window = self.window;
		self.state
			.with(|state| state.slot(window).is_some_and(|slot| slot.file_drag.is_some()))
	}
}

impl IDropTarget_Impl for DropTarget_Impl {
	fn DragEnter(
		&self,
		data: Ref<IDataObject>,
		_: MODIFIERKEYS_FLAGS,
		point: &POINTL,
		effect: *mut DROPEFFECT,
	) -> windows_core::Result<()> {
		let files = data.as_ref().map(files).unwrap_or_default();
		answer(effect, !files.is_empty());
		self.end(None);
		if !files.is_empty() {
			self.move_to(point, Some(FileEvents::Entered(files)));
		}
		Ok(())
	}

	fn DragOver(&self, _: MODIFIERKEYS_FLAGS, point: &POINTL, effect: *mut DROPEFFECT) -> windows_core::Result<()> {
		let carries_files = self.carries_files();
		answer(effect, carries_files);
		if carries_files {
			self.move_to(point, None);
		}
		Ok(())
	}

	fn DragLeave(&self) -> windows_core::Result<()> {
		self.end(self.carries_files().then_some(FileEvents::Left));
		Ok(())
	}

	fn Drop(
		&self,
		data: Ref<IDataObject>,
		_: MODIFIERKEYS_FLAGS,
		_: &POINTL,
		effect: *mut DROPEFFECT,
	) -> windows_core::Result<()> {
		let files = data.as_ref().map(files).unwrap_or_default();
		answer(effect, !files.is_empty());
		if !files.is_empty() {
			// A drop leaves the application the files came from in front, so whatever this one asks next would get no
			// keys. Windows may refuse, and then the user clicks the window.
			// SAFETY: The window is open while OLE calls its drop target.
			let _ = unsafe { SetForegroundWindow(window_handle(self.window)) };
		}
		self.end((!files.is_empty()).then_some(FileEvents::Dropped(files)));
		Ok(())
	}
}

/// Answers a drag with a copy when the window `takes` it and its source allows one, and refuses it otherwise.
fn answer(effect: *mut DROPEFFECT, takes: bool) {
	// SAFETY: OLE passes a valid pointer that holds the effects the source allows and receives the target's choice.
	unsafe {
		*effect = if takes { *effect & DROPEFFECT_COPY } else { DROPEFFECT_NONE };
	}
}

/// Returns the paths of the files `data` carries, or none when it carries something else.
fn files(data: &IDataObject) -> Vec<PathBuf> {
	let format = FORMATETC {
		cfFormat: CF_HDROP.0,
		ptd: std::ptr::null_mut(),
		dwAspect: DVASPECT_CONTENT.0,
		lindex: -1,
		tymed: TYMED_HGLOBAL.0 as u32,
	};
	// SAFETY: `format` lives through the call, and the medium it returns is released below.
	let Ok(mut medium) = (unsafe { data.GetData(&format) }) else {
		return Vec::new();
	};
	// SAFETY: The source answered with the one kind of medium `format` asks for, whose handle is a `HDROP`.
	let drop = HDROP(unsafe { medium.u.hGlobal }.0);
	// SAFETY: `drop` stays valid until the medium is released. An index of `u32::MAX` asks for the count.
	let count = unsafe { DragQueryFileW(drop, u32::MAX, None) };
	let files = (0..count)
		.map(|index| {
			// Without a buffer the call returns the length, which leaves out the terminator it writes.
			// SAFETY: See above.
			let length = unsafe { DragQueryFileW(drop, index, None) } as usize;
			let mut path = vec![0; length + 1];
			// SAFETY: See above.
			let written = unsafe { DragQueryFileW(drop, index, Some(&mut path)) } as usize;
			PathBuf::from(std::ffi::OsString::from_wide(&path[..written]))
		})
		.collect();
	// SAFETY: The medium came from `GetData`, which leaves releasing it to the caller.
	unsafe { ReleaseStgMedium(&mut medium) };
	files
}
