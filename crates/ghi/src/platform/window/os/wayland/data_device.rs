//! Reports files dragged over windows, for [`crate::platform::window::App::set_file_drops`].
//!
//! A drag's source writes the list of its files into a pipe the window asks for, whenever it gets to it. A waiting poll
//! watches the pipe with the display socket, so a slow source never blocks the window.

use std::{
	os::fd::{AsFd as _, BorrowedFd, OwnedFd},
	path::PathBuf,
};

use wayland_client::protocol::{
	wl_data_device::{self, WlDataDevice},
	wl_data_device_manager::{self, DndAction, WlDataDeviceManager},
	wl_data_offer::{self, WlDataOffer},
};

use super::{dialogs::file_uri_path, *};
use crate::platform::window::FileEvents;

/// The format every desktop offers dragged files in: one URI a line.
const URI_LIST: &str = "text/uri-list";

/// The `FileDrag` struct follows the drag of files over a window, from its entry until it leaves or its files are
/// read after a drop.
#[derive(Debug)]
pub(super) struct FileDrag {
	offer: WlDataOffer,
	window: WindowId,
	/// The pipe the source writes the list of files into, until it closed its end.
	source: Option<OwnedFd>,
	list: Vec<u8>,
	/// The files of the whole list.
	files: Vec<PathBuf>,
	/// Where it is on the window's surface.
	at: (f64, f64),
	/// Whether the source lets its files be copied, which finishing a drop needs.
	copies: bool,
	dropped: bool,
}

impl FileDrag {
	/// The pipe a waiting poll watches while the list of files is on its way.
	pub(super) fn fd(&self) -> Option<BorrowedFd<'_>> {
		self.source.as_ref().map(|source| source.as_fd())
	}
}

impl AppData {
	/// Asks the source of `offer`, whose drag entered `surface`, for its files, or refuses the drag.
	fn start_file_drag(&mut self, serial: u32, surface: &wl_surface::WlSurface, at: (f64, f64), offer: WlDataOffer) {
		let carries_files = self
			.data_offers
			.iter()
			.position(|(known, _)| *known == offer)
			.is_some_and(|index| self.data_offers.swap_remove(index).1);
		let window = self
			.windows
			.iter()
			.find(|window| window.surface == *surface && window.accepts_files)
			.map(|window| window.id);
		let pipe = window.filter(|_| carries_files).and_then(|window| {
			let (source, sink) = std::io::pipe().ok()?;
			let source = OwnedFd::from(source);
			// Only this end: the source may expect to write its whole list at once.
			rustix::fs::fcntl_setfl(&source, rustix::fs::OFlags::NONBLOCK).ok()?;
			Some((window, source, sink))
		});
		let Some((window, source, sink)) = pipe else {
			offer.accept(serial, None);
			offer.destroy();
			return;
		};

		offer.accept(serial, Some(URI_LIST.to_owned()));
		// Older sources always copy.
		let chooses = offer.version() >= 3;
		if chooses {
			offer.set_actions(DndAction::Copy, DndAction::Copy);
		}
		offer.receive(URI_LIST.to_owned(), sink.as_fd());
		// This end of the sink closes here, so the pipe ends when the source closes its own.
		self.end_file_drag();
		self.file_drag = Some(FileDrag {
			offer,
			window,
			source: Some(source),
			list: Vec::new(),
			files: Vec::new(),
			at,
			copies: !chooses,
			dropped: false,
		});
	}

	/// Reads what the drag's source wrote so far, and reports the files once their list is whole.
	pub(super) fn read_file_drag(&mut self) {
		let Some(drag) = &mut self.file_drag else {
			return;
		};
		if let Some(source) = &drag.source {
			let mut chunk = [0; 4096];
			loop {
				match rustix::io::read(source, &mut chunk) {
					Ok(0) => break,
					Ok(length) => drag.list.extend_from_slice(&chunk[..length]),
					Err(rustix::io::Errno::INTR) => {}
					Err(rustix::io::Errno::AGAIN) => return,
					Err(_) => break,
				}
			}
			drag.source = None;
			drag.files = listed_files(&drag.list);
			if !drag.dropped && !drag.files.is_empty() {
				self.events.push_back(Event::Files {
					window: drag.window,
					event: FileEvents::Entered(drag.files.clone()),
				});
				self.push_drag_position();
			}
		}
		if let Some(drag) = self.file_drag.as_mut().filter(|drag| drag.dropped) {
			let (window, files) = (drag.window, std::mem::take(&mut drag.files));
			if drag.copies && drag.offer.version() >= 3 {
				drag.offer.finish();
			}
			self.end_file_drag();
			if !files.is_empty() {
				self.events.push_back(Event::Files {
					window,
					event: FileEvents::Dropped(files),
				});
			}
		}
	}

	/// Reports where the drag is, once its files are known.
	fn push_drag_position(&mut self) {
		let Some(drag) = self.file_drag.as_ref().filter(|drag| !drag.files.is_empty()) else {
			return;
		};
		let window = drag.window;
		let place = self.window(window).and_then(|window| window.normalize(drag.at.0, drag.at.1));
		if let Some((x, y)) = place {
			self.events.push_back(Event::Files {
				window,
				event: FileEvents::Moved { x, y },
			});
		}
	}

	/// Lets go of the drag, if there is one.
	fn end_file_drag(&mut self) {
		if let Some(drag) = self.file_drag.take() {
			drag.offer.destroy();
		}
	}
}

/// Returns the paths a `text/uri-list` names, without its comments and the URIs of anything but files.
fn listed_files(list: &[u8]) -> Vec<PathBuf> {
	String::from_utf8_lossy(list)
		.lines()
		.filter(|line| !line.starts_with('#'))
		.filter_map(file_uri_path)
		.collect()
}

impl wayland_client::Dispatch<WlDataDeviceManager, ()> for AppData {
	/// The manager sends no events.
	fn event(
		_: &mut Self,
		_: &WlDataDeviceManager,
		_: wl_data_device_manager::Event,
		_: &(),
		_: &wayland_client::Connection,
		_: &wayland_client::QueueHandle<AppData>,
	) {
	}
}

impl wayland_client::Dispatch<WlDataDevice, ()> for AppData {
	fn event(
		this: &mut Self,
		_: &WlDataDevice,
		event: wl_data_device::Event,
		_: &(),
		_: &wayland_client::Connection,
		_: &wayland_client::QueueHandle<AppData>,
	) {
		match event {
			// The offer's formats follow, then what it's for: a drag or the clipboard.
			wl_data_device::Event::DataOffer { id } => this.data_offers.push((id, false)),
			wl_data_device::Event::Enter {
				serial,
				surface,
				id: Some(offer),
				x,
				y,
			} => this.start_file_drag(serial, &surface, (x, y), offer),
			wl_data_device::Event::Motion { x, y, .. } => {
				if let Some(drag) = &mut this.file_drag {
					drag.at = (x, y);
				}
				this.push_drag_position();
			}
			// Some compositors also send this after a drop, whose files may still be on their way.
			wl_data_device::Event::Leave if this.file_drag.as_ref().is_some_and(|drag| !drag.dropped) => {
				if let Some(drag) = this.file_drag.as_ref().filter(|drag| !drag.files.is_empty()) {
					this.events.push_back(Event::Files {
						window: drag.window,
						event: FileEvents::Left,
					});
				}
				this.end_file_drag();
			}
			wl_data_device::Event::Drop => {
				if let Some(drag) = &mut this.file_drag {
					drag.dropped = true;
				}
				this.read_file_drag();
			}
			// The clipboard isn't read on this platform yet, so its offers go at once.
			wl_data_device::Event::Selection { id: Some(offer) } => {
				this.data_offers.retain(|(known, _)| *known != offer);
				offer.destroy();
			}
			_ => {}
		}
	}

	wayland_client::event_created_child!(AppData, WlDataDevice, [
		wl_data_device::EVT_DATA_OFFER_OPCODE => (WlDataOffer, ()),
	]);
}

impl wayland_client::Dispatch<WlDataOffer, ()> for AppData {
	fn event(
		this: &mut Self,
		offer: &WlDataOffer,
		event: wl_data_offer::Event,
		_: &(),
		_: &wayland_client::Connection,
		_: &wayland_client::QueueHandle<AppData>,
	) {
		match event {
			wl_data_offer::Event::Offer { mime_type } if mime_type == URI_LIST => {
				if let Some((_, carries_files)) = this.data_offers.iter_mut().find(|(known, _)| known == offer) {
					*carries_files = true;
				}
			}
			wl_data_offer::Event::Action { dnd_action } => {
				if let Some(drag) = this.file_drag.as_mut().filter(|drag| drag.offer == *offer) {
					drag.copies = dnd_action
						.into_result()
						.is_ok_and(|action| action.contains(DndAction::Copy));
				}
			}
			_ => {}
		}
	}
}

#[cfg(test)]
mod tests {
	use super::*;

	#[test]
	fn a_uri_list_names_local_files_and_nothing_else() {
		let list = b"# comment\r\nfile:///home/ana/My%20kit.glb\r\nhttps://example.com/a.glb\r\nfile:///tmp/b.gltf\r\n";
		assert_eq!(
			listed_files(list),
			[PathBuf::from("/home/ana/My kit.glb"), PathBuf::from("/tmp/b.gltf")]
		);
		assert!(listed_files(b"").is_empty());
	}
}
