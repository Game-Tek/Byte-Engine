//! Loads the [thumbnails](/docs/reference/assets#thumbnails) the palette shows beside its resources, off the frame.
//!
//! Reading a thumbnail can bake it, and baking can take as long as its source does, so a thread of the loader's own
//! reads them through the inspector one at a time while the editor keeps drawing. The editor asks for the rows the
//! palette shows with [`ThumbnailLoader::want`] and takes what arrived with [`ThumbnailLoader::receive`] each frame.
//! Only development builds bake thumbnails; a release build's loader finds only those a debug bake stored.

use std::collections::HashMap;
use std::sync::mpsc;

use crate::ui::ImageSource;

/// What the loader knows about one resource's thumbnail.
enum Known {
	/// Asked for, and not arrived yet.
	Pending,
	/// Arrived: its pixels, or `None` when the resource has none, such as on a machine without a GPU. `current` is
	/// cleared when the palette opens again, so a thumbnail its source changed since is read again.
	Loaded { pixels: Option<ImageSource>, current: bool },
}

/// The `ThumbnailLoader` struct lets the editor show resource thumbnails in its palette without waiting on a bake: it
/// owns the thread that reads them and remembers what it read for the rest of the session.
///
/// The editor creates one at install. Each frame, call [`Self::receive`], then [`Self::want`] for each row that can
/// show a thumbnail, and draw [`Self::pixels`]. Call [`Self::refresh`] when the palette opens.
#[derive(Default)]
pub(crate) struct ThumbnailLoader {
	/// The thread that reads thumbnails, with the channels to and from it, once the first one was asked for.
	worker: Option<Worker>,
	known: HashMap<String, Known>,
}

/// The `Worker` struct is the loader's thread and the two ends the editor talks to it through.
struct Worker {
	/// `None` only while the loader is dropped, which closes it so the thread ends.
	requests: Option<mpsc::Sender<String>>,
	arrivals: mpsc::Receiver<(String, Result<Vec<u8>, String>)>,
	thread: Option<std::thread::JoinHandle<()>>,
}

impl ThumbnailLoader {
	/// Asks for the thumbnail of the resource `id` unless it's on its way or current, starting the loader's thread
	/// with `inspector` the first time.
	pub(crate) fn want(&mut self, inspector: &crate::core::EntityHandle<crate::inspector::DefaultInspector>, id: &str) {
		if matches!(self.known.get(id), Some(Known::Pending | Known::Loaded { current: true, .. })) {
			return;
		}
		let worker = self.worker.get_or_insert_with(|| Worker::start(inspector.clone()));
		let Some(requests) = &worker.requests else {
			return;
		};
		if requests.send(id.to_owned()).is_ok() {
			// A thumbnail being read again keeps showing its old pixels until the new ones arrive.
			match self.known.get_mut(id) {
				Some(Known::Loaded { current, .. }) => *current = true,
				_ => {
					self.known.insert(id.to_owned(), Known::Pending);
				}
			}
		}
	}

	/// Takes the thumbnails that arrived since the last call, and calls `arrived` with each one's ID.
	pub(crate) fn receive(&mut self, mut arrived: impl FnMut(&str)) {
		let Some(worker) = &self.worker else {
			return;
		};
		while let Ok((id, result)) = worker.arrivals.try_recv() {
			let pixels = match result {
				Ok(pixels) => Some(ImageSource::from(pixels)),
				// The thumbnail's bake already logged why; the row keeps its icon.
				Err(error) => {
					log::debug!("{error}");
					None
				}
			};
			arrived(&id);
			self.known.insert(id, Known::Loaded { pixels, current: true });
		}
	}

	/// Returns the pixels of the resource `id`'s thumbnail, once they arrived.
	pub(crate) fn pixels(&self, id: &str) -> Option<&ImageSource> {
		match self.known.get(id)? {
			Known::Loaded { pixels, .. } => pixels.as_ref(),
			Known::Pending => None,
		}
	}

	/// Marks every thumbnail read so far as possibly stale, so the next [`Self::want`] of each reads it again; the old
	/// pixels show until then.
	pub(crate) fn refresh(&mut self) {
		for known in self.known.values_mut() {
			if let Known::Loaded { current, .. } = known {
				*current = false;
			}
		}
	}
}

impl Worker {
	/// Starts the thread that reads each requested thumbnail through `inspector`, in the order asked, and sends back
	/// its pixels or why it has none.
	fn start(inspector: crate::core::EntityHandle<crate::inspector::DefaultInspector>) -> Self {
		let (requests, requested) = mpsc::channel::<String>();
		let (arrive, arrivals) = mpsc::channel();
		let thread = std::thread::Builder::new()
			.name("Editor thumbnails".to_owned())
			.spawn(move || {
				// The thread ends once the loader drops its sender, or stops listening.
				for id in requested {
					let pixels = inspector.thumbnail(&id);
					if arrive.send((id, pixels)).is_err() {
						break;
					}
				}
			})
			.inspect_err(|error| {
				log::warn!(
					"The editor couldn't start loading thumbnails: {error}. The most likely cause is a system out of threads. Close other applications and reopen the editor."
				)
			})
			.ok();
		Self {
			requests: thread.is_some().then_some(requests),
			arrivals,
			thread,
		}
	}
}

impl Drop for Worker {
	/// Closes both channels so the thread ends after the thumbnail it's reading, skipping those still queued, and
	/// waits for it.
	fn drop(&mut self) {
		self.requests = None;
		// With no one to send to, the thread stops at its next arrival instead of reading the rest of the queue.
		drop(std::mem::replace(&mut self.arrivals, mpsc::channel().1));
		if let Some(thread) = self.thread.take() {
			let _ = thread.join();
		}
	}
}
