//! Loads the [thumbnails](/docs/reference/assets#thumbnails) the palette shows beside its resources, off the editor loop.
//!
//! Each thumbnail is requested on [`DefaultInspector::thumbnail_async`]'s background priority lane, so interactive
//! inspector requests preempt thumbnails and closing or refreshing drops in-flight handles to cancel queued bakes.

use std::sync::mpsc::TryRecvError;

use utils::hash::HashMap;

use crate::inspector::{AsyncRequest, DefaultInspector};
use crate::ui::ImageSource;

/// What the loader knows about one resource's thumbnail.
enum Known {
	/// Asked for on the inspector's background lane, keeping any previous pixels until the refresh completes.
	Pending {
		request: AsyncRequest<Vec<u8>>,
		previous: Option<ImageSource>,
	},
	/// Arrived: its pixels, or `None` when the resource has none. `current` is cleared when the palette opens again.
	Loaded { pixels: Option<ImageSource>, current: bool },
}

/// The `ThumbnailLoader` struct tracks palette resource thumbnails via [`DefaultInspector::thumbnail_async`].
#[derive(Default)]
pub(crate) struct ThumbnailLoader {
	known: HashMap<String, Known>,
}

impl ThumbnailLoader {
	/// Requests the thumbnail of `id` on the inspector's background lane unless it is already pending or current.
	pub(crate) fn want(&mut self, inspector: &DefaultInspector, id: &str) {
		if matches!(
			self.known.get(id),
			Some(Known::Pending { .. } | Known::Loaded { current: true, .. })
		) {
			return;
		}
		let previous = match self.known.remove(id) {
			Some(Known::Loaded { pixels, .. }) => pixels,
			_ => None,
		};
		let request = inspector.thumbnail_async(id);
		self.known
			.insert(id.to_owned(), Known::Pending { request, previous });
	}

	/// Polls pending background thumbnail requests without blocking and calls `arrived` for each completed ID.
	pub(crate) fn receive(&mut self, mut arrived: impl FnMut(&str)) {
		let mut completed = Vec::new();
		for (id, state) in &self.known {
			if let Known::Pending { request, .. } = state {
				match request.try_recv() {
					Ok(result) => completed.push((id.clone(), Some(result))),
					Err(TryRecvError::Empty) => {}
					Err(TryRecvError::Disconnected) => completed.push((id.clone(), None)),
				}
			}
		}
		for (id, result) in completed {
			let pixels = match result {
				Some(Ok(pixels)) => Some(ImageSource::from(pixels)),
				Some(Err(error)) => {
					log::debug!("{error}");
					None
				}
				None => None,
			};
			arrived(&id);
			self.known.insert(id, Known::Loaded { pixels, current: true });
		}
	}

	/// Returns the latest pixels of `id`, if available.
	pub(crate) fn pixels(&self, id: &str) -> Option<&ImageSource> {
		match self.known.get(id)? {
			Known::Loaded { pixels, .. } => pixels.as_ref(),
			Known::Pending { previous, .. } => previous.as_ref(),
		}
	}

	/// Marks cached thumbnails as possibly stale and cancels any unstarted background requests.
	pub(crate) fn refresh(&mut self) {
		for known in self.known.values_mut() {
			match known {
				Known::Loaded { current, .. } => *current = false,
				Known::Pending { previous, .. } => {
					let pixels = previous.take();
					*known = Known::Loaded { pixels, current: false };
				}
			}
		}
	}

	/// Cancels any unstarted background thumbnail requests when the palette closes.
	pub(crate) fn cancel_pending(&mut self) {
		self.refresh();
	}
}
