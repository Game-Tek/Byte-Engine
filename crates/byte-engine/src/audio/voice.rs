//! Voices: the slots the audio worker keeps one playback in, named by the router that starts them.

/// How many playbacks can be live at once, from the router starting one until it sees it finish. It is the one
/// playback limit: the worker's graphs, the loader's pending loads, and the sample pool's slots are all sized by it.
pub(crate) const VOICE_CAPACITY: usize = 64;

/// The `Voice` struct names one playback between the main thread's router and the audio worker, so commands and
/// finish reports find their slot without searching and a slot reused for a new playback never answers for an old one.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub(crate) struct Voice {
	/// The slot, below [`VOICE_CAPACITY`].
	pub(crate) index: u8,
	/// Counts the playbacks the slot has held.
	pub(crate) generation: u32,
}

impl Voice {
	pub(crate) const fn new(index: u8, generation: u32) -> Self {
		Self { index, generation }
	}

	pub(crate) const fn slot(self) -> usize {
		self.index as usize
	}
}

const _: () = assert!(VOICE_CAPACITY <= u8::MAX as usize + 1);
