//! Audio channels: named groups of playbacks under one volume, such as music, sound effects, and the interface.

use std::borrow::Cow;

use crate::core::Entity;

/// How many channels the audio worker keeps volumes for, `master` included.
pub(crate) const CHANNEL_CAPACITY: usize = 32;

/// The index of `master`, which every other channel feeds and playbacks without a channel join.
pub(crate) const MASTER_CHANNEL: u8 = 0;

/// The name of the channel every other channel feeds.
pub const MASTER: &str = "master";

/// The `AudioChannel` struct sets the volume of one named group of playbacks, so a settings menu or a cutscene can
/// turn music, effects, or the interface up and down without touching each sound.
///
/// Publish it on the world: `world.create(AudioChannel::new("music").volume(0.5))`. The latest publication of a name
/// wins, and [`MASTER`] scales every playback. Playbacks join a channel when they're spawned, with
/// [`crate::audio::graph::AudioGraphAsset::channel`] or [`crate::audio::graph::AudioGraph::channel`]. The rules are in
/// the [audio reference](/docs/reference/audio#channels).
#[derive(Debug, Clone, PartialEq)]
pub struct AudioChannel {
	pub(crate) name: Cow<'static, str>,
	pub(crate) volume: f32,
}

impl AudioChannel {
	/// Names the channel, such as `"music"` or [`MASTER`], at a volume of one.
	pub fn new(name: impl Into<Cow<'static, str>>) -> Self {
		Self {
			name: name.into(),
			volume: 1.0,
		}
	}

	/// Sets the linear volume the channel's playbacks are heard at: 0 is silent and 1 is as authored.
	///
	/// # Panics
	///
	/// Panics when `volume` is negative or not finite.
	pub fn volume(mut self, volume: f32) -> Self {
		assert!(
			volume.is_finite() && volume >= 0.0,
			"Audio channel volume {volume} is invalid. The most likely cause is a negative or non-finite value; a volume is a linear factor of zero or more."
		);
		self.volume = volume;
		self
	}
}

impl Entity for AudioChannel {}
