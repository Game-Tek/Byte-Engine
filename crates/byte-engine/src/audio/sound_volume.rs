//! Sound volumes: regions a positioned playback is heard from instead of a point, for ambience.

use crate::core::Entity;

/// The fade distance a [`SoundVolume`] has unless it sets another, in meters.
pub const DEFAULT_FADE_DISTANCE: f32 = 4.0;

/// The `SoundVolume` struct makes a positioned playback fill a region, such as the ambience of a forest or a harbor,
/// so it plays all around inside it and fades out past its edges.
///
/// Publish it under the playback's handle next to its transform, whose scale sizes the region:
/// `world.create(asset).with(transform).with(SoundVolume::cuboid())`. Inside, a stereo sample's left channel comes from
/// the region's −X side and its right channel from its +X side, so turning the microphone turns them. The rules are in
/// the [audio reference](/docs/reference/audio#volumes).
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct SoundVolume {
	/// How far past the surface the sound fades to silence, in meters.
	pub(crate) fade: f32,
}

impl SoundVolume {
	/// Creates a cuboid: the cube of 1 m edges centered on the transform's position, scaled and turned by the
	/// transform, which fades out over [`DEFAULT_FADE_DISTANCE`].
	pub fn cuboid() -> Self {
		Self {
			fade: DEFAULT_FADE_DISTANCE,
		}
	}

	/// Sets how far past the surface the sound fades to silence, in meters; 0 cuts it at the surface.
	///
	/// # Panics
	///
	/// Panics when `distance` is negative or not finite.
	pub fn fade(mut self, distance: f32) -> Self {
		assert!(
			distance.is_finite() && distance >= 0.0,
			"Sound volume fade distance {distance} is invalid. The most likely cause is a negative or non-finite value. Use a distance of zero or more meters."
		);
		self.fade = distance;
		self
	}
}

impl Entity for SoundVolume {}
