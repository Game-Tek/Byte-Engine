//! Microphones: the listeners positioned playbacks are heard through.

use crate::core::Entity;

/// The `Microphone` struct is where a scene's positioned playbacks are heard from, usually the camera, so sounds pan
/// and fade as the view moves.
///
/// Publish it under the camera's handle, `world.create(camera).with(transform).with(Microphone::binaural())`, or under
/// any handle with a transform. A scene hears through its newest microphone; without one its positioned playbacks are
/// silent. The rules are in the [audio reference](/docs/reference/audio#placement).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct Microphone;

impl Microphone {
	/// Creates a pair of ears that attenuate positioned playbacks by distance and pan them across the speakers.
	pub fn binaural() -> Self {
		Self
	}
}

impl Entity for Microphone {}
