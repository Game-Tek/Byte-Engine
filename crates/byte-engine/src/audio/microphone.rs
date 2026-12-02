//! Microphones: the listeners positioned playbacks are heard through.

use math::Degrees;

use super::spatial::Front;
use crate::core::Entity;

/// The `Microphone` struct is where a scene's positioned playbacks are heard from, usually the camera, so sounds pan
/// and fade as the view moves.
///
/// Publish it under the camera's handle, `world.create(camera).with(transform).with(Microphone::binaural())`, or under
/// any handle with a transform. A scene hears through its newest microphone; without one its positioned playbacks are
/// silent. Give it a front that covers the view with [`Self::with_front`]. The rules are in the
/// [audio reference](/docs/reference/audio#placement).
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct Microphone {
	pub(super) front: Front,
}

impl Microphone {
	/// Creates a pair of ears that attenuate positioned playbacks by distance and pan them across the speakers.
	///
	/// Every source pans by its own direction until [`Self::with_front`] sets a front.
	pub fn binaural() -> Self {
		Self { front: Front::POINT }
	}

	/// Sets the horizontal angle the microphone hears as ahead: a source inside `angle` plays centered, and one outside
	/// it pans toward its side. Distance still attenuates from the microphone itself.
	///
	/// Pass the camera's horizontal field of view, so what's on screen sounds ahead and what's off screen sounds from
	/// the sides. The exact rule is in the [audio reference](/docs/reference/audio#spatialization).
	pub fn with_front(mut self, angle: Degrees) -> Self {
		self.front = Front::new(angle.to_radians().value());
		self
	}
}

impl Entity for Microphone {}
