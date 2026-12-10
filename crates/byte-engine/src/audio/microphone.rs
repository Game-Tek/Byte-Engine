//! Microphones: the listeners positioned playbacks are heard through.

use math::Degrees;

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

/// The `Front` struct is the horizontal angle a microphone hears as ahead, so a front that covers the view keeps
/// what's on screen centered and pans what's off screen to the sides.
///
/// Set it through [`Microphone::with_front`]; the mixer applies it as it places each playback.
#[derive(Debug, Clone, Copy, PartialEq)]
pub(crate) struct Front {
	/// How far the front reaches to each side per meter ahead: the tangent of half its angle.
	slope: f32,
}

impl Front {
	/// A front of no angle, which pans every source by its own direction.
	pub(crate) const POINT: Self = Self { slope: 0.0 };

	/// Creates a front `angle` radians wide, centered ahead, like a view. Angles below 0 and from π on are clamped.
	pub(crate) fn new(angle: f32) -> Self {
		Self {
			slope: (angle.clamp(0.0, std::f32::consts::PI - 1e-3) / 2.0).tan(),
		}
	}

	/// Returns how far the front reaches to each side at depth `z`; behind the microphone it reaches nowhere.
	pub(crate) fn half_width(self, z: f32) -> f32 {
		z.max(0.0) * self.slope
	}
}
