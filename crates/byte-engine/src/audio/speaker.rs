//! Speakers: entities that playbacks play from, such as a character whose footsteps follow it as it walks.

use crate::core::Entity;

/// The `Speaker` struct lets an entity be the place its sounds come from, so a character's footsteps or a car's engine
/// follow it while they play instead of staying where they started.
///
/// Publish it under the entity's handle, next to its transform: `world.create(mesh).with(transform).with(Speaker::new())`.
/// Then play sounds through it with [`AudioGraphAsset::through`](crate::audio::graph::AudioGraphAsset::through), which
/// needs no transform of its own. The rules are in the [audio reference](/docs/reference/audio#placement).
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub struct Speaker;

impl Speaker {
	/// Creates a speaker that plays its sounds from its entity's transform.
	pub fn new() -> Self {
		Self
	}
}

impl Entity for Speaker {}
