mod configuration;
mod core;

pub use core::Renderer;
pub(crate) use core::RendererScreenshotError;
pub use core::ScreenshotCapture;
#[cfg(test)]
use std::collections::VecDeque;

#[cfg(test)]
use configuration::{apply_render_pass_configuration, set_render_pass_state};

#[cfg(test)]
use crate::{
	configuration::{Configuration, ConfigurationValue},
	rendering::render_pass::RenderPassState,
};

#[cfg(test)]
#[allow(
	unsafe_code,
	clippy::undocumented_unsafe_blocks,
	reason = "Renderer tests manufacture opaque GHI handles without exposing a production constructor."
)]
pub(crate) mod tests {
	use super::*;
	use crate::configuration::ConfigurationUpdateState;
	use crate::rendering::targets::render_targets::{Placement, RenderTargets};

	/// Creates an opaque nonzero image handle for render-target bookkeeping tests.
	pub(crate) fn image_handle(value: u64) -> ghi::BaseImageHandle {
		assert_ne!(value, 0);
		// SAFETY: Test values are nonzero and `BaseImageHandle` is the transparent opaque handle representation used by GHI.
		unsafe { std::mem::transmute(value) }
	}

	/// Returns registrations named `names`, each enabled, as the renderer keeps their names and states.
	fn registrations<const N: usize>(names: [&'static str; N]) -> [(&'static str, RenderPassState); N] {
		names.map(|name| (name, RenderPassState::Enabled))
	}

	/// Sets `state` on every registration of `registrations` named `name`, as the renderer does.
	fn set(registrations: &mut [(&'static str, RenderPassState)], name: &str, state: RenderPassState) -> usize {
		set_render_pass_state(registrations.iter_mut().map(|(name, state)| (*name, state)), name, state)
	}

	#[test]
	fn render_configuration_sets_every_registration_with_the_name() {
		let configuration = Configuration::new();
		let port = configuration.register("render.pass.");
		let event = configuration.update("render.pass.bloom", "bypassed");
		let mut pending = VecDeque::new();
		let mut registrations = registrations(["bloom", "ui", "bloom"]);

		apply_render_pass_configuration(&port, &mut pending, |name, state| set(&mut registrations, name, state));

		assert_eq!(
			registrations.map(|(_, state)| state),
			[RenderPassState::Bypassed, RenderPassState::Enabled, RenderPassState::Bypassed]
		);
		assert_eq!(set(&mut registrations, "missing", RenderPassState::Enabled), 0);
		assert!(matches!(
			configuration.event(event).unwrap().state(),
			ConfigurationUpdateState::Set { value }
				if value == &ConfigurationValue::from("bypassed")
		));
	}

	#[test]
	fn render_configuration_stays_pending_until_the_pass_is_registered() {
		let configuration = Configuration::new();
		let port = configuration.register("render.pass.");
		let event = configuration.update("render.pass.bloom", "bypassed");
		let mut pending = VecDeque::new();
		let mut none: [(&'static str, RenderPassState); 0] = [];

		apply_render_pass_configuration(&port, &mut pending, |name, state| set(&mut none, name, state));

		assert_eq!(pending.len(), 1);
		assert_eq!(
			configuration.event(event).unwrap().state(),
			&ConfigurationUpdateState::Pending
		);

		let mut registrations = registrations(["bloom"]);
		apply_render_pass_configuration(&port, &mut pending, |name, state| set(&mut registrations, name, state));

		assert_eq!(pending.len(), 0);
		assert_eq!(registrations[0].1, RenderPassState::Bypassed);
	}

	#[test]
	fn render_targets_keep_names_and_aliases_isolated_by_sink() {
		let mut rt = RenderTargets::new();
		let first_image = image_handle(1);
		let second_image = image_handle(2);
		let other_sink_image = image_handle(3);

		rt.insert(
			"first".to_string(),
			0,
			first_image,
			ghi::Formats::RGBA16UNORM,
			ghi::Uses::empty(),
			crate::rendering::targets::render_targets::TargetScale::FULL,
			Placement::Persistent,
		);
		rt.insert(
			"second".to_string(),
			0,
			second_image,
			ghi::Formats::RGBA16UNORM,
			ghi::Uses::empty(),
			crate::rendering::targets::render_targets::TargetScale::FULL,
			Placement::Persistent,
		);
		rt.insert(
			"main".to_string(),
			1,
			other_sink_image,
			ghi::Formats::Depth32,
			ghi::Uses::empty(),
			crate::rendering::targets::render_targets::TargetScale::FULL,
			Placement::Persistent,
		);
		rt.alias(0, "first", "main");
		rt.alias(0, "second", "main");

		let (sink0_image, _) = rt.get("main", 0).expect("sink 0 main should resolve");
		let (sink1_image, _) = rt.get("main", 1).expect("sink 1 main should resolve");

		assert_eq!(sink0_image, second_image);
		assert_eq!(sink1_image, other_sink_image);
		assert_eq!(rt.get("missing", 0), None);
	}
}
