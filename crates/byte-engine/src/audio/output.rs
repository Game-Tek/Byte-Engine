//! Audio output devices: which device the application's audio plays on.

use crate::core::Entity;

/// The `AudioOutput` struct chooses the device the application's audio plays on, so a settings menu can let the
/// player pick headphones, speakers, or a display.
///
/// Publish it on the world: `world.create(AudioOutput::device(id))` with an `id` from `output_devices`, or
/// `world.create(AudioOutput::system_default())` to follow the system default output again. The latest publication
/// wins. The rules are in the [audio reference](/docs/reference/audio#output-devices).
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct AudioOutput {
	/// The device to play on, or `None` to follow the system default output.
	pub(crate) device: Option<String>,
}

impl AudioOutput {
	/// Plays on the output device with this identifier, such as one saved in the player's settings.
	pub fn device(id: impl Into<String>) -> Self {
		Self { device: Some(id.into()) }
	}

	/// Follows the system default output, moving with it when the player changes it. Audio starts this way.
	pub fn system_default() -> Self {
		Self { device: None }
	}
}

impl Entity for AudioOutput {}

/// Lists the connected audio output devices, for example to fill a settings menu.
///
/// Publish an [`AudioOutput::device`] with an [`ahi::audio_hardware_interface::OutputDevice::id`] to play on it.
/// Platforms that cannot list devices return [`ahi::audio_hardware_interface::AudioDeviceError::Unsupported`].
#[cfg(feature = "headed")]
pub fn output_devices()
-> Result<Vec<ahi::audio_hardware_interface::OutputDevice>, ahi::audio_hardware_interface::AudioDeviceError> {
	use ahi::audio_hardware_interface::AudioHardwareInterface as _;

	ahi::Device::output_devices()
}
