/// A borrowed mono audio buffer with signed 16-bit samples.
pub type Mono16Bit<'a> = &'a [i16];
/// A borrowed stereo audio buffer with signed 16-bit samples.
pub type Stereo16Bit<'a> = &'a [(i16, i16)];
/// A borrowed mono audio buffer with 32-bit floating-point samples.
pub type MonoFloat32<'a> = &'a [f32];
/// A borrowed stereo audio buffer with 32-bit floating-point samples.
pub type StereoFloat32<'a> = &'a [(f32, f32)];
/// A borrowed 5.1 audio buffer with signed 16-bit samples, each frame in [`ChannelLayout::FivePointOne`] order.
pub type FivePointOne16Bit<'a> = &'a [[i16; 6]];
/// A borrowed 5.1 audio buffer with 32-bit floating-point samples, each frame in [`ChannelLayout::FivePointOne`] order.
pub type FivePointOneFloat32<'a> = &'a [[f32; 6]];

/// A mutably borrowed mono audio buffer with signed 16-bit samples.
pub type Mono16BitMut<'a> = &'a mut [i16];
/// A mutably borrowed stereo audio buffer with signed 16-bit samples.
pub type Stereo16BitMut<'a> = &'a mut [(i16, i16)];
/// A mutably borrowed mono audio buffer with 32-bit floating-point samples.
pub type MonoFloat32Mut<'a> = &'a mut [f32];
/// A mutably borrowed stereo audio buffer with 32-bit floating-point samples.
pub type StereoFloat32Mut<'a> = &'a mut [(f32, f32)];
/// A mutably borrowed 5.1 audio buffer with signed 16-bit samples, each frame in [`ChannelLayout::FivePointOne`] order.
pub type FivePointOne16BitMut<'a> = &'a mut [[i16; 6]];
/// A mutably borrowed 5.1 audio buffer with 32-bit floating-point samples, each frame in [`ChannelLayout::FivePointOne`] order.
pub type FivePointOneFloat32Mut<'a> = &'a mut [[f32; 6]];

/// An audio buffer in a format supported by the active backend.
pub enum Streams<'a> {
	/// Mono audio with signed 16-bit samples.
	Mono16Bit(Mono16BitMut<'a>),
	/// Stereo audio with signed 16-bit samples.
	Stereo16Bit(Stereo16BitMut<'a>),
	/// Mono audio with 32-bit floating-point samples.
	MonoFloat32(MonoFloat32Mut<'a>),
	/// Stereo audio with 32-bit floating-point samples.
	StereoFloat32(StereoFloat32Mut<'a>),
	/// 5.1 audio with signed 16-bit samples.
	FivePointOne16Bit(FivePointOne16BitMut<'a>),
	/// 5.1 audio with 32-bit floating-point samples.
	FivePointOneFloat32(FivePointOneFloat32Mut<'a>),
}

impl Streams<'_> {
	/// Fills every sample with silence.
	pub fn zero(&mut self) {
		match self {
			Self::Mono16Bit(buf) => buf.fill(0),
			Self::Stereo16Bit(buf) => buf.fill((0, 0)),
			Self::MonoFloat32(buf) => buf.fill(0.0),
			Self::StereoFloat32(buf) => buf.fill((0.0, 0.0)),
			Self::FivePointOne16Bit(buf) => buf.fill([0; 6]),
			Self::FivePointOneFloat32(buf) => buf.fill([0.0; 6]),
		}
	}

	/// Returns how many frames the buffer holds; a frame carries one sample per channel.
	pub fn frames(&self) -> usize {
		match self {
			Self::Mono16Bit(buf) => buf.len(),
			Self::Stereo16Bit(buf) => buf.len(),
			Self::MonoFloat32(buf) => buf.len(),
			Self::StereoFloat32(buf) => buf.len(),
			Self::FivePointOne16Bit(buf) => buf.len(),
			Self::FivePointOneFloat32(buf) => buf.len(),
		}
	}
}

impl<'a> Streams<'a> {
	/// Views interleaved `samples` as the stream of `layout`. Backends call it once per period on the buffer the
	/// platform hands out, so the stream variant is chosen once and the writer never branches per sample.
	pub fn interleaved<S: Sample>(samples: &'a mut [S], layout: ChannelLayout) -> Self {
		S::stream(samples, layout)
	}
}

/// The `Sample` trait names the sample types a stream carries, so a backend builds its period's [`Streams`] from
/// interleaved samples with [`Streams::interleaved`].
pub trait Sample: Copy + sealed::Sealed {
	/// Views interleaved `samples` as the stream of `layout`.
	fn stream(samples: &mut [Self], layout: ChannelLayout) -> Streams<'_>;
}

mod sealed {
	pub trait Sealed {}
	impl Sealed for i16 {}
	impl Sealed for f32 {}
}

impl Sample for i16 {
	fn stream(samples: &mut [Self], layout: ChannelLayout) -> Streams<'_> {
		match layout {
			ChannelLayout::Mono => Streams::Mono16Bit(samples),
			ChannelLayout::Stereo => Streams::Stereo16Bit(pairs(samples)),
			ChannelLayout::FivePointOne => Streams::FivePointOne16Bit(samples.as_chunks_mut().0),
		}
	}
}

impl Sample for f32 {
	fn stream(samples: &mut [Self], layout: ChannelLayout) -> Streams<'_> {
		match layout {
			ChannelLayout::Mono => Streams::MonoFloat32(samples),
			ChannelLayout::Stereo => Streams::StereoFloat32(pairs(samples)),
			ChannelLayout::FivePointOne => Streams::FivePointOneFloat32(samples.as_chunks_mut().0),
		}
	}
}

/// Views interleaved samples as left and right pairs; a trailing half frame is left out.
fn pairs<S: Copy>(samples: &mut [S]) -> &mut [(S, S)] {
	assert!(size_of::<(S, S)>() == 2 * size_of::<S>() && align_of::<(S, S)>() == align_of::<S>());
	// SAFETY: A pair of one sample type has no padding and the sample's alignment, as the assertion checks, and lays
	// its fields out in order, which the stereo stream types rely on. Every bit pattern is a valid sample.
	unsafe { std::slice::from_raw_parts_mut(samples.as_mut_ptr().cast::<(S, S)>(), samples.len() / 2) }
}

/// An error that prevents audio playback.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum AudioPlayError {
	/// The backend could not recover the hardware stream after an audio device error.
	RecoveryFailed,
	/// The backend could not start the hardware stream after audio data was queued.
	StartFailed {
		/// The status returned by the platform audio API.
		platform_status: i32,
	},
	/// The requested audio format is not supported by the active backend.
	UnsupportedFormat,
	/// The backend could not move playback to a new output device after a device change.
	DeviceSwitchFailed,
}

impl std::fmt::Display for AudioPlayError {
	fn fmt(&self, formatter: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
		match self {
			Self::RecoveryFailed => write!(
				formatter,
				"Audio stream recovery failed. The most likely cause is that the audio device entered an unrecoverable error state."
			),
			Self::StartFailed { platform_status } => write!(
				formatter,
				"Audio stream start failed with platform status {platform_status}. The most likely cause is that the audio device rejected the configured playback stream."
			),
			Self::UnsupportedFormat => write!(
				formatter,
				"Audio playback format is unsupported. The most likely cause is that the requested channel count or bit depth is unavailable on this backend."
			),
			Self::DeviceSwitchFailed => write!(
				formatter,
				"Audio output device switch failed. The most likely cause is that the new output device rejected the playback stream format."
			),
		}
	}
}

impl std::error::Error for AudioPlayError {}

/// The `OutputDevice` struct describes an audio output endpoint an application can offer the player, for example in a
/// settings menu.
///
/// Pass `id` to [`AudioHardwareInterface::set_output_device`] to route playback to it. `id` stays the same across
/// reconnects and reboots, so it can be saved in settings.
#[derive(Clone, Debug, PartialEq, Eq, Hash)]
pub struct OutputDevice {
	/// The persistent identifier of the device.
	pub id: String,
	/// The human-readable name of the device.
	pub name: String,
}

/// An error that prevents listing or selecting output devices.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum AudioDeviceError {
	/// The active backend cannot list or select output devices.
	Unsupported,
	/// No connected output device has the requested identifier.
	NotFound,
	/// The backend found the device but could not move playback to it.
	SwitchFailed,
	/// The backend could not read the device list from the system.
	QueryFailed,
}

impl std::fmt::Display for AudioDeviceError {
	fn fmt(&self, formatter: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
		match self {
			Self::Unsupported => write!(
				formatter,
				"Audio output device selection is unsupported. The most likely cause is that this platform backend does not implement device listing or switching yet."
			),
			Self::NotFound => write!(
				formatter,
				"Audio output device not found. The most likely cause is that the device was disconnected or the identifier was saved on another machine."
			),
			Self::SwitchFailed => write!(
				formatter,
				"Audio output device switch failed. The most likely cause is that the device rejected the playback stream format."
			),
			Self::QueryFailed => write!(
				formatter,
				"Audio output device listing failed. The most likely cause is that the system audio service is unavailable or restarting."
			),
		}
	}
}

impl std::error::Error for AudioDeviceError {}

/// The `WritePlayFunction` trait lets clients write audio into a hardware-owned buffer.
pub trait WritePlayFunction = FnOnce(Streams);

/// The `AudioHardwareInterface` trait provides a platform-independent playback boundary.
pub trait AudioHardwareInterface {
	fn new(params: HardwareParameters) -> Result<Self, String>
	where
		Self: Sized;

	fn get_period_size(&self) -> usize;

	/// Returns the sample rate the device opened with, which may differ from the requested one.
	fn get_sample_rate(&self) -> u32;

	/// Returns the speaker layout the device opened with: the requested one, or the device's own when none was
	/// requested.
	fn get_layout(&self) -> ChannelLayout;

	/// Returns the number of hardware callback cycles that encountered at least one buffer underrun.
	///
	/// Backends that cannot provide this metric should return `0`.
	fn get_underrun_count(&self) -> usize {
		0
	}

	/// Waits until playback can accept more data without dropping or busy spinning.
	///
	/// Backends that cannot provide a direct wait mechanism should yield briefly.
	fn wait_for_playback_space(&self) {
		std::thread::yield_now();
	}

	/// Writes audio data to a hardware buffer and submits it for playback.
	///
	/// Returns the number of submitted frames. Backends that follow device changes apply pending ones here, on the
	/// calling thread.
	fn play(&mut self, wpf: impl WritePlayFunction) -> Result<usize, AudioPlayError>;

	/// Lists the connected output devices that can play audio.
	///
	/// Backends that cannot list devices return [`AudioDeviceError::Unsupported`].
	fn output_devices() -> Result<Vec<OutputDevice>, AudioDeviceError>
	where
		Self: Sized,
	{
		Err(AudioDeviceError::Unsupported)
	}

	/// Routes playback to the output device with the given [`OutputDevice::id`], or follows the system default output
	/// when `None`.
	///
	/// Backends that cannot select devices return [`AudioDeviceError::Unsupported`].
	fn set_output_device(&mut self, device: Option<&str>) -> Result<(), AudioDeviceError> {
		let _ = device;
		Err(AudioDeviceError::Unsupported)
	}
}

/// The `ChannelLayout` enum names the speaker layouts a stream can carry, so the engine mixes for the speakers the
/// device drives.
///
/// Every frame lists its channels in WAVE order: front left, front right, front center, low frequency, side left,
/// side right, truncated to the layout's channel count. Backends map that order to the platform's.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum ChannelLayout {
	/// One channel.
	Mono,
	/// Front left and front right.
	Stereo,
	/// Front left, front right, front center, low frequency, side left, and side right.
	FivePointOne,
}

impl ChannelLayout {
	/// Returns how many channels a frame of this layout holds.
	pub const fn channel_count(self) -> usize {
		match self {
			Self::Mono => 1,
			Self::Stereo => 2,
			Self::FivePointOne => 6,
		}
	}

	/// Returns the layout's name, the value the engine's `audio.speakers` setting takes for it.
	pub const fn name(self) -> &'static str {
		match self {
			Self::Mono => "mono",
			Self::Stereo => "stereo",
			Self::FivePointOne => "5.1",
		}
	}

	/// Chooses the layout to play on a device that drives `channel_count` speakers: mono for one, stereo for two to
	/// five, and 5.1 for six or more, which the platform maps onto its larger layouts.
	pub const fn for_device_channels(channel_count: u32) -> Self {
		match channel_count {
			0 | 1 => Self::Mono,
			2..=5 => Self::Stereo,
			_ => Self::FivePointOne,
		}
	}
}

impl std::fmt::Display for ChannelLayout {
	fn fmt(&self, formatter: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
		formatter.write_str(self.name())
	}
}

impl std::str::FromStr for ChannelLayout {
	type Err = String;

	/// Parses a layout [`ChannelLayout::name`].
	fn from_str(name: &str) -> Result<Self, Self::Err> {
		[Self::Mono, Self::Stereo, Self::FivePointOne]
			.into_iter()
			.find(|layout| layout.name() == name)
			.ok_or_else(|| {
				format!(
					"Speaker layout was not set. The most likely cause is that `{name}` is none of `mono`, `stereo`, or `5.1`."
				)
			})
	}
}

/// The `HardwareParameters` struct configures the format requested from an audio device.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub struct HardwareParameters {
	/// The sample rate of the audio hardware, in Hz.
	pub(crate) sample_rate: u32,
	/// The speaker layout to open, or `None` for the device's own.
	pub(crate) layout: Option<ChannelLayout>,
	/// The bit depth of the audio hardware.
	pub(crate) bit_depth: u32,
}

impl HardwareParameters {
	/// Creates parameters for 48 kHz, 16-bit playback in the device's own speaker layout.
	///
	/// # Defaults
	///
	/// - Sample rate: 48,000 Hz
	/// - Layout: the device's, chosen by [`ChannelLayout::for_device_channels`]
	/// - Bit depth: 16
	pub fn new() -> Self {
		HardwareParameters {
			sample_rate: 48000,
			layout: None,
			bit_depth: 16,
		}
	}

	/// Sets the requested hardware sample rate in Hz.
	///
	/// # Panics
	///
	/// Panics when `sample_rate` is zero.
	pub fn sample_rate(mut self, sample_rate: u32) -> Self {
		assert!(
			sample_rate > 0,
			"Audio hardware sample rate must be greater than zero. The most likely cause is a zeroed or uninitialized sample rate setting. Pass a positive sample rate in Hz, such as 48000."
		);
		self.sample_rate = sample_rate;
		self
	}

	/// Requests `layout` instead of the device's own; the platform converts it for the device's speakers.
	pub fn layout(mut self, layout: ChannelLayout) -> Self {
		self.layout = Some(layout);
		self
	}

	pub fn bit_depth(mut self, bit_depth: u32) -> Self {
		self.bit_depth = bit_depth;
		self
	}

	pub fn get_sample_rate(&self) -> u32 {
		self.sample_rate
	}

	/// Returns the requested speaker layout, or `None` for the device's own.
	pub fn get_layout(&self) -> Option<ChannelLayout> {
		self.layout
	}
}

impl Default for HardwareParameters {
	fn default() -> Self {
		Self::new()
	}
}

#[cfg(test)]
mod tests {
	use super::{ChannelLayout, HardwareParameters, Streams};

	#[test]
	fn interleaved_samples_become_the_frames_of_their_layout() {
		let mut samples = [0.0f32, 1.0, 2.0, 3.0, 4.0, 5.0];
		assert!(matches!(Streams::interleaved(&mut samples, ChannelLayout::Mono), Streams::MonoFloat32(frames) if frames.len() == 6));
		assert!(
			matches!(Streams::interleaved(&mut samples, ChannelLayout::Stereo), Streams::StereoFloat32(frames) if frames[1] == (2.0, 3.0))
		);
		let mut samples = [0i16; 12];
		assert_eq!(Streams::interleaved(&mut samples, ChannelLayout::FivePointOne).frames(), 2);
	}

	#[test]
	fn layout_names_parse_back_to_their_layout() {
		for layout in [ChannelLayout::Mono, ChannelLayout::Stereo, ChannelLayout::FivePointOne] {
			assert_eq!(layout.name().parse::<ChannelLayout>(), Ok(layout));
		}
		assert!("7.1".parse::<ChannelLayout>().is_err());
	}

	#[test]
	fn device_channel_counts_choose_the_largest_layout_they_can_play() {
		let chosen = [0, 1, 2, 3, 4, 5, 6, 8, 16].map(ChannelLayout::for_device_channels);

		assert_eq!(
			chosen,
			[
				ChannelLayout::Mono,
				ChannelLayout::Mono,
				ChannelLayout::Stereo,
				ChannelLayout::Stereo,
				ChannelLayout::Stereo,
				ChannelLayout::Stereo,
				ChannelLayout::FivePointOne,
				ChannelLayout::FivePointOne,
				ChannelLayout::FivePointOne,
			]
		);
	}

	#[test]
	#[should_panic(expected = "Audio hardware sample rate must be greater than zero")]
	fn hardware_parameters_reject_a_zero_sample_rate() {
		let _ = HardwareParameters::new().sample_rate(0);
	}
}
