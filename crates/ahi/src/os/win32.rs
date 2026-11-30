use std::time::{Duration, Instant};

use windows::Win32::{
	Foundation::RPC_E_CHANGED_MODE,
	Media::{
		Audio::{
			AUDCLNT_SHAREMODE_SHARED, AUDCLNT_STREAMFLAGS_AUTOCONVERTPCM, AUDCLNT_STREAMFLAGS_SRC_DEFAULT_QUALITY,
			IAudioClient, IAudioRenderClient, IMMDevice, IMMDeviceEnumerator, MMDeviceEnumerator, WAVEFORMATEX,
			WAVEFORMATEXTENSIBLE as WAVEFORMATEXTENSIBLE_t, eConsole, eRender,
		},
		KernelStreaming::{
			KSDATAFORMAT_SUBTYPE_PCM, SPEAKER_FRONT_CENTER, SPEAKER_FRONT_LEFT, SPEAKER_FRONT_RIGHT, SPEAKER_LOW_FREQUENCY,
			SPEAKER_SIDE_LEFT, SPEAKER_SIDE_RIGHT, WAVE_FORMAT_EXTENSIBLE,
		},
		Multimedia::KSDATAFORMAT_SUBTYPE_IEEE_FLOAT,
	},
	System::Com::{CLSCTX_ALL, COINIT_MULTITHREADED, CoCreateInstance, CoInitializeEx, CoTaskMemFree},
};

use crate::{
	Silent,
	audio_hardware_interface::{
		AudioHardwareInterface, AudioPlayError, ChannelLayout, HardwareParameters, Streams, WritePlayFunction,
	},
};

/// Keeps a format WASAPI allocated, such as the mix format, alive while it's read.
struct TaskFormat(*mut WAVEFORMATEX);

impl TaskFormat {
	fn get(&self) -> &WAVEFORMATEX {
		// SAFETY: WASAPI returned this non-null pointer and keeps it valid until CoTaskMemFree.
		unsafe { &*self.0 }
	}
}

impl Drop for TaskFormat {
	fn drop(&mut self) {
		// SAFETY: WASAPI allocated this pointer with the COM task allocator, and this wrapper owns it.
		unsafe { CoTaskMemFree(Some(self.0 as _)) };
	}
}

/// Creates the default render endpoint after initializing COM for the calling thread.
fn create_default_device() -> Result<IMMDevice, String> {
	// SAFETY: The current thread initializes COM before using any COM audio interface. A thread that reopens a lost
	// device already entered the apartment, which COM reports as `S_FALSE`, another success. A thread that another
	// library put in a single-threaded apartment reports `RPC_E_CHANGED_MODE`; COM is usable there too, and the audio
	// interfaces work from either apartment.
	let initialized = unsafe { CoInitializeEx(None, COINIT_MULTITHREADED) };
	if initialized.is_err() && initialized != RPC_E_CHANGED_MODE {
		return Err(format!(
			"Failed to initialize COM ({initialized}). The calling thread could not enter a COM apartment. Start audio from a thread that hasn't been shut out of COM, such as a new thread."
		));
	}

	// SAFETY: COM is initialized on this thread, and MMDeviceEnumerator is an in-process COM class.
	let enumerator: IMMDeviceEnumerator = unsafe { CoCreateInstance(&MMDeviceEnumerator, None, CLSCTX_ALL) }.map_err(|_| {
		"Failed to create device enumerator. The COM class for MMDeviceEnumerator could not be instantiated.".to_string()
	})?;

	// SAFETY: The enumerator is a live COM interface owned by this thread.
	unsafe { enumerator.GetDefaultAudioEndpoint(eRender, eConsole) }.map_err(|_| {
		"Failed to get default audio endpoint. The system has no default render device or it is unavailable.".to_string()
	})
}

/// Returns the speaker mask of `layout`, the speakers WAVE order lists its channels for.
///
/// 5.1 uses side speakers, as Windows' own 5.1 speaker configuration does.
fn channel_mask(layout: ChannelLayout) -> u32 {
	match layout {
		ChannelLayout::Mono => SPEAKER_FRONT_CENTER,
		ChannelLayout::Stereo => SPEAKER_FRONT_LEFT | SPEAKER_FRONT_RIGHT,
		ChannelLayout::FivePointOne => {
			SPEAKER_FRONT_LEFT
				| SPEAKER_FRONT_RIGHT
				| SPEAKER_FRONT_CENTER
				| SPEAKER_LOW_FREQUENCY
				| SPEAKER_SIDE_LEFT
				| SPEAKER_SIDE_RIGHT
		}
	}
}

/// Builds the extensible format the stream is opened with: integer PCM for 16-bit samples and IEEE float for 32-bit
/// ones, the sample types [`Stream::play`] writes, in `layout`.
fn requested_format(params: HardwareParameters, layout: ChannelLayout) -> WAVEFORMATEXTENSIBLE_t {
	let bits_per_sample = params.bit_depth;
	let channels = layout.channel_count() as u32;

	WAVEFORMATEXTENSIBLE_t {
		Format: WAVEFORMATEX {
			nChannels: channels as _,
			nSamplesPerSec: params.sample_rate,
			nBlockAlign: (channels * bits_per_sample / 8) as _,
			nAvgBytesPerSec: params.sample_rate * (channels * bits_per_sample / 8),
			wBitsPerSample: bits_per_sample.next_multiple_of(8) as _,
			wFormatTag: WAVE_FORMAT_EXTENSIBLE as _,
			cbSize: 22,
		},
		Samples: windows::Win32::Media::Audio::WAVEFORMATEXTENSIBLE_0 {
			wValidBitsPerSample: bits_per_sample as _,
		},
		dwChannelMask: channel_mask(layout),
		SubFormat: if bits_per_sample == 32 {
			KSDATAFORMAT_SUBTYPE_IEEE_FLOAT
		} else {
			KSDATAFORMAT_SUBTYPE_PCM
		},
	}
}

/// Opens the endpoint's audio client for `requested` and returns it with the layout it plays.
///
/// The layout is the requested one, or the one the mix format's channel count chooses. The stream asks WASAPI to
/// convert its channels and rate to the mix format, so any layout and rate opens on any shared-mode device.
fn create_audio_client(device: &IMMDevice, requested: HardwareParameters) -> Result<(IAudioClient, ChannelLayout), String> {
	if !matches!(requested.bit_depth, 16 | 32) {
		return Err(
			"Unsupported bit depth. The most likely cause is that this backend only writes 16-bit PCM and 32-bit float output."
				.into(),
		);
	}
	// SAFETY: The endpoint is a live COM interface, and Windows infers the requested IAudioClient interface from this type.
	let client: IAudioClient = unsafe { device.Activate(CLSCTX_ALL, None) }.map_err(|_| {
		"Failed to activate audio client. The audio endpoint could not provide an IAudioClient interface.".to_string()
	})?;
	let layout = match requested.layout {
		Some(layout) => layout,
		None => {
			// SAFETY: The client is live, and `TaskFormat` frees the returned allocation.
			let mix_format = TaskFormat(unsafe { client.GetMixFormat() }.map_err(|_| {
				"Failed to read the audio mix format. The audio endpoint went away while it opened.".to_string()
			})?);
			ChannelLayout::for_device_channels(u32::from(mix_format.get().nChannels))
		}
	};
	let format = requested_format(requested, layout);
	let flags = AUDCLNT_STREAMFLAGS_AUTOCONVERTPCM | AUDCLNT_STREAMFLAGS_SRC_DEFAULT_QUALITY;
	// SAFETY: The format is a live, fully initialized extensible format for the duration of the call.
	unsafe { client.Initialize(AUDCLNT_SHAREMODE_SHARED, flags, 0, 0, std::ptr::from_ref(&format.Format), None) }.map_err(
		|error| {
			format!(
				"Failed to initialize audio client ({error}). The most likely cause is that the device rejected a {} channel stream at {} Hz, which shared mode converts on Windows 10 and later.",
				layout.channel_count(),
				requested.sample_rate
			)
		},
	)?;

	Ok((client, layout))
}

/// How long a device that lost its endpoint waits between attempts to open the default endpoint again.
const REOPEN_INTERVAL: Duration = Duration::from_secs(1);

/// The `Stream` struct is a started WASAPI render stream on one endpoint.
struct Stream {
	_device: IMMDevice,
	client: IAudioClient,
	render_client: IAudioRenderClient,
	/// The bit depth the stream was opened with.
	bit_depth: u32,
	layout: ChannelLayout,
}

impl Stream {
	/// Opens the default render endpoint and starts a shared-mode stream in `requested`'s format.
	fn open(requested: HardwareParameters) -> Result<Self, String> {
		let device = create_default_device()?;
		let (client, layout) = create_audio_client(&device, requested)?;

		// SAFETY: The initialized audio client exposes services for the negotiated render stream.
		let render_client: IAudioRenderClient = unsafe { client.GetService() }.map_err(|_| {
			"Failed to get render client service. The audio client did not expose IAudioRenderClient.".to_string()
		})?;

		// SAFETY: The client has a negotiated shared-mode format and has not started yet.
		unsafe { client.Start() }.map_err(|_| {
			"Failed to start audio stream. The audio client could not transition to the running state.".to_string()
		})?;

		Ok(Self {
			_device: device,
			client,
			render_client,
			bit_depth: requested.bit_depth,
			layout,
		})
	}

	/// Returns how many frames the stream's buffer holds.
	fn buffer_size(&self) -> windows::core::Result<u32> {
		// SAFETY: The audio client stays initialized while the stream owns it.
		unsafe { self.client.GetBufferSize() }
	}

	/// Writes up to `frame_limit` frames through `wpf` and returns how many it submitted.
	fn play(&self, frame_limit: u32, wpf: impl WritePlayFunction) -> Result<u32, StreamError> {
		let buffer_size = self.buffer_size()?;
		// SAFETY: The audio client stays initialized and started while the stream owns it.
		let padding = unsafe { self.client.GetCurrentPadding() }?;
		// A replacement endpoint may hold more frames than the period the caller sized its mix buffers for.
		let available_space = buffer_size.saturating_sub(padding).min(frame_limit);

		if available_space == 0 {
			return Ok(0);
		}

		let samples = available_space as usize * self.layout.channel_count();
		match self.bit_depth {
			// SAFETY: A 16-bit stream holds i16 samples.
			16 => unsafe { self.write_render_buffer::<i16>(available_space, samples, |buffer| wpf(Streams::interleaved(buffer, self.layout))) }?,
			// SAFETY: A 32-bit stream holds f32 samples.
			32 => unsafe { self.write_render_buffer::<f32>(available_space, samples, |buffer| wpf(Streams::interleaved(buffer, self.layout))) }?,
			_ => return Err(StreamError::Format),
		}

		// SAFETY: GetBuffer succeeded for this frame count, and the writer no longer borrows the returned buffer.
		unsafe { self.render_client.ReleaseBuffer(available_space, 0) }?;

		Ok(available_space)
	}

	/// Gives the writer the current hardware buffer of `frame_count` frames as its `samples` interleaved samples.
	///
	/// # Safety
	///
	/// `S` must be the sample type of the stream's bit depth.
	unsafe fn write_render_buffer<S>(
		&self,
		frame_count: u32,
		samples: usize,
		writer: impl FnOnce(&mut [S]),
	) -> windows::core::Result<()> {
		// SAFETY: The caller guarantees the sample type matches the negotiated stream, and no render buffer is currently borrowed.
		let buffer = unsafe { self.render_client.GetBuffer(frame_count) }?.cast::<S>();
		// SAFETY: WASAPI returned a writable buffer of `frame_count` frames, which hold `samples` samples of the stream's type.
		let buffer = unsafe { std::slice::from_raw_parts_mut(buffer, samples) };
		writer(buffer);
		Ok(())
	}
}

impl Drop for Stream {
	fn drop(&mut self) {
		// SAFETY: This client was started when the stream opened and is stopped once before its interfaces are released.
		// A lost endpoint fails the call, which leaves nothing to stop.
		let _ = unsafe { self.client.Stop() };
	}
}

/// The `StreamError` enum tells why a stream could not take a period.
enum StreamError {
	/// A WASAPI call failed, most often because the endpoint went away, such as an unplugged headset or a monitor that
	/// carried the audio going to sleep.
	Lost(windows::core::Error),
	/// The stream was opened with a bit depth this backend can't write.
	Format,
}

impl From<windows::core::Error> for StreamError {
	fn from(error: windows::core::Error) -> Self {
		Self::Lost(error)
	}
}

/// The `Device` struct plays through the default render endpoint and outlives it.
///
/// When there is no endpoint, at creation or because it went away, the device plays through a [`Silent`] output at
/// the same pace, so sounds still end on time, and opens the default endpoint again, at most once every
/// [`REOPEN_INTERVAL`], so audio returns when a device does.
pub struct Device {
	/// The running stream, or `None` while no endpoint is available.
	stream: Option<Stream>,
	/// Takes the periods while there is no stream, with the stream's period, rate, and layout.
	silent: Silent,
	/// The format the device asked for, which a reopened stream asks for again. Its layout is the one the first stream
	/// opened with, so a reopened stream keeps the layout callers sized their mix buffers by.
	requested: HardwareParameters,
	layout: ChannelLayout,
	/// The frames one period holds, fixed when the device opened, since callers size their mix buffers by it.
	period_size: u32,
	/// When the device last tried to open an endpoint after losing one.
	last_reopen: Instant,
}

impl AudioHardwareInterface for Device {
	fn new(params: HardwareParameters) -> Result<Self, String> {
		let opened = Stream::open(params).and_then(|stream| {
			let period_size = stream.buffer_size().map_err(|error| {
				format!("Failed to read the audio buffer size. The audio endpoint went away while it opened. {error}")
			})?;
			Ok((stream, period_size))
		});
		let (stream, period_size, layout) = match opened {
			Ok((stream, period_size)) => {
				let layout = stream.layout;
				(Some(stream), period_size, layout)
			}
			Err(error) => {
				log::warn!("Audio playback starts silently. {error} Audio starts when a default audio device is available.");
				let silent = Silent::new(params)?;
				(None, silent.get_period_size() as u32, silent.get_layout())
			}
		};
		Ok(Device {
			stream,
			silent: Silent::with_period(params.get_sample_rate(), layout, period_size as usize),
			requested: params.layout(layout),
			layout,
			period_size,
			last_reopen: Instant::now(),
		})
	}

	fn get_period_size(&self) -> usize {
		self.period_size as usize
	}

	fn get_sample_rate(&self) -> u32 {
		// The stream converts from the requested rate to the mix format's, so the mix runs at the requested rate.
		self.requested.get_sample_rate()
	}

	fn get_layout(&self) -> ChannelLayout {
		self.layout
	}

	fn wait_for_playback_space(&self) {
		if self.stream.is_none() {
			self.silent.wait_for_playback_space();
		} else {
			std::thread::yield_now();
		}
	}

	fn play(&mut self, wpf: impl WritePlayFunction) -> Result<usize, AudioPlayError> {
		if self.stream.is_none() && self.last_reopen.elapsed() >= REOPEN_INTERVAL {
			self.last_reopen = Instant::now();
			if let Ok(reopened) = Stream::open(self.requested) {
				log::info!("Audio playback resumed on the default audio device.");
				self.stream = Some(reopened);
			}
		}
		let Some(current) = self.stream.as_ref() else {
			return self.silent.play(wpf);
		};
		match current.play(self.period_size, wpf) {
			Ok(frames) => Ok(frames as usize),
			Err(StreamError::Lost(error)) => {
				log::warn!(
					"Audio playback lost its device and continues silently. The most likely cause is that the audio device was removed or disabled. Audio resumes when a default audio device is available. {error}"
				);
				self.stream = None;
				self.last_reopen = Instant::now();
				Ok(0)
			}
			Err(StreamError::Format) => Err(AudioPlayError::UnsupportedFormat),
		}
	}
}

#[cfg(test)]
mod tests {
	use super::*;

	fn parameters(bit_depth: u32) -> HardwareParameters {
		HardwareParameters::new().bit_depth(bit_depth)
	}

	#[test]
	fn requested_32_bit_streams_are_float_and_16_bit_streams_are_integer() {
		let float = requested_format(parameters(32), ChannelLayout::Stereo);
		let integer = requested_format(parameters(16), ChannelLayout::Stereo);
		let (float_sub_format, integer_sub_format) = (float.SubFormat, integer.SubFormat);
		assert_eq!(float_sub_format, KSDATAFORMAT_SUBTYPE_IEEE_FLOAT);
		assert_eq!(integer_sub_format, KSDATAFORMAT_SUBTYPE_PCM);
	}

	#[test]
	fn requested_formats_name_the_speakers_of_their_layout() {
		let cases = [
			(ChannelLayout::Mono, 1, 0x4),
			(ChannelLayout::Stereo, 2, 0x3),
			// KSAUDIO_SPEAKER_5POINT1_SURROUND.
			(ChannelLayout::FivePointOne, 6, 0x60F),
		];
		for (layout, channels, mask) in cases {
			let format = requested_format(parameters(32), layout);
			let (format_channels, block_align, format_mask) =
				(format.Format.nChannels, format.Format.nBlockAlign, format.dwChannelMask);
			assert_eq!((format_channels, format_mask), (channels, mask));
			assert_eq!(block_align, channels * 4);
		}
	}
}
