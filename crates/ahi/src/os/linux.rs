use alsa::pcm::{ChmapPosition, IoFormat};

use crate::audio_hardware_interface::{AudioPlayError, ChannelLayout, HardwareParameters, Streams, WritePlayFunction};

/// The longest the audio worker blocks waiting for playback space before it checks for shutdown again.
const WAIT_TIMEOUT_MS: u32 = 50;

/// The 5.1 channel map in WAVE order, the order every stream frame uses.
const WAVE_FIVE_POINT_ONE: [ChmapPosition; 6] = [
	ChmapPosition::FL,
	ChmapPosition::FR,
	ChmapPosition::FC,
	ChmapPosition::LFE,
	ChmapPosition::SL,
	ChmapPosition::SR,
];

/// ALSA's own 6-channel order, which devices without a channel map use, as the `surround51` device does.
const ALSA_FIVE_POINT_ONE: [ChmapPosition; 6] = [
	ChmapPosition::FL,
	ChmapPosition::FR,
	ChmapPosition::RL,
	ChmapPosition::RR,
	ChmapPosition::FC,
	ChmapPosition::LFE,
];

pub struct Device {
	pcm: alsa::pcm::PCM,
	bit_depth: u32,
	/// The rate the device opened with, which ALSA may have moved to the nearest one it supports.
	sample_rate: u32,
	layout: ChannelLayout,
	/// The frames one period holds, read once when the device opened.
	period_size: usize,
	/// For each device channel of a 5.1 stream, the WAVE channel it plays, when the device's order isn't WAVE order.
	device_order: Option<[usize; 6]>,
}

impl crate::audio_hardware_interface::AudioHardwareInterface for Device {
	fn new(params: HardwareParameters) -> Result<Self, String> {
		let name = std::ffi::CString::new("default").unwrap();
		let pcm = alsa::pcm::PCM::open(&name, alsa::Direction::Playback, false)
			.map_err(|e| format!("Failed to open PCM device: {}", e))?;

		let layout = {
			let hwp = alsa::pcm::HwParams::any(&pcm).map_err(|e| format!("Failed to get hardware parameters: {}", e))?;
			// A hardware device has one channel count; a plugin such as PipeWire's accepts a range and converts it,
			// so only a fixed count says how many speakers there are. A requested layout the device can't take plays
			// in the device's own instead, which the engine mixes for.
			let channels = hwp.get_channels_min().ok().zip(hwp.get_channels_max().ok());
			let layout = match (params.layout, channels) {
				(Some(layout), Some((min, max))) if (min..=max).contains(&(layout.channel_count() as u32)) => layout,
				(Some(layout), None) => layout,
				(_, Some((min, max))) if min == max => ChannelLayout::for_device_channels(min),
				_ => ChannelLayout::Stereo,
			};
			hwp.set_channels(layout.channel_count() as u32)
				.map_err(|e| format!("Failed to set channels: {}", e))?;
			hwp.set_rate(params.sample_rate, alsa::ValueOr::Nearest)
				.map_err(|e| format!("Failed to set sample rate: {}", e))?;
			hwp.set_format(match params.bit_depth {
				16 => alsa::pcm::Format::S16LE,
				32 => alsa::pcm::Format::FloatLE,
				_ => {
					return Err(format!(
						"Unsupported bit depth: {}. The most likely cause is that this backend only writes 16-bit PCM and 32-bit float output.",
						params.bit_depth
					));
				}
			})
			.map_err(|e| format!("Failed to set format: {}", e))?;
			hwp.set_access(alsa::pcm::Access::MMapInterleaved)
				.map_err(|e| format!("Failed to set access type: {}", e))?;
			let effective_period_size = hwp
				.set_period_size_near(1024, alsa::ValueOr::Nearest)
				.map_err(|e| format!("Failed to set period size: {}", e))?;
			let _ = hwp.set_buffer_size_near(effective_period_size * 2);

			pcm.hw_params(&hwp)
				.map_err(|e| format!("Failed to apply hardware parameters: {}", e))?;
			layout
		};

		let (sample_rate, period_size) = {
			let hwp = pcm
				.hw_params_current()
				.map_err(|e| format!("Failed to get current hardware parameters: {}", e))?;
			let swp = pcm
				.sw_params_current()
				.map_err(|e| format!("Failed to get current software parameters: {}", e))?;
			let period_size = hwp
				.get_period_size()
				.map_err(|e| format!("Failed to get period size: {}", e))?;
			let sample_rate = hwp.get_rate().map_err(|e| format!("Failed to get sample rate: {}", e))?;
			swp.set_start_threshold(period_size)
				.map_err(|e| format!("Failed to set start threshold: {}", e))?;
			swp.set_avail_min(period_size)
				.map_err(|e| format!("Failed to set minimum available frames: {}", e))?;
			pcm.sw_params(&swp)
				.map_err(|e| format!("Failed to set software parameters: {}", e))?;
			(sample_rate, period_size as usize)
		};

		let device_order = if layout == ChannelLayout::FivePointOne {
			five_point_one_order(&pcm)
		} else {
			None
		};

		Ok(Device {
			pcm,
			bit_depth: params.bit_depth,
			sample_rate,
			layout,
			period_size,
			device_order,
		})
	}

	fn get_period_size(&self) -> usize {
		self.period_size
	}

	fn get_sample_rate(&self) -> u32 {
		self.sample_rate
	}

	fn get_layout(&self) -> ChannelLayout {
		self.layout
	}

	fn wait_for_playback_space(&self) {
		// ALSA wakes the wait once the device can take `avail_min` frames, one period. The timeout keeps the audio
		// worker checking for shutdown, and a failed wait is left for the next `play`, which recovers the stream.
		let _ = self.pcm.wait(Some(WAIT_TIMEOUT_MS));
	}

	fn play(&mut self, wpf: impl WritePlayFunction) -> Result<usize, AudioPlayError> {
		let pcm = &self.pcm;

		let available_frames = match pcm.avail_update() {
			Ok(frames) if frames > 0 => frames as usize,
			Ok(_) => return Ok(0),
			Err(error) => {
				return if pcm.try_recover(error, true).is_ok() {
					Ok(0)
				} else {
					Err(AudioPlayError::RecoveryFailed)
				};
			}
		};

		let frame_limit = self.period_size.min(available_frames);
		if frame_limit == 0 {
			return Ok(0);
		}

		let (layout, order) = (self.layout, self.device_order);
		let channels = layout.channel_count();
		// The format and access were fixed when the device opened, so each period skips ALSA's checks, which read
		// the hardware parameters into a fresh allocation.
		let frames = match self.bit_depth {
			16 => mmap_frames::<i16>(pcm, channels, frame_limit, |samples| {
				wpf(Streams::interleaved(&mut *samples, layout));
				reorder(samples, order);
			}),
			32 => mmap_frames::<f32>(pcm, channels, frame_limit, |samples| {
				wpf(Streams::interleaved(&mut *samples, layout));
				reorder(samples, order);
			}),
			_ => return Err(AudioPlayError::UnsupportedFormat),
		};

		let frames = match frames {
			Ok(frames) => frames,
			Err(error) => {
				return if pcm.try_recover(error, true).is_ok() {
					Ok(0)
				} else {
					Err(AudioPlayError::RecoveryFailed)
				};
			}
		};

		if frames > 0 && pcm.state() == alsa::pcm::State::Prepared {
			pcm.start().map_err(|error| AudioPlayError::StartFailed {
				platform_status: error.errno(),
			})?;
		}

		Ok(frames)
	}
}

/// Maps up to `frame_limit` frames of the device buffer, hands their interleaved samples to `write`, and commits them.
fn mmap_frames<S: IoFormat>(
	pcm: &alsa::pcm::PCM,
	channels: usize,
	frame_limit: usize,
	write: impl FnOnce(&mut [S]),
) -> alsa::Result<usize> {
	// SAFETY: The device opened with the sample format `S` stands for, and `play` holds the only IO for the stream.
	let io = unsafe { pcm.io_unchecked::<S>() };
	// The mapped region always holds whole frames, which the callback reports back as committed.
	io.mmap(frame_limit, |samples| {
		write(samples);
		samples.len() / channels
	})
}

/// Moves each 5.1 frame's WAVE-order samples to the device's channels, when the device orders them differently.
fn reorder<S: Copy>(samples: &mut [S], order: Option<[usize; 6]>) {
	let Some(order) = order else {
		return;
	};
	for frame in samples.as_chunks_mut::<6>().0 {
		let wave = *frame;
		for (device_channel, wave_channel) in order.iter().enumerate() {
			frame[device_channel] = wave[*wave_channel];
		}
	}
}

/// Gives the device a WAVE-order 5.1 channel map and returns how to reorder frames when it keeps its own.
///
/// A device that reports no map plays ALSA's own 6-channel order.
fn five_point_one_order(pcm: &alsa::pcm::PCM) -> Option<[usize; 6]> {
	if pcm.set_chmap(&alsa::pcm::Chmap::from(&WAVE_FIVE_POINT_ONE[..])).is_ok() {
		return None;
	}
	let positions = pcm
		.get_chmap()
		.map(|map| Vec::<ChmapPosition>::from(&map))
		.unwrap_or_else(|_| ALSA_FIVE_POINT_ONE.to_vec());
	device_order(&positions)
}

/// Returns, for each device channel, the WAVE channel that feeds it, or `None` when the device's order is WAVE order
/// or names speakers 5.1 doesn't have.
///
/// Rear speakers stand in for side ones, as ALSA's 5.1 devices name them.
fn device_order(positions: &[ChmapPosition]) -> Option<[usize; 6]> {
	if positions.len() != 6 {
		return None;
	}
	let mut order = [0; 6];
	for (device_channel, position) in positions.iter().enumerate() {
		order[device_channel] = match position {
			ChmapPosition::FL => 0,
			ChmapPosition::FR => 1,
			ChmapPosition::FC => 2,
			ChmapPosition::LFE => 3,
			ChmapPosition::SL | ChmapPosition::RL => 4,
			ChmapPosition::SR | ChmapPosition::RR => 5,
			_ => return None,
		};
	}
	(order != [0, 1, 2, 3, 4, 5]).then_some(order)
}

#[cfg(test)]
mod tests {
	use super::{ALSA_FIVE_POINT_ONE, WAVE_FIVE_POINT_ONE, device_order, reorder};

	#[test]
	fn alsa_order_frames_carry_each_wave_channel_to_its_speaker() {
		let order = device_order(&ALSA_FIVE_POINT_ONE);
		let mut samples = [0, 1, 2, 3, 4, 5];

		reorder(&mut samples, order);

		// FL FR RL RR FC LFE takes the WAVE side channels before the center and LFE.
		assert_eq!(samples, [0, 1, 4, 5, 2, 3]);
	}

	#[test]
	fn wave_order_devices_need_no_reordering() {
		assert_eq!(device_order(&WAVE_FIVE_POINT_ONE), None);
	}
}
