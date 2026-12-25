//! A clock that takes periods at a device's pace and plays nothing, for when there is no device to play on.

use std::time::{Duration, Instant};

use crate::audio_hardware_interface::{AudioHardwareInterface, AudioPlayError, ChannelLayout, HardwareParameters, Streams};

/// How many periods a silent output that fell behind, such as after the machine slept, plays at once before it
/// restarts its clock instead.
const CATCH_UP_PERIODS: u32 = 4;

/// The `Silent` struct stands in for an audio device that could not open or went away, so the engine keeps mixing
/// at the device's pace and every sound still ends at its real length.
///
/// Use it where a platform [`crate::Device`] fails: open it with the parameters the device was asked for, or with
/// [`Silent::with_period`] to keep the period a lost device had.
pub struct Silent {
	sample_rate: u32,
	layout: ChannelLayout,
	/// The interleaved samples of one period, which the writer fills and nothing reads.
	period: Box<[f32]>,
	/// How long one period plays.
	period_length: Duration,
	/// When the next period is due.
	next_period: Instant,
}

impl Silent {
	/// Creates a silent output of `period_size` frames per period, at `sample_rate` in `layout`.
	///
	/// A zero `sample_rate` or `period_size` is clamped to `1` so the clock and mixer always run at a positive rate.
	pub fn with_period(sample_rate: u32, layout: ChannelLayout, period_size: usize) -> Self {
		let sample_rate = sample_rate.max(1);
		let period_size = period_size.max(1);
		Self {
			sample_rate,
			layout,
			period: vec![0.0; period_size * layout.channel_count()].into_boxed_slice(),
			period_length: Duration::from_secs_f64(period_size as f64 / f64::from(sample_rate)),
			next_period: Instant::now(),
		}
	}
}

impl AudioHardwareInterface for Silent {
	/// Opens in the requested layout, or stereo, with 10 ms periods, a usual shared-mode period.
	fn new(params: HardwareParameters) -> Result<Self, String> {
		let sample_rate = params.get_sample_rate().max(1);
		let layout = params.get_layout().unwrap_or(ChannelLayout::Stereo);
		Ok(Self::with_period(sample_rate, layout, (sample_rate / 100) as usize))
	}

	fn get_period_size(&self) -> usize {
		self.period.len() / self.layout.channel_count()
	}

	fn get_sample_rate(&self) -> u32 {
		self.sample_rate
	}

	fn get_layout(&self) -> ChannelLayout {
		self.layout
	}

	fn wait_for_playback_space(&self) {
		std::thread::sleep(self.next_period.saturating_duration_since(Instant::now()));
	}

	fn play(&mut self, wpf: impl crate::audio_hardware_interface::WritePlayFunction) -> Result<usize, AudioPlayError> {
		let now = Instant::now();
		if now < self.next_period {
			return Ok(0);
		}
		self.next_period = if now - self.next_period > self.period_length * CATCH_UP_PERIODS {
			now + self.period_length
		} else {
			self.next_period + self.period_length
		};
		wpf(Streams::interleaved(&mut self.period, self.layout));
		Ok(self.get_period_size())
	}
}

#[cfg(test)]
mod tests {
	use super::Silent;
	use crate::audio_hardware_interface::{AudioHardwareInterface, ChannelLayout, Streams};

	#[test]
	fn a_silent_output_takes_one_period_each_time_one_is_due() {
		let mut output = Silent::with_period(48_000, ChannelLayout::FivePointOne, 480);

		let mut written = 0;
		let first = output.play(|streams| {
			assert!(matches!(streams, Streams::FivePointOneFloat32(_)));
			written = streams.frames();
		});

		assert_eq!((first, written), (Ok(480), 480));
		// The next period is due 10 ms later, so an immediate call takes nothing.
		assert_eq!(output.play(|_| {}), Ok(0));
	}

	#[test]
	fn a_silent_output_clamps_zero_sample_rate_and_period_size_to_positive_values() {
		let mut output = Silent::with_period(0, ChannelLayout::Stereo, 0);

		assert_eq!(output.get_sample_rate(), 1);
		assert_eq!(output.get_period_size(), 1);
		assert_eq!(output.play(|streams| assert_eq!(streams.frames(), 1)), Ok(1));
	}
}
