//! Streamed samples: which frames of a long sample to decode next, and decoding them from its baked payload.

use std::ops::Range;

use resource_management::{resource::ResourceReaderBacking, resources::audio::Audio};

use super::sample_pool::{bytes_per_sample, decode_pcm};

/// The `AudioStream` struct keeps what one playback of a long sample needs to decode its read-ahead as it plays:
/// the sample's baked payload, kept mapped instead of decoded whole, and how far it has decoded.
///
/// The pool owns it beside the read-ahead it fills; [`AudioSamplePool::refill_streams`] calls [`Self::fill`].
///
/// [`AudioSamplePool::refill_streams`]: super::sample_pool::AudioSamplePool::refill_streams
pub(crate) struct AudioStream {
	payload: ResourceReaderBacking,
	metadata: Audio,
	looping: bool,
	/// Frames in the read-ahead the stream fills.
	read_ahead: usize,
	/// One past the last position decoded into the read-ahead.
	filled: u64,
}

impl AudioStream {
	/// Keeps `payload`, the interleaved PCM that `metadata` describes, for a playback that `looping` plays over and
	/// over, through a read-ahead of `read_ahead` frames.
	pub(super) fn new(
		payload: ResourceReaderBacking,
		metadata: Audio,
		looping: bool,
		read_ahead: usize,
	) -> Result<Self, String> {
		let Some(bytes) = payload.try_as_slice() else {
			return Err(
				"The streamed sample's payload can't be read by the CPU. The most likely cause is that the resource reader kept it in memory only the GPU reads. Bake the sample again, and report it if the payload stays unreadable."
					.to_string(),
			);
		};
		if read_ahead == 0 || metadata.sample_count == 0 || metadata.channel_count == 0 {
			return Err(
				"Invalid audio stream metadata. The most likely cause is a sample with zero frames, zero channels, or a zero read-ahead window. Re-bake the audio asset."
					.to_string(),
			);
		}
		let expected = usize::try_from(metadata.sample_count)
			.ok()
			.and_then(|frames| frames.checked_mul(usize::from(metadata.channel_count)))
			.and_then(|samples| samples.checked_mul(bytes_per_sample(metadata.bit_depth)))
			.ok_or_else(|| {
				"Invalid audio sample layout. The most likely cause is metadata whose PCM byte length overflows platform addressing. Re-bake the audio asset."
					.to_string()
			})?;
		if bytes.len() != expected {
			return Err(format!(
				"Invalid audio sample payload. The resource contains {} bytes but its metadata requires {expected}.",
				bytes.len()
			));
		}
		Ok(Self {
			payload,
			metadata,
			looping,
			read_ahead,
			filled: 0,
		})
	}

	/// Decodes the positions after the decoded ones, up to a read-ahead past `consumed`, the position the playback reads
	/// next, and returns one past the last ready position: `u64::MAX` once a one-shot's last frame is decoded.
	///
	/// `ring` lends the read-ahead's scalars in a range, such as `0..8` for its first four stereo frames. Position `p`
	/// goes to frame `p % read_ahead`, so it overwrites only positions the playback has passed.
	pub(super) fn fill<'a>(&mut self, consumed: u64, mut ring: impl FnMut(Range<usize>) -> &'a mut [f32]) -> u64 {
		let frame_count = u64::from(self.metadata.sample_count);
		let channels = usize::from(self.metadata.channel_count);
		let frame_bytes = channels * bytes_per_sample(self.metadata.bit_depth);
		let end = if self.looping { u64::MAX } else { frame_count };
		let read_ahead = self.read_ahead as u64;
		// A muted playback skips ahead without reading; the positions it skipped are never decoded.
		let mut position = self.filled.max(consumed);
		let target = consumed.saturating_add(read_ahead).min(end);

		while position < target {
			let slot = (position % read_ahead) as usize;
			let frame = (position % frame_count) as usize;
			// Each run stops where the read-ahead wraps and where the sample does.
			let length = (target - position)
				.min(read_ahead - slot as u64)
				.min(frame_count - frame as u64) as usize;
			let bytes = frame * frame_bytes..(frame + length) * frame_bytes;
			let payload = self
				.payload
				.try_as_slice()
				.expect("the payload was checked to be CPU-readable");
			decode_pcm(
				self.metadata.bit_depth,
				&payload[bytes.clone()],
				ring(slot * channels..(slot + length) * channels),
			);
			// The frames are copied out, so their pages can leave memory; a loop reads them from the file again.
			self.payload.release(bytes);
			position += length as u64;
		}

		self.filled = self.filled.max(position);
		if self.filled >= end { u64::MAX } else { self.filled }
	}
}

#[cfg(test)]
mod tests {
	use resource_management::{
		resource::ResourceReaderBacking,
		resources::audio::Audio,
		types::BitDepths,
	};

	use super::AudioStream;

	#[test]
	fn audio_stream_rejects_zero_or_mismatched_metadata() {
		let valid_meta = Audio {
			sample_rate: 48_000,
			sample_count: 16,
			channel_count: 2,
			bit_depth: BitDepths::Sixteen,
		};
		assert!(
			AudioStream::new(ResourceReaderBacking::Buffer(vec![0u8; 64].into_boxed_slice()), valid_meta, false, 0).is_err()
		);

		let zero_frames = Audio {
			sample_count: 0,
			..valid_meta
		};
		assert!(AudioStream::new(ResourceReaderBacking::Buffer(Box::new([])), zero_frames, false, 4).is_err());

		let huge_meta = Audio {
			sample_count: u32::MAX,
			channel_count: u16::MAX,
			bit_depth: BitDepths::ThirtyTwo,
			..valid_meta
		};
		assert!(AudioStream::new(ResourceReaderBacking::Buffer(Box::new([])), huge_meta, false, 4).is_err());
	}
}
