//! PCM sample allocation, cache residency, and leases.

use std::{
	marker::PhantomData,
	mem::size_of,
	num::NonZeroUsize,
	ops::Range,
	ptr::NonNull,
	sync::atomic::{AtomicU64, Ordering},
};

use crossbeam_queue::ArrayQueue;
use resource_management::{resources::audio::Audio, types::BitDepths};
use utils::RangeAllocator;

use super::sample_stream::AudioStream;
use crate::audio::voice::VOICE_CAPACITY;

/// Holds every active graph lease plus a full completion queue of stale leases.
pub(crate) const AUDIO_SAMPLE_RELEASE_CAPACITY: usize = VOICE_CAPACITY * 2;

/// Covers the most free intervals the arena can have (one more than the slot count) plus one spare.
const AUDIO_SAMPLE_FREE_REGION_CAPACITY: usize = VOICE_CAPACITY + 2;

/// The decoded PCM byte budget used by the default audio setup.
pub const DEFAULT_AUDIO_SAMPLE_POOL_BYTE_BUDGET: usize = 64 * 1024 * 1024;

/// Samples whose decoded PCM is larger than this stream from their payload instead of being decoded whole.
const STREAMING_THRESHOLD_BYTES: usize = 16 * 1024 * 1024;

/// How many seconds of frames a streamed sample decodes ahead of its playback.
pub(super) const STREAM_READ_AHEAD_SECONDS: usize = 2;

/// How many pages a stream's read-ahead splits into. The mixer asks for a refill each time a playback moves past one.
pub(crate) const STREAM_PAGES: u64 = 4;

/// The `AudioSamplePoolConfig` struct sets the decoded PCM memory available to
/// the global audio sample pool.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub struct AudioSamplePoolConfig {
	pub(super) byte_budget: NonZeroUsize,
	/// The decoded size above which a sample streams; tests lower it to stream small samples.
	pub(super) streaming_threshold: usize,
}

impl AudioSamplePoolConfig {
	/// Creates a strict byte budget for decoded audio samples.
	pub const fn new(byte_budget: NonZeroUsize) -> Self {
		Self {
			byte_budget,
			streaming_threshold: STREAMING_THRESHOLD_BYTES,
		}
	}

	/// Returns the maximum decoded PCM bytes available to the sample pool.
	pub const fn byte_budget(self) -> usize {
		self.byte_budget.get()
	}
}

impl Default for AudioSamplePoolConfig {
	fn default() -> Self {
		Self::new(
			NonZeroUsize::new(DEFAULT_AUDIO_SAMPLE_POOL_BYTE_BUDGET)
				.expect("The default audio sample pool budget is non-zero."),
		)
	}
}

#[derive(Debug, Clone, PartialEq, Eq, Hash)]
/// The `AudioSampleCacheKey` struct distinguishes PCM payload and playback
/// metadata versions for one resource ID.
pub(super) struct AudioSampleCacheKey {
	resource_id: String,
	payload_hash: u64,
	bit_depth: u8,
	pub(super) channel_count: u16,
	pub(super) sample_rate: u32,
	pub(super) frame_count: u32,
}

impl AudioSampleCacheKey {
	pub(super) fn new(resource_id: &str, payload_hash: u64, metadata: Audio) -> Self {
		let bit_depth = match metadata.bit_depth {
			BitDepths::Eight => 8,
			BitDepths::Sixteen => 16,
			BitDepths::TwentyFour => 24,
			BitDepths::ThirtyTwo => 32,
		};
		Self {
			resource_id: resource_id.to_string(),
			payload_hash,
			bit_depth,
			channel_count: metadata.channel_count,
			sample_rate: metadata.sample_rate,
			frame_count: metadata.sample_count,
		}
	}
}

#[derive(Clone, Copy, Debug, Eq, PartialEq)]
/// The `AudioSampleLayout` struct retains the validated playback metadata for
/// one PCM arena region.
///
/// Resident PCM keeps the resource's channels, interleaved, so a region holds `channel_count` samples per frame and
/// the mixer decides per playback whether a stereo sample plays as stereo or as a point source.
pub(super) struct AudioSampleLayout {
	pub(super) sample_rate: u32,
	pub(super) frame_count: usize,
	/// 1 or 2.
	pub(super) channel_count: usize,
}

impl AudioSampleLayout {
	/// Validates resource playback metadata and describes the resident PCM the
	/// pool reserves storage for.
	pub(super) fn new(metadata: Audio) -> Result<Self, String> {
		if metadata.channel_count != 1 && metadata.channel_count != 2 {
			return Err("Unsupported audio sample channel count. The resource must contain mono or stereo PCM.".to_string());
		}
		if metadata.sample_rate == 0 {
			return Err("Invalid audio sample rate. The resource metadata reports zero hertz.".to_string());
		}
		if metadata.sample_count == 0 {
			return Err("Invalid audio sample length. The resource metadata reports zero frames.".to_string());
		}

		let frame_count = usize::try_from(metadata.sample_count)
			.map_err(|_| "Invalid audio sample length. The frame count does not fit this platform.".to_string())?;
		Ok(Self {
			sample_rate: metadata.sample_rate,
			frame_count,
			channel_count: usize::from(metadata.channel_count),
		})
	}

	/// Returns how many samples the region holds: one per channel of every frame.
	pub(super) fn scalar_count(self) -> Result<usize, String> {
		self.frame_count
			.checked_mul(self.channel_count)
			.ok_or_else(|| "Invalid audio sample layout. The decoded PCM sample count overflowed.".to_string())
	}

	/// Returns the exact normalized PCM allocation required by this metadata.
	pub(super) fn decoded_byte_count(self) -> Result<usize, String> {
		self.scalar_count()?
			.checked_mul(size_of::<f32>())
			.ok_or_else(|| "Invalid audio sample layout. The decoded PCM byte count overflowed.".to_string())
	}
}

/// Decodes one resource directly into its reserved PCM arena region.
pub(super) fn decode_into(metadata: Audio, bytes: &[u8], samples: &mut [f32]) -> Result<AudioSampleLayout, String> {
	let layout = AudioSampleLayout::new(metadata)?;
	if samples.len() != layout.scalar_count()? {
		return Err("Invalid audio sample reservation. The reserved PCM region has the wrong scalar count.".to_string());
	}
	let expected_byte_count = layout
		.scalar_count()?
		.checked_mul(bytes_per_sample(metadata.bit_depth))
		.ok_or_else(|| "Invalid audio sample layout. The PCM byte count overflowed.".to_string())?;

	if bytes.len() != expected_byte_count {
		return Err(format!(
			"Invalid audio sample payload. The resource contains {} bytes but its metadata requires {expected_byte_count}.",
			bytes.len()
		));
	}

	decode_pcm(metadata.bit_depth, bytes, samples);
	Ok(layout)
}

/// Returns how many bytes one sample of `bit_depth` takes in a payload.
pub(super) const fn bytes_per_sample(bit_depth: BitDepths) -> usize {
	match bit_depth {
		BitDepths::Eight => 1,
		BitDepths::Sixteen => 2,
		BitDepths::TwentyFour => 3,
		BitDepths::ThirtyTwo => 4,
	}
}

/// Normalizes the interleaved little-endian PCM in `bytes` into `samples`, one for one, such as one range of a
/// streamed payload.
pub(super) fn decode_pcm(bit_depth: BitDepths, bytes: &[u8], samples: &mut [f32]) {
	match bit_depth {
		// WAV PCM and the engine OGG baker both store 8-bit PCM as unsigned.
		BitDepths::Eight => decode_frames::<1>(bytes, samples, |[byte]| (byte as f32 - 128.0) / 128.0),
		BitDepths::Sixteen => decode_frames::<2>(bytes, samples, |sample| i16::from_le_bytes(sample) as f32 / 32_768.0),
		BitDepths::TwentyFour => decode_frames::<3>(bytes, samples, |sample| {
			let sign = if sample[2] & 0x80 == 0 { 0 } else { 0xff };
			i32::from_le_bytes([sample[0], sample[1], sample[2], sign]) as f32 / 8_388_608.0
		}),
		BitDepths::ThirtyTwo => {
			decode_frames::<4>(bytes, samples, |sample| i32::from_le_bytes(sample) as f32 / 2_147_483_648.0)
		}
	}
}

/// Normalizes interleaved source PCM into resident samples, one for one.
fn decode_frames<const BYTES: usize>(bytes: &[u8], samples: &mut [f32], decode: impl Fn([u8; BYTES]) -> f32) {
	let source = bytes.as_chunks::<BYTES>().0;
	for (destination, sample) in samples.iter_mut().zip(source) {
		*destination = decode(*sample);
	}
}

/// The `AudioSampleLeaseId` struct identifies one generation of a stable sample
/// pool slot.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub(crate) struct AudioSampleLeaseId {
	pub(super) slot: u8,
	pub(super) generation: u64,
}

/// The `StreamCursors` struct is how a streamed sample's playback and the loader that decodes it agree on which frames
/// of its read-ahead are ready, without locks.
///
/// Both count stream positions: frames played since the playback started, counting every pass of a loop, so
/// position `p` lives at frame `p % read_ahead` of the read-ahead.
#[derive(Debug, Default)]
pub(crate) struct StreamCursors {
	/// One past the last decoded position, or `u64::MAX` once every frame a one-shot plays is decoded. Only the loader
	/// writes it.
	filled: AtomicU64,
	/// The position the playback reads next. Only the mixer writes it.
	consumed: AtomicU64,
}

/// The `StreamRing` struct locates a streamed lease's cursors and the size of its read-ahead.
#[derive(Clone, Copy, Debug)]
pub(super) struct StreamRing {
	cursors: NonNull<StreamCursors>,
	/// Frames in the read-ahead.
	frames: usize,
}

/// The `AudioSampleLease` struct provides lock-free read access to one stable
/// pool-owned sample allocation: a whole decoded sample, or a streamed sample's read-ahead.
///
/// Read it through [`Self::frames`]. Return [`Self::into_id`] through the audio sample release queue after the graph
/// stops using this lease. The loader will then make the slot eligible for eviction, or free a stream's read-ahead.
#[derive(Debug)]
pub(crate) struct AudioSampleLease {
	pub(super) id: AudioSampleLeaseId,
	pub(super) samples: NonNull<f32>,
	pub(super) layout: AudioSampleLayout,
	/// The cursors of a streamed sample, whose `samples` hold its read-ahead instead of every frame.
	stream: Option<StreamRing>,
	#[cfg(test)]
	pub(super) owned_samples: Option<Box<[f32]>>,
}

impl AudioSampleLease {
	pub(super) fn new(id: AudioSampleLeaseId, samples: &[f32], layout: AudioSampleLayout) -> Self {
		debug_assert_eq!(samples.len(), layout.frame_count * layout.channel_count);
		Self {
			id,
			samples: NonNull::new(samples.as_ptr().cast_mut()).expect("Validated audio samples are not empty."),
			layout,
			stream: None,
			#[cfg(test)]
			owned_samples: None,
		}
	}

	/// Leases a streamed sample whose read-ahead of `ring.frames` frames starts at `samples`.
	fn streamed(id: AudioSampleLeaseId, samples: NonNull<f32>, layout: AudioSampleLayout, ring: StreamRing) -> Self {
		Self {
			id,
			samples,
			layout,
			stream: Some(ring),
			#[cfg(test)]
			owned_samples: None,
		}
	}

	pub(crate) fn into_id(self) -> AudioSampleLeaseId {
		self.id
	}

	#[cfg(test)]
	pub(super) fn id(&self) -> AudioSampleLeaseId {
		self.id
	}

	/// Wraps test-owned mono PCM in a lease that keeps the allocation alive.
	#[cfg(test)]
	pub(crate) fn for_test(sample_rate: u32, samples: Box<[f32]>) -> Self {
		Self::for_test_with_channels(sample_rate, 1, samples)
	}

	/// Wraps test-owned interleaved PCM of `channel_count` channels in a lease that keeps the allocation alive.
	#[cfg(test)]
	pub(crate) fn for_test_with_channels(sample_rate: u32, channel_count: usize, samples: Box<[f32]>) -> Self {
		let mut lease = Self::for_benchmark(sample_rate, channel_count, &samples);
		// Moving the box keeps its heap buffer in place, so the lease pointer stays valid.
		lease.owned_samples = Some(samples);
		lease
	}

	/// Borrows fixture-owned interleaved PCM of `channel_count` channels for the external runtime benchmark.
	///
	/// The benchmark state must retain `samples` until this lease is dropped.
	pub(crate) fn for_benchmark(sample_rate: u32, channel_count: usize, samples: &[f32]) -> Self {
		assert!(sample_rate > 0);
		assert!(matches!(channel_count, 1 | 2) && !samples.is_empty() && samples.len().is_multiple_of(channel_count));
		let layout = AudioSampleLayout {
			sample_rate,
			frame_count: samples.len() / channel_count,
			channel_count,
		};
		Self::new(
			AudioSampleLeaseId {
				slot: u8::MAX,
				generation: 0,
			},
			samples,
			layout,
		)
	}

	pub(crate) const fn sample_rate(&self) -> u32 {
		self.layout.sample_rate
	}

	/// Returns how many frames the sample has, all of them, even when it streams.
	pub(crate) const fn frame_count(&self) -> usize {
		self.layout.frame_count
	}

	/// Returns how many channels each frame holds, 1 or 2.
	pub(crate) const fn channel_count(&self) -> usize {
		self.layout.channel_count
	}

	/// Returns how many frames a streamed sample decodes ahead of its playback, or `None` when every frame is resident.
	pub(crate) fn read_ahead(&self) -> Option<usize> {
		self.stream.map(|ring| ring.frames)
	}

	/// Tells the loader that a streamed sample's playback reads `position` next, so it can decode past it. Does
	/// nothing for a resident sample.
	#[allow(unsafe_code)]
	pub(crate) fn publish_position(&self, position: u64) {
		if let Some(ring) = self.stream {
			// SAFETY: The pool keeps a slot's cursors at a stable address for as long as the slot is leased.
			unsafe { ring.cursors.as_ref() }.consumed.store(position, Ordering::Release);
		}
	}

	/// Returns the frames the mixer can read now, as frames of `C` channels.
	///
	/// `C` must be [`Self::channel_count`]; the mixer picks the instantiation once per playback, so reads stay
	/// branch-free. A streamed sample's view holds the frames decoded when it was taken.
	#[allow(unsafe_code)]
	pub(crate) fn frames<const C: usize>(&self) -> SampleFrames<'_, C> {
		assert_eq!(
			C, self.layout.channel_count,
			"Audio sample frames were read with the wrong channel count."
		);
		let (region_frames, filled) = match self.stream {
			// SAFETY: The pool keeps a slot's cursors at a stable address for as long as the slot is leased.
			// The acquire pairs with the loader's release, so every frame below `filled` is written.
			Some(ring) => (ring.frames, unsafe { ring.cursors.as_ref() }.filled.load(Ordering::Acquire)),
			None => (self.layout.frame_count, u64::MAX),
		};
		SampleFrames {
			start: self.samples.cast(),
			region_frames,
			frame_count: self.layout.frame_count,
			streamed: self.stream.is_some(),
			filled,
			lease: PhantomData,
		}
	}
}

/// The `SampleFrames` struct is what the mixer reads one period of a lease through: every frame of a resident sample,
/// or the decoded part of a stream's read-ahead.
///
/// It names frames twice: by the sample's own frame index, and by stream position, frames played since the playback
/// started. A resident sample reads by frame and a streamed one by position, so the mixer passes both.
#[derive(Clone, Copy, Debug)]
pub(crate) struct SampleFrames<'a, const C: usize> {
	start: NonNull<[f32; C]>,
	/// Frames in the region: the sample's, or the read-ahead's.
	region_frames: usize,
	frame_count: usize,
	streamed: bool,
	/// One past the last decoded position, or `u64::MAX` when every frame the playback reads is there.
	filled: u64,
	lease: PhantomData<&'a AudioSampleLease>,
}

impl<'a, const C: usize> SampleFrames<'a, C> {
	/// Returns how many frames from stream position `position` on are ready to read; `u64::MAX` when all of them are.
	pub(crate) fn ready(&self, position: u64) -> u64 {
		match self.filled {
			u64::MAX => u64::MAX,
			filled => filled.saturating_sub(position),
		}
	}

	/// Returns whether the frames are a stream's read-ahead, read by [`Self::ring_frame`], instead of a whole
	/// sample, read by [`Self::resident_frame`].
	pub(crate) fn is_streamed(&self) -> bool {
		self.streamed
	}

	/// Returns `frame` of a resident sample.
	#[allow(unsafe_code)]
	#[inline]
	pub(crate) fn resident_frame(&self, frame: usize) -> [f32; C] {
		debug_assert!(!self.streamed && frame < self.frame_count);
		// SAFETY: The frame lies inside the sample's region, which is immutable while leased.
		unsafe { *self.start.as_ptr().add(frame) }
	}

	/// Returns the frame a stream plays at `position`, which must be ready.
	#[allow(unsafe_code)]
	#[inline]
	pub(crate) fn ring_frame(&self, position: u64) -> [f32; C] {
		debug_assert!(self.streamed && self.ready(position) > 0);
		let index = (position % self.region_frames as u64) as usize;
		// SAFETY: The index lies inside the read-ahead, and a ready frame is written and stays untouched until the
		// playback publishes a position past it.
		unsafe { *self.start.as_ptr().add(index) }
	}

	/// Returns up to `max` ready frames from `frame` on, played from stream position `position`, as one run that stops
	/// at the sample's last frame. A streamed run also stops where its read-ahead wraps.
	#[allow(unsafe_code)]
	pub(crate) fn run(&self, position: u64, frame: usize, max: usize) -> &'a [[f32; C]] {
		// A stream's read-ahead holds position `p` at `p % region_frames`; a resident sample holds every frame in place.
		let index = if self.streamed {
			(position % self.region_frames as u64) as usize
		} else {
			frame
		};
		let ready = usize::try_from(self.ready(position)).unwrap_or(usize::MAX);
		let length = max.min(self.frame_count - frame).min(self.region_frames - index).min(ready);
		// SAFETY: The run lies inside the region, and its frames are ready, so the loader leaves them alone until the
		// playback publishes a position past them. A resident region is immutable while leased.
		unsafe { std::slice::from_raw_parts(self.start.as_ptr().add(index), length) }
	}
}

#[allow(unsafe_code)]
// SAFETY: The immutable allocation remains pool-owned until the audio thread returns
// this lease ID, so moving the pointer between the loader and audio thread preserves validity.
unsafe impl Send for AudioSampleLease {}

/// The `AudioSampleReleaseQueue` struct returns lease IDs from one audio thread
/// to one loader thread without locks or allocation.
pub(super) struct AudioSampleReleaseQueue {
	queue: ArrayQueue<AudioSampleLeaseId>,
}

impl AudioSampleReleaseQueue {
	pub(super) fn new() -> Self {
		Self {
			queue: ArrayQueue::new(AUDIO_SAMPLE_RELEASE_CAPACITY),
		}
	}

	/// Pushes one ID from the audio thread without waiting or contending on a lock.
	pub(super) fn push(&self, id: AudioSampleLeaseId) -> bool {
		self.queue.push(id).is_ok()
	}

	/// Pops one returned ID on the loader thread.
	pub(super) fn pop(&self) -> Option<AudioSampleLeaseId> {
		self.queue.pop()
	}
}

/// The `CachedAudioSample` struct retains one arena range and its loader-owned
/// residency state.
pub(super) struct CachedAudioSample {
	pub(super) key: AudioSampleCacheKey,
	/// The sample's scalar range in [`AudioSamplePool::storage`].
	pub(super) region: Range<usize>,
	pub(super) layout: AudioSampleLayout,
	pub(super) resident_bytes: usize,
	pub(super) last_used: u64,
	pub(super) lease_count: usize,
	/// The payload a streamed sample decodes its read-ahead from; `None` for a sample decoded whole.
	pub(super) stream: Option<AudioStream>,
}

/// The `AudioSampleSlot` struct preserves generation identity while cache
/// entries are evicted and replaced.
pub(super) struct AudioSampleSlot {
	pub(super) generation: u64,
	pub(super) entry: Option<CachedAudioSample>,
}

/// The `AudioSamplePool` struct owns the global preallocated PCM arena and its
/// byte-bounded LRU cache.
pub(super) struct AudioSamplePool {
	pub(super) storage: Box<[f32]>,
	pub(super) free_scalars: RangeAllocator,
	pub(super) slots: [AudioSampleSlot; VOICE_CAPACITY],
	pub(super) byte_budget: usize,
	pub(super) streaming_threshold: usize,
	pub(super) resident_bytes: usize,
	pub(super) next_use: u64,
	/// One pair per slot, boxed so leases can point at them while the pool moves.
	cursors: Box<[StreamCursors]>,
}

impl AudioSamplePool {
	pub(super) fn new(config: AudioSamplePoolConfig) -> Self {
		let scalar_capacity = config.byte_budget() / size_of::<f32>();
		Self {
			storage: vec![0.0; scalar_capacity].into_boxed_slice(),
			free_scalars: RangeAllocator::new(scalar_capacity, AUDIO_SAMPLE_FREE_REGION_CAPACITY),
			slots: std::array::from_fn(|_| AudioSampleSlot {
				generation: 0,
				entry: None,
			}),
			byte_budget: config.byte_budget(),
			streaming_threshold: config.streaming_threshold,
			resident_bytes: 0,
			next_use: 0,
			cursors: (0..VOICE_CAPACITY).map(|_| StreamCursors::default()).collect(),
		}
	}

	/// Returns a lease for an already resident sample and refreshes its LRU age.
	pub(super) fn lease(&mut self, key: &AudioSampleCacheKey) -> Option<AudioSampleLease> {
		// Every playback of a streamed sample streams on its own, so only whole samples are shared.
		let slot_index = self.slots.iter().position(|slot| {
			slot.entry
				.as_ref()
				.is_some_and(|entry| &entry.key == key && entry.stream.is_none())
		})?;
		let last_used = self.next_use();
		let (slots, storage) = (&mut self.slots, &self.storage);
		let slot = &mut slots[slot_index];
		let entry = slot.entry.as_mut().expect("The matching audio sample slot is occupied.");
		entry.last_used = last_used;
		entry.lease_count += 1;
		let samples = &storage[entry.region.clone()];
		Some(AudioSampleLease::new(
			AudioSampleLeaseId {
				slot: u8::try_from(slot_index).expect("Audio sample slot indices fit in u8."),
				generation: slot.generation,
			},
			samples,
			entry.layout,
		))
	}

	/// Applies every returned lease before checking cache residency or capacity.
	pub(super) fn release_returned(&mut self, releases: &AudioSampleReleaseQueue) {
		while let Some(id) = releases.pop() {
			let Some(slot) = self.slots.get_mut(usize::from(id.slot)) else {
				continue;
			};
			if slot.generation != id.generation {
				continue;
			}
			let Some(entry) = &mut slot.entry else {
				continue;
			};
			entry.lease_count = entry
				.lease_count
				.checked_sub(1)
				.expect("Returned audio sample lease must belong to an active slot generation.");
			// No other playback can lease a stream's read-ahead, so it's freed as soon as its playback ends.
			if entry.lease_count == 0 && entry.stream.is_some() {
				self.evict(usize::from(id.slot));
			}
		}
	}

	/// Frees the sample in `slot_index`, which no graph holds.
	fn evict(&mut self, slot_index: usize) {
		let evicted = self.slots[slot_index]
			.entry
			.take()
			.expect("The selected audio sample slot is occupied.");
		self.resident_bytes = self.resident_bytes.saturating_sub(evicted.resident_bytes);
		self.free_scalars.give_back(evicted.region);
		self.debug_assert_free_list_bounded();
	}

	/// Evicts inactive LRU samples before a decode allocation is created.
	pub(super) fn make_room(&mut self, required_bytes: usize) -> bool {
		let required_scalars = required_bytes / size_of::<f32>();
		if required_bytes > self.byte_budget || required_scalars > self.storage.len() {
			return false;
		}

		while !self.free_scalars.fits(required_scalars, 1) || self.slots.iter().all(|slot| slot.entry.is_some()) {
			let Some((slot_index, _)) = self
				.slots
				.iter()
				.enumerate()
				.filter_map(|(index, slot)| slot.entry.as_ref().map(|entry| (index, entry)))
				.filter(|(_, entry)| entry.lease_count == 0)
				.min_by_key(|(_, entry)| entry.last_used)
			else {
				return false;
			};
			self.evict(slot_index);
		}
		true
	}

	/// Decodes a resource into one free range and adopts it into a vacant slot.
	pub(super) fn decode_and_insert(
		&mut self,
		key: AudioSampleCacheKey,
		metadata: Audio,
		layout: AudioSampleLayout,
		bytes: &[u8],
	) -> Result<AudioSampleLease, String> {
		let scalar_count = layout
			.scalar_count()
			.expect("Validated audio sample sample count must fit this platform.");
		let region = self
			.free_scalars
			.take(scalar_count, 1)
			.expect("Audio sample admission reserved one contiguous PCM region.");
		self.debug_assert_free_list_bounded();
		let decoded = decode_into(metadata, bytes, &mut self.storage[region.clone()]);
		let decoded_layout = match decoded {
			Ok(decoded_layout) => decoded_layout,
			Err(error) => {
				self.free_scalars.give_back(region);
				self.debug_assert_free_list_bounded();
				return Err(error);
			}
		};
		debug_assert_eq!(decoded_layout, layout);
		Ok(self.insert(key, layout, region))
	}

	/// Checks that the free list stayed inside its preallocated capacity, so the audio thread never allocated.
	fn debug_assert_free_list_bounded(&self) {
		debug_assert!(
			self.free_scalars.free_range_count() <= AUDIO_SAMPLE_FREE_REGION_CAPACITY,
			"The audio sample free list grew past its preallocated capacity. The most likely cause is that more PCM regions are leased than VOICE_CAPACITY slots allow."
		);
	}

	/// Adopts a decoded arena region after [`Self::make_room`] reserved capacity.
	pub(super) fn insert(
		&mut self,
		key: AudioSampleCacheKey,
		layout: AudioSampleLayout,
		region: Range<usize>,
	) -> AudioSampleLease {
		assert!(
			region.len() == layout.frame_count * layout.channel_count,
			"Audio sample pool admission requires a region of the whole sample."
		);
		let id = self.occupy(key, layout, region.clone(), None);
		AudioSampleLease::new(id, &self.storage[region], layout)
	}

	/// Adopts a streamed sample after [`Self::make_room`] reserved room for its read-ahead of `read_ahead` frames,
	/// and decodes the read-ahead, so its playback starts with every frame of it ready.
	#[allow(unsafe_code)]
	pub(super) fn insert_stream(
		&mut self,
		key: AudioSampleCacheKey,
		layout: AudioSampleLayout,
		read_ahead: usize,
		stream: AudioStream,
	) -> AudioSampleLease {
		let region = self
			.free_scalars
			.take(read_ahead * layout.channel_count, 1)
			.expect("Audio sample admission reserved one contiguous PCM region.");
		self.debug_assert_free_list_bounded();
		let id = self.occupy(key, layout, region.clone(), Some(stream));
		let slot = usize::from(id.slot);
		let cursors = &self.cursors[slot];
		// A new playback starts at position 0; a reused slot's old positions mean nothing now.
		cursors.consumed.store(0, Ordering::Relaxed);
		cursors.filled.store(0, Ordering::Relaxed);
		self.refill(slot);
		// SAFETY: The region was just taken from the arena, inside `storage`, whose heap buffer never moves.
		let samples = unsafe { NonNull::new_unchecked(self.storage.as_mut_ptr().add(region.start)) };
		let ring = StreamRing {
			cursors: NonNull::from(&self.cursors[slot]),
			frames: read_ahead,
		};
		AudioSampleLease::streamed(id, samples, layout, ring)
	}

	/// Decodes what every playing stream's read-ahead lacks, up to a read-ahead past where its playback is.
	pub(super) fn refill_streams(&mut self) {
		for slot in 0..self.slots.len() {
			if self.slots[slot].entry.as_ref().is_some_and(|entry| entry.stream.is_some()) {
				self.refill(slot);
			}
		}
	}

	/// Decodes the frames the stream in `slot` lacks and tells its playback they're ready.
	#[allow(unsafe_code)]
	fn refill(&mut self, slot: usize) {
		let consumed = self.cursors[slot].consumed.load(Ordering::Acquire);
		let base = self.storage.as_mut_ptr();
		let entry = self.slots[slot].entry.as_mut().expect("a stream's slot is occupied");
		let region = entry.region.clone();
		let stream = entry.stream.as_mut().expect("only streams refill");
		let filled = stream.fill(consumed, |scalars| {
			debug_assert!(scalars.end <= region.len());
			// SAFETY: The scalars lie inside this stream's region. The stream writes only positions its playback has
			// moved past or never reached, which the playback doesn't read until `filled` says they're ready, so no
			// one else touches them.
			unsafe { std::slice::from_raw_parts_mut(base.add(region.start + scalars.start), scalars.len()) }
		});
		// The release makes the decoded frames visible to the playback's acquire before the new position.
		self.cursors[slot].filled.store(filled, Ordering::Release);
	}

	/// Puts `key` in a vacant slot over `region` with one lease, and returns the lease's ID.
	fn occupy(
		&mut self,
		key: AudioSampleCacheKey,
		layout: AudioSampleLayout,
		region: Range<usize>,
		stream: Option<AudioStream>,
	) -> AudioSampleLeaseId {
		assert!(
			self.slots.iter().any(|slot| slot.entry.is_none()) && region.end <= self.storage.len(),
			"Audio sample pool admission requires available entry and byte capacity."
		);
		let resident_bytes = region.len() * size_of::<f32>();
		let last_used = self.next_use();
		let slot_index = self
			.slots
			.iter()
			.position(|slot| slot.entry.is_none())
			.expect("Audio sample admission reserved one vacant slot.");
		let slot = &mut self.slots[slot_index];
		slot.generation = slot.generation.wrapping_add(1);
		slot.entry = Some(CachedAudioSample {
			key,
			region,
			layout,
			resident_bytes,
			last_used,
			lease_count: 1,
			stream,
		});
		self.resident_bytes += resident_bytes;
		AudioSampleLeaseId {
			slot: u8::try_from(slot_index).expect("Audio sample slot indices fit in u8."),
			generation: slot.generation,
		}
	}

	pub(super) fn next_use(&mut self) -> u64 {
		let use_stamp = self.next_use;
		self.next_use = self.next_use.wrapping_add(1);
		use_stamp
	}
}
