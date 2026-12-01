//! Audio sample loading facade.

#![cfg_attr(
	test,
	expect(
		clippy::disallowed_types,
		reason = "Not given one owner yet; see \"Give the remaining shared state one owner\" in todo.md"
	)
)]

mod sample_loading;
mod sample_pool;
mod sample_stream;

pub(crate) use sample_loading::{AudioLoadSource, AudioSampleLoader};
use sample_pool::*;
pub(crate) use sample_pool::{AUDIO_SAMPLE_RELEASE_CAPACITY, AudioSampleLease, AudioSampleLeaseId, STREAM_PAGES};
pub use sample_pool::{AudioSamplePoolConfig, DEFAULT_AUDIO_SAMPLE_POOL_BYTE_BUDGET};

/// The `TestStream` struct streams a test sample through a pool of its own, so mixer tests can play a stream and
/// decide when its loader catches up.
#[cfg(test)]
pub(crate) struct TestStream {
	pool: AudioSamplePool,
}

#[cfg(test)]
impl TestStream {
	/// Streams mono 16-bit `samples` at 48 kHz through a read-ahead of `read_ahead` frames, and returns the playback's
	/// lease, whose read-ahead is decoded.
	pub(crate) fn new(samples: &[i16], read_ahead: usize, looping: bool) -> (Self, AudioSampleLease) {
		use resource_management::{resource::ResourceReaderBacking, resources::audio::Audio, types::BitDepths};

		let metadata = Audio {
			bit_depth: BitDepths::Sixteen,
			channel_count: 1,
			sample_rate: 48_000,
			sample_count: u32::try_from(samples.len()).unwrap(),
		};
		let payload: Box<[u8]> = samples.iter().flat_map(|sample| sample.to_le_bytes()).collect();
		let stream =
			sample_stream::AudioStream::new(ResourceReaderBacking::Buffer(payload), metadata, looping, read_ahead).unwrap();
		let mut pool = AudioSamplePool::new(AudioSamplePoolConfig::default());
		assert!(pool.make_room(read_ahead * size_of::<f32>()));
		let layout = AudioSampleLayout::new(metadata).unwrap();
		let lease = pool.insert_stream(
			AudioSampleCacheKey::new("stream.wav", 0, metadata),
			layout,
			read_ahead,
			stream,
		);
		(Self { pool }, lease)
	}

	/// Decodes what the stream lacks after where its playback last said it is, as the loader does on a refill.
	pub(crate) fn refill(&mut self) {
		self.pool.refill_streams();
	}
}

#[cfg(test)]
mod tests {
	use std::{num::NonZeroUsize, sync::Arc};

	use resource_management::{resources::audio::Audio, types::BitDepths};

	use super::sample_loading::{AudioLoadCompletion, AudioLoadSource, AudioLoaderCommand, AudioSampleLoaderClient};
	use super::{
		AUDIO_SAMPLE_RELEASE_CAPACITY, AudioSampleCacheKey, AudioSampleLayout, AudioSampleLease,
		AudioSampleLeaseId, AudioSamplePool, AudioSamplePoolConfig, AudioSampleReleaseQueue, decode_into,
	};
	use crate::{
		audio::graph::{
			AudioGraphRenderPlan, AudioProcessor, PlaybackRate, PreparedAudioGraphRenderPlan, SamplePlaybackMode,
			fns::{gain, r#loop, sample},
		},
		audio::voice::Voice,
	};

	fn prepared_plan(
		playback_mode: SamplePlaybackMode,
		processors: impl IntoIterator<Item = AudioProcessor>,
	) -> PreparedAudioGraphRenderPlan {
		AudioGraphRenderPlan {
			playback_mode,
			playback_rate: PlaybackRate::UNITY,
			processors: processors.into_iter().collect(),
			muted: false,
			muted_drain_latency: 0,
		}
		.prepare(1)
	}

	fn compiled(graph: crate::audio::graph::AudioGraph) -> AudioLoadSource {
		AudioLoadSource::Compiled(Box::new(graph.compile().expect("a valid test graph")))
	}

	fn metadata(bit_depth: BitDepths, channel_count: u16, sample_count: u32) -> Audio {
		Audio {
			bit_depth,
			channel_count,
			sample_rate: 48_000,
			sample_count,
		}
	}

	fn lease(samples: impl Into<Box<[f32]>>) -> AudioSampleLease {
		AudioSampleLease::for_test(48_000, samples.into())
	}

	fn pool(byte_budget: usize) -> AudioSamplePool {
		AudioSamplePool::new(AudioSamplePoolConfig::new(
			NonZeroUsize::new(byte_budget).expect("test pool budget must be non-zero"),
		))
	}

	fn cache_key(resource_id: &str, payload_hash: u64, sample_count: u32) -> AudioSampleCacheKey {
		AudioSampleCacheKey::new(resource_id, payload_hash, metadata(BitDepths::Sixteen, 1, sample_count))
	}

	fn decode(metadata: Audio, bytes: &[u8]) -> Result<Box<[f32]>, String> {
		let layout = AudioSampleLayout::new(metadata)?;
		let mut samples = vec![0.0; layout.scalar_count()?].into_boxed_slice();
		decode_into(metadata, bytes, &mut samples)?;
		Ok(samples)
	}

	fn insert_normalized(
		pool: &mut AudioSamplePool,
		resource_id: &str,
		payload_hash: u64,
		samples: &[f32],
	) -> AudioSampleLease {
		let layout = AudioSampleLayout {
			sample_rate: 48_000,
			frame_count: samples.len(),
			channel_count: 1,
		};
		let resident_bytes = layout.decoded_byte_count().unwrap();

		assert!(pool.make_room(resident_bytes));
		let region = pool.free_scalars.take(samples.len(), 1).expect("test arena region");
		pool.storage[region.clone()].copy_from_slice(samples);
		pool.insert(
			cache_key(resource_id, payload_hash, u32::try_from(samples.len()).unwrap()),
			layout,
			region,
		)
	}

	fn release(pool: &mut AudioSamplePool, queue: &AudioSampleReleaseQueue, lease: AudioSampleLease) {
		assert!(queue.push(lease.into_id()));
		pool.release_returned(queue);
	}

	/// The decoded value of 16-bit `sample`.
	fn normalized(sample: i16) -> f32 {
		f32::from(sample) / 32_768.0
	}

	/// Returns `count` mono 16-bit frames whose value names their frame.
	fn counting(count: i16) -> Vec<i16> {
		(0..count).map(|frame| frame * 100).collect()
	}

	#[test]
	fn a_stream_decodes_its_read_ahead_then_refills_up_to_one_read_ahead_past_its_playback() {
		let (mut stream, lease) = super::TestStream::new(&counting(10), 4, false);

		// The playback starts with its whole read-ahead decoded.
		assert_eq!(lease.frames::<1>().ready(0), 4);
		assert_eq!(
			lease.frames::<1>().run(0, 0, 10),
			&[0, 100, 200, 300].map(|sample| [normalized(sample)])
		);

		lease.publish_position(3);
		stream.refill();
		let frames = lease.frames::<1>();

		assert_eq!(frames.ready(3), 4);
		// Position 3 sits at the read-ahead's end, so the next run wraps to its start.
		assert_eq!(frames.run(3, 3, 10), &[[normalized(300)]]);
		assert_eq!(frames.run(4, 4, 10), &[400, 500, 600].map(|sample| [normalized(sample)]));

		lease.publish_position(7);
		stream.refill();
		let frames = lease.frames::<1>();

		// Every frame a one-shot plays is decoded, through its last one.
		assert_eq!(frames.ready(7), u64::MAX);
		assert_eq!(frames.run(8, 8, 10), &[800, 900].map(|sample| [normalized(sample)]));
	}

	#[test]
	fn a_looping_stream_decodes_past_its_end_from_its_first_frame() {
		let samples = counting(6);
		let (mut stream, lease) = super::TestStream::new(&samples, 4, true);

		for position in 0..20_u64 {
			let frame = (position % 6) as usize;
			assert_eq!(
				lease.frames::<1>().ring_frame(position),
				[normalized(samples[frame])],
				"{position}"
			);
			lease.publish_position(position + 1);
			stream.refill();
		}
	}

	#[test]
	fn an_ended_stream_frees_its_read_ahead_and_is_never_shared() {
		let mut pool = pool(64);
		let releases = AudioSampleReleaseQueue::new();
		let metadata = metadata(BitDepths::Sixteen, 1, 8);
		let payload = resource_management::resource::ResourceReaderBacking::Buffer(vec![0; 16].into_boxed_slice());
		let stream = super::sample_stream::AudioStream::new(payload, metadata, true, 4).unwrap();
		let key = AudioSampleCacheKey::new("stream.wav", 0, metadata);
		assert!(pool.make_room(16));
		let lease = pool.insert_stream(key.clone(), AudioSampleLayout::new(metadata).unwrap(), 4, stream);

		// Another playback of the same sample streams on its own.
		assert!(pool.lease(&key).is_none());
		assert_eq!(pool.resident_bytes, 16);

		release(&mut pool, &releases, lease);

		assert_eq!(pool.resident_bytes, 0);
		assert!(pool.make_room(64));
	}

	fn loader_client(
		commands: kanal::Sender<AudioLoaderCommand>,
		completions: kanal::Receiver<AudioLoadCompletion>,
	) -> AudioSampleLoaderClient {
		AudioSampleLoaderClient::new(commands, completions, Arc::new(AudioSampleReleaseQueue::new()))
	}

	#[test]
	fn decoder_normalizes_supported_little_endian_pcm_depths_of_exact_payloads() {
		let eight = decode(metadata(BitDepths::Eight, 1, 3), &[0, 128, 255]).expect("expected test value");

		assert_eq!(&*eight, &[-1.0, 0.0, 127.0 / 128.0]);

		let mut sixteen_bytes = Vec::new();
		for sample in [i16::MIN, 0, i16::MAX] {
			sixteen_bytes.extend_from_slice(&sample.to_le_bytes());
		}
		let sixteen = decode(metadata(BitDepths::Sixteen, 1, 3), &sixteen_bytes).expect("expected test value");

		assert_eq!(sixteen[0], -1.0);
		assert_eq!(sixteen[1], 0.0);
		assert!((sixteen[2] - i16::MAX as f32 / 32_768.0).abs() < f32::EPSILON);

		let twenty_four_bytes = [0x00, 0x00, 0x80, 0x00, 0x00, 0x00, 0xff, 0xff, 0x7f];
		let twenty_four = decode(metadata(BitDepths::TwentyFour, 1, 3), &twenty_four_bytes).expect("expected test value");

		assert_eq!(twenty_four[0], -1.0);
		assert_eq!(twenty_four[1], 0.0);
		assert!((twenty_four[2] - 8_388_607.0 / 8_388_608.0).abs() < f32::EPSILON);

		let mut thirty_two_bytes = Vec::new();
		for sample in [i32::MIN, 0, i32::MAX] {
			thirty_two_bytes.extend_from_slice(&sample.to_le_bytes());
		}
		let thirty_two = decode(metadata(BitDepths::ThirtyTwo, 1, 3), &thirty_two_bytes).expect("expected test value");

		assert_eq!(thirty_two[0], -1.0);
		assert_eq!(thirty_two[1], 0.0);
		assert!(thirty_two[2] > 0.99);

		// The payload must hold exactly every interleaved sample of a supported channel count.
		let error = decode(metadata(BitDepths::Sixteen, 2, 2), &[0; 6]).unwrap_err();

		assert!(error.contains("requires 8"));
		assert!(decode(metadata(BitDepths::Sixteen, 0, 2), &[]).is_err());
		assert!(decode(metadata(BitDepths::Sixteen, 3, 2), &[0; 12]).is_err());
	}

	#[test]
	fn stereo_sources_stay_interleaved_and_take_twice_the_bytes() {
		let metadata = metadata(BitDepths::Sixteen, 2, 2);
		let layout = AudioSampleLayout::new(metadata).unwrap();
		let mut samples = [0.0; 4];
		let bytes: Vec<u8> = [16_384_i16, -16_384, 16_384, 8_192]
			.iter()
			.flat_map(|sample| sample.to_le_bytes())
			.collect();

		assert_eq!((layout.frame_count, layout.channel_count), (2, 2));
		assert_eq!(layout.decoded_byte_count(), Ok(16));
		assert_eq!(decode_into(metadata, &bytes, &mut samples), Ok(layout));
		assert_eq!(samples, [0.5, -0.5, 0.5, 0.25]);

		let lease = AudioSampleLease::for_test_with_channels(48_000, 2, samples.into());

		assert_eq!(lease.frames::<2>().run(0, 0, usize::MAX), &[[0.5, -0.5], [0.5, 0.25]]);
	}

	#[test]
	fn pool_keeps_leased_samples_resident_and_evicts_them_after_release() {
		let mut pool = pool(8);
		let releases = AudioSampleReleaseQueue::new();
		let active = insert_normalized(&mut pool, "active.wav", 1, &[0.0, 1.0]);
		let second = pool
			.lease(&cache_key("active.wav", 1, 2))
			.expect("active sample should support another lease");

		assert!(!pool.make_room(4));
		assert_eq!(pool.resident_bytes, 8);
		assert_eq!(active.frames::<1>().resident_frame(1), [1.0]);
		assert_eq!(second.frames::<1>().resident_frame(1), [1.0]);

		let active_id = active.id();
		drop(active);

		assert!(!pool.make_room(4));
		assert!(releases.push(active_id));
		pool.release_returned(&releases);

		assert!(!pool.make_room(4));
		release(&mut pool, &releases, second);

		assert!(pool.make_room(4));
		let replacement = insert_normalized(&mut pool, "replacement.wav", 2, &[0.5]);

		assert_eq!(replacement.frames::<1>().resident_frame(0), [0.5]);
		assert_eq!(pool.resident_bytes, 4);
		assert!(pool.lease(&cache_key("active.wav", 1, 2)).is_none());
		assert!(pool.resident_bytes <= pool.byte_budget);
	}

	#[test]
	fn pool_evicts_the_inactive_least_recently_used_sample() {
		let mut pool = pool(8);
		let releases = AudioSampleReleaseQueue::new();
		let old = insert_normalized(&mut pool, "old.wav", 1, &[0.0]);
		release(&mut pool, &releases, old);
		let recent = insert_normalized(&mut pool, "recent.wav", 2, &[1.0]);
		release(&mut pool, &releases, recent);
		let old = pool
			.lease(&cache_key("old.wav", 1, 1))
			.expect("old sample should be resident");
		release(&mut pool, &releases, old);

		assert!(pool.make_room(4));
		let new = insert_normalized(&mut pool, "new.wav", 3, &[2.0]);
		release(&mut pool, &releases, new);

		assert!(pool.lease(&cache_key("old.wav", 1, 1)).is_some());
		assert!(pool.lease(&cache_key("recent.wav", 2, 1)).is_none());
		assert!(pool.lease(&cache_key("new.wav", 3, 1)).is_some());
		assert_eq!(pool.resident_bytes, 8);
	}

	#[test]
	fn stale_release_id_cannot_unpin_a_reused_slot_generation() {
		let mut pool = pool(4);
		let releases = AudioSampleReleaseQueue::new();
		let first = insert_normalized(&mut pool, "first.wav", 1, &[0.0]);
		let stale_id = first.id();
		release(&mut pool, &releases, first);

		assert!(pool.make_room(4));

		let second = insert_normalized(&mut pool, "second.wav", 2, &[1.0]);

		assert_eq!(second.id().slot, stale_id.slot);
		assert_ne!(second.id().generation, stale_id.generation);
		assert!(releases.push(stale_id));
		pool.release_returned(&releases);

		assert!(!pool.make_room(4));

		release(&mut pool, &releases, second);

		assert!(pool.make_room(4));
	}

	#[test]
	fn release_queue_is_bounded_fifo_and_reuses_wrapped_slots() {
		let queue = AudioSampleReleaseQueue::new();
		for slot in 0..AUDIO_SAMPLE_RELEASE_CAPACITY {
			assert!(queue.push(AudioSampleLeaseId {
				slot: u8::try_from(slot % crate::audio::voice::VOICE_CAPACITY).unwrap(),
				generation: slot as u64,
			}));
		}

		assert!(!queue.push(AudioSampleLeaseId {
			slot: 0,
			generation: 999
		}));

		for generation in 0..AUDIO_SAMPLE_RELEASE_CAPACITY / 2 {
			assert_eq!(queue.pop().expect("queued release").generation, generation as u64);
		}
		for generation in AUDIO_SAMPLE_RELEASE_CAPACITY..AUDIO_SAMPLE_RELEASE_CAPACITY + 16 {
			assert!(queue.push(AudioSampleLeaseId {
				slot: 0,
				generation: generation as u64,
			}));
		}
		for generation in AUDIO_SAMPLE_RELEASE_CAPACITY / 2..AUDIO_SAMPLE_RELEASE_CAPACITY + 16 {
			assert_eq!(queue.pop().expect("queued release").generation, generation as u64);
		}

		assert!(queue.pop().is_none());
	}

	#[test]
	fn replaced_voices_reject_stale_completions() {
		let (commands, _command_receiver) = kanal::bounded_async(4);
		let (completion_sender, completions) = kanal::bounded_async(4);
		let completion_sender = completion_sender.to_sync();
		let mut client = loader_client(commands.to_sync(), completions.to_sync());
		// The router replaces a playback in the same slot with the next generation.
		let first = Voice::new(0, 1);
		let second = Voice::new(0, 2);

		client.queue(first, compiled(r#loop(sample("first.wav"))));
		client.queue(second, compiled(gain(sample("second.wav"), 0.25)));

		completion_sender
			.send(AudioLoadCompletion::Ready {
				voice: first,
				sample: lease([0.0]),
				render_plan: prepared_plan(SamplePlaybackMode::Loop, []),
			})
			.expect("expected test value");

		let mut created = Vec::new();
		client.update(|voice, _, plan| {
			created.push((voice, plan.playback_mode, plan.output_gain));
		});

		assert!(created.is_empty());
		assert_eq!(client.pending.len(), 1);
		assert_eq!(client.lease_release_epoch, 1);

		completion_sender
			.send(AudioLoadCompletion::Ready {
				voice: second,
				sample: lease([0.0]),
				render_plan: prepared_plan(SamplePlaybackMode::Once, [AudioProcessor::Gain(0.25)]),
			})
			.expect("expected test value");
		client.update(|voice, _, plan| {
			created.push((voice, plan.playback_mode, plan.output_gain));
		});

		assert_eq!(created, [(second, SamplePlaybackMode::Once, 0.25)]);
		assert!(client.pending.is_empty());
	}

	#[test]
	fn deleted_graph_rejects_a_completion_that_was_already_in_flight() {
		let (commands, _command_receiver) = kanal::bounded_async(4);
		let (completion_sender, completions) = kanal::bounded_async(4);
		let completion_sender = completion_sender.to_sync();
		let mut client = loader_client(commands.to_sync(), completions.to_sync());
		let handle = Voice::new(0, 0);

		client.queue(handle, compiled(sample("deleted.wav")));
		client.remove(handle);
		completion_sender
			.send(AudioLoadCompletion::Ready {
				voice: handle,
				sample: lease([0.0]),
				render_plan: prepared_plan(SamplePlaybackMode::Once, []),
			})
			.expect("expected test value");

		let mut created = false;
		client.update(|_, _, _| created = true);

		assert!(!created);
		assert_eq!(client.lease_release_epoch, 1);
	}

	#[test]
	fn capacity_wait_retries_after_a_lease_release() {
		let (commands, command_receiver) = kanal::bounded_async(4);
		let command_receiver = command_receiver.to_sync();
		let (completion_sender, completions) = kanal::bounded_async(4);
		let mut client = loader_client(commands.to_sync(), completions.to_sync());
		let handle = Voice::new(0, 0);

		client.queue(handle, compiled(r#loop(sample("replacement.wav"))));

		client.submit_requests();
		let Some(AudioLoaderCommand::Load(request)) = command_receiver.try_recv().expect("expected test value") else {
			panic!("expected submitted audio load");
		};
		completion_sender
			.to_sync()
			.send(AudioLoadCompletion::WaitingForCapacity { request })
			.expect("expected test value");
		client.update(|_, _, _| panic!("capacity-blocked load must not create a graph"));

		assert!(client.pending[0].waiting_for_capacity);
		assert!(client.return_lease(lease([0.0]).id()));
		client.submit_requests();

		assert!(matches!(
			command_receiver.try_recv().expect("expected test value"),
			Some(AudioLoaderCommand::Load(request)) if request.voice == handle
		));
		assert!(!client.pending[0].waiting_for_capacity);
	}

	#[test]
	fn lease_release_racing_with_capacity_completion_retries_without_another_release() {
		let (commands, command_receiver) = kanal::bounded_async(4);
		let command_receiver = command_receiver.to_sync();
		let (completion_sender, completions) = kanal::bounded_async(4);
		let mut client = loader_client(commands.to_sync(), completions.to_sync());
		let handle = Voice::new(0, 0);

		client.queue(handle, compiled(sample("racing.wav")));
		client.submit_requests();
		let Some(AudioLoaderCommand::Load(request)) = command_receiver.try_recv().expect("expected test value") else {
			panic!("expected submitted audio load");
		};

		assert!(client.return_lease(lease([0.0]).id()));
		completion_sender
			.to_sync()
			.send(AudioLoadCompletion::WaitingForCapacity { request })
			.expect("expected test value");
		client.update(|_, _, _| panic!("capacity-blocked load must not create a graph"));

		assert!(!client.pending[0].waiting_for_capacity);

		client.submit_requests();

		assert!(matches!(
			command_receiver.try_recv().expect("expected test value"),
			Some(AudioLoaderCommand::Load(request)) if request.voice == handle
		));
	}
}
