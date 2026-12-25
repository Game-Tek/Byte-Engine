//! Async sample loading and audio-thread completion delivery.

#![expect(
	clippy::disallowed_types,
	reason = "Not given one owner yet; see \"Give the remaining shared state one owner\" in todo.md"
)]

use std::{borrow::Cow, collections::HashMap, sync::Arc};

use resource_management::{
	Reference,
	resource::{ReadTargets, ReadTargetsMut, resource_manager::ResourceManager},
	resources::{
		audio::Audio,
		audio::audio_graph::{AudioGraph as BakedAudioGraph, AudioGraphNode},
	},
};

use super::{sample_stream::AudioStream, *};
use crate::{
	audio::{
		graph::{AudioGraph, CompiledAudioGraph, PreparedAudioGraphRenderPlan, SamplePlaybackMode},
		voice::{VOICE_CAPACITY, Voice},
	},
	core::{EntityHandle, execution::async_runtime},
};

#[derive(Debug)]
/// The `AudioLoadRequest` struct is one graph the audio worker asks the loader for, named by the voice that plays
/// it.
pub(super) struct AudioLoadRequest {
	pub(super) voice: Voice,
	pub(super) source: AudioLoadSource,
}

/// The `AudioLoaderCommand` enum is what the audio worker asks of the loader: a graph to load, or a refill of every
/// streamed sample's read-ahead once a playback has moved past part of it.
#[derive(Debug)]
pub(super) enum AudioLoaderCommand {
	Load(AudioLoadRequest),
	Refill,
}

/// The `AudioLoadSource` enum is what the audio worker asks the loader to play: a graph compiled where it was
/// published, boxed so commands that carry it stay small, or the ID of a baked graph that the loader selects a path
/// of.
#[derive(Debug)]
pub(crate) enum AudioLoadSource {
	Compiled(Box<CompiledAudioGraph>),
	Asset(Cow<'static, str>),
}

/// Carries a completed load back to the audio worker without exposing the
/// borrowed resource backing used during conversion.
pub(super) enum AudioLoadCompletion {
	Ready {
		voice: Voice,
		sample: AudioSampleLease,
		render_plan: PreparedAudioGraphRenderPlan,
	},
	WaitingForCapacity {
		request: AudioLoadRequest,
	},
	Failed {
		voice: Voice,
	},
}

/// The `PendingAudioGraph` struct retains a render plan and an unsent request
/// while the real-time channel is busy.
pub(super) struct PendingAudioGraph {
	pub(super) voice: Voice,
	/// The load to send, always [`AudioLoaderCommand::Load`] while it's unsent.
	request: Option<AudioLoaderCommand>,
	pub(super) waiting_for_capacity: bool,
	pub(super) submitted_release_epoch: u64,
}

/// The `AudioSampleLoaderClient` struct bridges the voices the audio worker starts to
/// the async loader without waiting for Kanal lock or queue capacity.
pub(crate) struct AudioSampleLoaderClient {
	commands: kanal::Sender<AudioLoaderCommand>,
	/// A refill a stream asked for that isn't sent yet; it waits for room in the channel like a load.
	refill: Option<AudioLoaderCommand>,
	completions: kanal::Receiver<AudioLoadCompletion>,
	releases: Arc<AudioSampleReleaseQueue>,
	pending_releases: Vec<AudioSampleLeaseId>,
	pub(super) pending: Vec<PendingAudioGraph>,
	/// Voices whose graph could not load since the last [`Self::drain_failed`], at most one per pending graph.
	failed: Vec<Voice>,
	pub(super) lease_release_epoch: u64,
	commands_closed: bool,
	completions_closed: bool,
}

impl AudioSampleLoaderClient {
	pub(super) fn new(
		commands: kanal::Sender<AudioLoaderCommand>,
		completions: kanal::Receiver<AudioLoadCompletion>,
		releases: Arc<AudioSampleReleaseQueue>,
	) -> Self {
		Self {
			commands,
			refill: None,
			completions,
			releases,
			pending_releases: Vec::with_capacity(AUDIO_SAMPLE_RELEASE_CAPACITY),
			pending: Vec::with_capacity(VOICE_CAPACITY),
			failed: Vec::with_capacity(VOICE_CAPACITY),
			lease_release_epoch: 0,
			commands_closed: false,
			completions_closed: false,
		}
	}

	/// Queues the graph of `voice` without allocating new audio-thread container storage.
	pub(crate) fn queue(&mut self, voice: Voice, source: AudioLoadSource) {
		self.remove(voice);
		// The router keeps at most this many voices live, and a voice is pending or playing, never both.
		assert!(
			self.pending.len() < VOICE_CAPACITY,
			"Pending audio graphs stay within the voice capacity the router enforces."
		);
		self.pending.push(PendingAudioGraph {
			voice,
			waiting_for_capacity: false,
			submitted_release_epoch: self.lease_release_epoch,
			request: Some(AudioLoaderCommand::Load(AudioLoadRequest { voice, source })),
		});
	}

	/// Asks the loader to refill every streamed sample's read-ahead, once a playback has moved past part of one. Asks
	/// made before the loader receives the refill are served by it.
	pub(crate) fn request_refill(&mut self) {
		self.refill = Some(AudioLoaderCommand::Refill);
	}

	/// Removes the pending graph in `voice`'s slot. A completion already in flight is rejected by its voice when it
	/// arrives.
	pub(crate) fn remove(&mut self, voice: Voice) {
		if let Some(index) = self.pending.iter().position(|graph| graph.voice.index == voice.index) {
			self.pending.swap_remove(index);
		}
	}

	/// Returns one lease ID without waiting for the loader thread.
	pub(crate) fn return_lease(&mut self, id: AudioSampleLeaseId) -> bool {
		if !self.releases.push(id) {
			return false;
		}
		self.mark_lease_released();
		true
	}

	fn mark_lease_released(&mut self) {
		self.lease_release_epoch = self.lease_release_epoch.wrapping_add(1);
		for graph in &mut self.pending {
			graph.waiting_for_capacity = false;
		}
	}

	/// Retains a stale completion release if the return ring is temporarily full.
	fn return_or_defer_lease(&mut self, id: AudioSampleLeaseId) {
		if self.return_lease(id) {
			return;
		}
		if self.pending_releases.len() < AUDIO_SAMPLE_RELEASE_CAPACITY {
			self.pending_releases.push(id);
		} else {
			log::error!(
				"Audio sample lease could not be returned. The most likely cause is duplicate lease release traffic exceeding the bounded return path."
			);
		}
	}

	fn flush_pending_releases(&mut self) {
		while let Some(id) = self.pending_releases.last().copied() {
			if !self.releases.push(id) {
				break;
			}
			self.pending_releases.pop();
			self.mark_lease_released();
		}
	}

	/// Submits waiting requests and adopts ready samples at a hardware-period
	/// boundary. The callback runs only for a still-pending voice; graphs that could not load wait in
	/// [`Self::drain_failed`].
	pub(crate) fn update(&mut self, mut create_graph: impl FnMut(Voice, AudioSampleLease, PreparedAudioGraphRenderPlan)) {
		self.flush_pending_releases();
		self.submit_requests();

		if self.completions_closed {
			return;
		}
		loop {
			match self.completions.try_recv_realtime() {
				Ok(Some(completion)) => self.process_completion(completion, &mut create_graph),
				Ok(None) => break,
				Err(_) => {
					self.completions_closed = true;
					break;
				}
			}
		}
	}

	/// Calls `report` with every voice whose graph could not load since the last call.
	pub(crate) fn drain_failed(&mut self, report: impl FnMut(Voice)) {
		self.failed.drain(..).for_each(report);
	}

	pub(super) fn submit_requests(&mut self) {
		if self.commands_closed {
			return;
		}

		// A playing stream runs out sooner than a waiting load would, so the refill goes first.
		if self.refill.is_some() && self.commands.try_send_option_realtime(&mut self.refill).is_err() {
			self.commands_closed = true;
			return;
		}
		for graph in &mut self.pending {
			if graph.waiting_for_capacity || graph.request.is_none() {
				continue;
			}
			graph.submitted_release_epoch = self.lease_release_epoch;
			// Kanal does not wait for its channel mutex or queue capacity here.
			// A successful send can still wake the application executor, so this
			// is a soft real-time boundary rather than a hard real-time guarantee.
			match self.commands.try_send_option_realtime(&mut graph.request) {
				Ok(true) | Ok(false) => {}
				Err(_) => {
					self.commands_closed = true;
					break;
				}
			}
		}
	}

	fn process_completion(
		&mut self,
		completion: AudioLoadCompletion,
		create_graph: &mut impl FnMut(Voice, AudioSampleLease, PreparedAudioGraphRenderPlan),
	) {
		let voice = match &completion {
			AudioLoadCompletion::Ready { voice, .. } | AudioLoadCompletion::Failed { voice } => *voice,
			AudioLoadCompletion::WaitingForCapacity { request } => request.voice,
		};
		let Some(index) = self.pending.iter().position(|graph| graph.voice == voice) else {
			if let AudioLoadCompletion::Ready { sample, .. } = completion {
				self.return_or_defer_lease(sample.into_id());
			}
			return;
		};

		match completion {
			AudioLoadCompletion::WaitingForCapacity { request } => {
				let graph = &mut self.pending[index];
				graph.request = Some(AudioLoaderCommand::Load(request));
				// A lease can be released after the loader checks capacity but before
				// this completion arrives. Retry immediately when that race occurred.
				graph.waiting_for_capacity = graph.submitted_release_epoch == self.lease_release_epoch;
			}
			AudioLoadCompletion::Ready { sample, render_plan, .. } => {
				self.pending.swap_remove(index);
				create_graph(voice, sample, render_plan);
			}
			AudioLoadCompletion::Failed { .. } => {
				self.pending.swap_remove(index);
				self.failed.push(voice);
			}
		}
	}
}

/// The `AudioSampleLoader` struct owns the global sample pool and converts baked
/// PCM into leases that can safely cross to the audio worker.
pub(crate) struct AudioSampleLoader {
	resource_manager: EntityHandle<ResourceManager>,
	commands: kanal::AsyncReceiver<AudioLoaderCommand>,
	completions: kanal::AsyncSender<AudioLoadCompletion>,
	releases: Arc<AudioSampleReleaseQueue>,
	pool: AudioSamplePool,
	/// Remembers the resolved pool key of each played resource so repeat
	/// playback can lease resident PCM without reopening the resource.
	/// The pool stays authoritative; a stale key only causes a miss.
	resident_keys: HashMap<String, AudioSampleCacheKey>,
	/// The expanded graph of each spawned asset ID. Keeping it keeps its
	/// selector state, so every spawn of the ID advances the same selectors.
	graphs: HashMap<String, AudioGraph>,
	resource_updates: resource_management::resource::resource_manager::ResourceUpdateListener,
}

enum AudioSamplePoolLoad {
	Ready(AudioSampleLease),
	WaitingForCapacity,
}

impl AudioSampleLoader {
	/// Creates the bounded real-time client and its application-runtime worker.
	pub(crate) fn new(
		resource_manager: EntityHandle<ResourceManager>,
		pool_config: AudioSamplePoolConfig,
	) -> (AudioSampleLoaderClient, Self) {
		let (commands, command_receiver) = kanal::bounded_async(VOICE_CAPACITY);
		let (completion_sender, completions) = kanal::bounded_async(VOICE_CAPACITY);
		let releases = Arc::new(AudioSampleReleaseQueue::new());

		(
			AudioSampleLoaderClient::new(commands.to_sync(), completions.to_sync(), Arc::clone(&releases)),
			Self {
				resource_updates: resource_manager.resource_updates(),
				resident_keys: HashMap::new(),
				graphs: HashMap::new(),
				resource_manager,
				commands: command_receiver,
				completions: completion_sender,
				releases,
				pool: AudioSamplePool::new(pool_config),
			},
		)
	}

	/// Handles resource requests and stream refills until the audio worker closes its channel.
	pub(crate) async fn run(mut self) {
		while let Ok(command) = self.commands.recv().await {
			match command {
				AudioLoaderCommand::Load(request) => {
					let completion = self.complete(request).await;
					if self.completions.send(completion).await.is_err() {
						break;
					}
				}
				AudioLoaderCommand::Refill => {
					// Ended streams free their read-ahead first, so only playing ones decode.
					self.pool.release_returned(&self.releases);
					self.pool.refill_streams();
				}
			}
			async_runtime::yield_now().await;
		}
	}

	/// Selects the path of an asset request, then leases the selected sample.
	///
	/// A request that waits for pool capacity comes back already compiled, so
	/// retrying it doesn't advance the asset's selectors again.
	async fn complete(&mut self, request: AudioLoadRequest) -> AudioLoadCompletion {
		let AudioLoadRequest { voice, source } = request;

		// Rebaked assets must resolve again so their new payload hash is seen.
		while let Some(update) = self.resource_updates.read() {
			self.resident_keys.remove(update.id());
			// An expanded graph holds copies of the graphs it nests, so any rebake may have changed it.
			self.graphs.clear();
		}

		let graph = match source {
			AudioLoadSource::Compiled(graph) => graph,
			AudioLoadSource::Asset(id) => match self.select(&id).await {
				Ok(graph) => Box::new(graph),
				Err(cause) => {
					log::error!(
						"Audio graph '{id}' was not played. {cause} See {}.",
						crate::online_docs_url("reference/audio#audio-graph-files")
					);
					return AudioLoadCompletion::Failed { voice };
				}
			},
		};

		let looping = graph.plan.playback_mode == SamplePlaybackMode::Loop;
		match self.load(&graph.resource_id, looping).await {
			Ok(AudioSamplePoolLoad::Ready(sample)) => AudioLoadCompletion::Ready {
				voice,
				render_plan: (*graph).into_parts().1.prepare(sample.channel_count()),
				sample,
			},
			Ok(AudioSamplePoolLoad::WaitingForCapacity) => AudioLoadCompletion::WaitingForCapacity {
				request: AudioLoadRequest {
					voice,
					source: AudioLoadSource::Compiled(graph),
				},
			},
			Err(error) => {
				log::error!(
					"Failed to load audio sample '{}'. The resource could not be prepared for playback: {}",
					graph.resource_id,
					error
				);
				AudioLoadCompletion::Failed { voice }
			}
		}
	}

	/// Compiles the next selection of the baked graph `id`, loading and
	/// expanding it on its first spawn.
	async fn select(&mut self, id: &str) -> Result<CompiledAudioGraph, String> {
		if !self.graphs.contains_key(id) {
			let baked = request_graphs(&self.resource_manager, id).await?;
			let graph = AudioGraph::expand(id, |id| baked.get(id))?;
			self.graphs.insert(id.to_string(), graph);
		}
		let graph = self.graphs.get_mut(id).expect("the graph was just kept");
		graph.select().map_err(|error| {
			format!("The most likely cause is that its nested graphs expand into an invalid graph: {error} Change the files so the expanded graph follows the audio graph rules.")
		})
	}

	/// Loads and converts one resource while its borrowed backing remains local
	/// to this async task, or starts streaming it when it's too large to decode whole. `looping` says whether the
	/// playback plays it over and over, which a stream decodes past its end.
	async fn load(&mut self, resource_id: &str, looping: bool) -> Result<AudioSamplePoolLoad, String> {
		self.pool.release_returned(&self.releases);

		// A miss means the pool evicted the sample; resolving below refreshes the key.
		if let Some(sample) = self.resident_keys.get(resource_id).and_then(|key| self.pool.lease(key)) {
			return Ok(AudioSamplePoolLoad::Ready(sample));
		}

		let mut reference: Reference<Audio> = self
			.resource_manager
			.request(resource_id)
			.await
			.map_err(|error| format!("Could not load audio sample '{resource_id}'. {error}"))?;
		let metadata = *reference.resource();
		let cache_key = AudioSampleCacheKey::new(resource_id, reference.hash(), metadata);
		self.resident_keys.insert(resource_id.to_string(), cache_key.clone());

		if let Some(sample) = self.pool.lease(&cache_key) {
			return Ok(AudioSamplePoolLoad::Ready(sample));
		}
		let layout = AudioSampleLayout::new(metadata)?;
		let resident_bytes = layout.decoded_byte_count()?;
		if resident_bytes > self.pool.streaming_threshold {
			return self.stream(resource_id, reference, cache_key, layout, looping).await;
		}
		if resident_bytes > self.pool.byte_budget {
			return Err(format!(
				"Audio sample exceeds the pool budget. The decoded sample requires {} but the pool allows {}.",
				utils::ByteSize::from(resident_bytes),
				utils::ByteSize::from(self.pool.byte_budget)
			));
		}
		if !self.make_room(resource_id, resident_bytes) {
			return Ok(AudioSamplePoolLoad::WaitingForCapacity);
		}

		let loaded = reference
			.load(ReadTargetsMut::backing_storage())
			.await
			.map_err(|error| format!("PCM read failed. The resource reader reported: {error:?}"))?;
		let bytes = loaded
			.buffer()
			.ok_or_else(|| "PCM read failed. The resource reader returned non-contiguous data.".to_string())?;
		let sample = self.pool.decode_and_insert(cache_key, metadata, layout, bytes)?;
		Ok(AudioSamplePoolLoad::Ready(sample))
	}

	/// Starts one playback of a sample too large to decode whole: keeps its mapped payload and decodes a read-ahead of
	/// it, which [`AudioSamplePool::refill_streams`] tops up as the playback moves.
	async fn stream(
		&mut self,
		resource_id: &str,
		mut reference: Reference<Audio>,
		cache_key: AudioSampleCacheKey,
		layout: AudioSampleLayout,
		looping: bool,
	) -> Result<AudioSamplePoolLoad, String> {
		if reference.requires_cpu_decompression() {
			return Err(format!(
				"The sample streams, and its payload was baked compressed, which can't be read in parts. The most likely cause is that an earlier engine version baked it. Bake '{resource_id}' again. See {}.",
				crate::online_docs_url("reference/audio#streaming")
			));
		}
		let read_ahead = (layout.sample_rate as usize)
			.saturating_mul(STREAM_READ_AHEAD_SECONDS)
			.min(layout.frame_count);
		let read_ahead_bytes = read_ahead
			.checked_mul(layout.channel_count)
			.and_then(|scalars| scalars.checked_mul(size_of::<f32>()))
			.ok_or_else(|| {
				"Invalid audio stream read-ahead size. The most likely cause is a sample rate or channel count whose read-ahead buffer overflows platform memory. Lower the sample rate or re-bake the audio asset."
					.to_string()
			})?;
		if read_ahead_bytes > self.pool.byte_budget {
			return Err(format!(
				"Audio stream read-ahead exceeds the sample pool budget. The most likely cause is that the stream's read-ahead requires {} while the pool allows {}. Raise `audio.sample-pool-mib` or lower the sample rate. See {}.",
				utils::ByteSize::from(read_ahead_bytes),
				utils::ByteSize::from(self.pool.byte_budget),
				crate::online_docs_url("reference/audio#sample-pool")
			));
		}
		if !self.make_room(resource_id, read_ahead_bytes) {
			return Ok(AudioSamplePoolLoad::WaitingForCapacity);
		}
		let metadata = *reference.resource();
		let ReadTargets::Backing(payload) = reference
			.load(ReadTargetsMut::backing_storage())
			.await
			.map_err(|error| format!("PCM read failed. The resource reader reported: {error:?}"))?
		else {
			return Err("PCM read failed. The resource reader returned no payload of its own.".to_string());
		};
		let stream = AudioStream::new(payload, metadata, looping, read_ahead)?;
		Ok(AudioSamplePoolLoad::Ready(
			self.pool.insert_stream(cache_key, layout, read_ahead, stream),
		))
	}

	/// Evicts idle samples until `bytes` fit, and reports the wait when they don't.
	fn make_room(&mut self, resource_id: &str, bytes: usize) -> bool {
		if self.pool.make_room(bytes) {
			return true;
		}
		// It retries each time a sample is released, so this reports at most once per release.
		log::warn!(
			"Audio sample '{resource_id}' waits for room in the sample pool. The most likely cause is that playing samples, such as loops, hold most of its {} budget, and '{resource_id}' needs {}. Raise `audio.sample-pool-mib`, or delete loops no one hears. See {}.",
			utils::ByteSize::from(self.pool.byte_budget),
			utils::ByteSize::from(bytes),
			crate::online_docs_url("reference/audio#sample-pool")
		);
		false
	}
}

/// Requests the baked graph `id` and every graph it nests, directly or through other nested graphs.
///
/// Each graph is requested once, so graphs that nest each other still finish; expanding them reports the cycle.
async fn request_graphs(resource_manager: &ResourceManager, id: &str) -> Result<HashMap<String, BakedAudioGraph>, String> {
	let mut graphs = HashMap::new();
	let mut pending = vec![id.to_string()];

	while let Some(id) = pending.pop() {
		if graphs.contains_key(&id) {
			continue;
		}
		let graph: BakedAudioGraph = resource_manager
			.request::<BakedAudioGraph>(&id)
			.await
			.map_err(|error| {
				format!("The most likely cause is that '{id}' isn't baked or its ID is wrong ({error}). Check that the ID is the file's path under the assets directory, and bake it.")
			})?
			.into_resource();
		pending.extend(graph.nodes.iter().filter_map(|node| match node {
			AudioGraphNode::Graph { resource_id } => Some(resource_id.to_string()),
			_ => None,
		}));
		graphs.insert(id, graph);
	}
	Ok(graphs)
}
