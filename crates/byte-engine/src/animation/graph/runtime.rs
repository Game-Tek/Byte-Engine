//! Bounded asynchronous animation loading and decoded clip residency.

use super::*;

#[derive(Debug)]
struct CachedAnimation {
	contents: PackedContents,
	/// The clip's skeleton in [`AnimationPool::skeletons`], which the clip holds one use of. `None` for a database.
	skeleton: Option<usize>,
	/// The clip's word range in [`AnimationPool::storage`].
	region: std::ops::Range<usize>,
	/// The last [`AnimationPool::update`] whose step sampled the clip, which eviction picks the oldest of.
	///
	/// Players on several lanes stamp it while they read the pool, so it is atomic.
	last_used: AtomicU64,
}

/// The `ResidentAnimation` struct lends one resident clip's skeleton and packed words to a player that samples it.
///
/// It borrows the pool, so no admission or eviction, which take the pool mutably, can move the words while it lives.
pub(crate) struct ResidentAnimation<'a> {
	pub(crate) skeleton: &'a Skeleton,
	pub(crate) packed: PackedAnimation<'a>,
	/// The clip's events, sorted by phase.
	pub(crate) events: &'a [crate::animation::event::ClipMark],
}

/// Tracks one clip through asynchronous loading, arena admission, residency, or failure.
enum AnimationPoolEntry {
	/// Holds the load command until [`AnimationPool::update`] sends it to the load worker.
	Loading {
		command: Option<AnimationLoadCommand>,
	},
	Resident(CachedAnimation),
	/// Holds a packed clip until the arena has room for it, with the use of its skeleton it already holds.
	Blocked {
		packed: PackedAnimationData,
		skeleton: Option<usize>,
	},
	Failed,
}

/// The `AnimationLoadCommand` struct asks the load worker for one clip or motion database.
struct AnimationLoadCommand {
	resource_id: String,
	/// Whether the worker must send the clip's skeleton even if it sent that skeleton before. The pool sets it after
	/// it dropped the skeleton with the last clip that used it.
	with_skeleton: bool,
}

/// The `PooledSkeleton` struct keeps the one copy of a skeleton that every resident clip authored for it samples
/// through.
#[derive(Debug)]
struct PooledSkeleton {
	id: Box<str>,
	skeleton: Skeleton,
	/// How many resident and blocked clips use the skeleton. The pool drops it with the last one.
	clips: usize,
}

/// A finished load: the requested resource ID and its packed clip or load error.
type AnimationLoadCompletion = (String, Result<PackedAnimationData, resource_management::RequestError>);

/// The `AnimationPoolRequest` enum reports whether a clip can be sampled immediately.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub enum AnimationPoolRequest {
	/// The clip is resident, so players sample it.
	Ready,
	/// Wait while the requested clip loads asynchronously.
	Loading,
	/// Retry when loading or residency capacity becomes available.
	WaitingForCapacity,
	/// Handle the load failure or call [`AnimationPool::retry`].
	Failed,
}

/// The `AnimationPoolEvent` enum reports load outcomes that require application-level handling.
#[derive(Clone, Debug, Eq, PartialEq)]
pub enum AnimationPoolEvent {
	/// Handle a resource that could not be loaded.
	LoadFailed {
		/// The identifier of the resource that failed to load.
		resource_id: String,
		/// The load error reported by the resource system.
		error: resource_management::RequestError,
	},
	/// Increase the pool budget or use a smaller animation resource.
	Oversized {
		/// The identifier of the resource that exceeded the pool budget.
		resource_id: String,
		/// The estimated decoded size required by the resource.
		resident_bytes: usize,
		/// The maximum decoded size available to the pool.
		byte_budget: usize,
	},
	/// Request the resource again before its next use.
	Evicted {
		/// The identifier of the resource removed from the resident cache.
		resource_id: String,
	},
}

/// The `AnimationPool` struct owns a preallocated word arena and byte-bounded LRU clip cache.
///
/// Graph clips keep their resource IDs as stable keys across eviction. Players only read the pool while they
/// evaluate, so any number of them can sample it at once, on any lanes; loads are admitted and clips evicted only
/// by the calls that take it mutably, [`Self::update`] and [`Self::request`], between evaluations.
pub struct AnimationPool {
	commands: kanal::Sender<AnimationLoadCommand>,
	completions: kanal::Receiver<AnimationLoadCompletion>,
	storage: Box<[u32]>,
	/// The skeletons of the resident and blocked clips, one per skeleton ID. A clip refers to its skeleton by slot, so
	/// a freed slot stays empty until another skeleton takes it. A project has few skeletons, so finding one by ID
	/// when a clip is admitted is a short scan.
	skeletons: Vec<Option<PooledSkeleton>>,
	free_words: utils::RangeAllocator,
	/// Players look up their clips several times per frame, so the map uses the engine's fast in-memory hasher.
	entries: utils::hash::HashMap<Box<str>, AnimationPoolEntry>,
	events: VecDeque<AnimationPoolEvent>,
	byte_budget: usize,
	resident_bytes: usize,
	/// Counts the clips the pool has made resident, which tells [`AnimationGraph::bind`] whether there is anything new
	/// to bind.
	admissions: u64,
	/// Counts [`Self::update`] calls, the steps whose use stamps each clip's least-recently-used order.
	step: u64,
	commands_closed: bool,
	/// Holds a database clip's ID while [`Self::request`] changes the pool that owns it; see
	/// [`AnimationGraphPlayer`]'s settling.
	request_scratch: String,
	completions_closed: bool,
	/// The poses each lane fills while it evaluates players, one per lane of the alley that advances them, which the
	/// single-player [`AnimationGraphPlayer::advance`] borrows the first of.
	scratch: LaneOwned<PoseScratch>,
	/// The hardware threads of the machine's fastest cores, the most lanes a step of players runs on, queried once
	/// when the pool is created.
	fast_lanes: usize,
}

impl AnimationPool {
	/// Creates the pool, preallocates its complete word arena for `byte_budget` decoded bytes, and returns its load
	/// worker.
	///
	/// Spawn [`AnimationLoadWorker::run`] next on the async runtime that serves resource requests.
	pub fn new(resource_manager: EntityHandle<ResourceManager>, byte_budget: NonZeroUsize) -> (Self, AnimationLoadWorker) {
		let (pool, commands, completions) = Self::with_load_queues(byte_budget.get());
		(
			pool,
			AnimationLoadWorker {
				resource_manager,
				commands,
				completions,
			},
		)
	}

	/// Creates a pool whose load queues have no worker, for tests and benchmarks that admit clips directly.
	///
	/// Dropping the worker ends closes both queues, so no request ever reaches a load worker.
	pub(crate) fn detached(byte_budget: usize) -> Self {
		Self::with_load_queues(byte_budget).0
	}

	/// Creates a detached pool pre-populated with in-memory animations and an optional motion database, for benchmarks.
	#[doc(hidden)]
	pub fn from_in_memory_clips(clips: Vec<(&str, Animation, Skeleton)>, database: Option<(&str, &str)>) -> Self {
		let mut packed: Vec<(&str, PackedAnimationData)> =
			Vec::with_capacity(clips.len() + usize::from(database.is_some()));
		if let Some((database_id, settings)) = database {
			let named: Vec<(String, &Animation, &Skeleton)> = clips
				.iter()
				.map(|(id, clip, skeleton)| ((*id).to_owned(), clip, skeleton))
				.collect();
			let db = crate::animation::matching::database_from_clips(settings, &named)
				.expect("the benchmark clips must form a motion database");
			packed.push((database_id, PackedAnimationData::from_database(db)));
		}
		for (id, clip, skeleton) in clips {
			packed.push((id, PackedAnimationData::from_resource(clip, Some(skeleton))));
		}
		let mut pool = Self::detached(packed.iter().map(|(_, data)| data.resident_bytes()).sum());
		for (id, data) in packed {
			pool.admit(id.into(), data);
		}
		pool
	}

	/// Preallocates the word arena and returns the pool with the worker ends of its load queues.
	fn with_load_queues(
		byte_budget: usize,
	) -> (
		Self,
		kanal::AsyncReceiver<AnimationLoadCommand>,
		kanal::AsyncSender<AnimationLoadCompletion>,
	) {
		let (commands, command_receiver) = kanal::bounded_async(ANIMATION_LOAD_QUEUE_CAPACITY);
		let (completion_sender, completions) = kanal::bounded_async(ANIMATION_LOAD_QUEUE_CAPACITY);
		let word_capacity = byte_budget / std::mem::size_of::<u32>();
		let pool = Self {
			commands: commands.to_sync(),
			completions: completions.to_sync(),
			storage: vec![0; word_capacity].into_boxed_slice(),
			skeletons: Vec::new(),
			free_words: utils::RangeAllocator::new(word_capacity, 1),
			entries: utils::hash::HashMap::with_capacity_and_hasher(ANIMATION_LOAD_QUEUE_CAPACITY, Default::default()),
			events: VecDeque::with_capacity(ANIMATION_POOL_EVENT_CAPACITY),
			byte_budget,
			resident_bytes: 0,
			admissions: 0,
			step: 0,
			commands_closed: false,
			request_scratch: String::new(),
			completions_closed: false,
			scratch: LaneOwned::default(),
			fast_lanes: crate::core::machine::performance_parallelism(),
		};
		(pool, command_receiver, completion_sender)
	}

	/// Submits queued loads and adopts completed clips without blocking the caller.
	///
	/// Call this once per application tick before advancing graph players that
	/// share this pool. This keeps asynchronous queue polling independent from
	/// the number of animated skeletons.
	pub fn update(&mut self) {
		self.step += 1;
		self.submit_requests();
		while !self.completions_closed {
			match self.completions.try_recv_realtime() {
				Ok(Some(completion)) => self.process_completion(completion),
				Ok(None) => break,
				Err(_) => self.completions_closed = true,
			}
		}
	}

	/// Returns clip residency or queues an asynchronous reload after eviction.
	pub fn request(&mut self, resource_id: &str) -> AnimationPoolRequest {
		let Some(entry) = self.entries.get(resource_id) else {
			return if self.queue_load(resource_id) {
				AnimationPoolRequest::Loading
			} else {
				AnimationPoolRequest::WaitingForCapacity
			};
		};
		match entry {
			AnimationPoolEntry::Resident(_) => AnimationPoolRequest::Ready,
			AnimationPoolEntry::Loading { .. } => AnimationPoolRequest::Loading,
			AnimationPoolEntry::Failed => AnimationPoolRequest::Failed,
			AnimationPoolEntry::Blocked { packed, .. } => {
				if !self.make_room(packed.resident_bytes()) {
					return AnimationPoolRequest::WaitingForCapacity;
				}
				let Some((resource_id, AnimationPoolEntry::Blocked { packed, skeleton })) =
					self.entries.remove_entry(resource_id)
				else {
					unreachable!("Blocked animation entry changed during synchronous admission.");
				};
				self.write_animation(resource_id, packed, skeleton);
				AnimationPoolRequest::Ready
			}
		}
	}

	/// Returns a resident clip to sample, and stamps it as used this step.
	///
	/// It only reads the pool, so players on several lanes call it at once.
	pub(crate) fn resident(&self, resource_id: &str) -> Option<ResidentAnimation<'_>> {
		let entry = self.used(resource_id)?;
		let PackedContents::Clip { events, .. } = &entry.contents else {
			return None;
		};
		let skeleton = &self.skeletons[entry.skeleton?]
			.as_ref()
			.expect("a resident clip holds a use of its skeleton, which keeps the skeleton in the pool")
			.skeleton;
		Some(ResidentAnimation {
			skeleton,
			events,
			packed: PackedAnimation::from_words(&self.storage[entry.region.clone()]),
		})
	}

	/// Returns a resident motion database to search or to read ground roots from, and stamps it as used this step.
	///
	/// It only reads the pool, like [`Self::resident`].
	pub(crate) fn resident_database(&self, resource_id: &str) -> Option<PackedDatabase<'_>> {
		let entry = self.used(resource_id)?;
		let PackedContents::Database(info) = &entry.contents else {
			return None;
		};
		Some(PackedDatabase::new(info, &self.storage[entry.region.clone()]))
	}

	/// Returns a resident entry and stamps it as used this step, which keeps it from eviction longest.
	fn used(&self, resource_id: &str) -> Option<&CachedAnimation> {
		let AnimationPoolEntry::Resident(entry) = self.entries.get(resource_id)? else {
			return None;
		};
		// Only the first use in a step writes, so lanes that share a clip don't contend for its stamp.
		if entry.last_used.load(Ordering::Relaxed) < self.step {
			entry.last_used.store(self.step, Ordering::Relaxed);
		}
		Some(entry)
	}

	/// Returns how many clips the pool has made resident since it was created.
	pub(crate) fn admissions(&self) -> u64 {
		self.admissions
	}

	/// Returns whether a clip is resident and can be sampled now.
	pub(crate) fn is_resident(&self, resource_id: &str) -> bool {
		matches!(self.entries.get(resource_id), Some(AnimationPoolEntry::Resident(_)))
	}

	/// Clears one recorded load failure and requests that clip again.
	pub fn retry(&mut self, resource_id: &str) -> AnimationPoolRequest {
		if matches!(self.entries.get(resource_id), Some(AnimationPoolEntry::Failed)) {
			self.entries.remove(resource_id);
		}
		self.request(resource_id)
	}

	/// Returns bytes occupied by resident packed clip regions.
	pub const fn resident_bytes(&self) -> usize {
		self.resident_bytes
	}

	/// Returns the configured arena byte budget.
	pub const fn byte_budget(&self) -> usize {
		self.byte_budget
	}

	/// Drains asynchronous load and eviction events without allocating a new event list.
	pub fn drain_events(&mut self) -> std::collections::vec_deque::Drain<'_, AnimationPoolEvent> {
		self.events.drain(..)
	}

	fn queue_load(&mut self, resource_id: &str) -> bool {
		let loading_count = self
			.entries
			.values()
			.filter(|entry| matches!(entry, AnimationPoolEntry::Loading { .. }))
			.count();
		if self.commands_closed || loading_count >= ANIMATION_LOAD_QUEUE_CAPACITY {
			return false;
		}
		self.entries.insert(
			resource_id.into(),
			AnimationPoolEntry::Loading {
				command: Some(AnimationLoadCommand {
					resource_id: resource_id.to_owned(),
					with_skeleton: false,
				}),
			},
		);
		true
	}

	fn push_event(&mut self, event: AnimationPoolEvent) {
		if self.events.len() == ANIMATION_POOL_EVENT_CAPACITY {
			self.events.pop_front();
		}
		self.events.push_back(event);
	}

	fn submit_requests(&mut self) {
		if self.commands_closed {
			return;
		}
		for entry in self.entries.values_mut() {
			// kanal panics on an empty option, so skip loads whose request already went out.
			if let AnimationPoolEntry::Loading { command } = entry
				&& command.is_some()
				&& self.commands.try_send_option_realtime(command).is_err()
			{
				self.commands_closed = true;
				break;
			}
		}
	}

	fn process_completion(&mut self, (resource_id, completion): AnimationLoadCompletion) {
		if !matches!(
			self.entries.get(resource_id.as_str()),
			Some(AnimationPoolEntry::Loading { .. })
		) {
			return;
		}
		match completion {
			Ok(packed) => self.admit(resource_id.into(), packed),
			Err(error) => {
				self.entries.insert(resource_id.as_str().into(), AnimationPoolEntry::Failed);
				self.push_event(AnimationPoolEvent::LoadFailed { resource_id, error });
			}
		}
	}

	pub(crate) fn admit(&mut self, resource_id: Box<str>, mut packed: PackedAnimationData) {
		let Ok(skeleton) = self.retain_skeleton(&mut packed) else {
			// The worker sent the clip without its skeleton, and the pool dropped that skeleton meanwhile. Load the
			// clip again with it.
			let command = Some(AnimationLoadCommand {
				resource_id: resource_id.as_ref().to_owned(),
				with_skeleton: true,
			});
			self.entries.insert(resource_id, AnimationPoolEntry::Loading { command });
			return;
		};
		let resident_bytes = packed.resident_bytes();
		if resident_bytes > self.byte_budget || resident_bytes / std::mem::size_of::<u32>() > self.storage.len() {
			self.release_skeleton(skeleton);
			self.entries.insert(resource_id.clone(), AnimationPoolEntry::Failed);
			self.push_event(AnimationPoolEvent::Oversized {
				resource_id: resource_id.into(),
				resident_bytes,
				byte_budget: self.byte_budget,
			});
			return;
		}
		if !self.make_room(resident_bytes) {
			let blocked_count = self
				.entries
				.values()
				.filter(|entry| matches!(entry, AnimationPoolEntry::Blocked { .. }))
				.count();
			if blocked_count < ANIMATION_LOAD_QUEUE_CAPACITY {
				self.entries
					.insert(resource_id, AnimationPoolEntry::Blocked { packed, skeleton });
			} else {
				// Drop this completed payload so a later request can retry after capacity frees.
				self.release_skeleton(skeleton);
				self.entries.remove(&resource_id);
			}
			return;
		}
		self.write_animation(resource_id, packed, skeleton);
	}

	/// Takes one use of the skeleton a staged clip names and returns its slot, adding the skeleton the clip carries
	/// when the pool doesn't hold it. A motion database names no skeleton, so it gets `None`.
	///
	/// Fails when the pool doesn't hold the skeleton and the clip doesn't carry it.
	fn retain_skeleton(&mut self, packed: &mut PackedAnimationData) -> Result<Option<usize>, ()> {
		let PackedContents::Clip { skeleton: id, .. } = &packed.contents else {
			return Ok(None);
		};
		let held = self
			.skeletons
			.iter()
			.position(|slot| slot.as_ref().is_some_and(|pooled| pooled.id == *id));
		let slot = match (held, packed.skeleton.take()) {
			// A copy the clip carries beside one the pool holds is dropped here.
			(Some(slot), _) => slot,
			(None, Some(skeleton)) => {
				let pooled = Some(PooledSkeleton {
					id: id.clone(),
					skeleton,
					clips: 0,
				});
				match self.skeletons.iter().position(Option::is_none) {
					Some(free) => {
						self.skeletons[free] = pooled;
						free
					}
					None => {
						self.skeletons.push(pooled);
						self.skeletons.len() - 1
					}
				}
			}
			(None, None) => return Err(()),
		};
		self.skeletons[slot].as_mut().expect("the slot was just found or filled").clips += 1;
		Ok(Some(slot))
	}

	/// Gives back one use of a skeleton, and drops the skeleton with its last use.
	fn release_skeleton(&mut self, slot: Option<usize>) {
		let Some(slot) = slot else {
			return;
		};
		let pooled = self.skeletons[slot].as_mut().expect("a held use keeps the skeleton in the pool");
		pooled.clips -= 1;
		if pooled.clips == 0 {
			self.skeletons[slot] = None;
		}
	}

	/// Copies a packed clip into the contiguous arena range that admission made room for.
	fn write_animation(&mut self, resource_id: Box<str>, packed: PackedAnimationData, skeleton: Option<usize>) {
		let resident_bytes = packed.resident_bytes();
		let region = self
			.free_words
			.take(packed.data.len(), 1)
			.expect("Animation admission reserved one contiguous arena region.");
		self.storage[region.clone()].copy_from_slice(&packed.data);
		self.resident_bytes += resident_bytes;
		self.admissions += 1;
		let replaced = self.entries.insert(
			resource_id,
			AnimationPoolEntry::Resident(CachedAnimation {
				contents: packed.contents,
				skeleton,
				region,
				last_used: AtomicU64::new(self.step),
			}),
		);
		debug_assert!(
			matches!(
				replaced,
				None | Some(AnimationPoolEntry::Loading { .. }) | Some(AnimationPoolEntry::Blocked { .. })
			),
			"Animation admission must not replace an unrelated entry."
		);
	}

	/// Evicts the least recently used entries until one contiguous arena range can hold the requested words.
	///
	/// It takes the pool mutably, so no player is sampling the clips it evicts.
	fn make_room(&mut self, required_bytes: usize) -> bool {
		let required_words = required_bytes.div_ceil(std::mem::size_of::<u32>());
		if required_bytes > self.byte_budget || required_words > self.storage.len() {
			return false;
		}
		while !self.free_words.fits(required_words, 1) {
			let Some(resource_id) = self
				.entries
				.iter()
				.filter_map(|(resource_id, entry)| match entry {
					AnimationPoolEntry::Resident(entry) => Some((resource_id, entry.last_used.load(Ordering::Relaxed))),
					_ => None,
				})
				.min_by_key(|(_, last_used)| *last_used)
				.map(|(resource_id, _)| resource_id.clone())
			else {
				return false;
			};
			let Some(AnimationPoolEntry::Resident(evicted)) = self.entries.remove(&resource_id) else {
				unreachable!("The selected eviction candidate must remain resident.");
			};
			self.resident_bytes = self
				.resident_bytes
				.saturating_sub(evicted.region.len() * std::mem::size_of::<u32>());
			self.free_words.give_back(evicted.region);
			self.release_skeleton(evicted.skeleton);
			self.push_event(AnimationPoolEvent::Evicted {
				resource_id: resource_id.into(),
			});
		}
		true
	}
}

/// The `AnimationLoadWorker` struct loads and packs clips and motion databases away from synchronous pose evaluation.
pub struct AnimationLoadWorker {
	resource_manager: EntityHandle<ResourceManager>,
	commands: kanal::AsyncReceiver<AnimationLoadCommand>,
	completions: kanal::AsyncSender<AnimationLoadCompletion>,
}

impl AnimationLoadWorker {
	/// Loads queued clips and motion databases until the animation pool drops its command channel.
	///
	/// A resource ID whose asset type is `motion.bead` names a motion database; every other ID names a clip.
	///
	/// A clip names its skeleton by ID. The worker requests a skeleton for the first clip that names it and for a clip
	/// the pool asks to have it with, so clips that share a skeleton read it from the store once.
	pub async fn run(self) {
		// The skeleton IDs already sent to the pool. The pool asks again for one it dropped.
		let mut sent: utils::hash::HashSet<String> = Default::default();
		while let Ok(AnimationLoadCommand {
			resource_id,
			with_skeleton,
		}) = self.commands.recv().await
		{
			// Animation resources keep decoded curves in metadata, so the
			// reference reader is intentionally released before pooling. Packing
			// here keeps the per-key work off the thread that calls `AnimationPool::update`.
			let completion = if is_motion_database(&resource_id) {
				self.resource_manager
					.request::<MotionDatabase>(&resource_id)
					.await
					.map(|reference| PackedAnimationData::from_database(reference.into_resource()))
			} else {
				self.load_clip(&resource_id, with_skeleton, &mut sent).await
			};
			if self.completions.send((resource_id, completion)).await.is_err() {
				break;
			}
			async_runtime::yield_now().await;
		}
	}

	/// Requests and packs one clip, with its skeleton when `with_skeleton` is set or `sent` doesn't list it yet.
	async fn load_clip(
		&self,
		resource_id: &str,
		with_skeleton: bool,
		sent: &mut utils::hash::HashSet<String>,
	) -> Result<PackedAnimationData, resource_management::RequestError> {
		let animation = self.resource_manager.request::<Animation>(resource_id).await?.into_resource();
		let skeleton_id = animation.skeleton.as_str();
		let skeleton = if with_skeleton || !sent.contains(skeleton_id) {
			let skeleton = self.resource_manager.request::<Skeleton>(skeleton_id).await?.into_resource();
			sent.insert(skeleton_id.to_owned());
			Some(skeleton)
		} else {
			None
		};
		Ok(PackedAnimationData::from_resource(animation, skeleton))
	}
}

/// Returns whether `resource_id` names a motion database, a `.motion.bead` file, rather than a clip.
fn is_motion_database(resource_id: &str) -> bool {
	resource_management::ResourceId::new(resource_id)
		.get_asset_type()
		.eq_ignore_ascii_case("motion.bead")
}

mod player;

pub(super) use player::GraphBinding;
use player::PoseScratch;

use crate::core::execution::alley::LaneOwned;

pub use player::{
	AnimationGraphPlayer, AnimationGraphPlayerError, AnimationGraphPose, RootMotionRotation, RootMotionSettings,
	RootMotionTranslation,
};

#[cfg(test)]
mod tests {

	use resource_management::{
		Link,
		resources::{
			geometry::animation::{Animation, NodeTrack, TranslationCurve},
			geometry::skeleton::{LocalTransform, Skeleton},
		},
	};

	use super::*;
	use crate::animation::test_node;

	fn test_skeleton() -> Skeleton {
		Skeleton {
			nodes: vec![test_node(Some("root"), None, LocalTransform::identity())],
			root_bone: None,
		}
	}

	/// The frame rate test clips are authored at: a frame every 0.1 s.
	pub(super) const TEST_FRAME_RATE: f32 = 10.0;

	/// Packs a one-node clip that moves its root along x. The [`player`] tests share it and its packed size.
	pub(super) fn test_animation(name: &str, end_translation: f32) -> PackedAnimationData {
		test_motion(name, [end_translation, 0.0, 0.0], 1.0)
	}

	/// Packs a one-node clip that moves its root from the origin to `end` over `duration` seconds, authored at
	/// [`TEST_FRAME_RATE`] frames per second.
	pub(super) fn test_motion(name: &str, end: [f32; 3], duration: f32) -> PackedAnimationData {
		test_motion_from(name, [0.0; 3], end, duration)
	}

	/// Packs a one-node clip that moves its root from `start` to `end` over `duration` seconds, authored at
	/// [`TEST_FRAME_RATE`] frames per second.
	pub(super) fn test_motion_from(name: &str, start: [f32; 3], end: [f32; 3], duration: f32) -> PackedAnimationData {
		let animation = Animation {
			name: Some(name.into()),
			skeleton: Link::new("test.skeleton"),
			duration,
			frame_rate: Some(TEST_FRAME_RATE),
			tracks: vec![NodeTrack {
				node: 0,
				translation: Some(TranslationCurve::Linear {
					times: Box::from([0.0, duration]),
					values: Box::from([
						math::Vector::new(start[0], start[1], start[2]),
						math::Vector::new(end[0], end[1], end[2]),
					]),
				}),
				rotation: None,
				scale: None,
			}],
			root_displacement: None,
			events: Vec::new(),
		};
		PackedAnimationData::from_resource(animation, Some(test_skeleton()))
	}

	/// Measures the representation retained by the pool rather than the transient resource representation.
	pub(super) fn packed_test_animation_bytes(name: &str, end_translation: f32) -> usize {
		test_animation(name, end_translation).resident_bytes()
	}

	#[test]
	fn pool_evicts_the_least_recently_sampled_clip_to_admit_another() {
		let budget = packed_test_animation_bytes("idle", 1.0) * 2;
		let mut pool = AnimationPool::detached(budget);
		pool.admit("idle.animation".into(), test_animation("idle", 1.0));
		pool.admit("walk.animation".into(), test_animation("walk", 2.0));

		// The next step samples the walk only, so the idle becomes the least recently used clip.
		pool.update();
		assert!(pool.resident("walk.animation").is_some());
		pool.admit("run.animation".into(), test_animation("run", 3.0));

		assert_eq!(pool.request("walk.animation"), AnimationPoolRequest::Ready);
		assert_eq!(pool.request("run.animation"), AnimationPoolRequest::Ready);
		assert!(
			pool.drain_events()
				.any(|event| matches!(event, AnimationPoolEvent::Evicted { resource_id } if resource_id == "idle.animation"))
		);
		assert_eq!(pool.request("idle.animation"), AnimationPoolRequest::Loading);
	}

	#[test]
	fn oversized_clips_fail_once_until_the_caller_explicitly_retries_them() {
		let animation = test_animation("oversized", 1.0);
		let mut pool = AnimationPool::detached(packed_test_animation_bytes("oversized", 1.0) - 1);
		pool.admit("oversized.animation".into(), animation);

		assert!(matches!(pool.request("oversized.animation"), AnimationPoolRequest::Failed));
		assert!(pool.drain_events().any(|event| matches!(
			event,
			AnimationPoolEvent::Oversized {
				resource_id,
				..
			} if resource_id == "oversized.animation"
		)));
	}
}
