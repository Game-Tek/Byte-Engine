#![expect(
	clippy::disallowed_types,
	reason = "Not given one owner yet; see \"Give the remaining shared state one owner\" in todo.md"
)]
use objc2::runtime::ImplementedBy;
use objc2_metal::MTL4CommandEncoder as _;

use super::super::*;

/// The `MetalResourceKey` enum identifies one native allocation across command recordings.
#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub(crate) enum MetalResourceKey {
	Buffer(BufferHandle),
	Image(ImageHandle),
	SwapchainDrawable(usize),
	/// Shared key for all bottom-level structures (each slot is a region; top-level builds read `Whole` because instances reference BLAS by GPU ID).
	BottomLevelAccelerationStructures,
	/// One copy of one top-level acceleration structure, by its handle bits and the frame sequence that builds it.
	TopLevelAccelerationStructure {
		handle: u64,
		copy: u8,
	},
	/// One image-group heap, identified by [`GroupSlot::heap_serial`]. Members are regions of it.
	GroupHeap(u64),
}

impl MetalResourceKey {
	fn drawable(texture: &ProtocolObject<dyn mtl::MTLTexture>) -> Self {
		Self::SwapchainDrawable(std::ptr::from_ref(texture).cast::<()>() as usize)
	}
}

/// The `MetalResourceRegion` enum limits hazard tracking to an accessed buffer range or texture subresource.
#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord)]
pub(crate) enum MetalResourceRegion {
	Buffer {
		start: usize,
		end: usize,
	},
	Texture {
		mip_level: Option<u32>,
		layer: Option<u32>,
	},
	/// The whole resource, for allocations Metal does not let a command access piecewise.
	Whole,
}

impl MetalResourceRegion {
	pub(crate) fn overlaps(self, other: Self) -> bool {
		match (self, other) {
			(
				Self::Buffer {
					start: left_start,
					end: left_end,
				},
				Self::Buffer {
					start: right_start,
					end: right_end,
				},
			) => left_start < right_end && right_start < left_end,
			(
				Self::Texture {
					mip_level: left_mip,
					layer: left_layer,
				},
				Self::Texture {
					mip_level: right_mip,
					layer: right_layer,
				},
			) => {
				left_mip.zip(right_mip).is_none_or(|(left, right)| left == right)
					&& left_layer.zip(right_layer).is_none_or(|(left, right)| left == right)
			}
			_ => true,
		}
	}

	fn union(self, other: Self) -> Self {
		match (self, other) {
			(
				Self::Buffer {
					start: left_start,
					end: left_end,
				},
				Self::Buffer {
					start: right_start,
					end: right_end,
				},
			) => Self::Buffer {
				start: left_start.min(right_start),
				end: left_end.max(right_end),
			},
			(
				Self::Texture {
					mip_level: left_mip,
					layer: left_layer,
				},
				Self::Texture {
					mip_level: right_mip,
					layer: right_layer,
				},
			) => Self::Texture {
				mip_level: if left_mip == right_mip { left_mip } else { None },
				layer: if left_layer == right_layer { left_layer } else { None },
			},
			_ => self,
		}
	}

	fn covers(self, other: Self) -> bool {
		match (self, other) {
			(
				Self::Buffer {
					start: left_start,
					end: left_end,
				},
				Self::Buffer {
					start: right_start,
					end: right_end,
				},
			) => left_start <= right_start && left_end >= right_end,
			(
				Self::Texture {
					mip_level: left_mip,
					layer: left_layer,
				},
				Self::Texture {
					mip_level: right_mip,
					layer: right_layer,
				},
			) => (left_mip.is_none() || left_mip == right_mip) && (left_layer.is_none() || left_layer == right_layer),
			(Self::Whole, Self::Whole) => true,
			_ => false,
		}
	}
}

/// The `MetalResourceUse` struct describes one resource access by one Metal command.
#[derive(Clone, Copy, PartialEq)]
pub(crate) struct MetalResourceUse {
	pub(crate) key: MetalResourceKey,
	pub(crate) region: MetalResourceRegion,
	pub(crate) stages: mtl::MTLStages,
	pub(crate) access: crate::AccessPolicies,
	/// The image-group member this use reaches through its heap, set by [`Self::in_group_memory`].
	pub(crate) member: Option<ImageHandle>,
}

impl MetalResourceUse {
	pub(crate) fn buffer(
		handle: BufferHandle,
		offset: usize,
		size: usize,
		stages: mtl::MTLStages,
		access: crate::AccessPolicies,
	) -> Self {
		Self::new(
			MetalResourceKey::Buffer(handle),
			MetalResourceRegion::Buffer {
				start: offset,
				end: offset.saturating_add(size),
			},
			stages,
			access,
		)
	}

	pub(crate) fn image(
		handle: ImageHandle,
		mip_level: Option<u32>,
		layer: Option<u32>,
		stages: mtl::MTLStages,
		access: crate::AccessPolicies,
	) -> Self {
		Self::new(
			MetalResourceKey::Image(handle),
			MetalResourceRegion::Texture { mip_level, layer },
			stages,
			access,
		)
	}

	/// Records a build, compaction, or size query's access to the bottom-level structure in `slot`.
	pub(crate) fn bottom_level(slot: u32, access: crate::AccessPolicies) -> Self {
		Self::new(
			MetalResourceKey::BottomLevelAccelerationStructures,
			MetalResourceRegion::Buffer {
				start: slot as usize,
				end: slot as usize + 1,
			},
			mtl::MTLStages::AccelerationStructure,
			access,
		)
	}

	/// Orders a top-level build after all earlier bottom-level builds and compactions.
	pub(crate) fn every_bottom_level() -> Self {
		Self::new(
			MetalResourceKey::BottomLevelAccelerationStructures,
			MetalResourceRegion::Whole,
			mtl::MTLStages::AccelerationStructure,
			crate::AccessPolicies::READ,
		)
	}

	/// Tracks one copy of a top-level structure as `Whole` (Metal treats acceleration structures as opaque allocations).
	pub(crate) fn top_level(
		handle: graphics_hardware_interface::TopLevelAccelerationStructureHandle,
		copy: u8,
		stages: mtl::MTLStages,
		access: crate::AccessPolicies,
	) -> Self {
		Self::new(
			MetalResourceKey::TopLevelAccelerationStructure {
				handle: handle.bits(),
				copy,
			},
			MetalResourceRegion::Whole,
			stages,
			access,
		)
	}

	pub(crate) fn drawable(
		texture: &ProtocolObject<dyn mtl::MTLTexture>,
		stages: mtl::MTLStages,
		access: crate::AccessPolicies,
	) -> Self {
		Self::new(
			MetalResourceKey::drawable(texture),
			MetalResourceRegion::Texture {
				mip_level: None,
				layer: None,
			},
			stages,
			access,
		)
	}

	fn new(key: MetalResourceKey, region: MetalResourceRegion, stages: mtl::MTLStages, access: crate::AccessPolicies) -> Self {
		Self {
			key,
			region,
			stages,
			access,
			member: None,
		}
	}

	/// Remaps an image-group member to its heap byte range so aliased members synchronize like overlapping buffer ranges.
	pub(crate) fn in_group_memory(
		self,
		images: &crate::ResourceCollection<Image, graphics_hardware_interface::BaseImageHandle, ImageHandle>,
	) -> Self {
		let MetalResourceKey::Image(handle) = self.key else {
			return self;
		};
		let Some(slot) = &images.resource(handle).slot else {
			return self;
		};
		Self {
			key: MetalResourceKey::GroupHeap(slot.heap_serial),
			region: MetalResourceRegion::Buffer {
				start: slot.offset,
				end: slot.offset + slot.size,
			},
			member: Some(handle),
			..self
		}
	}

	fn merge(&mut self, other: Self) {
		self.region = self.region.union(other.region);
		self.stages |= other.stages;
		self.access |= other.access;
	}
}

/// Stages Metal dispatches on its compute timeline (raygen is a compute kernel calling visible closest-hit functions).
pub(crate) const DISPATCH_STAGES: crate::Stages = crate::Stages::COMPUTE
	.union(crate::Stages::RAYGEN)
	.union(crate::Stages::CLOSEST_HIT);

/// Converts GHI shader-stage visibility to the stages Metal 4 accepts in barrier commands.
pub(crate) fn to_metal_stages(stages: crate::Stages) -> mtl::MTLStages {
	[
		(crate::Stages::VERTEX | crate::Stages::INDEX, mtl::MTLStages::Vertex),
		(crate::Stages::TASK, mtl::MTLStages::Object),
		(crate::Stages::MESH, mtl::MTLStages::Mesh),
		(crate::Stages::FRAGMENT, mtl::MTLStages::Fragment),
		(crate::Stages::TILE, mtl::MTLStages::Tile),
		(DISPATCH_STAGES, mtl::MTLStages::Dispatch),
		(crate::Stages::TRANSFER, mtl::MTLStages::Blit),
		(
			crate::Stages::ACCELERATION_STRUCTURE_BUILD,
			mtl::MTLStages::AccelerationStructure,
		),
	]
	.into_iter()
	.fold(mtl::MTLStages::empty(), |metal, (source, target)| {
		if stages.intersects(source) { metal | target } else { metal }
	})
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum MetalEncoderScope {
	Queue,
	Encoder(u32),
}

#[derive(Clone, Copy)]
struct MetalResourceState {
	region: MetalResourceRegion,
	stages: mtl::MTLStages,
	access: crate::AccessPolicies,
	scope: MetalEncoderScope,
	/// The newest recording that made this access, so the state can be dropped once that recording has completed.
	recording: u64,
	/// Unordered group id (`0` if outside); later uses in the same group skip hazards against this state.
	group: u64,
	/// Encoder barrier count when recorded; any encoder barrier logged at or after this index already orders this state.
	barriers: u32,
	/// For a write, the group of the newest covering read that waited on it; later writes outside that group wait on the read instead.
	read_after: Option<u64>,
}

impl MetalResourceState {
	/// Returns encoder scope only within the originating recording (else `Queue`), avoiding a full-state pass in [`MetalResourceTracker::finish_recording`].
	fn scope_in(&self, recording: u64) -> MetalEncoderScope {
		if self.recording == recording {
			self.scope
		} else {
			MetalEncoderScope::Queue
		}
	}
}

/// Access history the queue must still order later commands against for one resource.
#[derive(Clone)]
struct ResourceHistory {
	states: SmallVec<[MetalResourceState; 2]>,
	/// The number of the recording [`Self::settle`] last ran for, which merged what finished recordings left.
	settled: u64,
	/// The [`MetalResourceTracker::transaction`] that last saved the states for a rollback, or `0` when none did.
	saved: u64,
}

impl ResourceHistory {
	/// Promotes finished recordings' states to queue scope and merges duplicates so per-frame reads stay O(1) before `recording` mutates them.
	fn settle(&mut self, recording: u64) {
		for state in &mut self.states {
			state.scope = MetalEncoderScope::Queue;
		}
		let states = &mut self.states;
		while let Some((left, right)) = (0..states.len()).find_map(|left| {
			((left + 1)..states.len())
				.find(|&right| states[left].region == states[right].region && states[left].access == states[right].access)
				.map(|right| (left, right))
		}) {
			let right = states.swap_remove(right);
			states[left].stages |= right.stages;
			states[left].recording = states[left].recording.max(right.recording);
			// The merged write stands for both, so later writes skip it only when a read waited for each.
			states[left].read_after = states[left].read_after.and(right.read_after);
		}
		self.settled = recording;
	}
}

/// Barrier already encoded in the current encoder, used to suppress redundant later barriers.
#[derive(Clone, Copy)]
struct PlannedBarrier {
	after: mtl::MTLStages,
	before: mtl::MTLStages,
	/// Whether the barrier made prior writes visible to later reads, which a write-after-read barrier does not.
	device_visibility: bool,
	/// True for queue barriers (waiting on earlier encoders), false for intra-encoder barriers.
	queue: bool,
}

impl PlannedBarrier {
	/// Returns whether this barrier, encoded after `state` was recorded, orders a use of `stages` against it.
	fn covers(self, state: MetalResourceState, stages: mtl::MTLStages, needs_visibility: bool) -> bool {
		self.after.contains(state.stages) && self.before.contains(stages) && (self.device_visibility || !needs_visibility)
	}
}

/// The `MetalBarrier` struct contains the precise inter-encoder and intra-encoder dependencies for one command.
#[derive(Clone, Copy)]
pub(crate) struct MetalBarrier {
	pub(crate) queue_after: mtl::MTLStages,
	pub(crate) queue_before: mtl::MTLStages,
	pub(crate) encoder_after: mtl::MTLStages,
	pub(crate) encoder_before: mtl::MTLStages,
	queue_visibility: mtl::MTL4VisibilityOptions,
	encoder_visibility: mtl::MTL4VisibilityOptions,
}

impl Default for MetalBarrier {
	fn default() -> Self {
		Self {
			queue_after: mtl::MTLStages::empty(),
			queue_before: mtl::MTLStages::empty(),
			encoder_after: mtl::MTLStages::empty(),
			encoder_before: mtl::MTLStages::empty(),
			queue_visibility: mtl::MTL4VisibilityOptions::None,
			encoder_visibility: mtl::MTL4VisibilityOptions::None,
		}
	}
}

impl MetalBarrier {
	pub(super) fn has_queue_dependency(self) -> bool {
		!self.queue_after.is_empty()
	}

	pub(super) fn has_encoder_dependency(self) -> bool {
		!self.encoder_after.is_empty()
	}

	/// Encodes this dependency on a compute or render encoder.
	pub(crate) fn encode<E: objc2::Message + ?Sized>(self, encoder: &E)
	where
		dyn mtl::MTL4CommandEncoder: ImplementedBy<E>,
	{
		let encoder: &ProtocolObject<dyn mtl::MTL4CommandEncoder> = ProtocolObject::from_ref(encoder);
		if self.has_queue_dependency() {
			encoder.barrierAfterQueueStages_beforeStages_visibilityOptions(
				self.queue_after,
				self.queue_before,
				self.queue_visibility,
			);
		}
		if self.has_encoder_dependency() {
			encoder.barrierAfterEncoderStages_beforeEncoderStages_visibilityOptions(
				self.encoder_after,
				self.encoder_before,
				self.encoder_visibility,
			);
		}
	}
}

/// Consolidated resource uses of a descriptor table (writable first, key-sorted) so repeated commands in one encoder skip settled reads.
#[derive(Clone)]
pub(crate) struct DescriptorUses {
	/// Writable uses first, then read-only, each sorted by key; writable uses are always replanned per command.
	uses: SmallVec<[MetalResourceUse; 16]>,
	/// How many of `uses` write.
	writable: usize,
}

/// `(scope, generation, encoder_barrier_count)` snapshot after applying a table; while unchanged, its read-only uses need no replanning.
pub(crate) type SettledDescriptors = Option<(MetalEncoderScope, u64, usize)>;

/// Per-encoder tracking wrapper around immutable [`DescriptorUses`] so shared tables stay immutable across recordings.
pub(crate) struct TrackedTable {
	pub(crate) uses: std::sync::Arc<DescriptorUses>,
	pub(crate) settled: SettledDescriptors,
}

impl TrackedTable {
	/// Tracks `uses` in an encoder that has not planned them yet.
	pub(crate) fn new(uses: std::sync::Arc<DescriptorUses>) -> Self {
		Self { uses, settled: None }
	}
}

impl DescriptorUses {
	/// Returns the image-group members the table reaches.
	pub(crate) fn members(&self) -> impl Iterator<Item = ImageHandle> + '_ {
		self.uses.iter().filter_map(|resource_use| resource_use.member)
	}

	/// Consolidates `uses` and orders the writable ones first.
	pub(crate) fn new(mut uses: SmallVec<[MetalResourceUse; 16]>) -> Self {
		MetalResourceTracker::consolidate_in_place(&mut uses);
		// Stable partition puts writable uses first while preserving key order; read-only tables are already sorted.
		let writes = |resource_use: &MetalResourceUse| resource_use.access.intersects(crate::AccessPolicies::WRITE);
		if !uses.is_sorted_by_key(|resource_use| !writes(resource_use)) {
			uses.sort_by_key(|resource_use| !writes(resource_use));
		}
		let writable = uses.partition_point(writes);
		debug_assert!(
			uses[..writable].is_sorted_by_key(|resource_use| resource_use.key)
				&& uses[writable..].is_sorted_by_key(|resource_use| resource_use.key),
			"Metal descriptor uses lost their key order. The most likely cause is that consolidation stopped sorting uses by key.",
		);
		Self { uses, writable }
	}

	/// Clears and returns the backing `SmallVec` so rebuilding the table reuses its allocation.
	pub(crate) fn take_storage(&mut self) -> SmallVec<[MetalResourceUse; 16]> {
		self.writable = 0;
		std::mem::take(&mut self.uses)
	}

	/// Whether `resource_use` overlaps any use in this table (binary-searched by key per partition).
	fn overlaps(&self, resource_use: &MetalResourceUse) -> bool {
		let (writable, read_only) = self.uses.split_at(self.writable);
		Self::part_overlaps(writable, resource_use) || Self::part_overlaps(read_only, resource_use)
	}

	/// Returns whether `resource_use` overlaps one of `part`, which is ordered by key.
	fn part_overlaps(part: &[MetalResourceUse], resource_use: &MetalResourceUse) -> bool {
		let start = part.partition_point(|primary_use| primary_use.key < resource_use.key);
		part[start..]
			.iter()
			.take_while(|primary_use| primary_use.key == resource_use.key)
			.any(|primary_use| primary_use.region.overlaps(resource_use.region))
	}

	/// Whether `self` and `other` touch overlapping memory with at least one write (conflicting tables must be [`Self::merged`]).
	pub(crate) fn conflicts_with(&self, other: &Self) -> bool {
		// The smaller table is walked and the larger one searched.
		let (walked, searched) = if self.uses.len() <= other.uses.len() {
			(self, other)
		} else {
			(other, self)
		};
		let (writable, read_only) = walked.uses.split_at(walked.writable);
		writable.iter().any(|resource_use| searched.overlaps(resource_use))
			|| read_only
				.iter()
				.any(|resource_use| Self::part_overlaps(&searched.uses[..searched.writable], resource_use))
	}

	/// Returns one table that holds the uses of every table of `tables`, consolidated.
	pub(crate) fn merged<'a>(tables: impl IntoIterator<Item = &'a Self>) -> Self {
		Self::new(tables.into_iter().flat_map(|table| table.uses.iter().copied()).collect())
	}
}

/// The `MetalHazard` struct records one earlier access that forced a barrier, so capture tools can show why it exists.
#[cfg(debug_assertions)]
#[derive(Clone, Copy, PartialEq)]
pub(crate) struct MetalHazard {
	pub(crate) key: MetalResourceKey,
	pub(crate) region: MetalResourceRegion,
	pub(crate) previous: crate::AccessPolicies,
	pub(crate) next: crate::AccessPolicies,
}

/// The `MetalResourceTracker` struct retains region-aware access history for one Metal command queue.
#[derive(Default)]
pub(crate) struct MetalResourceTracker {
	states: HashMap<MetalResourceKey, ResourceHistory>,
	/// Pre-mutation snapshots for [`Self::rollback_recording`] (restored in reverse order).
	undo_states: Vec<(MetalResourceKey, Option<ResourceHistory>)>,
	recording: bool,
	/// Monotonic recording-attempt counter so each transaction snapshots a resource at most once.
	transaction: u64,
	/// Bumped on writes, removals, or recording boundaries to invalidate settled read-only [`DescriptorUses`].
	generation: u64,
	/// The number the recording in progress, or the next one, publishes its accesses under.
	next_recording: u64,
	/// Every recording numbered below this has completed on the GPU.
	completed_below: u64,
	/// Out-of-order completed recordings waiting for earlier ones before `completed_below` can advance.
	completed_ahead: SmallVec<[u64; 8]>,
	/// The unordered group being planned, or `0` outside a group. See [`Self::begin_unordered`].
	group: u64,
	/// The group number given out last. Numbers are never reused, so a state only ever matches its own group.
	last_group: u64,
	/// Barriers logged in `barrier_encoder` in encoding order; used to elide already-satisfied hazards (cleared on encoder switch).
	encoder_barriers: SmallVec<[PlannedBarrier; 8]>,
	barrier_encoder: u32,
	/// What [`Self::record_final`] last recorded and the history it left, see [`FinalUses`].
	last_final: Option<FinalUses>,
	/// Resources touched by the active recording (`written == true` if any use in this recording wrote the region),
	/// drained at [`Self::finish_recording`] for multi-queue hazard validation and automatic cross-frame ordering.
	recording_accesses: HashMap<MetalResourceKey, SmallVec<[(MetalResourceRegion, bool); 2]>>,
	/// The hazards behind the barrier of the most recently planned command.
	#[cfg(debug_assertions)]
	hazards: SmallVec<[MetalHazard; 4]>,
}

/// The `CrossQueueRegionState` struct tracks the latest GPU queue timeline values that wrote or read one concrete
/// resource region across frames so cross-queue submissions wait automatically without user-managed sync handles.
#[derive(Clone, Default)]
pub(crate) struct CrossQueueRegionState {
	pub(crate) region: MetalResourceRegion,
	/// `(queue_index, event_value)` of the latest writer across all queues.
	pub(crate) last_writer: Option<(usize, u64)>,
	/// Latest `(queue_index, event_value)` per queue that read this region since `last_writer`.
	pub(crate) last_readers: SmallVec<[(usize, u64); 2]>,
}

impl Default for MetalResourceRegion {
	fn default() -> Self {
		Self::Whole
	}
}

/// Memoizes the last [`MetalResourceTracker::record_final`] call so repeated per-draw attachment writes are a no-op when state hasn't changed.
struct FinalUses {
	scope: MetalEncoderScope,
	generation: u64,
	group: u64,
	barrier_encoder: u32,
	barriers: usize,
	uses: SmallVec<[MetalResourceUse; 8]>,
}

impl MetalResourceTracker {
	/// Returns the hazards behind the barrier of the most recently planned command.
	#[cfg(debug_assertions)]
	pub(crate) fn hazards(&self) -> &[MetalHazard] {
		&self.hazards
	}

	/// Starts a sparse transaction so abandoning a command recording can restore queue history.
	pub(crate) fn begin_recording(&mut self) {
		assert!(
			!self.recording,
			"Metal resource tracker transaction failed. The most likely cause is that queue history was reused before its previous recording finished.",
		);
		self.undo_states.clear();
		self.recording_accesses.clear();
		// Encoder ids restart with each recording, so the first encoder must not inherit the last one's barriers.
		self.encoder_barriers.clear();
		self.barrier_encoder = u32::MAX;
		// Encoder ids restart too, so the last recording's final uses say nothing about this one's.
		self.last_final = None;
		self.transaction += 1;
		self.recording = true;
	}

	/// Restores queue history after a command recording is abandoned before becoming executable.
	pub(crate) fn rollback_recording(&mut self) -> bool {
		if !std::mem::take(&mut self.recording) {
			return false;
		}
		self.recording_accesses.clear();
		// A resource removed and changed again was saved twice, so the oldest save is restored last.
		for (key, history) in self.undo_states.drain(..).rev() {
			if let Some(history) = history {
				self.states.insert(key, history);
			} else {
				self.states.remove(&key);
			}
		}
		self.generation += 1;
		true
	}

	/// Starts an unordered group ([`crate::submission::command_buffer::CommandBufferRecording::unordered`]) that skips intra-group hazards.
	pub(crate) fn begin_unordered(&mut self) {
		self.last_group += 1;
		self.group = self.last_group;
	}

	/// Ends the unordered group [`Self::begin_unordered`] started.
	pub(crate) fn end_unordered(&mut self) {
		self.group = 0;
	}

	/// Plans a command binding `bound` descriptor tables plus consolidated `additional_uses`, skipping settled read-only table uses.
	/// Bound tables must not conflict ([`DescriptorUses::conflicts_with`]) so skipped reads stay disjoint from command writes.
	pub(crate) fn consume_descriptor_tables(
		&mut self,
		scope: MetalEncoderScope,
		tables: &mut [TrackedTable],
		bound: &[u32],
		additional_uses: &[MetalResourceUse],
	) -> MetalBarrier {
		debug_assert!(
			additional_uses.is_sorted_by_key(|resource_use| (resource_use.key, resource_use.region)),
			"Unconsolidated Metal command uses. The most likely cause is that a caller skipped consolidate_in_place.",
		);
		let aliases_primary = additional_uses.iter().any(|additional_use| {
			bound
				.iter()
				.any(|&table| tables[table as usize].uses.overlaps(additional_use))
		});
		// Reset logged barriers when switching encoders (encoder ids also restart per recording).
		if let MetalEncoderScope::Encoder(encoder) = scope
			&& encoder != self.barrier_encoder
		{
			self.encoder_barriers.clear();
			self.barrier_encoder = encoder;
		}
		// Every table is judged against the history as the command found it.
		let current = (!aliases_primary).then_some((scope, self.generation, self.encoder_barriers.len()));
		/// Returns all uses if unsettled, or only writable uses when `table` already settled at `current`.
		fn unsettled_uses(table: &TrackedTable, current: SettledDescriptors) -> &[MetalResourceUse] {
			if current.is_some() && table.settled == current {
				&table.uses.uses[..table.uses.writable]
			} else {
				&table.uses.uses[..]
			}
		}

		let mut barrier = MetalBarrier::default();
		#[cfg(debug_assertions)]
		self.hazards.clear();
		for &table in bound {
			self.plan(scope, unsettled_uses(&tables[table as usize], current), &mut barrier);
		}
		self.plan(scope, additional_uses, &mut barrier);
		self.log_encoder_barrier(&barrier);

		if aliases_primary {
			// The uncommon alias path may copy descriptors so overlapping uses become one atomic command state.
			let mut uses = bound
				.iter()
				.flat_map(|&table| tables[table as usize].uses.uses.iter().copied())
				.collect::<SmallVec<[_; 16]>>();
			uses.extend_from_slice(additional_uses);
			Self::consolidate_in_place(&mut uses);
			for resource_use in uses {
				self.apply_use(scope, resource_use);
			}
			for &table in bound {
				tables[table as usize].settled = None;
			}
			return barrier;
		}
		for &table in bound {
			for &resource_use in unsettled_uses(&tables[table as usize], current) {
				self.apply_use(scope, resource_use);
			}
		}
		// Settle tables against post-command state; non-aliasing writes and additional uses don't invalidate table reads.
		for &resource_use in additional_uses {
			self.apply_use(scope, resource_use);
		}
		let settled = Some((scope, self.generation, self.encoder_barriers.len()));
		for &table in bound {
			tables[table as usize].settled = settled;
		}
		barrier
	}

	/// Logs barriers encoded before this command so later commands in the same encoder can elide covered hazards.
	fn log_encoder_barrier(&mut self, barrier: &MetalBarrier) {
		// Encoded before the command, so it orders later commands in this encoder against everything prior.
		for (after, before, visibility, queue) in [
			(
				barrier.encoder_after,
				barrier.encoder_before,
				barrier.encoder_visibility,
				false,
			),
			(barrier.queue_after, barrier.queue_before, barrier.queue_visibility, true),
		] {
			if !after.is_empty() {
				self.encoder_barriers.push(PlannedBarrier {
					after,
					before,
					device_visibility: visibility == mtl::MTL4VisibilityOptions::Device,
					queue,
				});
			}
		}
	}

	/// Plans and applies one command's uses, which must be consolidated as [`Self::consolidate_in_place`] leaves them.
	pub(crate) fn consume_consolidated(&mut self, scope: MetalEncoderScope, uses: &[MetalResourceUse]) -> MetalBarrier {
		// A command that binds no table plans and applies only its own uses.
		self.consume_descriptor_tables(scope, &mut [], &[], uses)
	}

	/// Records consolidated attachment writes produced by an encoder without planning a barrier (memoized via [`FinalUses`]).
	pub(crate) fn record_final(&mut self, scope: MetalEncoderScope, uses: &[MetalResourceUse]) {
		debug_assert!(
			uses.is_sorted_by_key(|resource_use| (resource_use.key, resource_use.region)),
			"Unconsolidated final Metal resource uses. The most likely cause is that a caller skipped consolidate_in_place.",
		);
		// A recorded read counts as having waited for the writes it covers, which only a planned read did.
		debug_assert!(
			uses.iter()
				.all(|resource_use| resource_use.access.intersects(crate::AccessPolicies::WRITE)),
			"A final Metal resource use only reads. The most likely cause is that a render pass recorded an attachment read as final. Record only attachment writes as final uses.",
		);
		if self.last_final.as_ref().is_some_and(|last| {
			last.scope == scope
				&& last.generation == self.generation
				&& last.group == self.group
				&& last.barrier_encoder == self.barrier_encoder
				&& last.barriers == self.encoder_barriers.len()
				&& last.uses[..] == *uses
		}) {
			return;
		}
		for &resource_use in uses {
			self.apply_use(scope, resource_use);
		}
		// Applying a new write advances the generation, so the history is remembered as these uses left it.
		let last = self.last_final.get_or_insert_with(|| FinalUses {
			scope,
			generation: 0,
			group: 0,
			barrier_encoder: 0,
			barriers: 0,
			uses: SmallVec::new(),
		});
		last.scope = scope;
		last.generation = self.generation;
		last.group = self.group;
		last.barrier_encoder = self.barrier_encoder;
		last.barriers = self.encoder_barriers.len();
		last.uses.clear();
		last.uses.extend_from_slice(uses);
	}

	/// Removes a presented drawable because CAMetalLayer will not expose this acquisition to later commands.
	pub(crate) fn forget_drawable(&mut self, texture: &ProtocolObject<dyn mtl::MTLTexture>) {
		let key = MetalResourceKey::drawable(texture);
		if let Some(history) = self.states.remove(&key) {
			// A recording that already changed the states saved them then.
			if self.recording && history.saved != self.transaction {
				self.undo_states.push((key, Some(history)));
			}
			self.generation += 1;
		}
	}

	/// Marks `recording` GPU-complete and prunes history states strictly below the contiguous completion watermark to keep history bounded.
	pub(crate) fn complete_recording(&mut self, recording: u64) {
		if recording < self.completed_below {
			return;
		}
		self.completed_ahead.push(recording);
		let before = self.completed_below;
		while let Some(index) = self
			.completed_ahead
			.iter()
			.position(|&completed| completed == self.completed_below)
		{
			self.completed_ahead.swap_remove(index);
			self.completed_below += 1;
		}
		if self.completed_below == before || self.recording {
			return;
		}

		let completed_below = self.completed_below;
		let mut removed = false;
		self.states.retain(|_, history| {
			let count = history.states.len();
			history.states.retain(|state| state.recording >= completed_below);
			removed |= history.states.len() != count;
			!history.states.is_empty()
		});
		if removed {
			// Earlier reads may have been skipped against the removed states, so they must be planned again.
			self.generation += 1;
		}
	}

	/// Drains the concrete resource accesses recorded during the active transaction for multi-queue hazard validation.
	pub(crate) fn take_recording_accesses(&mut self) -> Vec<(MetalResourceKey, MetalResourceRegion, bool)> {
		let mut accesses = Vec::with_capacity(self.recording_accesses.len());
		for (key, regions) in self.recording_accesses.drain() {
			for (region, written) in regions {
				accesses.push((key, region, written));
			}
		}
		accesses
	}

	/// Commits the recording transaction to queue history and returns its completion id for [`Self::complete_recording`].
	pub(crate) fn finish_recording(&mut self) -> u64 {
		assert!(
			std::mem::take(&mut self.recording),
			"Metal resource tracker finalization failed. The most likely cause is that resource recording was not started.",
		);
		self.undo_states.clear();
		self.recording_accesses.clear();
		// Finished states now stand at queue scope (`scope_in`), requiring queue barriers rather than encoder barriers.
		self.generation += 1;
		let recording = self.next_recording;
		self.next_recording += 1;
		recording
	}

	/// Sorts and merges overlapping uses per resource in place so planning compares only against prior commands.
	pub(crate) fn consolidate_in_place<A: smallvec::Array<Item = MetalResourceUse>>(uses: &mut SmallVec<A>) {
		uses.retain(|resource_use| !resource_use.stages.is_empty() && !resource_use.access.is_empty());
		// Most commands name one resource or none besides their descriptor tables.
		if uses.len() < 2 {
			return;
		}
		uses.sort_unstable_by_key(|resource_use| (resource_use.key, resource_use.region));

		// Same-resource uses are adjacent, so merging scans only the current resource's kept slice.
		let mut kept = 0;
		let mut resource_start = 0;
		let mut ordered = true;
		for index in 0..uses.len() {
			let mut resource_use = uses[index];
			if kept == resource_start || uses[resource_start].key != resource_use.key {
				resource_start = kept;
			}
			// Loop because widening a region can overlap earlier kept uses; O(1) for the typical 1-use/resource case.
			while let Some(overlapped) =
				(resource_start..kept).find(|&position| uses[position].region.overlaps(resource_use.region))
			{
				let mut merged = uses[overlapped];
				merged.merge(resource_use);
				resource_use = merged;
				uses.copy_within(overlapped + 1..kept, overlapped);
				kept -= 1;
			}
			ordered &= kept == resource_start || uses[kept - 1].region <= resource_use.region;
			// Until a use merges, every use already is where it stays.
			if kept != index {
				uses[kept] = resource_use;
			}
			kept += 1;
		}
		uses.truncate(kept);
		// A merged use takes the place of the last use it absorbed, which a wider region can put out of order.
		if !ordered {
			uses.sort_unstable_by_key(|resource_use| (resource_use.key, resource_use.region));
		}
	}

	fn plan(&mut self, scope: MetalEncoderScope, uses: &[MetalResourceUse], barrier: &mut MetalBarrier) {
		for resource_use in uses {
			let Some(history) = self.states.get(&resource_use.key) else {
				continue;
			};
			for state in history
				.states
				.iter()
				.filter(|state| state.region.overlaps(resource_use.region))
			{
				let state_scope = state.scope_in(self.next_recording);
				// Skip hazards within the same unordered group (caller guarantees disjoint memory).
				let in_group = self.group != 0 && state.group == self.group;
				if in_group || !Self::has_hazard(state.access, resource_use.access) {
					continue;
				}
				// A write waits for the read that waited for this write, which orders it after this write too.
				if resource_use.access.intersects(crate::AccessPolicies::WRITE)
					&& state.read_after.is_some_and(|group| group == 0 || group != self.group)
				{
					continue;
				}
				// Skip if a prior barrier in this encoder already spans the required stages and visibility.
				if scope != MetalEncoderScope::Queue {
					let needs_visibility = state.access.intersects(crate::AccessPolicies::WRITE)
						&& resource_use.access.intersects(crate::AccessPolicies::READ);
					let same_encoder = state_scope == scope;
					let logged = if same_encoder {
						&self.encoder_barriers[state.barriers as usize..]
					} else {
						&self.encoder_barriers[..]
					};
					if logged.iter().any(|barrier| {
						barrier.queue != same_encoder && barrier.covers(*state, resource_use.stages, needs_visibility)
					}) {
						continue;
					}
				}
				#[cfg(debug_assertions)]
				{
					let hazard = MetalHazard {
						key: resource_use.key,
						region: resource_use.region,
						previous: state.access,
						next: resource_use.access,
					};
					if !self.hazards.contains(&hazard) {
						self.hazards.push(hazard);
					}
				}
				let (after, before, visibility) = if state_scope == scope {
					(
						&mut barrier.encoder_after,
						&mut barrier.encoder_before,
						&mut barrier.encoder_visibility,
					)
				} else {
					(
						&mut barrier.queue_after,
						&mut barrier.queue_before,
						&mut barrier.queue_visibility,
					)
				};
				*after |= state.stages;
				*before |= resource_use.stages;
				if state.access.intersects(crate::AccessPolicies::WRITE)
					&& resource_use.access.intersects(crate::AccessPolicies::READ)
				{
					*visibility = mtl::MTL4VisibilityOptions::Device;
				}
			}
		}
	}

	fn apply_use(&mut self, scope: MetalEncoderScope, resource_use: MetalResourceUse) {
		if self.recording {
			let written = resource_use.access.intersects(crate::AccessPolicies::WRITE);
			let entries = self.recording_accesses.entry(resource_use.key).or_default();
			if let Some((_, prev_written)) = entries.iter_mut().find(|(region, _)| *region == resource_use.region) {
				*prev_written |= written;
			} else {
				entries.push((resource_use.region, written));
			}
		}
		// Only the current encoder's barriers are logged; a state in any other scope sees none.
		let barriers = match scope {
			MetalEncoderScope::Encoder(encoder) if encoder == self.barrier_encoder => self.encoder_barriers.len() as u32,
			_ => 0,
		};
		let recording = self.next_recording;
		// Snapshot once per transaction for rollback and settle finished recordings before mutating.
		let saved = if self.recording { self.transaction } else { 0 };
		let history = match self.states.entry(resource_use.key) {
			std::collections::hash_map::Entry::Occupied(entry) => {
				let history = entry.into_mut();
				if self.recording && history.saved != saved {
					self.undo_states.push((resource_use.key, Some(history.clone())));
					history.saved = saved;
				}
				if history.settled != recording {
					history.settle(recording);
				}
				history
			}
			std::collections::hash_map::Entry::Vacant(entry) => {
				if self.recording {
					self.undo_states.push((resource_use.key, None));
				}
				entry.insert(ResourceHistory {
					states: SmallVec::new(),
					settled: recording,
					saved,
				})
			}
		};
		let states = &mut history.states;
		let group = self.group;
		if resource_use.access.intersects(crate::AccessPolicies::WRITE) {
			// A write waits on all overlapping states, so it supersedes every state it covers.
			if states.iter().any(|state| state.region.overlaps(resource_use.region)) {
				// Fast-path identical repeated writes (e.g., per-draw attachment writes) in place without bumping generation.
				let mut covered = states.iter_mut().filter(|state| resource_use.region.covers(state.region));
				if let (Some(state), None) = (covered.next(), covered.next())
					&& state.scope_in(recording) == scope
					&& state.region == resource_use.region
					&& state.access == resource_use.access
					&& state.stages == resource_use.stages
				{
					// The state now also stands for this recording, so it stays until this recording completes.
					state.recording = recording;
					// This use was already planned against the state, so the group's later uses may skip it.
					state.group = group;
					// It now stands for the newest command too, which only barriers encoded after that one order.
					state.barriers = barriers;
					// No read has waited for the newest write yet.
					state.read_after = None;
					return;
				}
				states.retain(|state| !resource_use.region.covers(state.region));
			}
			self.generation += 1;
		} else {
			// Reads keep prior writes (barriers are encoder/stage-local), but tag covered writes so later writes wait on the read.
			for state in states.iter_mut().filter(|state| {
				state.access.intersects(crate::AccessPolicies::WRITE)
					&& resource_use.region.covers(state.region)
					&& !(group != 0 && state.group == group)
			}) {
				state.read_after = Some(group);
			}
			// Reads of different groups stay apart, so a write skips only the reads of its own group.
			if let Some(state) = states.iter_mut().find(|state| {
				state.scope_in(recording) == scope
					&& state.region == resource_use.region
					&& state.access == resource_use.access
					&& state.group == group
			}) {
				// Widening a read's stages cannot give another read a hazard.
				state.stages |= resource_use.stages;
				state.recording = recording;
				state.barriers = barriers;
				return;
			}
		}

		states.push(MetalResourceState {
			region: resource_use.region,
			stages: resource_use.stages,
			access: resource_use.access,
			scope,
			recording,
			group,
			barriers,
			read_after: None,
		});
	}

	fn has_hazard(previous: crate::AccessPolicies, next: crate::AccessPolicies) -> bool {
		(previous | next).intersects(crate::AccessPolicies::WRITE)
	}
}

#[cfg(test)]
mod tests {
	use std::ops::{Deref, DerefMut};

	use mtl::{MTL4VisibilityOptions as Visibility, MTLStages as Stage};

	use super::*;
	use crate::AccessPolicies;

	const READ: AccessPolicies = AccessPolicies::READ;
	const WRITE: AccessPolicies = AccessPolicies::WRITE;
	const QUEUE: MetalEncoderScope = MetalEncoderScope::Queue;

	fn enc(id: u32) -> MetalEncoderScope {
		MetalEncoderScope::Encoder(id)
	}

	fn buf(index: u32, offset: usize, size: usize, access: AccessPolicies, stages: Stage) -> MetalResourceUse {
		MetalResourceUse::buffer(BufferHandle::from_index(index.into()), offset, size, stages, access)
	}

	fn buffer(access: AccessPolicies, stages: Stage) -> MetalResourceUse {
		buf(1, 0, 64, access, stages)
	}

	fn second_buffer(access: AccessPolicies, stages: Stage) -> MetalResourceUse {
		buf(2, 0, 64, access, stages)
	}

	fn image(mip_level: Option<u32>, access: AccessPolicies, stages: Stage) -> MetalResourceUse {
		MetalResourceUse::image(ImageHandle::from_index(1), mip_level, None, stages, access)
	}

	fn descriptor_table(uses: &[MetalResourceUse]) -> TrackedTable {
		TrackedTable::new(std::sync::Arc::new(DescriptorUses::new(uses.iter().copied().collect())))
	}

	#[derive(Default)]
	struct Harness(MetalResourceTracker);

	impl Deref for Harness {
		type Target = MetalResourceTracker;
		fn deref(&self) -> &Self::Target {
			&self.0
		}
	}

	impl DerefMut for Harness {
		fn deref_mut(&mut self) -> &mut Self::Target {
			&mut self.0
		}
	}

	impl Harness {
		/// Plans one command that binds no descriptor table, consolidating its uses as a recording does.
		fn use_at(&mut self, scope: MetalEncoderScope, uses: impl IntoIterator<Item = MetalResourceUse>) -> MetalBarrier {
			let mut uses = uses.into_iter().collect::<SmallVec<[_; 16]>>();
			MetalResourceTracker::consolidate_in_place(&mut uses);
			self.0.consume_consolidated(scope, &uses)
		}

		fn use_one(&mut self, scope: MetalEncoderScope, resource_use: MetalResourceUse) -> MetalBarrier {
			self.use_at(scope, [resource_use])
		}

		/// Plans one command that binds `table`, plus its consolidated command-specific uses.
		fn use_table(
			&mut self,
			scope: MetalEncoderScope,
			table: &mut TrackedTable,
			additional_uses: &[MetalResourceUse],
		) -> MetalBarrier {
			self.0
				.consume_descriptor_tables(scope, std::slice::from_mut(table), &[0], additional_uses)
		}

		/// Records one finished recording that makes `resource_use` and returns the number it was published under.
		fn record(&mut self, resource_use: MetalResourceUse) -> u64 {
			self.0.begin_recording();
			self.use_one(enc(0), resource_use);
			self.0.finish_recording()
		}
	}

	fn assert_no_barrier(barrier: MetalBarrier) {
		assert!(!barrier.has_queue_dependency() && !barrier.has_encoder_dependency());
	}

	fn assert_encoder(barrier: MetalBarrier, after: Stage, before: Stage, visibility: Option<Visibility>) {
		assert_eq!((barrier.encoder_after, barrier.encoder_before), (after, before));
		if let Some(expected) = visibility {
			assert_eq!(barrier.encoder_visibility, expected);
		}
	}

	fn assert_queue(barrier: MetalBarrier, after: Stage, before: Stage, visibility: Option<Visibility>) {
		assert_eq!((barrier.queue_after, barrier.queue_before), (after, before));
		if let Some(expected) = visibility {
			assert_eq!(barrier.queue_visibility, expected);
		}
	}

	#[test]
	fn unordered_group_orders_only_against_work_outside_it() {
		let mut h = Harness::default();
		let write = buffer(WRITE, Stage::Dispatch);
		h.use_one(enc(1), buffer(WRITE, Stage::Blit));

		h.begin_unordered();
		let first = h.use_one(enc(1), write);
		let second = h.use_one(enc(1), write);
		h.end_unordered();
		let read = h.use_one(enc(1), buffer(READ, Stage::Blit));
		// A later group is a different group, so its first write waits for the read.
		h.begin_unordered();
		let later = h.use_one(enc(1), write);
		h.end_unordered();

		assert_encoder(first, Stage::Blit, Stage::Dispatch, None);
		assert_no_barrier(second);
		assert_encoder(read, Stage::Dispatch, Stage::Blit, Some(Visibility::Device));
		assert_encoder(later, Stage::Blit, Stage::Dispatch, None);
	}

	#[test]
	fn unordered_group_skips_descriptor_table_writes_between_its_dispatches() {
		let mut h = Harness::default();
		let mut descriptors = descriptor_table(&[buffer(WRITE, Stage::Dispatch), second_buffer(READ, Stage::Dispatch)]);
		h.use_one(enc(1), buffer(WRITE, Stage::Blit));

		h.begin_unordered();
		let first = h.use_table(enc(1), &mut descriptors, &[]);
		let second = h.use_table(enc(1), &mut descriptors, &[]);
		h.end_unordered();

		assert_eq!(first.encoder_after, Stage::Blit);
		assert_no_barrier(second);
	}

	/// Verifies exact queue/encoder barrier stages and visibility across read/write and disjoint-range pairs.
	#[test]
	fn a_use_after_another_plans_the_barrier_its_hazard_needs() {
		let (none, blit, dispatch) = (Stage::empty(), Stage::Blit, Stage::Dispatch);
		let range = |offset, stages, access| buf(1, offset, 64, access, stages);
		// (prior_scope, prior_use), next_use (in enc 1), (expected_queue_after, expected_encoder_after), device_visible.
		let cases = [
			((QUEUE, range(0, blit, READ)), range(0, dispatch, READ), (none, none), false),
			((QUEUE, range(0, blit, WRITE)), range(0, dispatch, READ), (blit, none), true),
			(
				(enc(1), range(0, dispatch, WRITE)),
				range(0, blit, READ),
				(none, dispatch),
				true,
			),
			(
				(enc(1), range(0, dispatch, READ)),
				range(0, blit, WRITE),
				(none, dispatch),
				false,
			),
			(
				(QUEUE, range(0, blit, WRITE)),
				range(128, dispatch, READ),
				(none, none),
				false,
			),
		];
		for ((first_scope, first), second, (queue_after, encoder_after), visible) in cases {
			let mut h = Harness::default();
			h.use_one(first_scope, first);
			let barrier = h.use_one(enc(1), second);

			assert_eq!((barrier.queue_after, barrier.encoder_after), (queue_after, encoder_after));
			let before = |after: Stage| if after.is_empty() { none } else { second.stages };
			assert_eq!(
				(barrier.queue_before, barrier.encoder_before),
				(before(queue_after), before(encoder_after))
			);
			assert_eq!(
				barrier.queue_visibility == Visibility::Device || barrier.encoder_visibility == Visibility::Device,
				visible
			);
		}
	}

	/// Verifies logged encoder barriers elide only hazards matching their stages, visibility, and order.
	#[test]
	fn encoded_barriers_cover_only_the_hazards_they_order() {
		let (blit, dispatch, none) = (Stage::Blit, Stage::Dispatch, (Stage::empty(), Stage::empty(), false));
		// Initial uses, then (subsequent_use, (expected_after, expected_before, device_visible)).
		let cases: [(_, &[_]); 3] = [
			// The second read is covered by the first read's barrier, but a write after that read is not.
			(
				[buffer(WRITE, dispatch), second_buffer(WRITE, dispatch)],
				&[
					(buffer(READ, dispatch), (dispatch, dispatch, true)),
					(second_buffer(READ, dispatch), none),
					(buffer(WRITE, dispatch), (dispatch, dispatch, false)),
				],
			),
			// The first read's barrier waits for dispatch work only, so a read of blit work needs its own.
			(
				[buffer(WRITE, dispatch), second_buffer(WRITE, blit)],
				&[
					(buffer(READ, dispatch), (dispatch, dispatch, true)),
					(second_buffer(READ, dispatch), (blit, dispatch, true)),
				],
			),
			// A write after a read only orders execution, which does not make another write visible to a later read.
			(
				[buffer(READ, dispatch), second_buffer(WRITE, dispatch)],
				&[
					(buffer(WRITE, dispatch), (dispatch, dispatch, false)),
					(second_buffer(READ, dispatch), (dispatch, dispatch, true)),
				],
			),
		];
		for (first, steps) in cases {
			let mut h = Harness::default();
			h.use_at(enc(1), first);
			for &(resource_use, expected) in steps {
				let barrier = h.use_one(enc(1), resource_use);
				let visible = barrier.encoder_visibility == Visibility::Device;
				assert_eq!((barrier.encoder_after, barrier.encoder_before, visible), expected);
				assert!(!barrier.has_queue_dependency());
			}
		}
	}

	#[test]
	fn encoded_barriers_do_not_carry_into_the_next_recording() {
		let mut h = Harness::default();
		h.begin_recording();
		h.use_one(enc(0), buffer(WRITE, Stage::Dispatch));
		h.use_one(enc(0), buffer(READ, Stage::Dispatch));
		h.finish_recording();

		h.begin_recording();
		h.use_one(enc(0), second_buffer(WRITE, Stage::Dispatch));
		let read = h.use_one(enc(0), second_buffer(READ, Stage::Dispatch));

		// The earlier recording's encoder 0 is a different encoder from this one's.
		assert_eq!(read.encoder_after, Stage::Dispatch);
		assert_eq!(read.encoder_visibility, Visibility::Device);
	}

	#[test]
	fn final_render_write_survives_an_aliased_descriptor_read() {
		let mut h = Harness::default();
		h.begin_recording();
		let attachment = buffer(WRITE, Stage::Fragment);
		h.use_one(enc(2), attachment);
		h.use_one(enc(2), buffer(READ, Stage::Fragment));
		h.record_final(enc(2), &[attachment]);
		h.finish_recording();

		let barrier = h.use_one(enc(3), buffer(READ, Stage::Dispatch));
		assert_queue(barrier, Stage::Fragment, Stage::Dispatch, Some(Visibility::Device));
	}

	#[test]
	fn table_read_after_a_barrier_is_not_ordered_by_it() {
		//! A table read after another hazard's barrier must still block later writes (barrier preceded the read).

		let mut h = Harness::default();
		let mut descriptors = descriptor_table(&[buffer(READ, Stage::Dispatch)]);
		let other = second_buffer(WRITE, Stage::Dispatch);
		h.use_one(enc(1), other);
		h.use_table(enc(1), &mut descriptors, &[]);
		// Writing the other buffer again needs a barrier, which changes nothing else in the history.
		let other_write = h.use_one(enc(1), other);
		h.use_table(enc(1), &mut descriptors, &[]);
		let write = h.use_one(enc(1), buffer(WRITE, Stage::Dispatch));

		assert_encoder(other_write, Stage::Dispatch, Stage::Dispatch, None);
		assert_encoder(write, Stage::Dispatch, Stage::Dispatch, None);
	}

	#[test]
	fn attachment_write_recorded_after_a_barrier_is_not_ordered_by_it() {
		//! An attachment write recorded after another hazard's barrier must still block later writes.

		let mut h = Harness::default();
		let attachment = buffer(WRITE, Stage::Fragment);
		let other = second_buffer(WRITE, Stage::Fragment);
		h.use_one(enc(1), other);
		h.record_final(enc(1), &[attachment]);
		// Writing the other buffer again needs a barrier, which changes nothing else in the history.
		let other_write = h.use_one(enc(1), other);
		h.record_final(enc(1), &[attachment]);
		let attachment_write = h.use_one(enc(1), attachment);

		assert_encoder(other_write, Stage::Fragment, Stage::Fragment, None);
		assert_encoder(attachment_write, Stage::Fragment, Stage::Fragment, None);
	}

	#[test]
	fn repeated_descriptor_reads_see_each_render_attachment_write() {
		let mut h = Harness::default();
		let attachment = buffer(WRITE, Stage::Fragment);
		let descriptor = buffer(READ, Stage::Fragment);
		h.use_one(enc(2), attachment);
		h.use_one(enc(2), descriptor);
		h.record_final(enc(2), &[attachment]);

		let barrier = h.use_one(enc(2), descriptor);
		assert_encoder(barrier, Stage::Fragment, Stage::Fragment, Some(Visibility::Device));
	}

	#[test]
	fn descriptor_read_after_an_intervening_blit_write_is_synchronized() {
		let mut h = Harness::default();
		let mut descriptors = descriptor_table(&[buffer(READ, Stage::Dispatch)]);
		h.use_table(enc(1), &mut descriptors, &[]);
		// The second command settles the reads, so the third must still notice the write in between.
		h.use_table(enc(1), &mut descriptors, &[]);
		h.use_one(enc(1), buffer(WRITE, Stage::Blit));

		let barrier = h.use_table(enc(1), &mut descriptors, &[]);
		assert_encoder(barrier, Stage::Blit, Stage::Dispatch, Some(Visibility::Device));
	}

	#[test]
	fn a_use_that_bridges_two_others_makes_them_one_use() {
		//! A write bridging two disjoint reads merges all three into one write covering the union of stages.

		let mut h = Harness::default();
		let range = |start: usize, end: usize, access, stages| buf(1, start, end - start, access, stages);
		h.use_at(
			enc(1),
			[
				range(0, 8, READ, Stage::Vertex),
				range(16, 24, READ, Stage::Fragment),
				range(4, 20, WRITE, Stage::Dispatch),
			],
		);
		let barrier = h.use_one(enc(1), range(20, 24, READ, Stage::Blit));

		assert_encoder(
			barrier,
			Stage::Vertex | Stage::Fragment | Stage::Dispatch,
			Stage::Blit,
			Some(Visibility::Device),
		);
	}

	#[test]
	fn overlapping_uses_in_one_command_preserve_the_write() {
		let mut h = Harness::default();
		let mut descriptors = descriptor_table(&[buffer(WRITE, Stage::Fragment)]);
		h.use_table(enc(1), &mut descriptors, &[buf(1, 0, 128, READ, Stage::Vertex)]);
		let barrier = h.use_one(enc(1), buf(1, 0, 128, READ, Stage::Blit));

		assert_encoder(barrier, Stage::Vertex | Stage::Fragment, Stage::Blit, Some(Visibility::Device));
	}

	#[test]
	fn repeated_descriptor_reads_still_order_a_later_write() {
		let mut h = Harness::default();
		let mut descriptors = descriptor_table(&[buffer(READ, Stage::Fragment)]);
		h.use_table(enc(1), &mut descriptors, &[]);
		h.use_table(enc(1), &mut descriptors, &[]);

		let barrier = h.use_one(enc(1), buffer(WRITE, Stage::Blit));
		assert_encoder(barrier, Stage::Fragment, Stage::Blit, None);
	}

	#[test]
	fn repeated_descriptor_writes_order_each_command() {
		let mut h = Harness::default();
		let mut descriptors = descriptor_table(&[buffer(WRITE, Stage::Dispatch), second_buffer(READ, Stage::Dispatch)]);
		h.use_table(enc(1), &mut descriptors, &[]);

		let barrier = h.use_table(enc(1), &mut descriptors, &[]);
		assert_encoder(barrier, Stage::Dispatch, Stage::Dispatch, None);
	}

	#[test]
	fn descriptor_reads_in_each_encoder_wait_for_an_earlier_write() {
		let mut h = Harness::default();
		// Reading one mip level leaves the whole-image write in the history, so every encoder must wait for it.
		let mut descriptors = descriptor_table(&[image(Some(0), READ, Stage::Fragment)]);
		h.use_one(QUEUE, image(None, WRITE, Stage::Dispatch));
		h.use_table(enc(1), &mut descriptors, &[]);

		let barrier = h.use_table(enc(2), &mut descriptors, &[]);
		assert_queue(barrier, Stage::Dispatch, Stage::Fragment, None);
	}

	#[test]
	fn abandoned_recording_restores_queue_history() {
		let mut h = Harness::default();
		h.use_one(QUEUE, buffer(WRITE, Stage::Blit));
		h.begin_recording();
		h.use_one(enc(1), buffer(READ, Stage::Dispatch));
		h.rollback_recording();

		let barrier = h.use_one(enc(2), buffer(READ, Stage::Dispatch));
		assert_queue(barrier, Stage::Blit, Stage::Dispatch, None);
	}

	#[test]
	fn completed_recording_write_needs_no_barrier() {
		let mut h = Harness::default();
		let write = h.record(buffer(WRITE, Stage::Blit));
		h.complete_recording(write);

		h.begin_recording();
		let barrier = h.use_one(enc(0), buffer(READ, Stage::Dispatch));
		assert_no_barrier(barrier);
	}

	#[test]
	fn reads_stay_ordered_until_every_earlier_recording_completes() {
		//! Tests that a later recording completing first does not drop a read an earlier, still running recording made.

		let mut h = Harness::default();
		let read = buffer(READ, Stage::Dispatch);
		let earlier = h.record(read);
		let later = h.record(read);
		let write = buffer(WRITE, Stage::Blit);

		h.complete_recording(later);
		h.begin_recording();
		let barrier = h.use_one(enc(0), write);
		h.rollback_recording();
		assert_queue(barrier, Stage::Dispatch, Stage::Blit, None);

		h.complete_recording(earlier);
		h.begin_recording();
		let barrier = h.use_one(enc(0), write);
		assert!(!barrier.has_queue_dependency());
	}

	#[test]
	fn reads_wait_for_a_write_another_read_already_waited_for() {
		//! A read's barrier is encoder/stage-local, so reads in other encoders or stages must still wait on the write.

		let mut h = Harness::default();
		h.use_one(enc(1), buffer(WRITE, Stage::Dispatch));
		h.use_one(enc(1), buffer(READ, Stage::Blit));

		let other_stage = h.use_one(enc(1), buffer(READ, Stage::Dispatch));
		let other_encoder = h.use_one(enc(2), buffer(READ, Stage::Blit));

		assert_encoder(other_stage, Stage::Dispatch, Stage::Dispatch, Some(Visibility::Device));
		assert_queue(other_encoder, Stage::Dispatch, Stage::Blit, Some(Visibility::Device));
	}

	#[test]
	fn reads_of_a_recording_that_read_its_own_write_wait_until_it_completes() {
		let mut h = Harness::default();
		let read = buffer(READ, Stage::Dispatch);
		h.begin_recording();
		h.use_one(enc(0), buffer(WRITE, Stage::AccelerationStructure));
		h.use_one(enc(0), read);
		let writing = h.finish_recording();

		h.begin_recording();
		let running = h.use_one(enc(0), read);
		h.finish_recording();
		h.complete_recording(writing);
		h.begin_recording();
		let completed = h.use_one(enc(0), read);

		assert_queue(running, Stage::AccelerationStructure, Stage::Dispatch, None);
		assert_no_barrier(completed);
	}

	#[test]
	fn a_queue_barrier_orders_the_later_commands_of_its_encoder() {
		let mut h = Harness::default();
		let read = buffer(READ, Stage::Dispatch);
		h.use_one(enc(1), buffer(WRITE, Stage::Blit));

		let first = h.use_one(enc(2), read);
		let second = h.use_one(enc(2), read);

		assert_eq!(first.queue_after, Stage::Blit);
		assert_no_barrier(second);
	}

	#[test]
	fn a_write_waits_for_the_read_that_waited_for_an_earlier_write() {
		//! Tests that a write after a read waits only for the read, which already waited for the write before it.

		let mut h = Harness::default();
		let write = buffer(WRITE, Stage::Fragment);
		h.use_one(enc(1), write);
		h.use_one(enc(2), buffer(READ, Stage::Dispatch));

		let later_write = h.use_one(enc(3), write);
		assert_queue(later_write, Stage::Dispatch, Stage::Fragment, Some(Visibility::None));
	}

	#[test]
	fn a_write_in_the_group_of_a_read_waits_for_the_write_the_read_waited_for() {
		//! A write inside a read's unordered group still waits on the earlier write that the read waited for.

		let mut h = Harness::default();
		h.use_one(enc(1), buffer(WRITE, Stage::Blit));

		// The read's queue barrier only orders enc(2), so enc(3)'s write must still wait on enc(1)'s write.
		h.begin_unordered();
		h.use_one(enc(2), buffer(READ, Stage::Dispatch));
		let write = h.use_one(enc(3), buffer(WRITE, Stage::Dispatch));
		h.end_unordered();

		assert_queue(write, Stage::Blit, Stage::Dispatch, None);
	}

	#[test]
	fn read_only_depth_attachment_shares_read_access_without_hazard() {
		//! Read-only depth attachment waits for prior depth write and shares read access with fragment sampling.

		let mut h = Harness::default();
		let depth_write = image(Some(0), WRITE, Stage::Fragment);
		let depth_read = image(Some(0), READ, Stage::Fragment);

		// Pass 1 writes the depth buffer.
		h.use_one(enc(1), depth_write);

		// Pass 2 attaches depth read-only (READ) and samples it in the fragment shader (READ) in the same encoder.
		let first_draw = h.use_at(enc(2), [depth_read, depth_read]);
		let second_draw = h.use_one(enc(2), depth_read);

		assert_queue(first_draw, Stage::Fragment, Stage::Fragment, Some(Visibility::Device));
		assert!(!first_draw.has_encoder_dependency());
		assert_no_barrier(second_draw);

		// Pass 3 reading depth again sees no spurious write from Pass 2.
		let later_read = h.use_one(enc(3), depth_read);
		assert_queue(later_read, Stage::Fragment, Stage::Fragment, Some(Visibility::Device));
	}
}
