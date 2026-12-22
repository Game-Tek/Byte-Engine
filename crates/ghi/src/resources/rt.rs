//! Ray-tracing acceleration structure geometry ([`TriangleGeometry`]) and per-frame instances ([`Instance`]).
//! Check [`crate::context::Context::supports_ray_tracing`], build bottom-level structures once, then place them in per-frame top-level structures.

use crate::graphics_hardware_interface::slots::Slots;
use crate::{
	BottomLevelAccelerationStructureHandle, BufferDescriptor, BufferStridedRange, DataTypes,
	TopLevelAccelerationStructureHandle, Uses,
};

/// Exclusive upper bound for [`Instance`] custom indices and hit group offsets (Vulkan's 24-bit limit).
pub const INSTANCE_INDEX_LIMIT: u32 = 1 << 24;

/// Indexed triangles for one bottom-level geometry (ordered as geometry index); buffers need [`crate::Uses::AccelerationStructureBuild`], 4-byte-aligned positions (`stride >= 12`), and index-aligned indices.
#[derive(Clone, Copy)]
pub struct TriangleGeometry {
	/// `[f32; 3]` positions separated by `stride`; vertex count is `size / stride`.
	pub positions: BufferStridedRange,
	/// Where the first index of the first triangle is. Indices count from the start of `positions`.
	pub indices: BufferDescriptor,
	/// [`DataTypes::U16`] or [`DataTypes::U32`].
	pub index_format: DataTypes,
	pub triangle_count: u32,
}

/// Places one bottom-level structure in a top-level build; hits report `custom_index` and SBT record `hit_group_offset + geometry_index`.
#[derive(Clone, Copy)]
pub struct Instance {
	/// 3×4 row-major object-to-world affine transform.
	pub transform: [[f32; 4]; 3],
	/// Hit-reported custom index (`< INSTANCE_INDEX_LIMIT`).
	pub custom_index: u32,
	/// A ray hits this instance only when the ray's mask and this mask share a bit.
	pub mask: u8,
	/// A value below [`INSTANCE_INDEX_LIMIT`] that a hit adds to its geometry index to give its record.
	pub hit_group_offset: u32,
	/// The structure this instance places. Record its build before the top-level build that reads this instance.
	pub bottom_level: BottomLevelAccelerationStructureHandle,
}

/// The `BuildState` enum follows a bottom-level structure through its one build.
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub(crate) enum BuildState {
	/// No executed recording built the structure, so a recording may build it.
	Unbuilt,
	/// A recording that has not executed yet holds the structure's build.
	Recorded,
	/// The recording that built the structure executed.
	#[cfg(not(target_os = "windows"))]
	Built,
}

/// The smallest scratch buffer an arena creates, so a frame of small builds does not grow it build by build.
pub(crate) const SMALLEST_SCRATCH_BUFFER: u64 = 1 << 20;

/// Per-frame-sequence bump arena handing disjoint scratch ranges to builds so they need no barriers between them.
pub(crate) struct ScratchArena<B> {
	pub(crate) buffer: Option<B>,
	base: u64,
	size: u64,
	cursor: u64,
}

impl<B> Default for ScratchArena<B> {
	fn default() -> Self {
		Self {
			buffer: None,
			base: 0,
			size: 0,
			cursor: 0,
		}
	}
}

impl<B> ScratchArena<B> {
	/// Rewinds the arena; the caller guarantees no command still uses its memory.
	pub(crate) fn reset(&mut self) {
		self.cursor = 0;
	}

	/// Returns how many bytes the buffer has left after the ranges handed out since the last reset.
	#[cfg(any(not(target_os = "macos"), test))]
	pub(crate) fn remaining(&self) -> u64 {
		self.size - self.cursor
	}

	/// Allocates a disjoint aligned address of `size` bytes, or `None` if the buffer is full.
	pub(crate) fn allocate(&mut self, size: u64, alignment: u64) -> Option<u64> {
		if self.size == 0 {
			return None;
		}
		// Scratch addresses must be aligned, not offsets, so the alignment applies to the address.
		let address = (self.base + self.cursor).next_multiple_of(alignment);
		let end = address - self.base + size.max(1);
		if end > self.size {
			return None;
		}
		self.cursor = end;
		Some(address)
	}

	/// Returns the size a replacement buffer needs so that `size` bytes at `alignment` fit, doubling the current one.
	pub(crate) fn grown_size(&self, size: u64, alignment: u64) -> u64 {
		(self.size * 2)
			.max(size.saturating_add(alignment))
			.max(SMALLEST_SCRATCH_BUFFER)
	}

	/// Swaps in a new backing buffer, rewinds the cursor, and returns the old buffer.
	pub(crate) fn replace(&mut self, buffer: Option<B>, base: u64, size: u64) -> Option<B> {
		self.base = base;
		self.size = size;
		self.cursor = 0;
		std::mem::replace(&mut self.buffer, buffer)
	}
}

/// The `CompactionSource` struct pairs replaced bottom-level storage with the epoch in which compaction replaced it.
struct CompactionSource<S> {
	storage: S,
	/// The epoch the replacement started. Top-level copies built in it or later name the replacement instead.
	epoch: u64,
}

/// A top-level acceleration structure with one frame-in-flight copy per slot.
pub(crate) struct TopLevel<C> {
	/// The copy a frame builds and reads, by the frame's sequence index.
	pub(crate) copies: smallvec::SmallVec<[C; crate::MAX_FRAMES_IN_FLIGHT]>,
	pub(crate) max_instance_count: u32,
	pub(crate) build_scratch_size: u64,
}

impl<C> TopLevel<C> {
	/// Returns the oldest recorded build epoch among copies that have been built at least once.
	pub(crate) fn min_built_epoch(&self, built_epoch: impl Fn(&C) -> Option<u64>) -> Option<u64> {
		self.copies.iter().filter_map(built_epoch).min()
	}
}

/// Pairs an executed compaction size query with its completion token.
pub(crate) struct PendingCompaction<Q, C> {
	pub(crate) query: Q,
	pub(crate) completion: C,
}

/// Stores bottom/top-level structures by handle plus replaced compaction sources kept alive for older top-level copies.
pub(crate) struct AccelerationStructureStore<B, T, S, P = (), C = ()> {
	pub(crate) bottom_levels: Slots<B>,
	pub(crate) top_levels: Slots<T>,
	/// Counts the compactions that replaced a structure, which orders them against top-level builds.
	pub(crate) epoch: u64,
	compaction_sources: Vec<CompactionSource<S>>,
	#[cfg_attr(target_os = "macos", allow(dead_code, reason = "Metal stores pending compactions separately for borrow splitting."))]
	pub(crate) pending_compactions: Vec<P>,
	#[cfg_attr(target_os = "macos", allow(dead_code, reason = "Metal stores compaction copies separately for borrow splitting."))]
	pub(crate) ready_compactions: Vec<C>,
}

impl<B, T, S, P, C> Default for AccelerationStructureStore<B, T, S, P, C> {
	fn default() -> Self {
		Self {
			bottom_levels: Slots::new(),
			top_levels: Slots::new(),
			epoch: 0,
			compaction_sources: Vec::new(),
			pending_compactions: Vec::new(),
			ready_compactions: Vec::new(),
		}
	}
}

impl<B, T, S, P, C> AccelerationStructureStore<B, T, S, P, C> {
	/// Returns the bottom-level structure `handle` names, or panics when it was destroyed.
	pub(crate) fn bottom_level(&self, handle: BottomLevelAccelerationStructureHandle) -> &B {
		self.bottom_levels
			.get(handle.bits())
			.unwrap_or_else(|| stale_handle("bottom-level"))
	}

	/// Mutable lookup for changing build state; panics if destroyed.
	pub(crate) fn bottom_level_mut(&mut self, handle: BottomLevelAccelerationStructureHandle) -> &mut B {
		self.bottom_levels
			.get_mut(handle.bits())
			.unwrap_or_else(|| stale_handle("bottom-level"))
	}

	/// Returns the top-level structure `handle` names, or panics when it was destroyed.
	pub(crate) fn top_level(&self, handle: TopLevelAccelerationStructureHandle) -> &T {
		self.top_levels
			.get(handle.bits())
			.unwrap_or_else(|| stale_handle("top-level"))
	}

	/// Mutable lookup for recording a frame build; panics if destroyed.
	#[cfg(not(target_os = "macos"))]
	pub(crate) fn top_level_mut(&mut self, handle: TopLevelAccelerationStructureHandle) -> &mut T {
		self.top_levels
			.get_mut(handle.bits())
			.unwrap_or_else(|| stale_handle("top-level"))
	}

	/// Bumps the compaction epoch and retains replaced `storage` until older top-level copies are rebuilt.
	pub(crate) fn record_compaction_source(&mut self, storage: S) {
		self.epoch += 1;
		self.compaction_sources.push(CompactionSource {
			storage,
			epoch: self.epoch,
		});
	}

	/// Releases replaced compaction storage once every top-level copy's `oldest_epoch` has passed it.
	pub(crate) fn take_released_compaction_sources<'a>(
		&'a mut self,
		oldest_epoch: impl Fn(&T) -> Option<u64>,
	) -> impl Iterator<Item = S> + 'a {
		let oldest = if self.compaction_sources.is_empty() {
			0
		} else {
			self.top_levels
				.values()
				.filter_map(oldest_epoch)
				.min()
				.unwrap_or(u64::MAX)
		};
		self.compaction_sources
			.extract_if(.., move |source| source.epoch <= oldest)
			.map(|source| source.storage)
	}

	/// Drains all retained compaction sources, for teardown once the device is idle.
	#[cfg(target_os = "linux")]
	pub(crate) fn drain_compaction_sources(&mut self) -> impl Iterator<Item = S> + '_ {
		self.compaction_sources.drain(..).map(|source| source.storage)
	}
}

/// Returns the bytes one index of `format` occupies: 2 for [`DataTypes::U16`], otherwise 4.
pub(crate) fn index_size(format: DataTypes) -> usize {
	match format {
		DataTypes::U16 => 2,
		_ => 4,
	}
}

/// Returns the bytes the indices of `geometry` span.
pub(crate) fn index_bytes(geometry: &TriangleGeometry) -> usize {
	geometry.triangle_count as usize * 3 * index_size(geometry.index_format)
}

/// Panics for a handle whose structure was destroyed. `level` is "bottom-level" or "top-level".
pub(crate) fn stale_handle(level: &str) -> ! {
	panic!(
		"The {level} acceleration structure handle is stale. The most likely cause is that the structure was destroyed before this call. Stop using a handle once you destroy its structure, and create a new structure instead."
	)
}

/// Panics when `backend` cannot ray-trace for `operation`.
// DX12 names the DXR tier it needs in its own message.
#[cfg(not(target_os = "windows"))]
pub(crate) fn unsupported(backend: &str, operation: &str) -> ! {
	panic!(
		"{backend} could not {operation}. The most likely cause is that the device was created without the ray tracing feature, or that its GPU does not support ray tracing. Check Context::supports_ray_tracing before you {operation}, and request Features::ray_tracing when you create the device."
	)
}

/// Validates non-empty geometries, U16/U32 indices, and 4-byte-aligned `stride >= 12`; follow with [`check_geometry_range`].
pub(crate) fn check_bottom_level_geometries(backend: &str, geometries: &[TriangleGeometry]) {
	assert!(
		!geometries.is_empty(),
		"{backend} bottom-level acceleration structure creation failed. The most likely cause is that no triangle geometry was given. Pass at least one geometry.",
	);
	for geometry in geometries {
		assert!(
			matches!(geometry.index_format, DataTypes::U16 | DataTypes::U32),
			"{backend} triangle geometry has an unsupported index format. The most likely cause is that the index format is not a 16-bit or 32-bit integer. Use DataTypes::U16 or DataTypes::U32.",
		);
		let stride = geometry.positions.stride;
		assert!(
			stride >= 12 && stride.is_multiple_of(4),
			"{backend} triangle geometry has an unsupported position stride. The most likely cause is that the stride is smaller than three floats or not a multiple of 4 bytes. stride={stride}. Use a stride of at least 12 bytes that is a multiple of 4.",
		);
	}
}

/// Validates `range` exists, has `AccelerationStructureBuild` use, fits in `buffer`, and meets `alignment` (4 for positions, [`index_size`] for indices).
pub(crate) fn check_geometry_range(
	backend: &str,
	range: &BufferDescriptor,
	size: usize,
	alignment: usize,
	buffer: Option<(Uses, usize)>,
) {
	let Some((uses, buffer_size)) = buffer else {
		panic!(
			"{backend} triangle geometry names a missing buffer. The most likely cause is that the buffer handle came from another context. Build geometry from buffers this context created."
		);
	};
	assert!(
		uses.contains(Uses::AccelerationStructureBuild),
		"{backend} triangle geometry reads a buffer without the acceleration structure build use. The most likely cause is that the buffer was created for drawing only. Add Uses::AccelerationStructureBuild to the buffer's builder.",
	);
	assert!(
		range.offset.checked_add(size).is_some_and(|end| end <= buffer_size),
		"{backend} triangle geometry passes the end of its buffer. The most likely cause is that the triangle count, stride, or offset describes more data than the buffer holds. range_end={}, buffer_size={buffer_size}. Reduce the count or fix the offset.",
		range.offset.saturating_add(size),
	);
	assert!(
		range.offset.is_multiple_of(alignment),
		"{backend} triangle geometry starts at a misaligned offset. The most likely cause is that the offset was not rounded to the element size. offset={}, alignment={alignment}. Align the offset to {alignment} bytes.",
		range.offset,
	);
}

/// Panics unless a top-level structure may be created for `max_instance_count` instances.
pub(crate) fn check_max_instance_count(backend: &str, max_instance_count: u32) {
	assert!(
		max_instance_count > 0,
		"{backend} top-level acceleration structure creation failed. The most likely cause is that the maximum instance count is zero. Pass the largest number of instances a frame places.",
	);
}

/// Panics unless a recording may claim the build of a bottom-level structure, which it may only while `unbuilt`.
pub(crate) fn check_unbuilt(backend: &str, unbuilt: bool) {
	assert!(
		unbuilt,
		"{backend} bottom-level acceleration structure was already built. The most likely cause is that its build was recorded twice, or that a recording which has not executed yet holds its build. Build each bottom-level structure once, and create a new structure for different geometry.",
	);
}

/// Panics because a top-level build was recorded without a frame, which picks the copy it builds.
pub(crate) fn outside_frame(backend: &str) -> ! {
	panic!(
		"{backend} top-level acceleration structure build was recorded outside a frame. The most likely cause is that the recording was created from a command buffer instead of a frame. Record top-level builds in a frame's recording, because each frame builds its own copy."
	)
}

/// Panics because a top-level structure has no copy for the recording's frame.
pub(crate) fn missing_frame_copy(backend: &str) -> ! {
	panic!(
		"{backend} top-level acceleration structure has no copy for this frame. The most likely cause is that the frames in flight grew after the structure was created. Create top-level structures after you set the frames in flight."
	)
}

/// Panics unless a top-level structure created for `max_instance_count` instances holds `instance_count`.
pub(crate) fn check_instance_count(backend: &str, instance_count: usize, max_instance_count: u32) {
	assert!(
		instance_count <= max_instance_count as usize,
		"{backend} top-level acceleration structure build has more instances than the structure holds. The most likely cause is that the scene grew past the maximum instance count given at creation. instances={instance_count}, max_instance_count={max_instance_count}. Create the structure with a larger maximum instance count.",
	);
}

/// Panics if a top-level copy is built more than once in the same frame.
// Only Vulkan and DX12 check this.
#[cfg(not(target_os = "macos"))]
pub(crate) fn check_first_build_this_frame(backend: &str, first: bool) {
	assert!(
		first,
		"{backend} top-level acceleration structure was built twice in one frame. The most likely cause is that two recordings of the frame build the same structure. Build each top-level structure once a frame, after every change to its instances.",
	);
}

/// Panics if `instance` exceeds 24-bit index limits or references an unbuilt bottom-level structure.
pub(crate) fn check_instance(backend: &str, instance: &Instance, bottom_level_built: bool) {
	assert!(
		instance.custom_index < INSTANCE_INDEX_LIMIT && instance.hit_group_offset < INSTANCE_INDEX_LIMIT,
		"{backend} acceleration structure instance has a custom index or hit group offset of 2^24 or more. The most likely cause is that an index table outgrew 24 bits. custom_index={}, hit_group_offset={}. Keep both values below rt::INSTANCE_INDEX_LIMIT.",
		instance.custom_index,
		instance.hit_group_offset,
	);
	assert!(
		bottom_level_built,
		"{backend} acceleration structure instance places a bottom-level structure that was never built. The most likely cause is that its build was not recorded before this top-level build. Record its build with build_bottom_level_acceleration_structures in this recording or an earlier one.",
	);
}

#[cfg(test)]
mod tests {
	use super::*;

	#[test]
	fn scratch_ranges_are_aligned_and_apart_until_the_arena_rewinds() {
		let mut arena = ScratchArena::<()>::default();
		assert_eq!(arena.allocate(16, 256), None);
		assert_eq!(arena.grown_size(16, 256), SMALLEST_SCRATCH_BUFFER);
		arena.replace(Some(()), 0x1000, 1024);
		assert_eq!(arena.allocate(100, 256), Some(0x1000));
		assert_eq!(arena.allocate(100, 256), Some(0x1100));
		assert_eq!(arena.allocate(600, 256), None);
		assert_eq!(arena.remaining(), 1024 - 0x164);
		arena.reset();
		assert_eq!(arena.allocate(600, 256), Some(0x1000));
		assert_eq!(
			arena.grown_size(4 * SMALLEST_SCRATCH_BUFFER, 256),
			4 * SMALLEST_SCRATCH_BUFFER + 256
		);
	}

	#[test]
	fn compaction_sources_release_once_every_top_level_copy_passes_their_epoch() {
		let mut store = AccelerationStructureStore::<(), Vec<Option<u64>>, u32>::default();
		let tl = TopLevelAccelerationStructureHandle::from_bits(store.top_levels.insert(vec![Some(0), Some(0)]));
		store.record_compaction_source(10);
		assert_eq!(store.epoch, 1);
		assert!(store.take_released_compaction_sources(|copies| copies.iter().flatten().copied().min()).next().is_none());

		store.top_levels.get_mut(tl.bits()).unwrap()[0] = Some(1);
		assert!(store.take_released_compaction_sources(|copies| copies.iter().flatten().copied().min()).next().is_none());

		store.top_levels.get_mut(tl.bits()).unwrap()[1] = Some(1);
		let released: Vec<_> = store
			.take_released_compaction_sources(|copies| copies.iter().flatten().copied().min())
			.collect();
		assert_eq!(released, vec![10]);
	}
}
