//! Internal native storage and state types owned by [`Context`].

use super::*;

/// Shader-visible CBV/SRV/UAV heap capacity for a rendering context.
pub(super) const RESOURCE_HEAP_CAPACITY: u32 = 1 << 18;

/// How many samplers the shader-visible sampler heap holds, the most a D3D12 shader-visible sampler heap may hold.
pub(super) const SAMPLER_HEAP_CAPACITY: u32 = 2048;

/// The `CommandBufferFrame` struct owns native recording state that can be reused after one frame sequence completes.
pub(super) struct CommandBufferFrame {
	pub(super) lifecycle: CommandBufferLifecycle,
	pub(super) allocator: ID3D12CommandAllocator,
	pub(super) command_list: ID3D12GraphicsCommandList7,
	pub(super) retained_resources: Vec<ID3D12Resource>,
	pub(super) retained_resource_keys: HashSet<usize>,
	pub(super) descriptor_requirements_scratch: descriptor_sets::DescriptorRequirementCollection,
	/// The backbuffers the recording rendered into, with the state each must end the recording in.
	pub(super) present_resources: SmallVec<[(ID3D12Resource, TextureBarrierState); 2]>,
	pub(super) recorded_readbacks: SmallVec<[TextureCopyHandle; 4]>,
	/// What the recording did to acceleration structures, which the context settles when the recording executes.
	pub(super) recorded_builds: acceleration_structures::RecordedBuilds,
	/// Bound vertex buffer views, kept so a later raster pipeline bind can patch their strides.
	pub(super) vertex_buffer_views: SmallVec<[D3D12_VERTEX_BUFFER_VIEW; 4]>,
	/// The vertex strides of the raster pipeline the recording bound last, by input slot.
	pub(super) vertex_strides: SmallVec<[u32; 4]>,
	pub(super) original_buffer_states: HashMap<usize, Option<BufferBarrierState>>,
	pub(super) original_image_states: HashMap<usize, Option<TextureBarrierState>>,
	/// The range of the shader-visible resource heap that this frame's UAV clears take their descriptors from.
	pub(super) clear_descriptors: Option<DescriptorLease>,
	/// Clear descriptor ranges outgrown during the recording, given back once its submission completes.
	pub(super) retired_clear_descriptors: SmallVec<[std::ops::Range<usize>; 2]>,
	pub(super) is_open: bool,
	pub(super) recorded_work: bool,
	pub(super) sequence_index: u8,
	pub(super) frame_synchronizer: Option<SynchronizerHandle>,
	pub(super) last_submission: Option<(SynchronizerHandle, u8)>,
}

impl CommandBufferFrame {
	/// Releases ownership recorded by the previous command list before this frame slot is reused.
	pub(super) fn clear_recording_state(&mut self) {
		self.recorded_work = false;
		self.frame_synchronizer = None;
		self.last_submission = None;
		self.retained_resources.clear();
		self.retained_resource_keys.clear();
		self.descriptor_requirements_scratch.clear();
		self.present_resources.clear();
		self.recorded_readbacks.clear();
		self.recorded_builds = Default::default();
		self.vertex_buffer_views.clear();
		self.vertex_strides.clear();
		self.original_buffer_states.clear();
		self.original_image_states.clear();
	}

	/// Starts the clear descriptor range over and gives back the ranges it outgrew, once no submission reads them.
	pub(super) fn rewind_clear_descriptors(&mut self, heaps: Option<&mut ShaderVisibleHeaps>) {
		if let Some(lease) = self.clear_descriptors.as_mut() {
			lease.used = 0;
		}
		if let Some(heaps) = heaps {
			for range in self.retired_clear_descriptors.drain(..) {
				heaps.free_resources.give_back(range);
			}
		} else {
			self.retired_clear_descriptors.clear();
		}
	}

	/// Gives back every clear descriptor range before changing the resource topology.
	pub(super) fn release_clear_descriptors(&mut self, heaps: Option<&mut ShaderVisibleHeaps>) {
		let clear_range = self.clear_descriptors.take().map(|lease| lease.range);
		if let Some(heaps) = heaps {
			for range in self.retired_clear_descriptors.drain(..) {
				heaps.free_resources.give_back(range);
			}
			if let Some(range) = clear_range {
				heaps.free_resources.give_back(range);
			}
		} else {
			self.retired_clear_descriptors.clear();
		}
	}
}

/// The `CommandBuffer` struct keeps one independently reusable native recording for each frame in flight.
pub(super) struct CommandBuffer {
	pub(super) queue_handle: QueueHandle,
	pub(super) frames: Vec<CommandBufferFrame>,
	pub(super) active_sequence_index: u8,
}

impl CommandBuffer {
	/// Selects the native recording state owned by the requested frame sequence.
	pub(super) fn activate_sequence(&mut self, sequence_index: u8) {
		assert!(
			(sequence_index as usize) < self.frames.len(),
			"Missing DX12 command-buffer frame. The most likely cause is that the command buffer was not extended after the frames-in-flight count increased."
		);
		self.active_sequence_index = sequence_index;
	}

	/// Returns whether any frame-local native recording matches the requested lifecycle predicate.
	pub(super) fn frames_any(&self, predicate: impl Fn(CommandBufferLifecycle) -> bool) -> bool {
		self.frames.iter().any(|frame| predicate(frame.lifecycle))
	}
}

impl std::ops::Deref for CommandBuffer {
	type Target = CommandBufferFrame;

	fn deref(&self) -> &Self::Target {
		&self.frames[self.active_sequence_index as usize]
	}
}

impl std::ops::DerefMut for CommandBuffer {
	fn deref_mut(&mut self) -> &mut Self::Target {
		&mut self.frames[self.active_sequence_index as usize]
	}
}

/// The `CommandBufferLifecycle` enum prevents a reusable native command list from being reset while an execution owns it.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(super) enum CommandBufferLifecycle {
	Idle,
	Recording,
	Scheduled,
	Submitted,
	Poisoned,
}

/// The `BufferBarrierState` struct preserves the synchronization and access contract for one buffer use.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) struct BufferBarrierState {
	pub(super) sync: D3D12_BARRIER_SYNC,
	pub(super) access: D3D12_BARRIER_ACCESS,
}

impl BufferBarrierState {
	pub(crate) const COMMON: Self = Self::new(D3D12_BARRIER_SYNC_ALL, D3D12_BARRIER_ACCESS_COMMON);
	pub(crate) const COPY_SOURCE: Self = Self::new(D3D12_BARRIER_SYNC_COPY, D3D12_BARRIER_ACCESS_COPY_SOURCE);
	pub(crate) const COPY_DESTINATION: Self = Self::new(D3D12_BARRIER_SYNC_COPY, D3D12_BARRIER_ACCESS_COPY_DEST);
	pub(crate) const VERTEX_BUFFER: Self = Self::new(D3D12_BARRIER_SYNC_VERTEX_SHADING, D3D12_BARRIER_ACCESS_VERTEX_BUFFER);
	pub(crate) const INDEX_BUFFER: Self = Self::new(D3D12_BARRIER_SYNC_INDEX_INPUT, D3D12_BARRIER_ACCESS_INDEX_BUFFER);
	pub(crate) const INDIRECT_ARGUMENT: Self =
		Self::new(D3D12_BARRIER_SYNC_EXECUTE_INDIRECT, D3D12_BARRIER_ACCESS_INDIRECT_ARGUMENT);
	pub(crate) const ACCELERATION_STRUCTURE_INPUT: Self =
		Self::new(D3D12_BARRIER_SYNC_ALL, D3D12_BARRIER_ACCESS_SHADER_RESOURCE);

	pub(crate) const fn new(sync: D3D12_BARRIER_SYNC, access: D3D12_BARRIER_ACCESS) -> Self {
		Self { sync, access }
	}

	pub(crate) const fn shader_resource(sync: D3D12_BARRIER_SYNC) -> Self {
		Self::new(sync, D3D12_BARRIER_ACCESS_SHADER_RESOURCE)
	}

	pub(crate) const fn constant_buffer(sync: D3D12_BARRIER_SYNC) -> Self {
		Self::new(sync, D3D12_BARRIER_ACCESS_CONSTANT_BUFFER)
	}

	pub(crate) const fn unordered_access(sync: D3D12_BARRIER_SYNC) -> Self {
		Self::new(sync, D3D12_BARRIER_ACCESS_UNORDERED_ACCESS)
	}
}

/// The `TextureBarrierState` struct preserves synchronization, access, and layout for one texture use.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) struct TextureBarrierState {
	pub(super) sync: D3D12_BARRIER_SYNC,
	pub(super) access: D3D12_BARRIER_ACCESS,
	pub(super) layout: D3D12_BARRIER_LAYOUT,
}

impl TextureBarrierState {
	pub(crate) const COMMON: Self = Self::new(D3D12_BARRIER_SYNC_ALL, D3D12_BARRIER_ACCESS_COMMON, D3D12_BARRIER_LAYOUT_COMMON);
	pub(crate) const PRESENT: Self = Self::new(D3D12_BARRIER_SYNC_NONE, D3D12_BARRIER_ACCESS_NO_ACCESS, D3D12_BARRIER_LAYOUT_PRESENT);
	pub(crate) const COPY_SOURCE: Self = Self::new(D3D12_BARRIER_SYNC_COPY, D3D12_BARRIER_ACCESS_COPY_SOURCE, D3D12_BARRIER_LAYOUT_COMMON);
	pub(crate) const COPY_DESTINATION: Self = Self::new(D3D12_BARRIER_SYNC_COPY, D3D12_BARRIER_ACCESS_COPY_DEST, D3D12_BARRIER_LAYOUT_COMMON);
	pub(crate) const RENDER_TARGET: Self = Self::new(D3D12_BARRIER_SYNC_RENDER_TARGET, D3D12_BARRIER_ACCESS_RENDER_TARGET, D3D12_BARRIER_LAYOUT_RENDER_TARGET);
	pub(crate) const DEPTH_WRITE: Self = Self::new(D3D12_BARRIER_SYNC_DEPTH_STENCIL, D3D12_BARRIER_ACCESS_DEPTH_STENCIL_WRITE, D3D12_BARRIER_LAYOUT_DEPTH_STENCIL_WRITE);
	pub(crate) const SHADING_RATE_SOURCE: Self = Self::new(d3d12::D3D12_BARRIER_SYNC_PIXEL_SHADING, d3d12::D3D12_BARRIER_ACCESS_SHADING_RATE_SOURCE, d3d12::D3D12_BARRIER_LAYOUT_SHADING_RATE_SOURCE);
	/// Simultaneous read-only depth testing and shader sampling during a render pass.
	pub(crate) const DEPTH_READ: Self = Self::new(
		D3D12_BARRIER_SYNC(D3D12_BARRIER_SYNC_DEPTH_STENCIL.0 | D3D12_BARRIER_SYNC_ALL_SHADING.0),
		D3D12_BARRIER_ACCESS(D3D12_BARRIER_ACCESS_DEPTH_STENCIL_READ.0 | D3D12_BARRIER_ACCESS_SHADER_RESOURCE.0),
		D3D12_BARRIER_LAYOUT_DIRECT_QUEUE_GENERIC_READ,
	);

	pub(crate) const fn new(sync: D3D12_BARRIER_SYNC, access: D3D12_BARRIER_ACCESS, layout: D3D12_BARRIER_LAYOUT) -> Self {
		Self { sync, access, layout }
	}

	pub(crate) const fn shader_resource(sync: D3D12_BARRIER_SYNC) -> Self {
		Self::new(sync, D3D12_BARRIER_ACCESS_SHADER_RESOURCE, D3D12_BARRIER_LAYOUT_SHADER_RESOURCE)
	}

	pub(crate) const fn unordered_access(sync: D3D12_BARRIER_SYNC) -> Self {
		Self::new(sync, D3D12_BARRIER_ACCESS_UNORDERED_ACCESS, D3D12_BARRIER_LAYOUT_UNORDERED_ACCESS)
	}
}

/// The `EnhancedBarrierBatch` struct owns grouped barriers and their retained resource references until submission.
#[derive(Default)]
pub(super) struct EnhancedBarrierBatch {
	pub(super) global: SmallVec<[D3D12_GLOBAL_BARRIER; 4]>,
	pub(super) buffer: SmallVec<[D3D12_BUFFER_BARRIER; 32]>,
	pub(super) texture: SmallVec<[D3D12_TEXTURE_BARRIER; 32]>,
	/// Legacy barriers for externally managed images (e.g., XR views) that enhanced barriers can't transition from non-COMMON layouts.
	pub(super) legacy: SmallVec<[D3D12_RESOURCE_BARRIER; 2]>,
}

impl EnhancedBarrierBatch {
	/// Reports whether the batch contains no barriers to submit.
	pub(super) fn is_empty(&self) -> bool {
		self.global.is_empty() && self.buffer.is_empty() && self.texture.is_empty() && self.legacy.is_empty()
	}

	/// Submits at most one native group for each enhanced barrier type.
	pub(super) fn submit(&self, command_list: &ID3D12GraphicsCommandList7) {
		let mut groups = SmallVec::<[D3D12_BARRIER_GROUP; 3]>::new();
		macro_rules! push_group {
			($barriers:expr, $ty:expr, $field:ident) => {
				if !$barriers.is_empty() {
					groups.push(D3D12_BARRIER_GROUP {
						Type: $ty,
						NumBarriers: $barriers.len() as u32,
						Anonymous: D3D12_BARRIER_GROUP_0 {
							$field: $barriers.as_ptr(),
						},
					});
				}
			};
		}
		push_group!(self.global, D3D12_BARRIER_TYPE_GLOBAL, pGlobalBarriers);
		push_group!(self.buffer, D3D12_BARRIER_TYPE_BUFFER, pBufferBarriers);
		push_group!(self.texture, D3D12_BARRIER_TYPE_TEXTURE, pTextureBarriers);
		if !self.legacy.is_empty() {
			// SAFETY: The barriers live in this batch, and the synchronous call only borrows them.
			unsafe { command_list.ResourceBarrier(&self.legacy) };
		}
		if !groups.is_empty() {
			// SAFETY: Each group points into this live batch, and the synchronous call only borrows the arrays.
			unsafe { command_list.Barrier(&groups) };
		}
	}
}

impl Drop for EnhancedBarrierBatch {
	fn drop(&mut self) {
		for barrier in &mut self.buffer {
			unsafe { std::mem::ManuallyDrop::drop(&mut barrier.pResource) };
		}
		for barrier in &mut self.texture {
			unsafe { std::mem::ManuallyDrop::drop(&mut barrier.pResource) };
		}
		for barrier in &mut self.legacy {
			unsafe { std::mem::ManuallyDrop::drop(&mut (*barrier.Anonymous.Transition).pResource) };
		}
	}
}

/// The `DescriptorHeap` struct caches native heap starts for allocation-free handle arithmetic.
#[derive(Clone)]
pub(super) struct DescriptorHeap {
	pub(super) native: ID3D12DescriptorHeap,
	pub(super) cpu_start: D3D12_CPU_DESCRIPTOR_HANDLE,
	pub(super) gpu_start: Option<D3D12_GPU_DESCRIPTOR_HANDLE>,
}

/// Shader-visible resource and sampler heaps (sampler heap reserves the first [`FIXED_SAMPLER_COUNT`] slots for fixed samplers) plus their range allocators.
pub(super) struct ShaderVisibleHeaps {
	pub(super) resources: DescriptorHeap,
	pub(super) samplers: DescriptorHeap,
	pub(super) free_resources: ::utils::RangeAllocator,
	pub(super) free_samplers: ::utils::RangeAllocator,
	/// How many descriptors `resources` holds.
	pub(super) resource_capacity: u32,
}

/// Bump-allocated range of the shader-visible resource heap for a command-buffer frame's UAV clears.
pub(super) struct DescriptorLease {
	pub(super) range: std::ops::Range<usize>,
	pub(super) used: u32,
}

/// The `DescriptorHeapArena` struct exists to reuse descriptor slots across command-buffer recordings.
pub(super) struct DescriptorHeapArena {
	pub(super) heap: DescriptorHeap,
	pub(super) capacity: u32,
	pub(super) used: u32,
}

/// The `RetainedCpuDescriptor` struct identifies a stable CPU descriptor slot owned by the device pool.
#[derive(Clone)]
pub(super) struct RetainedCpuDescriptor {
	pub(super) heap: DescriptorHeap,
	pub(super) page_index: usize,
	pub(super) slot: u32,
}

/// The `AttachmentViewKey` struct identifies a lazily created CPU descriptor for one native image attachment slice.
#[derive(Clone, Copy, PartialEq, Eq, Hash)]
pub(super) struct AttachmentViewKey {
	pub(super) resource: usize,
	pub(super) format: i32,
	pub(super) first_layer: u32,
	pub(super) layer_count: u32,
	pub(super) read_only: bool,
}

/// The `RenderTargetAttachment` struct carries one resolved color or depth attachment through native binding.
pub(super) struct RenderTargetAttachment {
	pub(super) image_handle: Option<crate::BaseImageHandle>,
	pub(super) resource: ID3D12Resource,
	pub(super) format: Formats,
	pub(super) array_layers: u32,
	pub(super) first_layer: u32,
	pub(super) layer_count: u32,
	pub(super) clear: Option<ClearValue>,
	pub(super) read_only: bool,
	pub(super) depth: bool,
}

/// Logical DX12 buffer holding copy 0 plus per-frame copies when [`crate::Copies::PerFrame`].
pub(crate) struct Buffer {
	pub(crate) memory: BufferMemory,
	pub(crate) frame_copies: Vec<BufferMemory>,
	pub(crate) size: usize,
	pub(crate) align: usize,
	pub(crate) uses: Uses,
	pub(crate) host_access: crate::HostAccess,
	pub(crate) copies: crate::Copies,
	pub(crate) name: Option<Box<str>>,
}

impl Buffer {
	/// Returns the storage that `sequence_index` uses: its own copy, or copy 0 for a buffer with one copy.
	pub(super) fn memory(&self, sequence_index: u8) -> &BufferMemory {
		match sequence_index {
			0 => &self.memory,
			index => self.frame_copies.get(index as usize - 1).unwrap_or(&self.memory),
		}
	}

	/// Returns the typed CPU view for `sequence_index`; panics if the buffer has no CPU mapping.
	pub(super) fn typed_pointer<T: ?Sized + crate::resources::buffer::BufferContents>(&self, sequence_index: u8) -> *mut T {
		let memory = self.memory(sequence_index);
		let data = if self.size == 0 {
			std::ptr::without_provenance_mut(self.align)
		} else {
			assert!(
				!memory.mapped.is_null(),
				"DX12 buffer has no CPU mapping. The most likely cause is a buffer built without host access. Build it with HostAccess::Write or HostAccess::Read."
			);
			memory.mapped
		};
		<T as crate::resources::buffer::BufferContents>::from_raw_parts(data, self.size).expect(
			"Failed to view a typed DX12 buffer. The most likely cause is that the buffer was built for another type. Use the handle with the type it was built with.",
		)
	}
}

/// Native resource for one buffer copy plus its persistent CPU mapping (when host-accessible).
pub(crate) struct BufferMemory {
	pub(crate) resource: Option<ID3D12Resource>,
	pub(crate) mapped: *mut u8,
	pub(crate) heap_kind: BufferHeapKind,
}

// SAFETY: `mapped` belongs exclusively to this value's resource and is unmapped on drop.
unsafe impl Send for BufferMemory {}

impl Drop for BufferMemory {
	fn drop(&mut self) {
		if !self.mapped.is_null()
			&& let Some(resource) = self.resource.as_ref()
		{
			unsafe {
				resource.Unmap(0, None);
			}
		}
	}
}

pub(super) struct BufferCopyInfo {
	pub(super) resource: ID3D12Resource,
	pub(super) size: usize,
}

/// The `ResourceIoBufferDestination` struct carries a static DX12 buffer into a DirectStorage request.
pub(crate) struct ResourceIoBufferDestination {
	pub(crate) resource: ID3D12Resource,
	pub(crate) size: usize,
	pub(crate) common_state: bool,
	pub(crate) direct_storage_compatible: bool,
}

/// The `ResourceIoImageDestination` struct carries a static DX12 image into a DirectStorage request.
pub(crate) struct ResourceIoImageDestination {
	pub(crate) resource: ID3D12Resource,
	pub(crate) extent: Extent,
	pub(crate) format: Formats,
	pub(crate) array_layers: u32,
	pub(crate) mip_levels: u32,
	pub(crate) common_state: bool,
}

/// The `TextureReadback` struct keeps one DX12 transfer result and optional native staging alive until consumption.
pub(super) struct TextureReadback {
	pub(super) completion: Option<(crate::resources::synchronizer::SynchronizerHandle, u64)>,
	pub(super) resource: Option<ID3D12Resource>,
	pub(super) sequence_index: u8,
	pub(super) row_pitch: usize,
	pub(super) height: usize,
	pub(super) depth: usize,
	pub(super) size: usize,
	pub(super) mapping_failed: bool,
	pub(super) data: MappedTextureReadback,
}

/// The `BufferHeapKind` enum names the native heap a buffer lives in, which its CPU access and uses decide.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum BufferHeapKind {
	Default,
	Upload,
	Readback,
}

pub(crate) struct Image {
	pub(crate) extent: Extent,
	pub(crate) is_3d: bool,
	pub(crate) format: Formats,
	pub(crate) uses: Uses,
	pub(crate) array_layers: u32,
	pub(crate) requested_mip_levels: u32,
	pub(crate) resource: Option<ID3D12Resource>,
	pub(crate) frame_resources: Option<Vec<Option<ID3D12Resource>>>,
	pub(crate) optimized_clear_value: Option<D3D12_CLEAR_VALUE>,
	pub(crate) name: Option<Box<str>>,
}

impl Image {
	/// Returns how many mips the image holds at its current extent; see [`crate::resources::image::mip_count`].
	pub(super) fn mip_levels(&self) -> u32 {
		crate::resources::image::mip_count(self.extent, self.requested_mip_levels)
	}
}

/// Logical descriptor set holding retained writes, one shared sampler heap range, and per-sequence resource heap copies.
/// Copy `0` serves out-of-frame recordings (`Context::record`); copies `1..=frames` serve each frame sequence.
pub(super) struct DescriptorSet {
	pub(super) layout: crate::resources::shader::DescriptorSetLayout,
	pub(super) read_only_textures_only: bool,
	pub(super) sampler_bases: Box<[u32]>,
	pub(super) sampler_count: u32,
	pub(super) descriptors: Box<[Option<RetainedDescriptor>]>,
	pub(super) sampler_base: u32,
	pub(super) sampler_reader: Option<SetReader>,
	pub(super) sampler_stale: Vec<u32>,
	pub(super) copies: SmallVec<[SetCopy; crate::MAX_FRAMES_IN_FLIGHT + 1]>,
}

/// One copy's shader-visible resource heap range, dirty list, and incrementally maintained deduplicated consumptions.
pub(super) struct SetCopy {
	pub(super) resource_base: u32,
	pub(super) reader: Option<SetReader>,
	pub(super) stale: Vec<u32>,
	pub(super) resolved_elements: Box<[Option<(usize, u8)>]>,
	pub(super) consumptions: Vec<SetConsumption>,
	pub(super) consumption_index: Option<HashMap<usize, usize>>,
	pub(super) settled_raster_read_only: bool,
	pub(super) dirty_consumptions: Vec<u32>,
}

impl SetCopy {
	pub(super) fn find_consumption(&self, resource_key: usize) -> Option<usize> {
		match &self.consumption_index {
			Some(index) => index.get(&resource_key).copied(),
			None => self
				.consumptions
				.iter()
				.position(|consumption| consumption.resource_key == resource_key),
		}
	}

	pub(super) fn mark_dirty_consumption(&mut self, index: u32) {
		if !self.settled_raster_read_only {
			return;
		}
		let limit = self.consumptions.len().max(16);
		if self.dirty_consumptions.len() >= limit {
			self.settled_raster_read_only = false;
			self.dirty_consumptions.clear();
		} else {
			self.dirty_consumptions.push(index);
		}
	}
}

/// One deduplicated native resource referenced by a [`SetCopy`], with per-slot reference counts for O(1) incremental updates.
pub(super) struct SetConsumption {
	pub(super) resource: ID3D12Resource,
	pub(super) resource_key: usize,
	pub(super) image: Option<crate::BaseImageHandle>,
	pub(super) acceleration_structure: bool,
	pub(super) resources: u64,
	pub(super) resource_counts: SmallVec<[(u8, u32); 2]>,
}

/// Selects which copy of a [`DescriptorSet`] a recording reads: copy 0 outside frames, or `1 + sequence` inside a frame.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum SetCopyKey {
	Recording,
	Frame { sequence: u8, epoch: u64 },
}

impl SetCopyKey {
	pub(crate) fn index(self) -> usize {
		match self {
			Self::Recording => 0,
			Self::Frame { sequence, .. } => 1 + sequence as usize,
		}
	}

	pub(super) fn sequence(self) -> u8 {
		match self {
			Self::Recording => 0,
			Self::Frame { sequence, .. } => sequence,
		}
	}

	pub(super) fn reader(self) -> SetReader {
		match self {
			Self::Recording => SetReader::OpenRecording,
			Self::Frame { epoch, .. } => SetReader::Frame(epoch),
		}
	}
}

/// Identifies the work that last read a heap range, so a dirty write knows whether it must relocate instead of overwriting.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(super) enum SetReader {
	Frame(u64),
	OpenRecording,
}

/// Key for [`Context::descriptor_references`] to dirty only the set elements referencing a resized or replaced resource.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub(crate) enum DescriptorReferenceKey {
	Buffer(BaseBufferHandle),
	Image(crate::BaseImageHandle),
	Swapchain(SwapchainHandle),
}

#[derive(Clone, Copy, PartialEq, Eq, Hash)]
pub(super) struct RetainedDescriptor {
	pub(super) descriptor: WriteData,
	pub(super) frame_offset: i32,
}

pub(crate) struct Pipeline {
	pub(crate) layout: PipelineLayoutHandle,
	pub(crate) kind: super::super::factory::PipelineKind,
	pub(super) native: super::super::factory::NativePipeline,
	pub(super) has_mesh_shader: bool,
	pub(crate) screen: bool,
	pub(crate) topology: crate::resources::pipelines::raster::PrimitiveTopology,
	pub(super) vertex_strides: SmallVec<[u32; 4]>,
}

/// Clamps DXGI swapchain buffer count to `[max(frames + 1, 2), 8]` so `Present` doesn't block; see [`super::super::pacing::frame_latency`].
pub(super) fn swapchain_image_count(frames: u8, desired_image_count: Option<u8>) -> u8 {
	let minimum = (frames + 1).max(2);
	desired_image_count.unwrap_or(minimum).clamp(minimum, 8)
}

/// Distinguishes DXGI window swapchains from XR runtime view swapchains.
pub(super) enum Native {
	Window {
		handles: window::Handles,
		swapchain: IDXGISwapChain3,
		latency_waitable: windows::core::Owned<HANDLE>,
	},
	#[cfg_attr(not(feature = "xr"), allow(dead_code, reason = "Constructed only when the xr feature is enabled."))]
	XrView(usize),
}

pub(crate) struct Swapchain {
	pub(super) native: Native,
	pub(super) extent: Extent,
	pub(super) image_count: u8,
	pub(super) desired_image_count: Option<u8>,
	pub(super) next_image_index: u8,
	pub(super) present_mode: PresentationModes,
	pub(super) image: Option<ImageHandle>,
	pub(super) proxy_uses: Uses,
	pub(super) proxy_resource_uses: Uses,
	pub(super) backbuffers: [Option<ID3D12Resource>; 8],
	pub(super) acquired_image_indices: [u8; 8],
	pub(super) acquired_sequences: [bool; 8],
	pub(super) queue_handle: QueueHandle,
	pub(super) present_interval: Option<std::time::Duration>,
	pub(super) next_present_slot: Option<std::time::Instant>,
	pub(super) flags: DXGI_SWAP_CHAIN_FLAG,
	pub(super) allows_tearing: bool,
	pub(super) frame_latency: u32,
	pub(super) sync_interval: u32,
	pub(super) refresh: Option<(HMONITOR, std::time::Instant, Option<std::time::Duration>)>,
	pub(super) shown_instant: Option<(i64, std::time::Instant)>,
	pub(super) last_target: Option<std::time::Instant>,
}

impl Swapchain {
	/// Releases backbuffers (required by DXGI) and resizes the swapchain; panics if DXGI rejects it.
	pub(super) fn resize_buffers(&mut self, image_count: u8, extent: Extent) {
		let Native::Window { swapchain, .. } = &self.native else {
			unreachable!("XR views keep the extent the runtime recommended");
		};
		self.backbuffers = std::array::from_fn(|_| None);
		self.acquired_sequences = [false; 8];
		unsafe {
			swapchain.ResizeBuffers(
				image_count as u32,
				extent.width(),
				extent.height(),
				DXGI_FORMAT_B8G8R8A8_UNORM,
				self.flags,
			)
		}
		.expect("Failed to resize the DXGI swapchain buffers. The most likely cause is that the swapchain is still in use or the device was removed.");
		self.extent = extent;
		self.image_count = image_count;
		self.next_image_index %= image_count;
	}

	const REFRESH_RECHECK: std::time::Duration = std::time::Duration::from_secs(1);

	/// Returns the window's monitor refresh interval, cached until monitor change or [`Self::REFRESH_RECHECK`].
	pub(super) fn refresh_interval(&mut self) -> Option<std::time::Duration> {
		let Native::Window { handles, .. } = &self.native else {
			return None;
		};
		let monitor = unsafe { MonitorFromWindow(handles.hwnd, MONITOR_DEFAULTTONEAREST) };
		let now = std::time::Instant::now();
		match self.refresh {
			Some((cached, read_at, interval)) if cached == monitor && now - read_at < Self::REFRESH_RECHECK => interval,
			_ => {
				let interval = crate::platform::window::os::win32::monitor_refresh_interval(monitor);
				self.refresh = Some((monitor, now, interval));
				interval
			}
		}
	}
}

// SAFETY: Window handles are only passed to thread-safe `GetClientRect`; all other fields are free-threaded or plain data.
unsafe impl Send for Swapchain {}

pub(crate) struct Synchronizer {
	pub(crate) next: Option<crate::resources::synchronizer::SynchronizerHandle>,
	pub(super) fence: ID3D12Fence,
	pub(super) value: u64,
	pub(super) last_signal_queue: Option<QueueHandle>,
}

/// The `DeferredTask` enum keeps per-sequence DX12 resize work with the frame sequence that can safely process it.
pub(super) enum DeferredTask {
	ResizeImage { handle: ImageHandle, extent: Extent },
}

/// The `RetiredObject` enum keeps replaced GPU objects and descriptor heap ranges alive until all in-flight frames finish.
pub(super) enum RetiredObject {
	Resource(ID3D12Resource),
	Heap(ID3D12Heap),
	DescriptorRange {
		sampler_heap: bool,
		range: std::ops::Range<usize>,
	},
}

pub(super) fn map_upload_write_only(resource: &ID3D12Resource, expect_msg: &str) -> *mut std::ffi::c_void {
	let mut mapped = std::ptr::null_mut();
	// SAFETY: Upload buffers map for writing, and the empty read range says the CPU reads nothing.
	unsafe { resource.Map(0, Some(&D3D12_RANGE { Begin: 0, End: 0 }), Some(&mut mapped)) }.expect(expect_msg);
	mapped
}
