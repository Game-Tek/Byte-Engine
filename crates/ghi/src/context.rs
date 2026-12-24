use utils::Extent;

use crate::resources::synchronizer::SynchronizerHandle as PrivateSynchronizerHandle;
use crate::{
	BaseBufferHandle, BottomLevelAccelerationStructureHandle, BufferHandle, CounterHandle, DescriptorSetHandle, Formats,
	ImageHandle, PipelineHandle, PresentationModes, QueueHandle, SamplerHandle, ShaderBindingTableHandle,
	ShaderHandle, ShaderTypes, SwapchainHandle, SynchronizerHandle, TextureCopyHandle, TopLevelAccelerationStructureHandle,
	Uses, resources::buffer,
	resources::buffer::BufferContents,
	resources::descriptors, resources::image,
	resources::rt, resources::sampler,
	resources::shader::{self, Sources},
	platform::window,
};

/// Presentation target for [`Context::bind`], unifying windows and XR views.
pub enum SwapchainTarget<'a> {
	/// Window surface; `desired_image_count` is clamped by backend (Metal: 2–3), and `fallback_extent` supplies size when the surface doesn't (keep current via [`Context::set_window_extent`]).
	Window {
		handles: &'a window::Handles,
		presentation_mode: PresentationModes,
		desired_image_count: Option<u8>,
		fallback_extent: Extent,
	},
	/// The view at this index of [`Context::xr_display`]. Its images have the view's recommended extent.
	XrView(usize),
}

/// Owned bytes and authoritative strides (`bytes_per_row`, `bytes_per_image`) from one completed texture readback; don't derive strides from `extent`.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct TextureReadback {
	/// The copied bytes for this transfer invocation.
	pub bytes: Vec<u8>,
	/// The copied source extent.
	pub extent: Extent,
	/// The copied source format.
	pub format: Formats,
	/// The byte distance between adjacent rows.
	pub bytes_per_row: usize,
	/// The byte distance between adjacent depth slices or array layers.
	pub bytes_per_image: usize,
}

/// Reports why a texture transfer could not be recorded or mapped.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum TextureTransferError {
	/// The selected backend does not implement the requested transfer source.
	Unsupported,
	/// The source handle does not identify a transferable image or swapchain in this context.
	InvalidSource,
	/// The source format has no supported buffer-copy layout.
	UnsupportedFormat(Formats),
	/// The requested mip, extent, or layer count is outside the current transfer contract.
	UnsupportedSubresource,
	/// The physical source resource was not created for transfer-source access.
	MissingTransferSource,
	/// The source layout cannot be represented without overflow.
	UnsupportedLayout,
	/// The transfer handle does not identify a live transfer in this context.
	InvalidHandle(TextureCopyHandle),
	/// The backend could not allocate CPU-readable transfer storage.
	AllocationFailed,
	/// The backend could not synchronize or map transfer storage.
	MappingFailed,
}

impl std::fmt::Display for TextureTransferError {
	fn fmt(&self, formatter: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
		let message = match self {
			Self::Unsupported => {
				"Texture transfer is unsupported. The most likely cause is that the backend cannot read this source."
			}
			Self::InvalidSource => {
				"Texture transfer source is invalid. The most likely cause is that its handle is stale or belongs to another context."
			}
			Self::UnsupportedFormat(_) => {
				"Texture transfer format is unsupported. The most likely cause is that it has no color buffer-copy layout."
			}
			Self::UnsupportedSubresource => {
				"Texture transfer subresource is unsupported. The most likely cause is that it is not one base-mip image with a single array layer."
			}
			Self::MissingTransferSource => {
				"Texture transfer source usage is missing. The most likely cause is that the image lacks TransferSource use."
			}
			Self::UnsupportedLayout => {
				"Texture transfer layout is unsupported. The most likely cause is that its byte layout overflows."
			}
			Self::InvalidHandle(_) => {
				"Texture transfer handle is invalid. The most likely cause is that it is stale, consumed, or belongs to another context."
			}
			Self::AllocationFailed => {
				"Texture transfer allocation failed. The most likely cause is that CPU-readable staging memory is unavailable."
			}
			Self::MappingFailed => {
				"Texture transfer mapping failed. The most likely cause is that recording was not submitted or GPU synchronization failed."
			}
		};
		formatter.write_str(message)
	}
}

impl std::error::Error for TextureTransferError {}

/// The `TextureTransferLayout` struct provides the checked compact layout for one supported transfer source.
pub(crate) struct TextureTransferLayout {
	pub(crate) bytes_per_row: usize,
	#[cfg_attr(target_os = "linux", allow(dead_code, reason = "Only the Metal and DX12 backends use it."))]
	pub(crate) row_count: usize,
	pub(crate) bytes_per_image: usize,
	pub(crate) depth_slices: usize,
}

/// Validates the base-mip, single-array-layer color transfer contract and computes its compact layout.
pub(crate) fn texture_transfer_layout(
	format: Formats,
	extent: Extent,
	array_layers: u32,
	uses: Uses,
) -> Result<TextureTransferLayout, TextureTransferError> {
	if !uses.contains(Uses::TransferSource) {
		return Err(TextureTransferError::MissingTransferSource);
	}
	if extent.width() == 0 || extent.height() == 0 || array_layers != 1 {
		return Err(TextureTransferError::UnsupportedSubresource);
	}
	if format.is_depth()
		|| matches!(
			format,
			Formats::RGB8F
				| Formats::RGB8UNORM
				| Formats::RGB8SNORM
				| Formats::RGB8sRGB
				| Formats::RGB16F
				| Formats::RGB16UNORM
				| Formats::RGB16SNORM
				| Formats::RGB16sRGB
		) {
		return Err(TextureTransferError::UnsupportedFormat(format));
	}

	let (bytes_per_row, row_count, bytes_per_image) =
		format.copy_layout(extent).ok_or(TextureTransferError::UnsupportedLayout)?;

	Ok(TextureTransferLayout {
		bytes_per_row,
		row_count,
		bytes_per_image,
		depth_slices: usize::try_from(extent.depth().max(1)).map_err(|_| TextureTransferError::UnsupportedLayout)?,
	})
}

enum TextureReadbackState<T> {
	Recorded(T),
	/// Submitted with its completion synchronizer so mapping waits only on this transfer, leaving other submissions running.
	Submitted(T, Option<PrivateSynchronizerHandle>),
	MappingFailed,
	Vacant,
}

impl<T> TextureReadbackState<T> {
	#[cfg_attr(not(test), allow(dead_code, reason = "Only tests read a readback in place."))]
	fn value(&self) -> Option<&T> {
		match self {
			Self::Recorded(value) | Self::Submitted(value, _) => Some(value),
			Self::MappingFailed | Self::Vacant => None,
		}
	}

	#[cfg_attr(not(target_os = "windows"), allow(dead_code, reason = "Only the DX12 backend uses it."))]
	fn value_mut(&mut self) -> Option<&mut T> {
		match self {
			Self::Recorded(value) | Self::Submitted(value, _) => Some(value),
			Self::MappingFailed | Self::Vacant => None,
		}
	}
}

struct TextureReadbackSlot<T> {
	generation: u32,
	state: TextureReadbackState<T>,
}

/// The `TextureReadbackRegistry` struct provides reusable generational slots for context-local transfer handles.
pub(crate) struct TextureReadbackRegistry<T> {
	slots: Vec<TextureReadbackSlot<T>>,
	free: Vec<u32>,
}

impl<T> TextureReadbackRegistry<T> {
	pub(crate) fn new() -> Self {
		Self {
			slots: Vec::new(),
			free: Vec::new(),
		}
	}

	/// Inserts one recorded readback and returns a generation-qualified stable handle.
	pub(crate) fn insert(&mut self, value: T) -> TextureCopyHandle {
		// A new slot starts at generation zero, so its first handle has generation one like a reused slot's next one.
		let index = self.free.pop().unwrap_or_else(|| {
			let index = u32::try_from(self.slots.len()).expect(
				"Texture readback registry exhausted its handle index space. The most likely cause is more than u32::MAX simultaneous transfers.",
			);
			self.slots.push(TextureReadbackSlot {
				generation: 0,
				state: TextureReadbackState::Vacant,
			});
			index
		});
		let slot = &mut self.slots[index as usize];
		slot.generation = slot.generation.checked_add(1).expect(
			"Texture readback generation overflowed. The most likely cause is that one registry slot was reused more than u32::MAX times.",
		);
		slot.state = TextureReadbackState::Recorded(value);
		Self::handle(index, slot.generation)
	}

	/// Records that the readback's command was submitted, signaling `synchronizer` when it completes.
	pub(crate) fn mark_submitted(
		&mut self,
		handle: TextureCopyHandle,
		synchronizer: Option<PrivateSynchronizerHandle>,
	) -> bool {
		let Some(slot) = self.slot_mut(handle) else {
			return false;
		};
		let TextureReadbackState::Recorded(value) = std::mem::replace(&mut slot.state, TextureReadbackState::Vacant) else {
			return false;
		};
		slot.state = TextureReadbackState::Submitted(value, synchronizer);
		true
	}

	#[cfg_attr(not(test), allow(dead_code, reason = "Only tests read a readback in place."))]
	pub(crate) fn get(&self, handle: TextureCopyHandle) -> Option<&T> {
		self.slot(handle)?.state.value()
	}

	#[cfg_attr(not(target_os = "windows"), allow(dead_code, reason = "Only the DX12 backend uses it."))]
	pub(crate) fn get_mut(&mut self, handle: TextureCopyHandle) -> Option<&mut T> {
		self.slot_mut(handle)?.state.value_mut()
	}

	/// Returns a submitted readback and the synchronizer to wait for before mapping it, if its submission signaled one.
	pub(crate) fn submitted(
		&self,
		handle: TextureCopyHandle,
	) -> Result<(&T, Option<PrivateSynchronizerHandle>), TextureTransferError> {
		match self.slot(handle).map(|slot| &slot.state) {
			Some(TextureReadbackState::Submitted(value, synchronizer)) => Ok((value, *synchronizer)),
			Some(TextureReadbackState::Recorded(_) | TextureReadbackState::MappingFailed) => {
				Err(TextureTransferError::MappingFailed)
			}
			Some(TextureReadbackState::Vacant) | None => Err(TextureTransferError::InvalidHandle(handle)),
		}
	}

	pub(crate) fn take_submitted(&mut self, handle: TextureCopyHandle) -> Result<T, TextureTransferError> {
		self.submitted(handle)?;
		let (index, _) = Self::parts(handle);
		let slot = &mut self.slots[index as usize];
		let TextureReadbackState::Submitted(value, _) = std::mem::replace(&mut slot.state, TextureReadbackState::Vacant) else {
			unreachable!();
		};
		if slot.generation != u32::MAX {
			self.free.push(index);
		}
		Ok(value)
	}

	/// Releases an unsubmitted value and leaves a reusable failed slot for deterministic mapping errors.
	pub(crate) fn abandon_recorded(&mut self, handle: TextureCopyHandle) -> Option<T> {
		let slot = self
			.slot_mut(handle)
			.filter(|slot| matches!(slot.state, TextureReadbackState::Recorded(_)))?;
		let TextureReadbackState::Recorded(value) = std::mem::replace(&mut slot.state, TextureReadbackState::MappingFailed)
		else {
			unreachable!();
		};
		if slot.generation != u32::MAX {
			self.free.push(Self::parts(handle).0);
		}
		Some(value)
	}

	#[cfg_attr(
		not(test),
		allow(dead_code, reason = "Only tests and the DX12 backend read every readback.")
	)]
	pub(crate) fn values(&self) -> impl Iterator<Item = &T> {
		self.slots.iter().filter_map(|slot| slot.state.value())
	}

	#[cfg_attr(not(target_os = "windows"), allow(dead_code, reason = "Only the DX12 backend uses it."))]
	pub(crate) fn values_mut(&mut self) -> impl Iterator<Item = &mut T> {
		self.slots.iter_mut().filter_map(|slot| slot.state.value_mut())
	}

	fn slot(&self, handle: TextureCopyHandle) -> Option<&TextureReadbackSlot<T>> {
		let (index, generation) = Self::parts(handle);
		self.slots.get(index as usize).filter(|slot| slot.generation == generation)
	}

	fn slot_mut(&mut self, handle: TextureCopyHandle) -> Option<&mut TextureReadbackSlot<T>> {
		let (index, generation) = Self::parts(handle);
		self.slots
			.get_mut(index as usize)
			.filter(|slot| slot.generation == generation)
	}

	fn handle(index: u32, generation: u32) -> TextureCopyHandle {
		TextureCopyHandle::from_bits((u64::from(generation) << 32) | u64::from(index))
	}

	fn parts(handle: TextureCopyHandle) -> (u32, u32) {
		(handle.bits() as u32, (handle.bits() >> 32) as u32)
	}
}

/// Owns GPU resources bounded by its lifetime; create via [`ContextCreate`], run out-of-frame work via [`Self::record`], and submit frames via [`Self::queue`].
pub trait Context: ContextCreate {
	type Queue<'a>: crate::submission::queue::Queue
	where
		Self: 'a;
	/// Multi-queue submission plan opened by [`Self::execute_frame`].
	type FramePlan<'a>: crate::submission::queue::SubmissionPlan<'a>
	where
		Self: 'a;
	/// The recording a workload records into; see [`Self::record`].
	type Recording<'a>: crate::submission::command_buffer::CommandBufferRecording + crate::submission::command_buffer::CommonCommandBufferMode
	where
		Self: 'a;

	/// Returns whether the underlying API has encountered any errors.
	fn has_errors(&self) -> bool;

	/// Whether ray tracing is enabled ([`crate::device::Features::ray_tracing`]) and supported; check before creating acceleration structures.
	fn supports_ray_tracing(&self) -> bool;

	/// Whether render passes can run per-tile shaders via tile memory; fall back to compute + storage images when `false`.
	fn supports_tile_functions(&self) -> bool {
		false
	}

	/// Shading-rate attachment support when [`crate::device::Features::variable_rate_shading`] is enabled and supported (always `None` on Metal); see [`crate::AttachmentInformation::shading_rate`].
	fn shading_rate_support(&self) -> Option<crate::ShadingRateSupport> {
		None
	}

	/// Whether [`crate::submission::frame::Frame::place_image_group`] supports [`crate::ImageGroupMember::alias_of`]; copy instead when `false`.
	fn supports_image_aliases(&self) -> bool {
		false
	}

	/// Supported per-axis input-to-output scale range for [`ContextCreate::build_temporal_upscaler`], or `None` if unavailable.
	fn temporal_upscaler_scale_range(&self) -> Option<std::ops::RangeInclusive<f32>> {
		None
	}

	/// Format of presented swapchain images, needed so pipelines rendering directly to the swapchain match it.
	fn swapchain_format(&self) -> crate::Formats;

	/// Current byte size of a bottom-level acceleration structure (shrinks after post-build compaction).
	fn bottom_level_acceleration_structure_size(&self, handle: BottomLevelAccelerationStructureHandle) -> usize;

	/// Seeds the device-wide pipeline cache from prior [`Self::pipeline_cache_data`] bytes (retained in place; ignored if mismatched or [`crate::device::Features::pipeline_cache`] is off).
	fn load_pipeline_cache(&self, _data: Vec<u8>) {}

	/// Borrows the device's [`crate::resources::pipelines::CacheData`] to persist before exit; blocks cache lookups while `read` runs.
	fn pipeline_cache_data<R>(&self, read: impl FnOnce(crate::resources::pipelines::CacheData<'_>) -> R) -> R {
		read(crate::resources::pipelines::CacheData { loaded: &[], added: &[] })
	}

	/// Returns a borrowed queue wrapper that exposes queue-local command submission.
	fn queue<'a>(&'a mut self, queue_handle: QueueHandle) -> Self::Queue<'a>;

	/// Opens a frame across one or more queues, records a validated multi-queue [`crate::submission::queue::SubmissionPlan`],
	/// submits all batches with automatic cross-queue and cross-frame synchronization, and presents returned keys on `primary_queue`.
	fn execute_frame<'a, P>(
		&'a mut self,
		request: crate::submission::queue::FrameRequest<'a>,
		primary_queue: QueueHandle,
		execute: impl FnOnce(&mut Self::FramePlan<'a>) -> P,
	) where
		P: AsRef<[crate::PresentKey]>;

	/// Records and executes an out-of-frame GPU workload synchronously (flushing pending staged copies first), returning `record`'s result.
	fn record<'a, R>(
		&'a mut self,
		queue: QueueHandle,
		name: Option<&str>,
		record: impl FnOnce(&mut Self::Recording<'a>) -> R,
	) -> R;

	/// Changes the maximum frames in flight (expensive; may reallocate per-frame resources).
	fn set_frames_in_flight(&mut self, frames: u8);

	/// Returns a device accessible address for the provided buffer handle.
	fn get_buffer_address(&self, buffer_handle: BaseBufferHandle) -> u64;

	/// Maps a single-copy host-accessible buffer without GPU sync, for caller-managed staging arenas.
	/// # Safety: context must outlive the mapping, CPU/GPU access must not overlap, and the buffer must not already be mapped; panics unless host-accessible with [`crate::Copies::One`].
	unsafe fn map_unsynchronized<T: ?Sized + BufferContents>(
		&mut self,
		buffer_handle: BufferHandle<T>,
	) -> crate::resources::buffer::Mapping;

	/// Updates retained descriptor sets before recording (no per-draw resource overrides exist).
	fn write(&mut self, descriptor_set_writes: &[descriptors::DescriptorWrite]);

	/// Creates a swapchain for a window or XR view; keep windows alive until [`Self::destroy_swapchain`] or context drop (Wayland teardown talks to the window).
	/// Panics on [`SwapchainTarget::XrView`] if [`Self::xr_display`] is `None` or the view index is invalid.
	fn bind(&mut self, target: SwapchainTarget<'_>, uses: Uses) -> SwapchainHandle;

	/// Returns the active XR display if available; bind one [`SwapchainTarget::XrView`] swapchain per view.
	fn xr_display(&mut self) -> Option<crate::platform::xr::Display> {
		None
	}

	/// All input controls reported by XR tracked devices, so triggers can be registered before [`Self::poll_xr`].
	fn xr_controls(&self) -> &[crate::platform::xr::Control] {
		&[]
	}

	/// Appends XR lifecycle and input events; call once per tick after acquiring swapchain images so input matches display time.
	fn poll_xr(&mut self, _events: &mut Vec<crate::platform::xr::Event>) {}

	/// Sets a persistent XR controller output (e.g., haptics) from the next frame on; returns `false` if unavailable or mistyped.
	fn set_xr_output(&mut self, _output: &str, _value: crate::platform::xr::ControlValue) -> bool {
		false
	}

	/// Acquires the swapchain image for `frame`, blocking on frame-sequence reuse (and display pacing except Metal; see [`Self::swapchain_ready`]).
	/// Returns `None` when no drawable is available (hidden/out-of-date/exhausted) so the caller skips presenting.
	fn acquire_swapchain_image(
		&mut self,
		frame: crate::submission::queue::FrameRequest<'_>,
		swapchain: SwapchainHandle,
	) -> Option<crate::submission::frame::SwapchainAcquisition>;

	/// Whether [`Self::acquire_swapchain_image`] can return without waiting; poll [`crate::platform::window::App::poll`] on Metal until `true`.
	fn swapchain_ready(&self, _swapchain: SwapchainHandle) -> bool {
		true
	}

	/// Sets or clears the minimum present interval (snapped to display refresh when synced, or paced on acquisition).
	fn set_present_interval(&mut self, swapchain: SwapchainHandle, interval: Option<std::time::Duration>);

	/// Updates the swapchain's pixel size for surfaces that don't report their own (e.g., Wayland); call on every resize.
	fn set_window_extent(&mut self, swapchain: SwapchainHandle, extent: Extent);

	/// Waits for GPU idle and destroys `swapchain` so its window can be dropped while the context stays alive; no-op if already destroyed.
	fn destroy_swapchain(&mut self, swapchain: SwapchainHandle);

	/// Waits for a submitted [`crate::submission::command_buffer::CommandBufferRecording::transfer_texture`], frees staging, and consumes its context-local handle (reuse returns [`TextureTransferError::InvalidHandle`]).
	fn get_image_data(&mut self, texture_copy_handle: TextureCopyHandle) -> Result<TextureReadback, TextureTransferError>;

	/// Replaces every copy of a slice buffer with zeroed storage of `length` elements, keeping old copies alive for in-flight frames; panics on non-slice buffers.
	fn resize_buffer<T: ?Sized + crate::resources::buffer::BufferContents>(&mut self, buffer_handle: BufferHandle<T>, length: usize);

	/// Waits for one synchronizer's submission so CPU work doesn't stall on unrelated GPU work.
	fn wait_for_synchronizer(&mut self, synchronizer: SynchronizerHandle);

	/// Waits for all pending operations to complete.
	fn wait(&mut self);

	/// GPU duration of `counter` from the most recently completed frame, or `None` if unrecorded or [`crate::device::Features::counters`] is off.
	fn counter_duration(&self, counter: CounterHandle) -> Option<std::time::Duration>;

	/// Whether [`crate::CounterKind::PipelineStatistics`] counters record data (DX12 only; Metal/Vulkan return `None`).
	fn supports_pipeline_statistics(&self) -> bool;

	/// Pipeline statistics for `counter` from the last completed frame, or `None` if unrecorded or unsupported.
	fn counter_statistics(&self, counter: CounterHandle) -> Option<crate::PipelineStatistics>;
}

/// The `ContextCreate` trait provides creation operations for resources owned by a GHI context.
pub trait ContextCreate {
	/// Creates a shader with `descriptor_sets` in native source order; errs on GLSL compile failure or misaligned SPIR-V.
	fn create_shader(
		&mut self,
		name: Option<&str>,
		shader_source_type: Sources,
		stage: ShaderTypes,
		descriptor_sets: impl IntoIterator<Item = shader::ShaderDescriptorSet>,
	) -> Result<ShaderHandle, ()>;

	/// Creates an empty descriptor set for `layout`, usable with any pipeline sharing its [`shader::DescriptorSetLayout::identity`].
	fn create_descriptor_set(&mut self, name: Option<&str>, layout: &shader::DescriptorSetLayout) -> DescriptorSetHandle;

	/// Creates a graphics/rasterization pipeline from a builder.
	fn create_raster_pipeline(&mut self, builder: crate::resources::pipelines::raster::Builder) -> PipelineHandle;

	/// Creates a pipeline that runs one shader per pixel of a render pass.
	///
	/// Next, bind it with [`crate::submission::command_buffer::RasterizationRenderPassMode::bind_screen_pipeline`].
	fn create_screen_pipeline(&mut self, builder: crate::resources::pipelines::screen::Builder) -> PipelineHandle;

	/// Creates a compute pipeline.
	fn create_compute_pipeline(&mut self, builder: crate::resources::pipelines::compute::Builder) -> PipelineHandle;

	/// Creates a tile pipeline; panics unless [`Context::supports_tile_functions`] is `true`.
	fn create_tile_pipeline(&mut self, _builder: crate::resources::pipelines::tile::Builder) -> PipelineHandle {
		crate::resources::pipelines::tile::unsupported(std::any::type_name::<Self>())
	}

	/// Creates a ray tracing pipeline; check [`Context::supports_ray_tracing`] first.
	fn create_ray_tracing_pipeline(&mut self, builder: crate::resources::pipelines::ray_tracing::Builder) -> PipelineHandle;

	/// Creates an empty shader binding table; panics unless [`Context::supports_ray_tracing`] is `true`.
	fn create_shader_binding_table(&mut self, name: Option<&str>) -> ShaderBindingTableHandle;

	/// Replaces `table`'s records for `pipeline` (`hit_groups[i]` at record `i`), preserving in-flight traces; panics if `pipeline` or any hit group is invalid.
	fn write_shader_binding_table(&mut self, table: ShaderBindingTableHandle, pipeline: PipelineHandle, hit_groups: &[u32]);

	/// Creates a zero-initialized [`bytemuck::Pod`] value or slice buffer; panics if slice/value length declaration mismatches `T`.
	fn build_buffer<T: ?Sized + BufferContents>(&mut self, builder: buffer::Builder) -> BufferHandle<T>;

	/// Creates a host-writable buffer and runs `initialize` on every copy before GPU use; panics without [`crate::HostAccess::Write`].
	fn build_buffer_with<T: ?Sized + BufferContents>(
		&mut self,
		builder: buffer::Builder,
		initialize: impl Fn(&mut T),
	) -> BufferHandle<T>;

	/// Creates an image with undefined contents; images in an [`image::Builder::group`] have no memory until [`crate::submission::frame::Frame::place_image_group`].
	fn build_image(&mut self, builder: image::Builder) -> ImageHandle;

	/// Creates an empty group for transient images whose lifetimes don't overlap to alias device memory.
	fn create_image_group(&mut self, name: Option<&str>) -> crate::ImageGroupHandle;

	/// Creates a sampler; reuse samplers because devices cap sampler counts.
	fn build_sampler(&mut self, builder: sampler::Builder) -> SamplerHandle;

	/// Creates a bottom-level acceleration structure for `geometries` (auto-compacts after its one build); panics without [`Context::supports_ray_tracing`].
	fn create_bottom_level_acceleration_structure(
		&mut self,
		name: Option<&str>,
		geometries: &[rt::TriangleGeometry],
	) -> BottomLevelAccelerationStructureHandle;

	/// Creates a per-frame top-level acceleration structure for up to `max_instance_count` instances; panics without [`Context::supports_ray_tracing`].
	fn create_top_level_acceleration_structure(
		&mut self,
		name: Option<&str>,
		max_instance_count: u32,
	) -> TopLevelAccelerationStructureHandle;

	/// Invalidates `handle` immediately while deferring resource destruction until in-flight frames finish; rebuild top-level copies referencing it before tracing again.
	fn destroy_bottom_level_acceleration_structure(&mut self, handle: BottomLevelAccelerationStructureHandle);

	/// Invalidates `handle` immediately while keeping its copies alive until in-flight frames complete.
	fn destroy_top_level_acceleration_structure(&mut self, handle: TopLevelAccelerationStructureHandle);

	/// Creates a per-frame synchronization primitive (semaphore/fence/event).
	fn create_synchronizer(&mut self, name: Option<&str>, signaled: bool) -> SynchronizerHandle;

	/// Creates a GPU timing or pipeline-statistics counter (up to 512/frame); no-op with zero GPU memory when [`crate::device::Features::counters`] is off.
	fn create_counter(&mut self, name: Option<&str>, kind: crate::CounterKind) -> CounterHandle;

	/// Builds a temporal upscaler (or returns [`crate::upscaler::UpscalerError::Unsupported`]); check [`Context::temporal_upscaler_scale_range`] first.
	fn build_temporal_upscaler(
		&mut self,
		_builder: crate::upscaler::Builder,
	) -> Result<crate::upscaler::TemporalUpscalerHandle, crate::upscaler::UpscalerError> {
		Err(crate::upscaler::UpscalerError::Unsupported)
	}
}

/// Forwards [`ContextCreate`] methods to `self.device` so backend frame recorders don't duplicate boilerplate.
/// ```ignore
/// impl<'a> crate::context::ContextCreate for Frame<'a> {
///     crate::context::delegate_context_create_to_device!();
/// }
/// ```
macro_rules! delegate_context_create_to_device {
	() => {
		fn create_shader(
			&mut self,
			name: Option<&str>,
			shader_source_type: $crate::resources::shader::Sources,
			stage: $crate::ShaderTypes,
			descriptor_sets: impl IntoIterator<Item = $crate::resources::shader::ShaderDescriptorSet>,
		) -> Result<$crate::ShaderHandle, ()> {
			self.device
				.create_shader(name, shader_source_type, stage, descriptor_sets)
		}

		fn create_descriptor_set(
			&mut self,
			name: Option<&str>,
			layout: &$crate::resources::shader::DescriptorSetLayout,
		) -> $crate::DescriptorSetHandle {
			self.device.create_descriptor_set(name, layout)
		}

		fn create_raster_pipeline(&mut self, builder: $crate::resources::pipelines::raster::Builder) -> $crate::PipelineHandle {
			self.device.create_raster_pipeline(builder)
		}

		fn create_screen_pipeline(&mut self, builder: $crate::resources::pipelines::screen::Builder) -> $crate::PipelineHandle {
			self.device.create_screen_pipeline(builder)
		}

		fn create_compute_pipeline(&mut self, builder: $crate::resources::pipelines::compute::Builder) -> $crate::PipelineHandle {
			self.device.create_compute_pipeline(builder)
		}

		fn create_tile_pipeline(&mut self, builder: $crate::resources::pipelines::tile::Builder) -> $crate::PipelineHandle {
			self.device.create_tile_pipeline(builder)
		}

		fn create_ray_tracing_pipeline(&mut self, builder: $crate::resources::pipelines::ray_tracing::Builder) -> $crate::PipelineHandle {
			self.device.create_ray_tracing_pipeline(builder)
		}

		fn create_shader_binding_table(&mut self, name: Option<&str>) -> $crate::ShaderBindingTableHandle {
			self.device.create_shader_binding_table(name)
		}

		fn write_shader_binding_table(
			&mut self,
			table: $crate::ShaderBindingTableHandle,
			pipeline: $crate::PipelineHandle,
			hit_groups: &[u32],
		) {
			self.device.write_shader_binding_table(table, pipeline, hit_groups)
		}

		fn build_buffer<T: ?Sized + $crate::resources::buffer::BufferContents>(
			&mut self,
			builder: $crate::resources::buffer::Builder,
		) -> $crate::BufferHandle<T> {
			self.device.build_buffer(builder)
		}

		fn build_buffer_with<T: ?Sized + $crate::resources::buffer::BufferContents>(
			&mut self,
			builder: $crate::resources::buffer::Builder,
			initialize: impl Fn(&mut T),
		) -> $crate::BufferHandle<T> {
			self.device.build_buffer_with(builder, initialize)
		}

		fn create_image_group(&mut self, name: Option<&str>) -> $crate::ImageGroupHandle {
			self.device.create_image_group(name)
		}

		fn build_image(&mut self, builder: $crate::resources::image::Builder) -> $crate::ImageHandle {
			self.device.build_image(builder)
		}

		fn build_sampler(&mut self, builder: $crate::resources::sampler::Builder) -> $crate::SamplerHandle {
			self.device.build_sampler(builder)
		}

		fn create_bottom_level_acceleration_structure(
			&mut self,
			name: Option<&str>,
			geometries: &[$crate::resources::rt::TriangleGeometry],
		) -> $crate::BottomLevelAccelerationStructureHandle {
			self.device.create_bottom_level_acceleration_structure(name, geometries)
		}

		fn create_top_level_acceleration_structure(
			&mut self,
			name: Option<&str>,
			max_instance_count: u32,
		) -> $crate::TopLevelAccelerationStructureHandle {
			self.device
				.create_top_level_acceleration_structure(name, max_instance_count)
		}

		fn destroy_bottom_level_acceleration_structure(&mut self, handle: $crate::BottomLevelAccelerationStructureHandle) {
			self.device.destroy_bottom_level_acceleration_structure(handle)
		}

		fn destroy_top_level_acceleration_structure(&mut self, handle: $crate::TopLevelAccelerationStructureHandle) {
			self.device.destroy_top_level_acceleration_structure(handle)
		}

		fn create_synchronizer(&mut self, name: Option<&str>, signaled: bool) -> $crate::SynchronizerHandle {
			self.device.create_synchronizer(name, signaled)
		}

		fn create_counter(&mut self, name: Option<&str>, kind: $crate::CounterKind) -> $crate::CounterHandle {
			self.device.create_counter(name, kind)
		}

		fn build_temporal_upscaler(
			&mut self,
			builder: $crate::upscaler::Builder,
		) -> Result<$crate::upscaler::TemporalUpscalerHandle, $crate::upscaler::UpscalerError> {
			self.device.build_temporal_upscaler(builder)
		}
	};
}

pub(crate) use delegate_context_create_to_device;

#[cfg(test)]
mod texture_transfer_tests {
	use super::*;

	#[test]
	fn layout_accepts_supported_2d_and_3d_images() {
		for depth in [0, 1, 3] {
			let layout = texture_transfer_layout(Formats::RGBA8UNORM, Extent::new(3, 2, depth), 1, Uses::TransferSource)
				.expect("A single-array-layer color image with TransferSource use must have a readback layout.");
			assert_eq!((layout.bytes_per_row, layout.row_count, layout.bytes_per_image), (12, 2, 24));
			assert_eq!(layout.depth_slices, depth.max(1) as usize);
		}
	}

	#[test]
	fn layout_rejects_unsupported_sources() {
		let extent = Extent::rectangle(1, 1);
		for (format, extent, layers, uses, error) in [
			(
				Formats::RGBA8UNORM,
				extent,
				2,
				Uses::TransferSource,
				TextureTransferError::UnsupportedSubresource,
			),
			(
				Formats::Depth32,
				extent,
				1,
				Uses::TransferSource,
				TextureTransferError::UnsupportedFormat(Formats::Depth32),
			),
			(
				Formats::RGB8UNORM,
				extent,
				1,
				Uses::TransferSource,
				TextureTransferError::UnsupportedFormat(Formats::RGB8UNORM),
			),
			(
				Formats::RGBA8UNORM,
				extent,
				1,
				Uses::Image,
				TextureTransferError::MissingTransferSource,
			),
			(
				Formats::RGBA16F,
				Extent::rectangle(u32::MAX, u32::MAX),
				1,
				Uses::TransferSource,
				TextureTransferError::UnsupportedLayout,
			),
		] {
			assert_eq!(texture_transfer_layout(format, extent, layers, uses).map(|_| ()), Err(error));
		}
	}

	#[test]
	fn unsubmitted_and_abandoned_handles_fail_mapping_without_leaking_storage() {
		let mut registry = TextureReadbackRegistry::new();
		let handle = registry.insert(7_u32);
		assert_eq!(registry.take_submitted(handle), Err(TextureTransferError::MappingFailed));
		assert_eq!(registry.get(handle), Some(&7));
		assert_eq!(registry.abandon_recorded(handle), Some(7));
		assert_eq!(registry.take_submitted(handle), Err(TextureTransferError::MappingFailed));
		assert_eq!(registry.values().count(), 0);
	}

	#[test]
	fn consumed_handle_is_stale_after_slot_reuse() {
		let mut registry = TextureReadbackRegistry::new();
		let stale = registry.insert(1_u32);
		assert!(registry.mark_submitted(stale, None));
		assert_eq!(registry.take_submitted(stale), Ok(1));

		let current = registry.insert(2_u32);
		assert_ne!(stale, current);
		assert_eq!(
			registry.take_submitted(stale),
			Err(TextureTransferError::InvalidHandle(stale))
		);
	}
}
