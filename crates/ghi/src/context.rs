use utils::Extent;

use crate::resources::synchronizer::SynchronizerHandle as PrivateSynchronizerHandle;
use crate::{
	BaseBufferHandle, BottomLevelAccelerationStructureHandle, BufferHandle, CounterHandle, DescriptorSetHandle, Formats,
	ImageHandle, MeshHandle, PipelineHandle, PresentationModes, QueueHandle, SamplerHandle, ShaderBindingTableHandle,
	ShaderHandle, ShaderTypes, SwapchainHandle, SynchronizerHandle, TextureCopyHandle, TopLevelAccelerationStructureHandle,
	Uses, resources::buffer,
	resources::buffer::BufferContents,
	resources::descriptors, resources::image,
	resources::pipelines::VertexElement,
	resources::rt, resources::sampler,
	resources::shader::{self, Sources},
	platform::window,
};

/// The `SwapchainTarget` enum names what a swapchain presents to, so windows and XR display views bind through one
/// call, [`Context::bind`].
pub enum SwapchainTarget<'a> {
	/// A window's surface.
	///
	/// `desired_image_count` asks the presentation engine for that many images, clamped to what the backend and
	/// surface support (Metal accepts only 2 or 3). `None` keeps the backend's default for `presentation_mode`.
	/// `fallback_extent` is the window's size in pixels, from [`crate::platform::window::App::extent`], which a surface that
	/// reports no size of its own takes; keep it current with [`Context::set_window_extent`].
	Window {
		handles: &'a window::Handles,
		presentation_mode: PresentationModes,
		desired_image_count: Option<u8>,
		fallback_extent: Extent,
	},
	/// The view at this index of [`Context::xr_display`]. Its images have the view's recommended extent.
	XrView(usize),
}

/// The `TextureReadback` struct owns the bytes and layout from one completed texture-transfer invocation.
///
/// `bytes_per_row` and `bytes_per_image` describe the authoritative layout in `bytes`.
/// Callers must use these values instead of deriving strides from the extent.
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
	/// Submitted with the private synchronizer its submission signals, when it signaled one. Mapping waits for that
	/// synchronizer alone, so other submissions in flight on the context keep running.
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

/// The `Context` trait identifies objects that own render resources created from a GPU device.
/// Implementations use the context lifetime to bound the lifetime of owned GPU resources.
///
/// Create resources through [`ContextCreate`], run work outside frames as a workload with [`Self::record`], and
/// submit frame work through a queue returned by [`Self::queue`].
pub trait Context: ContextCreate {
	type Queue<'a>: crate::submission::queue::Queue
	where
		Self: 'a;
	/// The recording a workload records into; see [`Self::record`].
	type Recording<'a>: crate::submission::command_buffer::CommandBufferRecording + crate::submission::command_buffer::CommonCommandBufferMode
	where
		Self: 'a;

	/// Returns whether the underlying API has encountered any errors.
	fn has_errors(&self) -> bool;

	/// Returns whether this context can build acceleration structures and trace rays through them.
	///
	/// It is `true` when the device was created with [`crate::device::Features::ray_tracing`] and the GPU supports ray
	/// tracing. Check it before you create acceleration structures, and use a technique without rays when it is
	/// `false`. Next, create structures with [`ContextCreate::create_bottom_level_acceleration_structure`].
	fn supports_ray_tracing(&self) -> bool;

	/// Returns whether this context runs tile functions: compute-like shaders that a render pass runs once per tile,
	/// writing its color attachments through tile memory.
	///
	/// Check it before you create a tile pipeline with [`ContextCreate::create_tile_pipeline`]. When it is `false`,
	/// run the work as a compute shader that writes storage images instead.
	fn supports_tile_functions(&self) -> bool {
		false
	}

	/// Returns how this context's render passes read a shading-rate attachment, or `None` when they take none.
	///
	/// It is `Some` when the device was created with [`crate::device::Features::variable_rate_shading`] and its GPU
	/// reads shading rates from an image; Metal always reports `None`. Check it before you attach a rate image with
	/// [`crate::AttachmentInformation::shading_rate`], write the image with one texel per
	/// [`crate::ShadingRateSupport::tile_size`] tile, and shade at full rate when it is `None`. See
	/// [Shading-rate attachments](/docs/reference/ghi#shading-rate-attachments).
	fn shading_rate_support(&self) -> Option<crate::ShadingRateSupport> {
		None
	}

	/// Returns whether [`crate::submission::frame::Frame::place_image_group`] takes a member that is another member's image; see
	/// [`crate::ImageGroupMember::alias_of`].
	///
	/// Check it before you place such a member. When it is `false`, copy the other member's image instead.
	fn supports_image_aliases(&self) -> bool {
		false
	}

	/// Returns the input-to-output scales, per axis, this context's temporal upscaler takes, or `None` when it has
	/// none.
	///
	/// Check it before you build one with [`ContextCreate::build_temporal_upscaler`], and render at a scale inside
	/// the range. When it is `None`, resolve jittered frames with a shader of your own instead.
	fn temporal_upscaler_scale_range(&self) -> Option<std::ops::RangeInclusive<f32>> {
		None
	}

	/// Returns the format of the images a swapchain presents.
	///
	/// A pass that writes a swapchain image as a color attachment, such as a tile pass, declares this format in its
	/// pipeline, since a pipeline's attachment formats must match the images it renders to.
	fn swapchain_format(&self) -> crate::Formats;

	/// Returns the bytes a bottom-level acceleration structure occupies.
	///
	/// The size drops to the structure's compacted size a few frames after its build completes.
	fn bottom_level_acceleration_structure_size(&self, handle: BottomLevelAccelerationStructureHandle) -> usize;

	/// Loads the pipelines an earlier run compiled, so creating them again skips shader compilation.
	///
	/// Pass the bytes saved from [`Self::pipeline_cache_data`], before creating pipelines. The device keeps `data` as
	/// the cache's storage instead of copying it. The cache belongs to the device, so every context and factory of
	/// the device creates pipelines from it. Data from another GPU or driver version is ignored. This does nothing
	/// unless the device was created with [`crate::device::Features::pipeline_cache`] and the backend supports an
	/// application-owned cache.
	fn load_pipeline_cache(&self, _data: Vec<u8>) {}

	/// Lends the device's pipeline cache to `read`, as the bytes that were loaded and the bytes added since.
	///
	/// Call this once, before the application exits, and save what [`crate::resources::pipelines::CacheData`] describes.
	/// Pipelines are not created from the cache while `read` runs. Both parts are empty when the device keeps no
	/// application-owned cache.
	fn pipeline_cache_data<R>(&self, read: impl FnOnce(crate::resources::pipelines::CacheData<'_>) -> R) -> R {
		read(crate::resources::pipelines::CacheData { loaded: &[], added: &[] })
	}

	/// Returns a borrowed queue wrapper that exposes queue-local command submission.
	fn queue<'a>(&'a mut self, queue_handle: QueueHandle) -> Self::Queue<'a>;

	/// Records a workload with `record`, submits it on `queue`, and returns once the GPU finished it.
	///
	/// A workload is GPU work outside frames, such as a loader's batch of copies or an offline bake. Unlike a frame,
	/// which waits when its sequence starts again, a workload waits when it is submitted, so what it wrote and read
	/// back is complete when this returns. It carries the copies of staged writes queued before it, ahead of its own
	/// commands. Returns what `record` returns, such as the handles of texture transfers to read next.
	fn record<'a, R>(
		&'a mut self,
		queue: QueueHandle,
		name: Option<&str>,
		record: impl FnOnce(&mut Self::Recording<'a>) -> R,
	) -> R;

	/// Changes the maximum number of frames in flight.
	///
	/// This expensive operation can create more frame resources.
	fn set_frames_in_flight(&mut self, frames: u8);

	/// Returns a device accessible address for the provided buffer handle.
	fn get_buffer_address(&self, buffer_handle: BaseBufferHandle) -> u64;

	/// Gives exclusive CPU access to a whole buffer with one copy, without synchronizing with the GPU.
	///
	/// Use it for memory the application orders against GPU work itself, such as a staging arena whose regions it
	/// leases to loader threads and reuses only after the copies that read them complete.
	///
	/// # Safety
	///
	/// The context must outlive the returned mapping and every region derived from it. CPU access to any byte must
	/// not overlap GPU access to it, and the buffer must not be mapped again while the mapping exists.
	///
	/// # Panics
	///
	/// Panics unless the buffer has host access and [`crate::Copies::One`].
	unsafe fn map_unsynchronized<T: ?Sized + BufferContents>(
		&mut self,
		buffer_handle: BufferHandle<T>,
	) -> crate::resources::buffer::Mapping;

	/// Updates retained descriptor-set state before command recording.
	///
	/// Rendering only binds complete retained sets; resource overrides are not recorded per draw.
	fn write(&mut self, descriptor_set_writes: &[descriptors::DescriptorWrite]);

	/// Creates a swapchain for a window or for one view of the XR display, and returns its handle.
	///
	/// Acquire its images with [`Self::acquire_swapchain_image`] and present them through
	/// [`crate::submission::queue::Queue::execute`] either way: an XR view's image is handed back to the runtime on present, and
	/// once every view of the display has presented, the display's frame is sent. `uses` are the uses its images take.
	///
	/// For a window, keep it alive until the swapchain is destroyed, with [`Self::destroy_swapchain`] or when the
	/// context drops: on some platforms, such as Wayland, destroying it still talks to the window.
	///
	/// # Panics
	///
	/// Panics for [`SwapchainTarget::XrView`] when [`Self::xr_display`] returns no display, or the view isn't one of it.
	fn bind(&mut self, target: SwapchainTarget<'_>, uses: Uses) -> SwapchainHandle;

	/// Returns the XR display this context can show, or `None` when the device has no XR runtime or no headset.
	///
	/// Bind one swapchain per view with [`SwapchainTarget::XrView`]. Backends without XR support return `None`. See
	/// [XR](/docs/reference/xr).
	fn xr_display(&mut self) -> Option<crate::platform::xr::Display> {
		None
	}

	/// Returns every input control the XR display's tracked devices may report, so their triggers can be registered
	/// before [`Self::poll_xr`] reports a value. Empty without an XR display.
	fn xr_controls(&self) -> &[crate::platform::xr::Control] {
		&[]
	}

	/// Appends what the XR display did since the last call to `events`: visibility and focus changes, the session's end,
	/// and the controls that changed at the last acquired frame's display time.
	///
	/// Call it once per tick, after acquiring swapchain images, so input is sampled for the frame about to render. Does
	/// nothing without an XR display.
	fn poll_xr(&mut self, _events: &mut Vec<crate::platform::xr::Event>) {}

	/// Sets the XR display's output named `output`, such as `LeftHand.Vibration`, to `value` from the next frame on, so
	/// feedback reaches the player through the controller in their hand.
	///
	/// The display keeps the value until it's set again. Returns `false`, changing nothing, when there is no XR display,
	/// it has no such output, or `value` isn't the output's type. See [Outputs](/docs/reference/xr#outputs).
	fn set_xr_output(&mut self, _output: &str, _value: crate::platform::xr::ControlValue) -> bool {
		false
	}

	/// Acquires the swapchain image that `frame` will present.
	///
	/// This can run before the frame is started so simulation can follow the presentation cadence.
	/// It blocks until the frame sequence's previous submission allows reuse. A backend whose presentation engine
	/// has no spare image may also block here until the display frees one. Metal doesn't; see
	/// [`Self::swapchain_ready`]. It reports when a display-synced swapchain's frame will be shown through
	/// [`crate::submission::frame::SwapchainAcquisition::target_present_time`]. DX12 always waits here, for room in the swapchain's
	/// present queue, and reports a target time from its frame statistics.
	/// Returns `None` when the presentation engine has no image to give (an exhausted drawable pool, a hidden
	/// window, or an out-of-date surface); the caller skips presenting that swapchain for the frame.
	fn acquire_swapchain_image(
		&mut self,
		frame: crate::submission::queue::FrameRequest<'_>,
		swapchain: SwapchainHandle,
	) -> Option<crate::submission::frame::SwapchainAcquisition>;

	/// Returns whether [`Self::acquire_swapchain_image`] would give `swapchain` an image without waiting for the
	/// display.
	///
	/// Wait for events with [`crate::platform::window::App::poll`] until it does: Metal hands out display-synced drawables only
	/// while the main thread waits for window events. Backends that wait inside acquisition always return `true`.
	fn swapchain_ready(&self, _swapchain: SwapchainHandle) -> bool {
		true
	}

	/// Sets the minimum interval between presented frames of a swapchain, or removes it with `None`.
	///
	/// With display sync enabled, frames land on the first refresh at or after the interval, so an interval of
	/// two refresh periods shows every other refresh. DX12 holds an interval of one to four refreshes with its sync
	/// interval. Backends without a timed present, and other intervals on DX12, pace the acquisition instead.
	fn set_present_interval(&mut self, swapchain: SwapchainHandle, interval: Option<std::time::Duration>);

	/// Gives `swapchain` the size of its window's content in pixels, as [`crate::platform::window::App::extent`] and each
	/// [`crate::platform::window::Events::Resize`] report it.
	///
	/// A surface that reports no size of its own, as Wayland's don't, takes this one: the next acquisition recreates
	/// the swapchain at it when it changed. Other surfaces report their own size, so their backends ignore it. Call it
	/// for every resize the window reports.
	fn set_window_extent(&mut self, swapchain: SwapchainHandle, extent: Extent);

	/// Destroys a swapchain, so its window can close while the context lives on, such as when an application closes
	/// one of several windows.
	///
	/// Waits for the GPU to finish all submitted work first, so no frame in flight still presents to it. Stop using
	/// the handle afterwards: no frame may acquire or present it, and no descriptor may still bind it. Other
	/// swapchains keep their handles. Destroying a destroyed swapchain does nothing. Drop the window after this call.
	fn destroy_swapchain(&mut self, swapchain: SwapchainHandle);

	/// Waits for the submission that recorded one transfer, consumes its handle, and returns its owned result.
	///
	/// A transfer handle is local to the context that created it. Handle values can overlap across contexts,
	/// so pass the handle only to that same context. Record the transfer with
	/// [`crate::submission::command_buffer::CommandBufferRecording::transfer_texture`] and submit its command before calling
	/// this method. Successful mapping releases the backend staging resource. The handle is then consumed even
	/// though it is copyable; a second call with the same value returns [`TextureTransferError::InvalidHandle`].
	fn get_image_data(&mut self, texture_copy_handle: TextureCopyHandle) -> Result<TextureReadback, TextureTransferError>;

	/// Replaces every copy of an array buffer with copies of `length` elements.
	///
	/// The new copies start zero-initialized. The old copies stay valid until every frame recorded before the resize
	/// completes. Descriptor sets that name the buffer name the new copies.
	///
	/// # Panics
	///
	/// Panics when the buffer holds a single value instead of a slice.
	fn resize_buffer<T: ?Sized + crate::resources::buffer::BufferContents>(&mut self, buffer_handle: BufferHandle<T>, length: usize);

	/// Waits for operations associated with one synchronizer to complete.
	///
	/// Call this after submitting a command buffer when later CPU work depends only on that submission.
	fn wait_for_synchronizer(&mut self, synchronizer: SynchronizerHandle);

	/// Waits for all pending operations to complete.
	fn wait(&mut self);

	/// Returns the GPU time `counter` measured in the most recently completed frame.
	///
	/// A frame completes when a later frame start reuses its sequence, which is the frame
	/// [`crate::submission::queue::QueueExecution::completed_frame`] reports. Returns `None` until a frame that recorded the
	/// counter completes, and whenever the last completed frame did not record it or did not end it. Always returns
	/// `None` on a device created without [`crate::device::Features::counters`].
	fn counter_duration(&self, counter: CounterHandle) -> Option<std::time::Duration>;

	/// Returns whether [`crate::CounterKind::PipelineStatistics`] counters measure anything on this device. DX12 does;
	/// Metal and Vulkan don't yet, and there those counters write nothing and read `None`.
	fn supports_pipeline_statistics(&self) -> bool;

	/// Returns what the pipeline stages processed while a [`crate::CounterKind::PipelineStatistics`] counter was open in
	/// the most recently completed frame.
	///
	/// Like [`Self::counter_duration`], this returns `None` until a frame that recorded and ended the counter completes,
	/// on a device created without [`crate::device::Features::counters`], and where
	/// [`Self::supports_pipeline_statistics`] is `false`.
	fn counter_statistics(&self, counter: CounterHandle) -> Option<crate::PipelineStatistics>;
}

/// The `ContextCreate` trait provides creation operations for resources owned by a GHI context.
pub trait ContextCreate {
	/// Uploads indexed mesh data and returns a reusable mesh handle.
	fn add_mesh_from_vertices_and_indices(
		&mut self,
		vertex_count: u32,
		index_count: u32,
		vertices: &[u8],
		indices: &[u8],
		vertex_layout: &[VertexElement],
	) -> MeshHandle;

	/// Creates a shader and returns its handle.
	///
	/// # Errors
	///
	/// Returns an error when GLSL compilation fails or SPIR-V input is not aligned
	/// to four bytes.
	///
	/// `descriptor_sets` declares the shader's descriptor set layouts, in the order its native source declares
	/// them. See [`shader::ShaderDescriptorSet`].
	fn create_shader(
		&mut self,
		name: Option<&str>,
		shader_source_type: Sources,
		stage: ShaderTypes,
		descriptor_sets: impl IntoIterator<Item = shader::ShaderDescriptorSet>,
	) -> Result<ShaderHandle, ()>;

	/// Creates an empty descriptor set that holds the resources `layout` declares.
	///
	/// Next, give it resources with [`Context::write`], then bind it with
	/// [`crate::submission::command_buffer::BoundPipelineLayoutMode::bind_descriptor_sets`] for any pipeline whose shaders
	/// declare a layout of the same [`shader::DescriptorSetLayout::identity`].
	fn create_descriptor_set(&mut self, name: Option<&str>, layout: &shader::DescriptorSetLayout) -> DescriptorSetHandle;

	/// Creates a graphics/rasterization pipeline from a builder.
	fn create_raster_pipeline(&mut self, builder: crate::resources::pipelines::raster::Builder) -> PipelineHandle;

	/// Creates a compute pipeline.
	fn create_compute_pipeline(&mut self, builder: crate::resources::pipelines::compute::Builder) -> PipelineHandle;

	/// Creates a tile pipeline.
	///
	/// Check [`Context::supports_tile_functions`] first; backends without tile functions panic. Next, record it with
	/// [`crate::submission::command_buffer::CommandBufferRecording::start_tile_pass`].
	fn create_tile_pipeline(&mut self, _builder: crate::resources::pipelines::tile::Builder) -> PipelineHandle {
		crate::resources::pipelines::tile::unsupported(std::any::type_name::<Self>())
	}

	/// Creates a ray tracing pipeline.
	///
	/// Check [`Context::supports_ray_tracing`] first. Next, map hit records to the pipeline's hit groups with
	/// [`Self::create_shader_binding_table`] and [`Self::write_shader_binding_table`].
	fn create_ray_tracing_pipeline(&mut self, builder: crate::resources::pipelines::ray_tracing::Builder) -> PipelineHandle;

	/// Creates a shader binding table that holds no records.
	///
	/// Next, give it records with [`Self::write_shader_binding_table`]. Panics when the context does not
	/// [`Context::supports_ray_tracing`].
	fn create_shader_binding_table(&mut self, name: Option<&str>) -> ShaderBindingTableHandle;

	/// Replaces the records of `table` with one record per entry of `hit_groups`, for `pipeline`: record `i` runs the
	/// hit group numbered `hit_groups[i]`.
	///
	/// A hit's record is its instance's hit group offset plus its geometry index, so give each mesh a run of records
	/// that starts at the offset its instances carry. Traces recorded after the write use the new records, and traces
	/// recorded before it keep theirs. A trace uses the table only with the pipeline its last write named, so write
	/// it again for another pipeline, such as one created again with more hit groups. Next, trace with
	/// [`crate::submission::command_buffer::BoundRayTracingPipelineMode::trace_rays`].
	///
	/// # Panics
	///
	/// Panics when `pipeline` is not a ray tracing pipeline or has no hit group that an entry names.
	fn write_shader_binding_table(&mut self, table: ShaderBindingTableHandle, pipeline: PipelineHandle, hit_groups: &[u32]);

	/// Creates a zero-initialized buffer from a builder.
	///
	/// `T` is one [`bytemuck::Pod`] value, or a slice `[E]` of [`bytemuck::Pod`] elements whose count comes from
	/// [`buffer::Builder::length`]. [`bytemuck::Pod`] keeps zero initialization and later GPU-written bytes valid. The
	/// builder's [`crate::HostAccess`] and [`crate::Copies`] decide how the CPU reaches it. Resize array buffers with
	/// [`Context::resize_buffer`].
	///
	/// # Panics
	///
	/// Panics when a slice buffer has no builder length or a single-value buffer has one. See [`BufferContents`].
	fn build_buffer<T: ?Sized + BufferContents>(&mut self, builder: buffer::Builder) -> BufferHandle<T>;

	/// Creates a buffer the CPU writes, with `initialize` writing every copy before any command can read it.
	///
	/// Use it for parameters and tables that are known when the buffer is created.
	///
	/// # Panics
	///
	/// Panics unless the builder declares [`crate::HostAccess::Write`], and in the cases [`Self::build_buffer`] does.
	fn build_buffer_with<T: ?Sized + BufferContents>(
		&mut self,
		builder: buffer::Builder,
		initialize: impl Fn(&mut T),
	) -> BufferHandle<T>;

	/// Creates an image from a builder.
	///
	/// The image starts without valid contents. Fill it with a copy from a buffer, through
	/// [`crate::submission::command_buffer::CommandBufferRecording::copy_buffer_to_images`], or render to it before reading it.
	///
	/// When the builder names a group with [`image::Builder::group`], the image joins that group and has no usable
	/// memory until [`crate::submission::frame::Frame::place_image_group`] places it.
	fn build_image(&mut self, builder: image::Builder) -> ImageHandle;

	/// Creates an empty group of images that may share device memory.
	///
	/// Group images whose uses do not overlap in time, such as the intermediate targets of one frame. Next, add
	/// members with [`image::Builder::group`] and [`Self::build_image`].
	fn create_image_group(&mut self, name: Option<&str>) -> crate::ImageGroupHandle;

	/// Creates an image sampler from a builder.
	///
	/// Devices can limit their sampler count. Reuse samplers when possible.
	fn build_sampler(&mut self, builder: sampler::Builder) -> SamplerHandle;

	/// Creates a bottom-level acceleration structure that holds `geometries`, numbered in the order given.
	///
	/// Use one for each mesh, with one geometry for each of its opaque primitives. The structure stays available to
	/// every trace until you destroy it. Build it once with
	/// [`crate::submission::command_buffer::CommandBufferRecording::build_bottom_level_acceleration_structures`]; after that build
	/// completes, it compacts itself and keeps its handle. Then place it in a top-level structure with
	/// [`crate::resources::rt::Instance`]. Panics when the context does not [`Context::supports_ray_tracing`].
	fn create_bottom_level_acceleration_structure(
		&mut self,
		name: Option<&str>,
		geometries: &[rt::TriangleGeometry],
	) -> BottomLevelAccelerationStructureHandle;

	/// Creates a top-level acceleration structure that holds up to `max_instance_count` instances.
	///
	/// It has one copy per frame in flight. Each frame builds its own copy with
	/// [`crate::submission::command_buffer::CommandBufferRecording::build_top_level_acceleration_structure`], and the descriptor sets
	/// that frame binds read it; bind the structure with [`crate::resources::descriptors::DescriptorWrite::acceleration_structure`].
	/// Panics when the context does not [`Context::supports_ray_tracing`].
	fn create_top_level_acceleration_structure(
		&mut self,
		name: Option<&str>,
		max_instance_count: u32,
	) -> TopLevelAccelerationStructureHandle;

	/// Destroys a bottom-level acceleration structure.
	///
	/// The handle stops working at once, while the structure stays valid until every frame recorded before this call
	/// completes, so top-level structures those frames built can still reach it. Build again every top-level copy that
	/// holds an instance of it before a later frame traces that copy.
	fn destroy_bottom_level_acceleration_structure(&mut self, handle: BottomLevelAccelerationStructureHandle);

	/// Destroys a top-level acceleration structure and all its copies.
	///
	/// The handle stops working at once, while the copies stay valid until every frame recorded before this call
	/// completes.
	fn destroy_top_level_acceleration_structure(&mut self, handle: TopLevelAccelerationStructureHandle);

	/// Creates a synchronization primitive (implemented as a semaphore/fence/event).\
	/// Multiple underlying synchronization primitives are created, one for each frame
	fn create_synchronizer(&mut self, name: Option<&str>, signaled: bool) -> SynchronizerHandle;

	/// Creates a GPU timing counter.
	///
	/// Bracket the frame work it measures with [`crate::submission::command_buffer::CommonCommandBufferMode::counter`], once per
	/// frame, then read the time with [`Context::counter_duration`] once that frame completes. A frame can record up
	/// to 512 counters.
	///
	/// Every backend creates counters whether or not the device enabled [`crate::device::Features::counters`], so
	/// callers create and record them the same way in every build. Without the feature, a counter takes no GPU
	/// memory, its starts and ends write nothing, and its duration is always `None`.
	///
	/// `kind` chooses between GPU time and pipeline statistics; a statistics counter must start and end in the same
	/// recording, and reads back through [`Context::counter_statistics`].
	fn create_counter(&mut self, name: Option<&str>, kind: crate::CounterKind) -> CounterHandle;

	/// Builds a temporal upscaler for the images `builder` describes, such as MetalFX's temporal scaler on Metal.
	///
	/// Check [`Context::temporal_upscaler_scale_range`] first. Next, record it each frame with
	/// [`crate::submission::command_buffer::CommandBufferRecording::upscale`]. A backend without a temporal upscaler returns
	/// [`crate::upscaler::UpscalerError::Unsupported`].
	fn build_temporal_upscaler(
		&mut self,
		_builder: crate::upscaler::Builder,
	) -> Result<crate::upscaler::TemporalUpscalerHandle, crate::upscaler::UpscalerError> {
		Err(crate::upscaler::UpscalerError::Unsupported)
	}
}

/// Forwards every [`ContextCreate`] method to the `device` field of the implementing type.
///
/// Each backend's per-frame recorder owns a `device` and adds no behavior of its own on the
/// resource-creation path, so the backends share this one delegation body instead of keeping three
/// copies that drift apart whenever [`ContextCreate`] gains a method. Invoke it inside the impl
/// block so each backend still states the type it implements the trait for:
///
/// ```ignore
/// impl<'a> crate::context::ContextCreate for Frame<'a> {
///     crate::context::delegate_context_create_to_device!();
/// }
/// ```
macro_rules! delegate_context_create_to_device {
	() => {
		fn add_mesh_from_vertices_and_indices(
			&mut self,
			vertex_count: u32,
			index_count: u32,
			vertices: &[u8],
			indices: &[u8],
			vertex_layout: &[$crate::resources::pipelines::VertexElement],
		) -> $crate::MeshHandle {
			self.device
				.add_mesh_from_vertices_and_indices(vertex_count, index_count, vertices, indices, vertex_layout)
		}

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
