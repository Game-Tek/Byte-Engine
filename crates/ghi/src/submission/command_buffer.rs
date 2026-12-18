use smallvec::SmallVec;
use utils::Extent;

use crate::{
	AttachmentInformation, BaseBufferHandle, BaseImageHandle, BufferCopyDescriptor, BufferDescriptor, BufferHandle,
	BufferImageCopyDescriptor, ClearValue, CounterHandle, DescriptorSetHandle, DispatchExtent, FrameKey, ImageOrSwapchain,
	Layouts, PipelineHandle, Pod, ShaderBindingTableHandle, TextureCopyHandle, TextureTransferError, resources::rt,
};

/// Returns the byte range of record `entry_index` in an indirect buffer that holds `N` records of type `R`.
pub(crate) fn indirect_entry_range<R, const N: usize>(entry_index: usize) -> std::ops::Range<usize> {
	assert!(
		entry_index < N,
		"Indirect entry is out of bounds. The most likely cause is that entry_index exceeds the typed indirect buffer length. entry_index={entry_index}, entry_count={N}",
	);
	// N records fit in the typed allocation, so a valid index cannot overflow.
	let start = entry_index * size_of::<R>();
	start..start + size_of::<R>()
}

/// The `DebugLabelWriter` struct exists so command-buffer implementations can provide temporary label storage without forcing callers to allocate strings.
#[derive(Default)]
pub struct DebugLabelWriter {
	bytes: SmallVec<[u8; 128]>,
}

impl DebugLabelWriter {
	/// Creates an empty label writer with inline storage for common debug-label sizes.
	pub fn new() -> Self {
		Self { bytes: SmallVec::new() }
	}

	/// Returns the written label as UTF-8 text.
	pub fn as_str(&self) -> &str {
		std::str::from_utf8(&self.bytes).expect("Invalid debug label. The label writer most likely received non UTF-8 bytes.")
	}

	/// Writes text into the label buffer.
	pub fn write_str(&mut self, s: &str) -> std::fmt::Result {
		self.bytes.extend_from_slice(s.as_bytes());
		Ok(())
	}

	/// Appends a null terminator so the label can be passed to C APIs.
	pub fn null_terminate(&mut self) {
		self.bytes.push(0);
	}

	/// Returns the written bytes for backend-specific native API calls.
	pub fn as_bytes(&self) -> &[u8] {
		&self.bytes
	}
}

impl std::fmt::Write for DebugLabelWriter {
	fn write_str(&mut self, s: &str) -> std::fmt::Result {
		self.write_str(s)
	}
}

/// The `CommandBufferRecording` trait captures backend command encoding so GPU work can be recorded before submission.
pub trait CommandBufferRecording: Sized {
	/// Returns the frame key that scoped this command-buffer recording.
	fn frame_key(&self) -> FrameKey;

	/// Records the builds of bottom-level acceleration structures, which may run at the same time.
	///
	/// Each structure is built once, from the geometry it was created with. A build takes effect when this recording
	/// executes; when the recording is dropped instead, the structure stays unbuilt and you can build it again. The GHI
	/// provides the scratch memory. Next, place the structures in a frame's top-level structure with
	/// [`Self::build_top_level_acceleration_structure`].
	fn build_bottom_level_acceleration_structures(&mut self, structures: &[crate::BottomLevelAccelerationStructureHandle]);

	/// Records the build of this frame's copy of a top-level acceleration structure from `instances`.
	///
	/// Only a frame's recordings build top-level structures. Record the builds of the bottom-level structures the
	/// instances place before this one, in this recording or an earlier one. The descriptor sets this frame binds read
	/// the copy this build writes, and the copy keeps it until a later frame of the same sequence builds it again.
	fn build_top_level_acceleration_structure(
		&mut self,
		structure: crate::TopLevelAccelerationStructureHandle,
		instances: &[rt::Instance],
	);

	/// Starts a render pass on the GPU.
	/// The render pass uses the supplied render targets for subsequent draw commands.
	///
	/// The draws of one render pass are not ordered against each other's shader writes, as in an
	/// [`CommandBufferRecording::unordered`] group. Keep draws that read another draw's storage writes in separate
	/// render passes. Draws that read another draw's color attachment values at their own pixel stay in one pass,
	/// ordered by [`RasterizationRenderPassMode::read_attachments`].
	fn start_render_pass(
		&mut self,
		extent: Extent,
		attachments: &[AttachmentInformation],
	) -> &mut impl RasterizationRenderPassMode;

	/// Starts a raster render pass configured for in-pass tile dispatches on `tile` x `tile` pixel tiles, reserving
	/// `threadgroup_memory` bytes of per-tile threadgroup storage.
	///
	/// Use this instead of [`Self::start_render_pass`] when the pass will also call
	/// [`RasterizationRenderPassMode::bind_tile_pipeline`] and [`RasterizationRenderPassMode::dispatch_tile_threads`].
	/// `tile` must be 16 or 32, matching every tile pipeline bound inside the pass, and `threadgroup_memory` must be a
	/// multiple of 16 at least as large as any bound tile pipeline's workgroup storage. On backends without tile
	/// functions, this starts an ordinary render pass identical to [`Self::start_render_pass`].
	fn start_tiled_render_pass(
		&mut self,
		extent: Extent,
		attachments: &[AttachmentInformation],
		tile: u32,
		threadgroup_memory: u32,
	) -> &mut impl RasterizationRenderPassMode;

	/// Starts a render pass that runs tile pipeline `pipeline` on `extent`, with `outputs` as its color attachments in
	/// the order the pipeline's outputs take them.
	///
	/// The pipeline's tile function runs once for every tile of `extent`, including the partial tiles at its edges,
	/// and writes the outputs through tile memory, so they need render-target usage and no shader-write usage. Next,
	/// bind the descriptor sets the pipeline declares and call [`BoundTilePipelineMode::dispatch_tiles`], which ends
	/// the pass. Check [`crate::context::Context::supports_tile_functions`] first; backends without tile functions
	/// panic.
	#[allow(unreachable_code)]
	fn start_tile_pass(
		&mut self,
		_pipeline: PipelineHandle,
		_extent: Extent,
		_outputs: &[AttachmentInformation],
	) -> &mut Self
	where
		Self: BoundTilePipelineMode,
	{
		crate::resources::pipelines::tile::unsupported(std::any::type_name::<Self>());
		self
	}

	/// Clears the provided images to their requested values.
	fn clear_images(&mut self, textures: &[(BaseImageHandle, ClearValue)]);

	/// Marks the images' contents as undefined so the next command can overwrite them.
	///
	/// Call this before the first write to an image-group member when that write is not a clear or a render pass
	/// with [`crate::LoadOp::Clear`] or [`crate::LoadOp::Discard`], for example a compute shader writing a storage
	/// image. It orders the member's next access after every earlier access to the memory it shares. Images outside
	/// groups only lose their contents.
	fn discard_images(&mut self, images: &[BaseImageHandle]);
	/// Clears the provided buffers before later GPU work consumes them.
	fn clear_buffers(&mut self, buffer_handles: &[BaseBufferHandle]);

	/// Copies byte ranges between buffers.
	fn copy_buffers(&mut self, copies: &[BufferCopyDescriptor]);
	/// Copies buffer byte ranges into whole mips of images, or into regions of them.
	///
	/// Use it to update images that GPU work already uses, from a buffer the CPU writes, such as a buffer with
	/// [`crate::Copies::PerFrame`] mapped with [`crate::submission::frame::Frame::map`].
	fn copy_buffer_to_images(&mut self, copies: &[BufferImageCopyDescriptor]);
	/// Records one copy into backend-owned CPU-readable staging.
	///
	/// Each successful call returns a distinct handle, including repeated transfers from the same source.
	/// Submit the command before mapping the handle with [`crate::Context::get_image_data`].
	fn transfer_texture(&mut self, source: ImageOrSwapchain) -> Result<TextureCopyHandle, TextureTransferError>;

	/// Records one copy of another frame's copy of a per-frame image into backend-owned CPU-readable staging.
	///
	/// Use this to read history images, such as the copy the previous frame wrote with an offset of `-1`. The offset
	/// selects a frame the same way [`crate::DescriptorWrite::with_frame_offset`] does, and it wraps around the
	/// frames in flight. Submit the command before mapping the handle with [`crate::Context::get_image_data`].
	fn transfer_texture_with_frame(
		&mut self,
		image: BaseImageHandle,
		frame_offset: i32,
	) -> Result<TextureCopyHandle, TextureTransferError>;

	/// Records an image blit between two images and layouts.
	fn blit_image(
		&mut self,
		source_image: BaseImageHandle,
		source_layout: Layouts,
		destination_image: BaseImageHandle,
		destination_layout: Layouts,
	);

	/// Records a temporal upscaler built with [`crate::context::ContextCreate::build_temporal_upscaler`], which reads
	/// `inputs`' color, depth, motion, and reactive images and writes its output image.
	///
	/// The recording orders the upscaler after the commands that wrote its inputs and before the commands that read its
	/// output, like any other command. Call it outside a render pass.
	///
	/// # Panics
	///
	/// Panics on a backend without a temporal upscaler, which can't have built `upscaler`.
	fn upscale(&mut self, upscaler: crate::upscaler::TemporalUpscalerHandle, inputs: &crate::upscaler::Inputs) {
		let _ = inputs;
		panic!(
			"Temporal upscaler {upscaler:?} was recorded on a backend without one. The most likely cause is a handle from another context, since this backend never builds upscalers. Check `Context::temporal_upscaler_scale_range` and resolve frames another way when it is `None`."
		);
	}

	/// Records the commands `f` records as one unordered group, so the GPU can overlap its dispatches.
	///
	/// Inside the group no dispatch is ordered after another: a write one makes is neither complete nor visible when
	/// another runs. Use it only when the group's dispatches touch disjoint memory, such as per-material evaluation
	/// of a visibility buffer, where every pixel belongs to one material. The first command in the group still waits
	/// for earlier work, and commands after the group wait for every command in it. Do not nest groups.
	fn unordered(&mut self, f: impl FnOnce(&mut Self));
}

/// The `CommonCommandBufferMode` trait exposes commands that stay valid across multiple command-buffer recording states.
pub trait CommonCommandBufferMode {
	/// Binds a compute pipeline so subsequent commands can dispatch compute work.
	fn bind_compute_pipeline(&mut self, pipeline_handle: PipelineHandle) -> &mut impl BoundComputePipelineMode;
	/// Binds a ray tracing pipeline so subsequent commands can trace rays with it.
	///
	/// Next, bind the descriptor sets its ray generation shader declares, then call
	/// [`BoundRayTracingPipelineMode::trace_rays`].
	fn bind_ray_tracing_pipeline(&mut self, pipeline_handle: PipelineHandle) -> &mut impl BoundRayTracingPipelineMode;

	/// Starts a named GPU debug region.
	fn start_region(&mut self, write_label: impl FnOnce(&mut DebugLabelWriter) -> std::fmt::Result);

	/// Ends the current GPU debug region.
	fn end_region(&mut self);

	/// Starts a debug region on the GPU and executes the closure.
	///
	/// Every backend scopes a region the same way, so this pairs [`Self::start_region`] with
	/// [`Self::end_region`] here instead of asking each backend to repeat it.
	fn region(&mut self, write_label: impl FnOnce(&mut DebugLabelWriter) -> std::fmt::Result, f: impl FnOnce(&mut Self)) {
		self.start_region(write_label);
		f(self);
		self.end_region();
	}

	/// Writes the GPU timestamp that starts `counter` for this frame.
	///
	/// Record each counter once per frame, in a frame recording. Measure whole passes: inside a render pass, Metal
	/// samples after the fragment stage of the draws recorded so far, and tile-based GPUs may not separate draws.
	///
	/// On a device created without [`crate::device::Features::counters`], this writes nothing and adds no GPU work,
	/// but still checks the same rules: a frame recording, and one start per counter per frame.
	fn start_counter(&mut self, counter: CounterHandle);

	/// Writes the GPU timestamp that ends `counter` for this frame.
	///
	/// Like [`Self::start_counter`], this writes nothing without [`crate::device::Features::counters`].
	fn end_counter(&mut self, counter: CounterHandle);

	/// Measures the GPU time the closure's commands take, from the last completed frame's point of view.
	///
	/// Pairs [`Self::start_counter`] with [`Self::end_counter`] the way [`Self::region`] pairs debug labels. Read
	/// the result with [`crate::context::Context::counter_duration`] once the frame completes.
	fn counter(&mut self, counter: CounterHandle, f: impl FnOnce(&mut Self)) {
		self.start_counter(counter);
		f(self);
		self.end_counter(counter);
	}
}

/// The `RasterizationRenderPassMode` trait provides commands valid inside an active raster render pass.
pub trait RasterizationRenderPassMode: CommonCommandBufferMode {
	/// Binds a raster pipeline for subsequent draw commands in the render pass.
	fn bind_raster_pipeline(&mut self, pipeline_handle: PipelineHandle) -> &mut impl BoundRasterizationPipelineMode;

	/// Binds a tile pipeline for subsequent [`Self::dispatch_tile_threads`] commands inside this open render pass.
	///
	/// Unlike [`CommandBufferRecording::start_tile_pass`], dispatching a tile pipeline here keeps the render pass open
	/// so earlier raster draws can populate color attachments that the tile shader reads on-chip, and later draws can
	/// follow in the same pass. Start the pass with [`CommandBufferRecording::start_tiled_render_pass`] and check
	/// [`crate::context::Context::supports_tile_functions`] first; backends without tile functions panic.
	#[allow(unreachable_code, unused_variables)]
	fn bind_tile_pipeline(
		&mut self,
		pipeline_handle: PipelineHandle,
	) -> &mut (impl BoundPipelineLayoutMode + RasterizationRenderPassMode) {
		crate::resources::pipelines::tile::unsupported(std::any::type_name::<Self>());
		self.bind_raster_pipeline(pipeline_handle)
	}

	/// Runs the bound tile pipeline once for every tile of the open render pass without ending the pass.
	///
	/// Call [`Self::bind_tile_pipeline`] and bind its descriptor sets first. Later draws or tile dispatches in the
	/// same render pass see the imageblock values written here. Backends without tile functions panic.
	fn dispatch_tile_threads(&mut self) {
		crate::resources::pipelines::tile::unsupported(std::any::type_name::<Self>());
	}

	/// Binds vertex buffers for subsequent draw commands.
	fn bind_vertex_buffers(&mut self, buffer_descriptors: &[BufferDescriptor]);

	/// Binds the index buffer for subsequent indexed draw commands.
	fn bind_index_buffer(&mut self, buffer_descriptor: &BufferDescriptor);

	/// Restricts subsequent draws to a pixel rectangle of the render area.
	///
	/// `start_render_pass` resets the scissor to the full extent. The rectangle is
	/// clamped to the render area, so a region computed against a stale extent is safe.
	fn set_scissor(&mut self, origin: [u32; 2], extent: Extent);

	/// Lets the draws after this call read what the draws before it wrote to the color attachments at `attachments`,
	/// their indices in the pass, at the pixel each fragment shades.
	///
	/// The attachments need [`crate::Uses::InputAttachment`]; shaders read them through input attachment descriptors
	/// whose attachment index is the attachment's index in the pass. Draws after the read don't write them: every
	/// pipeline bound after it marks them [`crate::resources::pipelines::raster::AttachmentDescriptor::unwritten`]. Next, bind the pipeline
	/// that reads them and the descriptor set that holds the input attachments.
	fn read_attachments(&mut self, attachments: &[u8]);

	/// Ends a render pass on the GPU.
	fn end_render_pass(&mut self);
}

/// The `BoundPipelineLayoutMode` trait provides resource binding for a selected pipeline layout.
pub trait BoundPipelineLayoutMode: CommonCommandBufferMode {
	/// Binds the descriptor sets the bound pipeline reads, replacing every set bound before.
	///
	/// Each layout the pipeline's shaders declare takes the set created from that layout, so the order of `sets`
	/// does not matter. A set the pipeline declares no layout for is ignored, which lets pipelines that differ in the
	/// layouts they declare share one call.
	///
	/// # Panics
	///
	/// A later draw or dispatch panics when `sets` holds no set for a layout the pipeline declares.
	fn bind_descriptor_sets(&mut self, sets: &[DescriptorSetHandle]) -> &mut Self;

	/// Writes plain data without padding to the push-constant register.
	fn write_push_constant<T: Pod>(&mut self, offset: u32, data: T);
}

/// The `BoundRasterizationPipelineMode` trait provides draw commands for a bound raster pipeline.
pub trait BoundRasterizationPipelineMode: BoundPipelineLayoutMode + RasterizationRenderPassMode {
	/// Records a non-indexed draw call.
	fn draw(&mut self, vertex_count: u32, instance_count: u32, first_vertex: u32, first_instance: u32);

	/// Records an indexed draw call.
	fn draw_indexed(
		&mut self,
		index_count: u32,
		instance_count: u32,
		first_index: u32,
		vertex_offset: i32,
		first_instance: u32,
	);

	/// Dispatches mesh shading workgroups.
	fn dispatch_meshes(&mut self, x: u32, y: u32, z: u32);

	/// Dispatches the mesh shading workgroups whose counts the GPU reads from `buffer` at `entry_index`.
	///
	/// Use this when earlier GPU work, such as a compute pass that lists what to draw, decides how many workgroups
	/// run, so the CPU needn't know the count. Each record is `[x, y, z]` workgroups, which is the native layout on
	/// every backend. Next, write the record from a compute pass that runs before the render pass starts.
	fn dispatch_meshes_indirect<const N: usize>(&mut self, buffer: BufferHandle<[[u32; 3]; N]>, entry_index: usize);

	/// Records one non-indexed draw whose vertex and instance counts the GPU reads from `buffer` at `entry_index`.
	///
	/// Use this when earlier GPU work, such as a compute pass, decides how much to draw, so a pass draws only what
	/// that work produced instead of a CPU-chosen upper bound. Each record is
	/// `[vertex_count, instance_count, first_vertex, first_instance]`, which is the native layout on every backend.
	fn draw_indirect<const N: usize>(&mut self, buffer: BufferHandle<[[u32; 4]; N]>, entry_index: usize);
}

/// The `BoundComputePipelineMode` trait provides dispatch commands for a bound compute pipeline.
pub trait BoundComputePipelineMode: BoundPipelineLayoutMode + CommandBufferRecording {
	/// Dispatches compute workgroups.
	fn dispatch(&mut self, dispatch: DispatchExtent);

	/// Dispatches compute workgroups using parameters stored in a buffer.
	fn indirect_dispatch<const N: usize>(&mut self, buffer: BufferHandle<[[u32; 3]; N]>, entry_index: usize);
}

/// The `BoundTilePipelineMode` trait runs the tile pipeline of a tile pass that
/// [`CommandBufferRecording::start_tile_pass`] started.
pub trait BoundTilePipelineMode: BoundPipelineLayoutMode + CommandBufferRecording {
	/// Runs the pass's tile function once for every tile of the pass's extent, then ends the pass.
	///
	/// Later commands see everything the tile function wrote to the pass's outputs.
	fn dispatch_tiles(&mut self) {
		crate::resources::pipelines::tile::unsupported(std::any::type_name::<Self>());
	}
}

/// The `BoundRayTracingPipelineMode` trait launches the ray generation shader of a bound ray tracing pipeline.
pub trait BoundRayTracingPipelineMode: BoundPipelineLayoutMode + CommandBufferRecording {
	/// Runs the bound pipeline's ray generation shader once for each point of `extent`, with `table` mapping the
	/// records of the hits it finds to the pipeline's hit groups.
	///
	/// No invocation runs beyond `extent`, and an extent with a zero dimension runs none. `table` must have been
	/// written for the bound pipeline with [`crate::context::ContextCreate::write_shader_binding_table`].
	fn trace_rays(&mut self, table: ShaderBindingTableHandle, extent: Extent);
}
