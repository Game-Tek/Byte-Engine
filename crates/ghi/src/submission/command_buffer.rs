use std::marker::PhantomData;

use smallvec::SmallVec;
use utils::Extent;

use crate::{
	AttachmentInformation, BaseBufferHandle, BaseImageHandle, BufferCopyDescriptor, BufferDescriptor, BufferHandle,
	BufferImageCopyDescriptor, ClearValue, CounterHandle, DescriptorSetHandle, DispatchExtent, FrameKey, ImageOrSwapchain,
	Layouts, PipelineHandle, Pod, ShaderBindingTableHandle, TextureCopyHandle, TextureTransferError, resources::rt,
};

/// The `PassDescriptorSet` struct represents a descriptor set declared for a render pass before rendering opens.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct PassDescriptorSet<'p> {
	pub(crate) handle: DescriptorSetHandle,
	_pass: PhantomData<&'p ()>,
}

/// The `PassIndirectBuffer` struct represents an indirect argument buffer declared for a render pass before rendering opens.
#[derive(Clone, Copy, Debug)]
pub struct PassIndirectBuffer<'p, R, const N: usize> {
	pub(crate) handle: BufferHandle<[R; N]>,
	_pass: PhantomData<&'p ()>,
}

/// The `PassVertexBuffer` struct represents a vertex buffer declared for a render pass before rendering opens.
#[derive(Clone, Copy)]
pub struct PassVertexBuffer<'p> {
	pub(crate) descriptor: BufferDescriptor,
	_pass: PhantomData<&'p ()>,
}

/// The `PassIndexBuffer` struct represents an index buffer declared for a render pass before rendering opens.
#[derive(Clone, Copy)]
pub struct PassIndexBuffer<'p> {
	pub(crate) descriptor: BufferDescriptor,
	_pass: PhantomData<&'p ()>,
}

/// The `RenderPassInputs` struct carries the attachments and declared resources that a render pass transitions before opening rendering.
pub struct RenderPassInputs<'a> {
	pub extent: Extent,
	pub attachments: &'a [AttachmentInformation],
	pub tile: Option<(u32, u32)>,
	pub sets: &'a [DescriptorSetHandle],
	pub indirect_buffers: &'a [BaseBufferHandle],
	pub vertex_buffers: &'a [BaseBufferHandle],
	pub index_buffers: &'a [BaseBufferHandle],
}

/// The `RenderPassBuilder` struct declares every descriptor set and buffer a render pass will read so barriers run once before rendering opens.
///
/// Start with [`CommandBufferRecording::render_pass`] or [`CommandBufferRecording::tiled_render_pass`], declare
/// resources with [`Self::use_set`], [`Self::use_indirect`], [`Self::use_vertex_buffer`], and [`Self::use_index_buffer`],
/// then call [`Self::begin`] to open the render pass.
pub struct RenderPassBuilder<'p, C: CommandBufferRecording> {
	recording: &'p mut C,
	extent: Extent,
	attachments: SmallVec<[AttachmentInformation; 8]>,
	tile: Option<(u32, u32)>,
	sets: SmallVec<[DescriptorSetHandle; 8]>,
	indirect_buffers: SmallVec<[BaseBufferHandle; 4]>,
	vertex_buffers: SmallVec<[BaseBufferHandle; 4]>,
	index_buffers: SmallVec<[BaseBufferHandle; 4]>,
}

impl<'p, C: CommandBufferRecording> RenderPassBuilder<'p, C> {
	fn new(
		recording: &'p mut C,
		extent: Extent,
		attachments: &[AttachmentInformation],
		tile: Option<(u32, u32)>,
	) -> Self {
		Self {
			recording,
			extent,
			attachments: SmallVec::from_slice(attachments),
			tile,
			sets: SmallVec::new(),
			indirect_buffers: SmallVec::new(),
			vertex_buffers: SmallVec::new(),
			index_buffers: SmallVec::new(),
		}
	}

	/// Declares a descriptor set that draws in this render pass may bind.
	pub fn use_set(&mut self, set: DescriptorSetHandle) -> PassDescriptorSet<'p> {
		if !self.sets.contains(&set) {
			self.sets.push(set);
		}
		PassDescriptorSet {
			handle: set,
			_pass: PhantomData,
		}
	}

	/// Declares several descriptor sets that draws in this render pass may bind.
	pub fn use_sets<const N: usize>(&mut self, sets: [DescriptorSetHandle; N]) -> [PassDescriptorSet<'p>; N] {
		sets.map(|set| self.use_set(set))
	}

	/// Declares a slice of descriptor sets that draws in this render pass may bind.
	pub fn use_set_slice(&mut self, sets: &[DescriptorSetHandle]) -> SmallVec<[PassDescriptorSet<'p>; 8]> {
		sets.iter().map(|&set| self.use_set(set)).collect()
	}

	/// Declares an indirect argument buffer that indirect draws or mesh dispatches in this render pass may read.
	pub fn use_indirect<R, const N: usize>(&mut self, buffer: BufferHandle<[R; N]>) -> PassIndirectBuffer<'p, R, N> {
		let base: BaseBufferHandle = buffer.into();
		if !self.indirect_buffers.contains(&base) {
			self.indirect_buffers.push(base);
		}
		PassIndirectBuffer {
			handle: buffer,
			_pass: PhantomData,
		}
	}

	/// Declares a vertex buffer that draws in this render pass may bind.
	pub fn use_vertex_buffer(&mut self, buffer: impl Into<BufferDescriptor>) -> PassVertexBuffer<'p> {
		let descriptor = buffer.into();
		if !self.vertex_buffers.contains(&descriptor.buffer) {
			self.vertex_buffers.push(descriptor.buffer);
		}
		PassVertexBuffer {
			descriptor,
			_pass: PhantomData,
		}
	}

	/// Declares an index buffer that indexed draws in this render pass may bind.
	pub fn use_index_buffer(&mut self, buffer: impl Into<BufferDescriptor>) -> PassIndexBuffer<'p> {
		let descriptor = buffer.into();
		if !self.index_buffers.contains(&descriptor.buffer) {
			self.index_buffers.push(descriptor.buffer);
		}
		PassIndexBuffer {
			descriptor,
			_pass: PhantomData,
		}
	}

	/// Transitions the attachments and every declared resource, then opens the render pass.
	pub fn begin(self) -> &'p mut (impl RasterizationRenderPassMode<'p> + use<'p, C>) {
		let inputs = RenderPassInputs {
			extent: self.extent,
			attachments: &self.attachments,
			tile: self.tile,
			sets: &self.sets,
			indirect_buffers: &self.indirect_buffers,
			vertex_buffers: &self.vertex_buffers,
			index_buffers: &self.index_buffers,
		};
		self.recording.begin_render_pass(inputs)
	}
}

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

/// The `TransferRecording` trait exposes copy, clear, and discard commands valid on transfer, compute, and graphics queues.
pub trait TransferRecording: Sized {
	/// Returns the frame key that scoped this command-buffer recording.
	fn frame_key(&self) -> FrameKey;

	/// Clears the provided images to their requested values.
	fn clear_images(&mut self, textures: &[(BaseImageHandle, ClearValue)]);

	/// Marks contents undefined to order an image-group member's first non-clear/non-discard write (e.g., storage write) after earlier aliased uses.
	fn discard_images(&mut self, images: &[BaseImageHandle]);

	/// Clears the provided buffers before later GPU work consumes them.
	fn clear_buffers(&mut self, buffer_handles: &[BaseBufferHandle]);

	/// Copies byte ranges between buffers.
	fn copy_buffers(&mut self, copies: &[BufferCopyDescriptor]);

	/// Copies buffer byte ranges into image mips or regions, e.g. from host-written [`crate::Copies::PerFrame`] staging.
	fn copy_buffer_to_images(&mut self, copies: &[BufferImageCopyDescriptor]);
}

/// The `ComputeRecording` trait extends [`TransferRecording`] with compute, ray tracing, and acceleration structure commands valid on compute and graphics queues.
pub trait ComputeRecording: TransferRecording + CommonCommandBufferMode {
	/// Records one-time bottom-level acceleration structure builds (auto-managed scratch; dropped recordings leave structures unbuilt).
	fn build_bottom_level_acceleration_structures(&mut self, structures: &[crate::BottomLevelAccelerationStructureHandle]);

	/// Builds this frame's top-level acceleration structure copy from `instances` (requires a frame recording and previously built bottom-level structures).
	fn build_top_level_acceleration_structure(
		&mut self,
		structure: crate::TopLevelAccelerationStructureHandle,
		instances: &[rt::Instance],
	);

	/// Lets dispatches inside `f` overlap without inter-dispatch barriers; caller guarantees disjoint writes, and groups must not nest.
	fn unordered(&mut self, f: impl FnOnce(&mut Self));
}

/// The `CommandBufferRecording` trait extends [`ComputeRecording`] with graphics, tile, blit, upscaler, and readback commands valid on graphics queues.
pub trait CommandBufferRecording: ComputeRecording {
	/// Prepares a render pass; declare every set and buffer its draws will read on the returned [`RenderPassBuilder`], then call [`RenderPassBuilder::begin`].
	///
	/// Draws inside the pass have unordered shader writes (like [`ComputeRecording::unordered`]), while same-pixel color reads use [`RasterizationRenderPassMode::read_attachments`].
	fn render_pass<'p>(&'p mut self, extent: Extent, attachments: &[AttachmentInformation]) -> RenderPassBuilder<'p, Self> {
		RenderPassBuilder::new(self, extent, attachments, None)
	}

	/// Prepares a render pass configured for in-pass tile dispatches (`tile` 16 or 32, `threadgroup_memory` a multiple of 16); behaves like [`Self::render_pass`] without tile support.
	fn tiled_render_pass<'p>(
		&'p mut self,
		extent: Extent,
		attachments: &[AttachmentInformation],
		tile: u32,
		threadgroup_memory: u32,
	) -> RenderPassBuilder<'p, Self> {
		RenderPassBuilder::new(self, extent, attachments, Some((tile, threadgroup_memory)))
	}

	#[doc(hidden)]
	fn begin_render_pass<'p>(
		&'p mut self,
		inputs: RenderPassInputs<'_>,
	) -> &'p mut (impl RasterizationRenderPassMode<'p> + use<'p, Self>);

	/// Starts a tile-only render pass writing `outputs` via tile memory (no storage-write usage needed); end with [`BoundTilePipelineMode::dispatch_tiles`], panics without [`crate::context::Context::supports_tile_functions`].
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

	/// Records a copy into CPU-readable staging, returning a unique handle to map via [`crate::Context::get_image_data`] after submission.
	fn transfer_texture(&mut self, source: ImageOrSwapchain) -> Result<TextureCopyHandle, TextureTransferError>;

	/// Records a staging copy of a per-frame image at wrapping `frame_offset` (e.g. `-1` for history); map via [`crate::Context::get_image_data`] after submission.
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

	/// Records a temporal upscaler outside a render pass with normal input/output ordering; panics on backends without upscaler support.
	fn upscale(&mut self, upscaler: crate::upscaler::TemporalUpscalerHandle, inputs: &crate::upscaler::Inputs) {
		let _ = inputs;
		panic!(
			"Temporal upscaler {upscaler:?} was recorded on a backend without one. The most likely cause is a handle from another context, since this backend never builds upscalers. Check `Context::temporal_upscaler_scale_range` and resolve frames another way when it is `None`."
		);
	}
}

/// The `CommonCommandBufferMode` trait exposes commands that stay valid across multiple command-buffer recording states.
pub trait CommonCommandBufferMode {
	/// Binds a compute pipeline so subsequent commands can dispatch compute work.
	fn bind_compute_pipeline(&mut self, pipeline_handle: PipelineHandle) -> &mut impl BoundComputePipelineMode;
	/// Binds a ray tracing pipeline for subsequent [`BoundRayTracingPipelineMode::trace_rays`] calls.
	fn bind_ray_tracing_pipeline(&mut self, pipeline_handle: PipelineHandle) -> &mut impl BoundRayTracingPipelineMode;

	/// Starts a named GPU debug region.
	fn start_region(&mut self, write_label: impl FnOnce(&mut DebugLabelWriter) -> std::fmt::Result);

	/// Ends the current GPU debug region.
	fn end_region(&mut self);

	/// Brackets `f` in a debug region so backends don't repeat [`Self::start_region`]/[`Self::end_region`] pairing.
	fn region(&mut self, write_label: impl FnOnce(&mut DebugLabelWriter) -> std::fmt::Result, f: impl FnOnce(&mut Self)) {
		self.start_region(write_label);
		f(self);
		self.end_region();
	}

	/// Starts `counter` once per frame (measure whole passes; validates rules even when [`crate::device::Features::counters`] is off).
	fn start_counter(&mut self, counter: CounterHandle);

	/// Ends `counter` for this frame (no-op without [`crate::device::Features::counters`]).
	fn end_counter(&mut self, counter: CounterHandle);

	/// Brackets `f` in [`Self::start_counter`]/[`Self::end_counter`]; read via [`crate::context::Context::counter_duration`] after completion.
	fn counter(&mut self, counter: CounterHandle, f: impl FnOnce(&mut Self)) {
		self.start_counter(counter);
		f(self);
		self.end_counter(counter);
	}
}

/// The `RasterizationRenderPassMode` trait provides commands valid inside an active raster render pass.
pub trait RasterizationRenderPassMode<'p>: CommonCommandBufferMode {
	/// Binds a raster pipeline for subsequent draw commands in the render pass.
	fn bind_raster_pipeline(&mut self, pipeline_handle: PipelineHandle) -> &mut impl BoundRasterizationPipelineMode<'p>;

	/// Binds a screen pipeline, which shades the pass's pixels without geometry. Raster and screen draws mix in one pass.
	///
	/// Panics if `pipeline_handle` isn't from [`crate::ContextCreate::create_screen_pipeline`]. Next, record
	/// [`BoundScreenPipelineMode::draw_screen`].
	fn bind_screen_pipeline(&mut self, pipeline_handle: PipelineHandle) -> &mut impl BoundScreenPipelineMode<'p>;

	/// Binds a tile pipeline inside an open [`CommandBufferRecording::tiled_render_pass`] for on-chip attachment access; panics without tile support.
	#[allow(unreachable_code, unused_variables)]
	fn bind_tile_pipeline(
		&mut self,
		pipeline_handle: PipelineHandle,
	) -> &mut (impl BoundPassPipelineLayoutMode<'p> + RasterizationRenderPassMode<'p>) {
		crate::resources::pipelines::tile::unsupported(std::any::type_name::<Self>());
		self.bind_raster_pipeline(pipeline_handle)
	}

	/// Dispatches the bound tile pipeline across the open pass without ending it, making imageblock writes visible to later draws; panics without tile support.
	fn dispatch_tile_threads(&mut self) {
		crate::resources::pipelines::tile::unsupported(std::any::type_name::<Self>());
	}

	/// Binds vertex buffers declared on this pass's [`RenderPassBuilder`] for subsequent draw commands.
	fn bind_vertex_buffers(&mut self, buffers: &[PassVertexBuffer<'p>]);

	/// Binds the index buffer declared on this pass's [`RenderPassBuilder`] for subsequent indexed draw commands.
	fn bind_index_buffer(&mut self, buffer: PassIndexBuffer<'p>);

	/// Clamps draws to a pixel rectangle (clamped to the render area for stale extents; reset by `render_pass`).
	fn set_scissor(&mut self, origin: [u32; 2], extent: Extent);

	/// Transitions pass color `attachments` (needing [`crate::Uses::InputAttachment`]) for same-pixel reads by subsequent pipelines marking them [`crate::resources::pipelines::raster::AttachmentDescriptor::unwritten`].
	fn read_attachments(&mut self, attachments: &[u8]);

	/// Ends a render pass on the GPU.
	fn end_render_pass(&mut self);
}

/// The `BoundPipelineLayoutMode` trait provides resource binding for a pipeline bound outside a render pass.
pub trait BoundPipelineLayoutMode: CommonCommandBufferMode {
	/// Replaces bound descriptor sets matched by layout identity (order-independent, extras ignored); dispatches panic if a declared layout is missing.
	fn bind_descriptor_sets(&mut self, sets: &[DescriptorSetHandle]) -> &mut Self;

	/// Writes plain data without padding to the push-constant register.
	fn write_push_constant<T: Pod>(&mut self, offset: u32, data: T);
}

/// The `BoundPassPipelineLayoutMode` trait provides resource binding for a pipeline bound inside an active render pass.
pub trait BoundPassPipelineLayoutMode<'p>: CommonCommandBufferMode {
	/// Replaces bound descriptor sets declared on this pass's [`RenderPassBuilder`], matched by layout identity.
	fn bind_descriptor_sets(&mut self, sets: &[PassDescriptorSet<'p>]) -> &mut Self;

	/// Writes plain data without padding to the push-constant register.
	fn write_push_constant<T: Pod>(&mut self, offset: u32, data: T);
}

/// The `BoundRasterizationPipelineMode` trait provides draw commands for a bound raster pipeline.
pub trait BoundRasterizationPipelineMode<'p>: BoundPassPipelineLayoutMode<'p> + RasterizationRenderPassMode<'p> {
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

	/// Dispatches mesh workgroups using GPU-written `[x, y, z]` counts at `entry_index` from an indirect buffer declared on this pass.
	fn dispatch_meshes_indirect<const N: usize>(
		&mut self,
		buffer: PassIndirectBuffer<'p, [u32; 3], N>,
		entry_index: usize,
	);

	/// Records a non-indexed draw using GPU-written `[vertex_count, instance_count, first_vertex, first_instance]` at `entry_index` from an indirect buffer declared on this pass.
	fn draw_indirect<const N: usize>(&mut self, buffer: PassIndirectBuffer<'p, [u32; 4], N>, entry_index: usize);
}

/// The `BoundScreenPipelineMode` trait provides the draw command for a bound screen pipeline.
pub trait BoundScreenPipelineMode<'p>: BoundPassPipelineLayoutMode<'p> + RasterizationRenderPassMode<'p> {
	/// Runs the pipeline's shader once for each pixel the scissor keeps and the depth test passes.
	///
	/// The draw's depth is the far plane, a reversed depth of `0.0`.
	fn draw_screen(&mut self);
}

/// The `BoundComputePipelineMode` trait provides dispatch commands for a bound compute pipeline.
pub trait BoundComputePipelineMode: BoundPipelineLayoutMode + ComputeRecording {
	/// Dispatches compute workgroups.
	fn dispatch(&mut self, dispatch: DispatchExtent);

	/// Dispatches compute workgroups using parameters stored in a buffer.
	fn indirect_dispatch<const N: usize>(&mut self, buffer: BufferHandle<[[u32; 3]; N]>, entry_index: usize);
}

/// Runs the tile pipeline of a pass started by [`CommandBufferRecording::start_tile_pass`].
pub trait BoundTilePipelineMode: BoundPipelineLayoutMode + CommandBufferRecording {
	/// Runs the tile function across every tile and ends the pass, making output writes visible to later commands.
	fn dispatch_tiles(&mut self) {
		crate::resources::pipelines::tile::unsupported(std::any::type_name::<Self>());
	}
}

/// The `BoundRayTracingPipelineMode` trait launches the ray generation shader of a bound ray tracing pipeline.
pub trait BoundRayTracingPipelineMode: BoundPipelineLayoutMode + ComputeRecording {
	/// Traces rays over `extent` (no-op if any dimension is zero) using `table` written for the bound pipeline via [`crate::context::ContextCreate::write_shader_binding_table`].
	fn trace_rays(&mut self, table: ShaderBindingTableHandle, extent: Extent);
}
