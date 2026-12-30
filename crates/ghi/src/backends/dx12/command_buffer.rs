use smallvec::SmallVec;
use utils::Extent;

use crate::{
	AttachmentInformation, BaseBufferHandle, BaseImageHandle, BufferCopyDescriptor, BufferDescriptor, BufferHandle,
	BufferImageCopyDescriptor, ClearValue, DescriptorSetHandle, DispatchExtent, ImageOrSwapchain, Layouts,
	PipelineHandle, PipelineLayoutHandle, SynchronizerHandle, TextureCopyHandle,
	resources::pipelines::raster::PrimitiveTopology,
	submission::command_buffer::{
		BoundComputePipelineMode, BoundPassPipelineLayoutMode, BoundPipelineLayoutMode, BoundRasterizationPipelineMode,
		BoundRayTracingPipelineMode, BoundScreenPipelineMode, CommonCommandBufferMode, PassDescriptorSet, PassIndexBuffer,
		PassIndirectBuffer, PassVertexBuffer, RasterizationRenderPassMode, RenderPassInputs,
	},
};

use super::context::SetCopyKey;

/// The `ComputeCommandBufferRecording` type alias exposes DX12 compute recordings under the shared cross-backend name.
pub type ComputeCommandBufferRecording<'a> = CommandBufferRecording<'a>;

impl<'a> CommandBufferRecording<'a> {
	/// Borrows this graphics recording as a compute-only recording so compute stages can fold onto the graphics queue
	/// without creating a separate command buffer.
	pub fn as_compute_mut(&mut self) -> &mut ComputeCommandBufferRecording<'a> {
		self
	}
}

pub struct CommandBufferRecording<'a> {
	device: &'a mut super::Context,
	command_buffer: crate::CommandBufferHandle,
	frame_key: Option<crate::FrameKey>,
	/// Monotonic frame epoch for frame recordings, or `None` for out-of-frame workloads.
	frame_epoch: Option<u64>,
	bound_pipeline_layout: Option<PipelineLayoutHandle>,
	bound_pipeline: Option<PipelineHandle>,
	/// Cached native graphics/compute root signature pointers to avoid redundant `Set*RootSignature` calls.
	bound_graphics_root_signature: Option<usize>,
	bound_compute_root_signature: Option<usize>,
	/// Cached primitive topology to avoid redundant `IASetPrimitiveTopology` calls.
	bound_topology: Option<PrimitiveTopology>,
	/// Cached graphics/compute root-constant set bases `(root_parameter, dword_count, bases)` to skip redundant writes.
	bound_graphics_bases: SmallVec<[(u32, u32, [u32; 32]); 3]>,
	bound_compute_bases: SmallVec<[(u32, u32, [u32; 32]); 3]>,
	/// Whether the context's shader-visible descriptor heaps have been bound to this command list.
	shader_visible_heaps_bound: bool,
	bound_descriptor_sets: SmallVec<[DescriptorSetHandle; 8]>,
	descriptor_tables_dirty: bool,
	/// Set when recorded GPU work may have written or moved the state of a resource the bound sets hold, so the next
	/// compute or ray-tracing command transitions them again.
	descriptor_states_stale: bool,
	/// Whether a raster render pass is open; declared pass resources are transitioned upfront before rendering begins.
	in_render_pass: bool,
	/// Descriptor sets declared on the open render pass's [`RenderPassInputs`] and already transitioned upfront.
	pass_sets: SmallVec<[DescriptorSetHandle; 8]>,
	/// Active attachments `(image, native_resource_key, read_only)` of the open render pass. An attachment read moves
	/// named color attachments out once they transition to shader resources.
	active_attachments: SmallVec<[(BaseImageHandle, usize, bool); 8]>,
	/// The open render pass's attachments, in the pass's order, which attachment reads name by index and rebind.
	pass_attachments: SmallVec<[AttachmentInformation; 8]>,
	/// The attachments of the open render pass that attachment reads named, one bit per index in the pass. They stay
	/// shader resources with null render-target views in their slots until the pass ends.
	read_attachments: u32,
	active_extent: Option<Extent>,
	queued_for_submission: bool,
	/// The first counter slot this recording may write, so finishing resolves only the slots it wrote.
	counter_slots_start: u32,
	/// The first statistics slot this recording opens, so it resolves the ones it wrote.
	statistics_slots_start: u32,
}

impl Drop for CommandBufferRecording<'_> {
	fn drop(&mut self) {
		if !self.queued_for_submission {
			self.device.discard_command_buffer_recording(self.command_buffer);
		}
	}
}

impl<'a> CommandBufferRecording<'a> {
	pub(crate) fn new(
		device: &'a mut super::Context,
		command_buffer: crate::CommandBufferHandle,
		frame_key: Option<crate::FrameKey>,
	) -> Self {
		let frame_epoch = frame_key.map(|_| device.current_frame_epoch());
		let counter_slots_start = frame_key.map_or(0, |frame_key| device.counter_written_slots(frame_key.sequence_index).end);
		let statistics_slots_start =
			frame_key.map_or(0, |frame_key| device.statistics_written_slots(frame_key.sequence_index).end);
		Self {
			device,
			command_buffer,
			frame_key,
			frame_epoch,
			bound_pipeline_layout: None,
			bound_pipeline: None,
			bound_graphics_root_signature: None,
			bound_compute_root_signature: None,
			bound_topology: None,
			bound_graphics_bases: SmallVec::new(),
			bound_compute_bases: SmallVec::new(),
			shader_visible_heaps_bound: false,
			bound_descriptor_sets: SmallVec::new(),
			descriptor_tables_dirty: false,
			descriptor_states_stale: false,
			in_render_pass: false,
			pass_sets: SmallVec::new(),
			active_attachments: SmallVec::new(),
			pass_attachments: SmallVec::new(),
			read_attachments: 0,
			active_extent: None,
			queued_for_submission: false,
			counter_slots_start,
			statistics_slots_start,
		}
	}

	/// Submits a workload's recording with `synchronizer`, for [`crate::context::Context::record`], which waits for it.
	pub(crate) fn submit_workload(self, synchronizer: SynchronizerHandle) {
		// Unwind cleanup stays armed until submission moves the recording into the native queue.
		self.device.finish_command_buffer_recording(self.command_buffer);
		self.device.submit_command_buffer(self.command_buffer, synchronizer);
	}

	/// Returns the bound pipeline, which every shader command and binding needs.
	fn pipeline(&self) -> PipelineHandle {
		self.bound_pipeline
			.expect("No pipeline is bound. The most likely cause is that a shader command or binding came before bind_*_pipeline. Bind a pipeline first.")
	}

	fn sequence_index(&self) -> u8 {
		self.frame_key.map(|frame_key| frame_key.sequence_index).unwrap_or(0)
	}

	fn copy_key(&self) -> SetCopyKey {
		match (self.frame_key, self.frame_epoch) {
			(Some(frame_key), Some(epoch)) => SetCopyKey::Frame {
				sequence: frame_key.sequence_index,
				epoch,
			},
			_ => SetCopyKey::Recording,
		}
	}

	/// Binds the context's shader-visible descriptor heaps once per recording, lazily on first descriptor or UAV clear use.
	fn ensure_shader_visible_heaps_bound(&mut self) {
		if self.shader_visible_heaps_bound {
			return;
		}
		self.device.bind_shader_visible_heaps(self.command_buffer);
		self.shader_visible_heaps_bound = true;
	}

	/// Binds descriptor-set root constants (and transitions resources if outside a render pass or undeclared) when dirty.
	fn ensure_descriptor_bindings(&mut self, transition_resources: bool) {
		let pipeline = self.pipeline();
		if self.descriptor_tables_dirty {
			let copy_key = self.copy_key();
			let need_transitions = transition_resources
				&& !self.bound_descriptor_sets.is_empty()
				&& (!self.in_render_pass
					|| self
						.bound_descriptor_sets
						.iter()
						.any(|set| !self.pass_sets.contains(set)));
			if need_transitions {
				self.device.flush_pending_descriptor_texture_syncs(
					self.command_buffer,
					pipeline,
					&self.bound_descriptor_sets,
					copy_key,
				);
			}
			let compute_root = matches!(
				self.device.pipelines[pipeline.index() as usize].kind,
				super::factory::PipelineKind::Compute | super::factory::PipelineKind::RayTracing
			);
			let cached_bases = if compute_root {
				&mut self.bound_compute_bases
			} else {
				&mut self.bound_graphics_bases
			};
			self.device.bind_descriptor_sets_native(
				self.command_buffer,
				pipeline,
				&self.bound_descriptor_sets,
				copy_key,
				&self.active_attachments,
				cached_bases,
			);
			self.descriptor_tables_dirty = false;
			if need_transitions || self.in_render_pass {
				self.descriptor_states_stale = false;
			}
			return;
		}
		if transition_resources && self.descriptor_states_stale && !self.bound_descriptor_sets.is_empty() {
			if !self.in_render_pass
				|| self
					.bound_descriptor_sets
					.iter()
					.any(|set| !self.pass_sets.contains(set))
			{
				self.device.flush_pending_descriptor_texture_syncs(
					self.command_buffer,
					pipeline,
					&self.bound_descriptor_sets,
					self.copy_key(),
				);
			}
			self.descriptor_states_stale = false;
		}
	}

	/// Readies the bound sets for a draw inside an active render pass (no per-draw barriers for declared pass sets).
	fn prepare_pass_draw(&mut self) {
		self.ensure_descriptor_bindings(true);
	}

	/// Readies the bound sets for a compute or ray-tracing command outside a render pass.
	fn prepare_shader_work(&mut self) {
		self.ensure_descriptor_bindings(true);
	}

	/// Binds a pipeline's native state (deduplicating root signature, PSO, and topology) and defers descriptor root
	/// constant updates until the next draw or dispatch.
	fn bind_pipeline(&mut self, pipeline_handle: PipelineHandle) -> &mut Self {
		// Every root signature enables direct descriptor-heap indexing, so bind shader-visible heaps once before the
		// first root signature or draw/dispatch in this recording.
		self.ensure_shader_visible_heaps_bound();
		let same_pipeline = self.bound_pipeline == Some(pipeline_handle);
		self.bound_pipeline = Some(pipeline_handle);
		self.bound_pipeline_layout = Some(self.device.pipelines[pipeline_handle.index() as usize].layout);
		let root_sig_changed = self.device.bind_pipeline_native_state(
			self.command_buffer,
			pipeline_handle,
			same_pipeline,
			&mut self.bound_graphics_root_signature,
			&mut self.bound_compute_root_signature,
			&mut self.bound_topology,
		);
		if root_sig_changed {
			if matches!(
				self.device.pipelines[pipeline_handle.index() as usize].kind,
				super::factory::PipelineKind::Compute | super::factory::PipelineKind::RayTracing
			) {
				self.bound_compute_bases.clear();
			} else {
				self.bound_graphics_bases.clear();
			}
		}
		if !same_pipeline || root_sig_changed {
			self.descriptor_tables_dirty = true;
			if !self.in_render_pass {
				self.descriptor_states_stale = true;
			}
		}
		self
	}

	/// Validates an image as a transfer source and records its readback from one frame sequence.
	fn transfer_image(
		&mut self,
		handle: BaseImageHandle,
		sequence_index: u8,
	) -> Result<TextureCopyHandle, crate::TextureTransferError> {
		self.descriptor_states_stale = true;
		self.device
			.record_image_readback_for_copy(self.command_buffer, crate::ImageHandle(handle), sequence_index)
	}

	pub(crate) fn record_present_preparation(&mut self, present_keys: &[crate::PresentKey]) {
		self.device.record_present_preparation(self.command_buffer, present_keys);
	}

	/// Opens a DX12 raster render pass, transitioning attachments and all declared pass inputs in one barrier batch.
	fn open_render_pass(&mut self, inputs: RenderPassInputs<'_>) -> &mut Self {
		let extent = inputs.extent;
		let attachments = inputs.attachments;
		AttachmentInformation::render_pass_layer_count(attachments);
		// Integer render-target clears use `ClearUnorderedAccessViewUint`, which requires shader-visible heaps bound.
		if attachments
			.iter()
			.any(|attachment| matches!(attachment.load, crate::LoadOp::Clear(crate::ClearValue::Integer(..))))
		{
			self.ensure_shader_visible_heaps_bound();
		}
		let sequence_index = self.sequence_index();
		let copy_key = self.copy_key();

		let mut seen_images = SmallVec::<[BaseImageHandle; 8]>::new();
		for attachment in attachments {
			let ImageOrSwapchain::Image(image) = attachment.target else {
				continue;
			};
			assert!(
				!seen_images.contains(&image),
				"Incompatible DX12 attachment aliases. The most likely cause is that one whole image was bound more than once as a writable render-pass attachment. See https://microsoft.github.io/DirectX-Specs/d3d/D3D12EnhancedBarriers.html#single-queue-simultaneous-access."
			);
			seen_images.push(image);
		}

		// Integer color clears use ClearUnorderedAccessViewUint, which requires shader-visible heaps to be bound first.
		if attachments.iter().any(|attachment| {
			matches!(attachment.load, crate::LoadOp::Clear(ClearValue::Integer(..)))
				&& self.device.attachment_format(attachment) == crate::Formats::U32
		}) {
			self.ensure_shader_visible_heaps_bound();
		}

		let active_attachments = self.device.bind_render_targets_native(
			self.command_buffer,
			extent,
			attachments,
			inputs.sets,
			inputs.vertex_buffers,
			inputs.index_buffers,
			inputs.indirect_buffers,
			sequence_index,
			copy_key,
		);
		self.device.set_render_area_native(self.command_buffer, extent);

		self.active_attachments = active_attachments;
		self.pass_attachments.clear();
		self.pass_attachments.extend_from_slice(attachments);
		self.pass_sets.clear();
		self.pass_sets.extend_from_slice(inputs.sets);
		self.read_attachments = 0;
		self.active_extent = Some(extent);
		self.in_render_pass = true;
		self.descriptor_states_stale = false;
		// Validate any raster pipeline left bound from earlier if its sets were already bound.
		if let Some(pipeline) = self.bound_pipeline.filter(|&pipeline| {
			!self.bound_descriptor_sets.is_empty()
				&& !self.descriptor_tables_dirty
				&& self.device.pipelines[pipeline.index() as usize].kind == super::factory::PipelineKind::Raster
		}) {
			let resolved = self.device.resolve_bound_sets(pipeline, &self.bound_descriptor_sets);
			self.device.validate_descriptor_binding_contract(
				pipeline,
				&resolved,
				copy_key.index(),
				&self.active_attachments,
			);
		}

		self
	}

	/// Transfers readback ownership to the queue path that will submit this command buffer.
	pub(crate) fn finish_for_submission(&mut self) {
		if let Some(frame_key) = self.frame_key {
			// Timestamps live in an opaque heap until resolved, so the list copies the slots it wrote out last.
			let slots = self.counter_slots_start..self.device.counter_written_slots(frame_key.sequence_index).end;
			self.device.resolve_counter_slots(self.command_buffer, slots);
			let slots = self.statistics_slots_start..self.device.statistics_written_slots(frame_key.sequence_index).end;
			self.device.resolve_statistics_slots(self.command_buffer, slots);
		}
		self.device.finish_command_buffer_recording(self.command_buffer);
		self.queued_for_submission = true;
	}
}

impl crate::submission::command_buffer::TransferRecording for CommandBufferRecording<'_> {
	fn frame_key(&self) -> crate::FrameKey {
		self.frame_key.expect(
			"Command buffer recording has no frame key. The most likely cause is that it was created from a command buffer instead of a frame.",
		)
	}

	fn discard_images(&mut self, images: &[BaseImageHandle]) {
		let sequence_index = self.sequence_index();
		for &image in images {
			self.device.initialize_image_contents(image, sequence_index);
		}
	}

	fn clear_images(&mut self, textures: &[(BaseImageHandle, ClearValue)]) {
		if !textures.is_empty() {
			self.ensure_shader_visible_heaps_bound();
		}
		self.device
			.clear_images(self.command_buffer, textures, self.sequence_index());
		self.descriptor_states_stale = true;
	}

	fn clear_buffers(&mut self, buffer_handles: &[BaseBufferHandle]) {
		if !buffer_handles.is_empty() {
			self.ensure_shader_visible_heaps_bound();
		}
		self.device
			.clear_buffers(self.command_buffer, buffer_handles, self.sequence_index());
		self.descriptor_states_stale = true;
	}

	fn copy_buffers(&mut self, copies: &[BufferCopyDescriptor]) {
		self.device.copy_buffers(self.command_buffer, copies, self.sequence_index());
		self.descriptor_states_stale = true;
	}

	fn copy_buffer_to_images(&mut self, copies: &[BufferImageCopyDescriptor]) {
		self.device
			.copy_buffer_to_images(self.command_buffer, copies, self.sequence_index());
		self.descriptor_states_stale = true;
	}
}

impl crate::submission::command_buffer::ComputeRecording for CommandBufferRecording<'_> {
	fn unordered(&mut self, f: impl FnOnce(&mut Self)) {
		self.device.unordered_group = Some(SmallVec::new());
		f(self);
		self.device.unordered_group = None;
	}

	fn build_top_level_acceleration_structure(
		&mut self,
		structure: crate::TopLevelAccelerationStructureHandle,
		instances: &[crate::resources::rt::Instance],
	) {
		let frame_key = self.frame_key.unwrap_or_else(|| crate::resources::rt::outside_frame("DX12"));
		self.device
			.record_top_level_build(self.command_buffer, frame_key, structure, instances);
	}

	fn build_bottom_level_acceleration_structures(&mut self, structures: &[crate::BottomLevelAccelerationStructureHandle]) {
		let frame_sequence = self.frame_key.map(|frame_key| frame_key.sequence_index);
		self.device
			.record_bottom_level_builds(self.command_buffer, frame_sequence, self.sequence_index(), structures);
	}
}

impl<'a> crate::submission::command_buffer::CommandBufferRecording for CommandBufferRecording<'a> {
	fn begin_render_pass<'p>(
		&'p mut self,
		inputs: RenderPassInputs<'_>,
	) -> &'p mut (impl RasterizationRenderPassMode<'p> + use<'a, 'p>) {
		self.open_render_pass(inputs)
	}

	fn transfer_texture(&mut self, source: ImageOrSwapchain) -> Result<TextureCopyHandle, crate::TextureTransferError> {
		let sequence_index = self.sequence_index();
		let handle = match source {
			ImageOrSwapchain::Image(handle) => handle,
			// A swapchain's frames render through its proxy image, which presentation copies into the backbuffer.
			ImageOrSwapchain::Swapchain(swapchain) => self
				.device
				.get_swapchain_image(swapchain, crate::Uses::TransferSource)
				.0
				.into(),
		};
		self.transfer_image(handle, sequence_index)
	}

	fn transfer_texture_with_frame(
		&mut self,
		image: BaseImageHandle,
		frame_offset: i32,
	) -> Result<TextureCopyHandle, crate::TextureTransferError> {
		crate::resources::descriptors::assert_frame_offset(self.device.image_copy_count(image), frame_offset);
		// Descriptor writes select other frames' copies the same way, so both paths agree on which copy is "previous".
		let sequence_index = self.device.frame_index_with_offset(self.sequence_index(), frame_offset);
		self.transfer_image(image, sequence_index)
	}

	fn blit_image(
		&mut self,
		source_image: BaseImageHandle,
		_source_layout: Layouts,
		destination_image: BaseImageHandle,
		_destination_layout: Layouts,
	) {
		self.device
			.record_image_copy(self.command_buffer, source_image, destination_image, self.sequence_index());
		self.descriptor_states_stale = true;
	}
}

impl CommonCommandBufferMode for CommandBufferRecording<'_> {
	fn bind_compute_pipeline(&mut self, pipeline_handle: PipelineHandle) -> &mut impl BoundComputePipelineMode {
		self.bind_pipeline(pipeline_handle)
	}

	fn bind_ray_tracing_pipeline(&mut self, pipeline_handle: PipelineHandle) -> &mut impl BoundRayTracingPipelineMode {
		self.bind_pipeline(pipeline_handle)
	}

	fn start_region(&mut self, _write_label: impl FnOnce(&mut crate::submission::command_buffer::DebugLabelWriter) -> std::fmt::Result) {
		let mut label = crate::submission::command_buffer::DebugLabelWriter::new();
		_write_label(&mut label).expect("Invalid debug label. The label closure most likely failed while formatting.");
		self.device.begin_debug_region(self.command_buffer, label.as_str());
	}

	fn end_region(&mut self) {
		self.device.end_debug_region(self.command_buffer);
	}

	fn start_counter(&mut self, counter: crate::CounterHandle) {
		let sequence_index = crate::submission::counters::frame_sequence(self.frame_key);
		self.device.record_counter(self.command_buffer, sequence_index, counter, true);
	}

	fn end_counter(&mut self, counter: crate::CounterHandle) {
		let sequence_index = crate::submission::counters::frame_sequence(self.frame_key);
		self.device
			.record_counter(self.command_buffer, sequence_index, counter, false);
	}
}

impl<'p> RasterizationRenderPassMode<'p> for CommandBufferRecording<'_> {
	fn bind_raster_pipeline(&mut self, pipeline_handle: PipelineHandle) -> &mut impl BoundRasterizationPipelineMode<'p> {
		self.bind_pipeline(pipeline_handle)
	}

	fn bind_screen_pipeline(&mut self, pipeline_handle: PipelineHandle) -> &mut impl BoundScreenPipelineMode<'p> {
		if !self.device.pipelines[pipeline_handle.index() as usize].screen {
			crate::resources::pipelines::screen::not_a_screen_pipeline(pipeline_handle);
		}
		self.bind_pipeline(pipeline_handle)
	}

	fn bind_vertex_buffers(&mut self, buffers: &[PassVertexBuffer<'p>]) {
		let descriptors: SmallVec<[BufferDescriptor; 8]> = buffers.iter().map(|buffer| buffer.descriptor).collect();
		self.device.bind_vertex_buffers_native(
			self.command_buffer,
			&descriptors,
			self.sequence_index(),
			!self.in_render_pass,
		);
	}

	fn bind_index_buffer(&mut self, buffer: PassIndexBuffer<'p>) {
		self.device.bind_index_buffer_native(
			self.command_buffer,
			&buffer.descriptor,
			self.sequence_index(),
			!self.in_render_pass,
		);
	}

	fn set_scissor(&mut self, origin: [u32; 2], extent: Extent) {
		let active = self
			.active_extent
			.expect("No active render pass. The most likely cause is that set_scissor was called outside render_pass.");
		let (origin, extent) = crate::clamp_scissor(origin, extent, active);
		self.device.set_scissor_native(self.command_buffer, origin, extent);
	}

	fn read_attachments(&mut self, attachments: &[u8]) {
		for &index in attachments {
			let attachment = self.pass_attachments.get(index as usize).expect(
				"Invalid DX12 attachment read. The most likely cause is an attachment index past the render pass's attachments. Name attachments by their index in render_pass.",
			);
			let ImageOrSwapchain::Image(image) = attachment.target else {
				panic!(
					"Invalid DX12 attachment read. The most likely cause is a read of a swapchain attachment, which has no input attachment use. Render into an image created with Uses::InputAttachment and read that."
				);
			};
			self.read_attachments |= 1 << index;
			// The image stops being a render target, so the sets the following draws bind may hold it.
			self.active_attachments.retain(|(attachment, _, _)| *attachment != image);
		}
		self.device.read_attachments_native(
			self.command_buffer,
			&self.pass_attachments,
			self.read_attachments,
			self.sequence_index(),
		);
		// `read_attachments_native` already transitioned the named attachments directly to `shader_resource(ALL_SHADING)`.
	}

	fn end_render_pass(&mut self) {
		self.device.end_render_pass_native(self.command_buffer);
		self.active_attachments.clear();
		self.pass_attachments.clear();
		self.pass_sets.clear();
		self.read_attachments = 0;
		self.active_extent = None;
		self.in_render_pass = false;
		// The pass left its attachments as render targets, which a set may hold for the next shader command.
		self.descriptor_states_stale = true;
	}
}

impl BoundPipelineLayoutMode for CommandBufferRecording<'_> {
	fn bind_descriptor_sets(&mut self, sets: &[DescriptorSetHandle]) -> &mut Self {
		let _ = self.pipeline();
		// Binding replaces every bound set; rebinding identical sets keeps their root constants and defers updates until draw/dispatch.
		if self.bound_descriptor_sets.as_slice() != sets {
			self.bound_descriptor_sets.clear();
			self.bound_descriptor_sets.extend_from_slice(sets);
			self.descriptor_tables_dirty = true;
		}
		if !self.in_render_pass {
			self.descriptor_states_stale = true;
		}
		self
	}

	fn write_push_constant<T: crate::Pod>(&mut self, offset: u32, data: T) {
		let pipeline = self.pipeline();
		self.device
			.write_push_constants_native(self.command_buffer, pipeline, offset, bytemuck::bytes_of(&data));
	}
}

impl<'p> BoundPassPipelineLayoutMode<'p> for CommandBufferRecording<'_> {
	fn bind_descriptor_sets(&mut self, sets: &[PassDescriptorSet<'p>]) -> &mut Self {
		let handles: SmallVec<[DescriptorSetHandle; 8]> = sets.iter().map(|set| set.handle).collect();
		BoundPipelineLayoutMode::bind_descriptor_sets(self, &handles)
	}

	fn write_push_constant<T: crate::Pod>(&mut self, offset: u32, data: T) {
		BoundPipelineLayoutMode::write_push_constant(self, offset, data);
	}
}

impl<'p> BoundScreenPipelineMode<'p> for CommandBufferRecording<'_> {
	fn draw_screen(&mut self) {
		self.draw(crate::resources::pipelines::screen::VERTEX_COUNT, 1, 0, 0);
	}
}

impl<'p> BoundRasterizationPipelineMode<'p> for CommandBufferRecording<'_> {
	fn draw(&mut self, vertex_count: u32, instance_count: u32, first_vertex: u32, first_instance: u32) {
		self.prepare_pass_draw();
		self.device.draw_native(
			self.command_buffer,
			vertex_count,
			instance_count,
			first_vertex,
			first_instance,
		);
	}

	fn draw_indexed(
		&mut self,
		index_count: u32,
		instance_count: u32,
		first_index: u32,
		vertex_offset: i32,
		first_instance: u32,
	) {
		self.prepare_pass_draw();
		self.device.draw_indexed_native(
			self.command_buffer,
			index_count,
			instance_count,
			first_index,
			vertex_offset,
			first_instance,
		);
	}

	fn dispatch_meshes(&mut self, x: u32, y: u32, z: u32) {
		self.prepare_pass_draw();
		self.device
			.dispatch_meshes_native(self.command_buffer, self.pipeline(), x, y, z);
	}

	fn dispatch_meshes_indirect<const N: usize>(
		&mut self,
		buffer: PassIndirectBuffer<'p, [u32; 3], N>,
		entry_index: usize,
	) {
		self.prepare_pass_draw();
		self.device.dispatch_meshes_indirect_native::<N>(
			self.command_buffer,
			self.pipeline(),
			buffer.handle.into(),
			entry_index,
			self.sequence_index(),
			!self.in_render_pass,
		);
	}

	fn draw_indirect<const N: usize>(&mut self, buffer: PassIndirectBuffer<'p, [u32; 4], N>, entry_index: usize) {
		self.prepare_pass_draw();
		self.device.draw_indirect_native::<N>(
			self.command_buffer,
			buffer.handle.into(),
			entry_index,
			self.sequence_index(),
			!self.in_render_pass,
		);
	}
}

impl BoundComputePipelineMode for CommandBufferRecording<'_> {
	fn dispatch(&mut self, dispatch: DispatchExtent) {
		self.prepare_shader_work();
		self.device.dispatch_compute_native(self.command_buffer, dispatch);
		self.descriptor_states_stale = true;
	}

	fn indirect_dispatch<const N: usize>(&mut self, buffer: BufferHandle<[[u32; 3]; N]>, entry_index: usize) {
		self.prepare_shader_work();
		self.device.dispatch_compute_indirect_native::<N>(
			self.command_buffer,
			buffer.into(),
			entry_index,
			self.sequence_index(),
		);
		self.descriptor_states_stale = true;
	}
}

impl BoundRayTracingPipelineMode for CommandBufferRecording<'_> {
	fn trace_rays(&mut self, table: crate::ShaderBindingTableHandle, extent: Extent) {
		self.prepare_shader_work();
		self.device
			.trace_rays_native(self.command_buffer, self.bound_pipeline, table, extent);
		self.descriptor_states_stale = true;
	}
}

impl crate::submission::command_buffer::BoundTilePipelineMode for CommandBufferRecording<'_> {}
