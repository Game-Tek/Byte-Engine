//! Native raster, compute, indirect, and ray-tracing command encoding.

use crate::DataTypes;
use crate::backends::dx12::ray_tracing::{MAX_TRACE_INVOCATIONS, RayTracingState};

use super::*;

impl Context {
	/// Binds native DX12 vertex buffer views for raster input assembly.
	pub(crate) fn bind_vertex_buffers_native(
		&mut self,
		command_buffer_handle: CommandBufferHandle,
		buffer_descriptors: &[BufferDescriptor],
		sequence_index: u8,
		transition: bool,
	) {
		let mut views = SmallVec::<[D3D12_VERTEX_BUFFER_VIEW; 8]>::new();
		let mut barriers = EnhancedBarrierBatch::default();
		for buffer_descriptor in buffer_descriptors {
			let Some(resource) = self.buffer_resource_for_sequence(buffer_descriptor.buffer, sequence_index) else {
				continue;
			};
			let buffer = self.buffer(buffer_descriptor.buffer);
			assert!(
				buffer_descriptor.offset <= buffer.size,
				"DX12 vertex buffer offset exceeds the buffer. The most likely cause is that BufferDescriptor::offset was built from stale mesh metadata. offset={}, buffer_size={}",
				buffer_descriptor.offset,
				buffer.size,
			);
			let remaining = buffer.size - buffer_descriptor.offset;
			let size_in_bytes = u32::try_from(remaining).expect(
				"DX12 vertex buffer view exceeds four GiB. The most likely cause is that one buffer view spans more bytes than D3D12_VERTEX_BUFFER_VIEW can represent.",
			);
			let buffer_location = unsafe { resource.GetGPUVirtualAddress() }
				.checked_add(buffer_descriptor.offset as u64)
				.expect(
					"DX12 vertex buffer address overflowed. The most likely cause is an invalid native resource address or offset.",
				);
			if transition {
				self.transition_tracked_buffer_into(&resource, BufferBarrierState::VERTEX_BUFFER, false, &mut barriers);
			}
			views.push(D3D12_VERTEX_BUFFER_VIEW {
				BufferLocation: buffer_location,
				SizeInBytes: size_in_bytes,
				StrideInBytes: 0,
			});
		}

		if views.is_empty() {
			return;
		}
		// The bound raster pipeline gives the strides; a pipeline bound later fills them in.
		let command_buffer = &mut self.command_buffers[command_buffer_handle.index() as usize];
		for (slot, view) in views.iter_mut().enumerate() {
			view.StrideInBytes = command_buffer.vertex_strides.get(slot).copied().unwrap_or(0);
		}
		command_buffer.vertex_buffer_views.clear();
		command_buffer.vertex_buffer_views.extend_from_slice(&views);
		if !barriers.is_empty() {
			barriers.submit(&command_buffer.command_list);
		}
		unsafe {
			command_buffer.command_list.IASetVertexBuffers(0, Some(&views));
		}
		command_buffer.recorded_work = true;
	}

	/// Binds a native DX12 index buffer view for raster input assembly.
	pub(crate) fn bind_index_buffer_native(
		&mut self,
		command_buffer_handle: CommandBufferHandle,
		buffer_descriptor: &BufferDescriptor,
		sequence_index: u8,
		transition: bool,
	) {
		let Some(resource) = self.buffer_resource_for_sequence(buffer_descriptor.buffer, sequence_index) else {
			return;
		};
		let buffer = self.buffer(buffer_descriptor.buffer);
		let (format, index_element_size) = match buffer_descriptor.index_type {
			Some(DataTypes::U16) => (DXGI_FORMAT_R16_UINT, std::mem::size_of::<u16>()),
			Some(DataTypes::U32) => (DXGI_FORMAT_R32_UINT, std::mem::size_of::<u32>()),
			Some(_) => panic!(
				"Unsupported index buffer type. The most likely cause is that bind_index_buffer was given a DataTypes value other than U16 or U32."
			),
			None => panic!(
				"Missing index buffer type. The most likely cause is that bind_index_buffer was called with a BufferDescriptor that did not specify index_type(DataTypes::U16) or index_type(DataTypes::U32)."
			),
		};
		assert!(
			buffer_descriptor.offset <= buffer.size,
			"DX12 index buffer offset exceeds the buffer. The most likely cause is that BufferDescriptor::offset was built from stale mesh metadata. offset={}, buffer_size={}",
			buffer_descriptor.offset,
			buffer.size,
		);
		assert!(
			buffer_descriptor.offset.is_multiple_of(index_element_size),
			"DX12 index buffer offset is misaligned. The most likely cause is that BufferDescriptor::offset is not a multiple of the selected index element size.",
		);
		let remaining = buffer.size - buffer_descriptor.offset;
		let size_in_bytes = u32::try_from(remaining).expect(
			"DX12 index buffer view exceeds four GiB. The most likely cause is that one buffer view spans more bytes than D3D12_INDEX_BUFFER_VIEW can represent.",
		);
		let buffer_location = unsafe { resource.GetGPUVirtualAddress() }
			.checked_add(buffer_descriptor.offset as u64)
			.expect(
				"DX12 index buffer address overflowed. The most likely cause is an invalid native resource address or offset.",
			);
		assert!(
			buffer_location.is_multiple_of(index_element_size as u64),
			"DX12 index buffer address is misaligned. The most likely cause is an invalid native buffer allocation or index offset.",
		);
		let view = D3D12_INDEX_BUFFER_VIEW {
			BufferLocation: buffer_location,
			SizeInBytes: size_in_bytes,
			Format: format,
		};

		let mut barriers = EnhancedBarrierBatch::default();
		if transition {
			self.transition_tracked_buffer_into(&resource, BufferBarrierState::INDEX_BUFFER, false, &mut barriers);
		}
		let command_buffer = &mut self.command_buffers[command_buffer_handle.index() as usize];
		if !barriers.is_empty() {
			barriers.submit(&command_buffer.command_list);
		}
		unsafe {
			command_buffer.command_list.IASetIndexBuffer(Some(&view));
		}
		command_buffer.recorded_work = true;
	}

	/// Encodes a native DX12 non-indexed draw command.
	pub(crate) fn draw_native(
		&mut self,
		command_buffer_handle: CommandBufferHandle,
		vertex_count: u32,
		instance_count: u32,
		first_vertex: u32,
		first_instance: u32,
	) {
		let command_buffer = &mut self.command_buffers[command_buffer_handle.index() as usize];
		unsafe {
			command_buffer
				.command_list
				.DrawInstanced(vertex_count, instance_count, first_vertex, first_instance);
		}
		command_buffer.recorded_work = true;
	}

	/// Encodes a native DX12 non-indexed draw whose counts come from one record of a GPU buffer.
	pub(crate) fn draw_indirect_native<const N: usize>(
		&mut self,
		command_buffer_handle: CommandBufferHandle,
		base_buffer_handle: BaseBufferHandle,
		entry_index: usize,
		sequence_index: u8,
		transition: bool,
	) {
		self.execute_indirect_native(
			command_buffer_handle,
			base_buffer_handle,
			sequence_index,
			D3D12_INDIRECT_ARGUMENT_TYPE_DRAW,
			crate::submission::command_buffer::indirect_entry_range::<[u32; 4], N>(entry_index),
			transition,
		);
	}

	/// Encodes a native DX12 indexed draw command.
	pub(crate) fn draw_indexed_native(
		&mut self,
		command_buffer_handle: CommandBufferHandle,
		index_count: u32,
		instance_count: u32,
		first_index: u32,
		vertex_offset: i32,
		first_instance: u32,
	) {
		let command_buffer = &mut self.command_buffers[command_buffer_handle.index() as usize];
		unsafe {
			command_buffer.command_list.DrawIndexedInstanced(
				index_count,
				instance_count,
				first_index,
				vertex_offset,
				first_instance,
			);
		}
		command_buffer.recorded_work = true;
	}

	/// Encodes a native DX12 mesh shader dispatch when a mesh pipeline is bound.
	pub(crate) fn dispatch_meshes_native(
		&mut self,
		command_buffer_handle: CommandBufferHandle,
		pipeline_handle: PipelineHandle,
		x: u32,
		y: u32,
		z: u32,
	) {
		if !self.pipelines[pipeline_handle.index() as usize].has_mesh_shader {
			return;
		}
		// ID3D12GraphicsCommandList7 extends ID3D12GraphicsCommandList6, which declares DispatchMesh.
		let command_buffer = &mut self.command_buffers[command_buffer_handle.index() as usize];
		unsafe {
			command_buffer.command_list.DispatchMesh(x, y, z);
		}
		command_buffer.recorded_work = true;
	}

	/// Encodes a native DX12 mesh shader dispatch whose workgroup counts come from one record of a GPU buffer, when
	/// a mesh pipeline is bound.
	pub(crate) fn dispatch_meshes_indirect_native<const N: usize>(
		&mut self,
		command_buffer_handle: CommandBufferHandle,
		pipeline_handle: PipelineHandle,
		base_buffer_handle: BaseBufferHandle,
		entry_index: usize,
		sequence_index: u8,
		transition: bool,
	) {
		if !self.pipelines[pipeline_handle.index() as usize].has_mesh_shader {
			return;
		}
		self.execute_indirect_native(
			command_buffer_handle,
			base_buffer_handle,
			sequence_index,
			D3D12_INDIRECT_ARGUMENT_TYPE_DISPATCH_MESH,
			crate::submission::command_buffer::indirect_entry_range::<[u32; 3], N>(entry_index),
			transition,
		);
	}

	/// Returns a lazily created RTV or DSV for one attachment layer range from the device's pooled CPU descriptor
	/// arenas. D3D12 copies CPU-only RTV/DSV descriptors during `OMSetRenderTargets`/`Clear*`, and the arena pages
	/// outlive every command list.
	pub(crate) fn retained_attachment_view(
		&mut self,
		resource: &ID3D12Resource,
		format: Formats,
		array_layers: u32,
		first_layer: u32,
		layer_count: u32,
		read_only: bool,
	) -> D3D12_CPU_DESCRIPTOR_HANDLE {
		assert!(
			layer_count > 0 && first_layer.checked_add(layer_count).is_some_and(|end| end <= array_layers),
			"Invalid DX12 attachment layer range. The most likely cause is that the render pass requested layers outside the image. Select layers below the image's array layer count."
		);
		let native_format = Self::dxgi_format(format).expect(
			"Unsupported DX12 attachment format. The most likely cause is that the attachment uses a format without a native RTV or DSV mapping.",
		);
		let depth = format.is_depth();
		let heap_type = Self::attachment_heap_type(format);
		let key = AttachmentViewKey {
			resource: Self::native_resource_key(resource),
			format: native_format.0,
			first_layer,
			layer_count,
			read_only: depth && read_only,
		};
		if let Some(descriptor) = self.attachment_views.get(&key) {
			return self.descriptor_cpu_handle(&descriptor.heap, heap_type, descriptor.slot);
		}

		let descriptor = self.allocate_attachment_cpu_descriptor(depth);
		let handle = self.descriptor_cpu_handle(&descriptor.heap, heap_type, descriptor.slot);
		unsafe {
			if depth {
				let desc = Self::depth_stencil_view_desc(format, array_layers, first_layer, layer_count, read_only);
				self.device.CreateDepthStencilView(resource, Some(&desc), handle);
			} else {
				let desc = Self::render_target_view_desc(format, array_layers, first_layer, layer_count);
				self.device.CreateRenderTargetView(resource, Some(&desc), handle);
			}
		}
		self.attachment_views.insert(key, descriptor);
		handle
	}

	/// Returns the descriptor heap type of an attachment's views: DSVs for a depth format, RTVs otherwise.
	fn attachment_heap_type(format: Formats) -> windows::Win32::Graphics::Direct3D12::D3D12_DESCRIPTOR_HEAP_TYPE {
		if format.is_depth() {
			D3D12_DESCRIPTOR_HEAP_TYPE_DSV
		} else {
			D3D12_DESCRIPTOR_HEAP_TYPE_RTV
		}
	}

	/// Returns the value an attachment is cleared to when its pass starts, or `None` when it loads or discards.
	fn attachment_clear(attachment: &AttachmentInformation) -> Option<ClearValue> {
		match attachment.load {
			crate::LoadOp::Clear(clear) => Some(clear),
			crate::LoadOp::Load | crate::LoadOp::Discard => None,
		}
	}

	/// Transitions attachments and all declared render-pass inputs (descriptor sets, vertex/index/indirect buffers) in
	/// one native barrier batch, records clears, and binds render targets. Returns the active attachment list
	/// `(image, native_resource_key, read_only)` for binding validation.
	#[allow(clippy::too_many_arguments)]
	pub(crate) fn bind_render_targets_native(
		&mut self,
		command_buffer_handle: CommandBufferHandle,
		extent: Extent,
		attachments: &[AttachmentInformation],
		pass_sets: &[DescriptorSetHandle],
		vertex_buffers: &[BaseBufferHandle],
		index_buffers: &[BaseBufferHandle],
		indirect_buffers: &[BaseBufferHandle],
		sequence_index: u8,
		copy_key: SetCopyKey,
	) -> SmallVec<[(crate::BaseImageHandle, usize, bool); 8]> {
		AttachmentInformation::render_pass_layer_count(attachments);
		// A pass that clears or discards an attachment gives an image-group member new contents.
		for attachment in attachments {
			if let (crate::ImageOrSwapchain::Image(image), false) = (attachment.target, attachment.loads())
				&& self.image_groups.member(image).is_some()
			{
				self.initialize_image_contents(image, sequence_index);
			}
		}

		let mut targets = SmallVec::<[RenderTargetAttachment; 8]>::new();
		let mut active_attachments = SmallVec::<[(crate::BaseImageHandle, usize, bool); 8]>::new();
		let mut pass_attachment_keys = SmallVec::<[usize; 8]>::new();
		let mut shading_rate_image = None;
		for attachment in attachments {
			let format = self.attachment_format(attachment);
			attachment.check_format(format);
			let Some((image_handle, resource)) =
				self.attachment_render_target_resource(command_buffer_handle, attachment, sequence_index)
			else {
				continue;
			};
			let resource_key = Self::native_resource_key(&resource);
			pass_attachment_keys.push(resource_key);
			if attachment.role() == crate::AttachmentRole::ShadingRate {
				// The shading-rate constructor only takes images, so the attachment always has an image handle.
				let image_handle = image_handle.expect("A shading-rate attachment targets an image.");
				let image = &self.images[image_handle.index() as usize];
				AttachmentInformation::check_shading_rate_image(self.shading_rate, extent, image.extent, image.uses);
				active_attachments.push((image_handle, resource_key, false));
				shading_rate_image = Some((image_handle, resource));
				continue;
			}
			let depth = attachment.role() == crate::AttachmentRole::Depth;
			if let Some(image_handle) = image_handle {
				active_attachments.push((image_handle, resource_key, depth && attachment.read_only));
			}
			let array_layers = image_handle.map_or(1, |image_handle| self.images[image_handle.index() as usize].array_layers);
			let (first_layer, layer_count) = attachment.layer_selection();
			targets.push(RenderTargetAttachment {
				image_handle,
				resource,
				format,
				array_layers,
				first_layer,
				layer_count,
				clear: Self::attachment_clear(attachment),
				read_only: attachment.read_only,
				depth,
			});
		}

		// Materialize any dirty pass sets upfront so their deduplicated consumptions join this single barrier batch.
		for &set_handle in pass_sets {
			self.prepare_set_for_bind(set_handle.index() as usize, copy_key);
		}

		// Integer images clear through a UAV; every other color target clears as a float render target.
		let integer_clear = |target: &RenderTargetAttachment| {
			target
				.image_handle
				.filter(|_| matches!(target.clear, Some(ClearValue::Integer(..))) && target.format == Formats::U32)
		};

		// Plan all pass-opening transitions (attachments, shading rate, declared sets, and geometry/indirect buffers)
		// into one native Barrier call. Transition attachments first so any attachment also present in a settled
		// read-only set marks its consumption dirty before we inspect sets.
		let mut attachment_barriers = EnhancedBarrierBatch::default();
		for target in &targets {
			let (state, writes) = if target.depth && target.read_only {
				(TextureBarrierState::DEPTH_READ, false)
			} else if target.depth {
				(TextureBarrierState::DEPTH_WRITE, true)
			} else if integer_clear(target).is_some() {
				(
					TextureBarrierState::unordered_access(D3D12_BARRIER_SYNC_CLEAR_UNORDERED_ACCESS_VIEW),
					true,
				)
			} else {
				(TextureBarrierState::RENDER_TARGET, true)
			};
			match target.image_handle {
				Some(image_handle) => {
					self.transition_tracked_image_into(image_handle, &target.resource, state, writes, &mut attachment_barriers);
				}
				None => {
					self.transition_swapchain_texture_into(&target.resource, state, &mut attachment_barriers);
				}
			}
		}
		if let Some((image_handle, resource)) = &shading_rate_image {
			self.transition_tracked_image_into(
				*image_handle,
				resource,
				TextureBarrierState::SHADING_RATE_SOURCE,
				false,
				&mut attachment_barriers,
			);
		}

		let copy_index = copy_key.index();
		let all_pass_sets_read_only_textures = pass_sets
			.iter()
			.all(|set| self.descriptor_sets[set.index() as usize].read_only_textures_only);
		let mut requirements = std::mem::take(
			&mut self.command_buffers[command_buffer_handle.index() as usize].descriptor_requirements_scratch,
		);
		requirements.clear();
		let mut retained_structures = SmallVec::<[ID3D12Resource; 4]>::new();
		let mut newly_settled_sets = SmallVec::<[usize; 4]>::new();
		for &set_handle in pass_sets {
			let set_index = set_handle.index() as usize;
			if all_pass_sets_read_only_textures && self.descriptor_sets[set_index].copies[copy_index].settled_raster_read_only {
				let skipped_attachment = self.collect_settled_raster_set_dirty_requirements(
					set_index,
					copy_index,
					&pass_attachment_keys,
					&mut requirements,
				);
				if skipped_attachment {
					let copy = &mut self.descriptor_sets[set_index].copies[copy_index];
					copy.settled_raster_read_only = false;
					copy.dirty_consumptions.clear();
				}
			} else {
				let skipped_attachment = self.collect_set_copy_requirements(
					set_index,
					copy_index,
					u64::MAX,
					PipelineKind::Raster,
					&pass_attachment_keys,
					true,
					&mut requirements,
					&mut retained_structures,
				);
				if all_pass_sets_read_only_textures && !skipped_attachment {
					newly_settled_sets.push(set_index);
				}
			}
		}
		for &(buffers, state) in &[
			(vertex_buffers, BufferBarrierState::VERTEX_BUFFER),
			(index_buffers, BufferBarrierState::INDEX_BUFFER),
			(indirect_buffers, BufferBarrierState::INDIRECT_ARGUMENT),
		] {
			for &buffer_handle in buffers {
				let Some(resource) = self.buffer_resource_for_sequence(buffer_handle, sequence_index) else {
					continue;
				};
				requirements.merge_or_insert(
					Self::native_resource_key(&resource),
					super::descriptor_sets::DescriptorRequirement {
						resource,
						image: None,
						state: super::descriptor_sets::DescriptorAliasState::Buffer(state),
						writes: false,
					},
					true,
				);
			}
		}
		for structure in &retained_structures {
			self.retain_command_buffer_resource(command_buffer_handle, structure);
		}
		for (_, requirement) in &requirements.entries {
			match (requirement.image, requirement.state) {
				(None, super::descriptor_sets::DescriptorAliasState::Buffer(state)) => {
					self.transition_tracked_buffer_into(&requirement.resource, state, requirement.writes, &mut attachment_barriers);
				}
				(Some(image), super::descriptor_sets::DescriptorAliasState::Texture(state)) => {
					self.transition_tracked_image_into(
						image,
						&requirement.resource,
						state,
						requirement.writes,
						&mut attachment_barriers,
					);
				}
				_ => unreachable!("A DX12 descriptor requirement names an image exactly when it holds a texture state."),
			}
		}
		for set_index in newly_settled_sets {
			let copy = &mut self.descriptor_sets[set_index].copies[copy_index];
			copy.settled_raster_read_only = true;
			copy.dirty_consumptions.clear();
		}
		let had_pass_work =
			!targets.is_empty() || shading_rate_image.is_some() || !requirements.entries.is_empty() || !pass_sets.is_empty();
		requirements.clear();
		self.command_buffers[command_buffer_handle.index() as usize].descriptor_requirements_scratch = requirements;

		if !attachment_barriers.is_empty() {
			let command_list = &self.command_buffers[command_buffer_handle.index() as usize].command_list;
			attachment_barriers.submit(command_list);
		}
		if let Some((_, resource)) = &shading_rate_image {
			// The pipeline's 1 × 1 base rate passes through the per-primitive stage, which draws never set, and the
			// image's rate overrides it. `end_render_pass_native` restores full-rate shading.
			let combiners = [
				d3d12::D3D12_SHADING_RATE_COMBINER_PASSTHROUGH,
				d3d12::D3D12_SHADING_RATE_COMBINER_OVERRIDE,
			];
			let command_list = &self.command_buffers[command_buffer_handle.index() as usize].command_list;
			unsafe {
				command_list.RSSetShadingRate(d3d12::D3D12_SHADING_RATE_1X1, Some(combiners.as_ptr()));
				command_list.RSSetShadingRateImage(resource);
			}
		}

		if targets.is_empty() {
			if had_pass_work {
				self.mark_command_buffer_work(command_buffer_handle);
			}
			return active_attachments;
		}

		let mut handles = SmallVec::<[D3D12_CPU_DESCRIPTOR_HANDLE; 8]>::new();
		let mut depth_handle = None;
		let mut post_clear_barriers = EnhancedBarrierBatch::default();
		for target in &targets {
			let handle = self.retained_attachment_view(
				&target.resource,
				target.format,
				target.array_layers,
				target.first_layer,
				target.layer_count,
				target.read_only,
			);
			match (target.clear, integer_clear(target)) {
				(Some(clear), _) if target.depth => {
					let command_list = &self.command_buffers[command_buffer_handle.index() as usize].command_list;
					unsafe {
						command_list.ClearDepthStencilView(handle, D3D12_CLEAR_FLAG_DEPTH, clear.depth_or(1.0), 0, None);
					}
				}
				(Some(clear), Some(image_handle)) => {
					self.record_image_clear(command_buffer_handle, image_handle, clear, sequence_index, false);
					self.transition_tracked_image_into(
						image_handle,
						&target.resource,
						TextureBarrierState::RENDER_TARGET,
						true,
						&mut post_clear_barriers,
					);
				}
				(Some(clear), None) => {
					let command_list = &self.command_buffers[command_buffer_handle.index() as usize].command_list;
					unsafe {
						command_list.ClearRenderTargetView(handle, &clear.to_rgba_f32(), None);
					}
				}
				(None, _) => {}
			}
			if target.depth {
				depth_handle = Some(handle);
			} else {
				handles.push(handle);
			}
		}
		let command_buffer = &mut self.command_buffers[command_buffer_handle.index() as usize];
		if !post_clear_barriers.is_empty() {
			post_clear_barriers.submit(&command_buffer.command_list);
		}
		unsafe {
			command_buffer.command_list.OMSetRenderTargets(
				handles.len() as u32,
				(!handles.is_empty()).then_some(handles.as_ptr()),
				false,
				depth_handle
					.as_ref()
					.map(|handle| handle as *const D3D12_CPU_DESCRIPTOR_HANDLE),
			);
		}
		command_buffer.recorded_work = true;
		active_attachments
	}

	/// Makes the attachments `read` names, one bit per index in `attachments`, readable as shader resources by the
	/// draws that follow in the render pass.
	///
	/// D3D12 can't read a texture that is a bound render target, so the read moves each named attachment from the
	/// render-target layout into the shader-resource state that input attachment descriptors read raster pipelines'
	/// resources in. It then binds the pass's render targets again with a null RTV of the same format in each read
	/// slot: the slot count and formats still match the pipelines, which leave those attachments unwritten.
	pub(crate) fn read_attachments_native(
		&mut self,
		command_buffer_handle: CommandBufferHandle,
		attachments: &[AttachmentInformation],
		read: u32,
		sequence_index: u8,
	) {
		let mut barriers = EnhancedBarrierBatch::default();
		let mut handles = SmallVec::<[D3D12_CPU_DESCRIPTOR_HANDLE; 8]>::new();
		let mut depth_handle = None;
		for (index, attachment) in attachments.iter().enumerate() {
			// The shading-rate image stays set as the rate image; only render targets are bound again.
			if attachment.role() == crate::AttachmentRole::ShadingRate {
				continue;
			}
			let depth = attachment.role() == crate::AttachmentRole::Depth;
			let format = self.attachment_format(attachment);
			// The pass bound only the attachments with a resource, so the rebind skips the same ones.
			let Some((image_handle, resource)) =
				self.attachment_render_target_resource(command_buffer_handle, attachment, sequence_index)
			else {
				continue;
			};
			if read & (1 << index) == 0 {
				let array_layers =
					image_handle.map_or(1, |image_handle| self.images[image_handle.index() as usize].array_layers);
				let (first_layer, layer_count) = attachment.layer_selection();
				let handle = self.retained_attachment_view(
					&resource,
					format,
					array_layers,
					first_layer,
					layer_count,
					attachment.read_only,
				);
				if depth {
					depth_handle = Some(handle);
				} else {
					handles.push(handle);
				}
				continue;
			}
			let image_handle = image_handle.filter(|&image_handle| {
				let image = &self.images[image_handle.index() as usize];
				image.uses.intersects(Uses::InputAttachment) && !depth
			});
			let Some(image_handle) = image_handle else {
				panic!(
					"Invalid DX12 attachment read. The most likely cause is a read of a depth attachment or of an image without the input attachment use. Read only color attachments created with Uses::InputAttachment."
				);
			};
			// Raster pipelines' descriptors read in this state, so binding the input attachments records no barrier.
			// An attachment an earlier read named is already in it, and moves no further.
			self.transition_tracked_image_into(
				image_handle,
				&resource,
				TextureBarrierState::shader_resource(D3D12_BARRIER_SYNC_ALL_SHADING),
				false,
				&mut barriers,
			);
			handles.push(self.null_render_target_view(format));
		}
		let command_buffer = &mut self.command_buffers[command_buffer_handle.index() as usize];
		if !barriers.is_empty() {
			barriers.submit(&command_buffer.command_list);
		}
		unsafe {
			command_buffer.command_list.OMSetRenderTargets(
				handles.len() as u32,
				(!handles.is_empty()).then_some(handles.as_ptr()),
				false,
				depth_handle
					.as_ref()
					.map(|handle| handle as *const D3D12_CPU_DESCRIPTOR_HANDLE),
			);
		}
		command_buffer.recorded_work = true;
	}

	/// Returns a null RTV of `format` from the pooled RTV arena, creating it on first use.
	fn null_render_target_view(&mut self, format: Formats) -> D3D12_CPU_DESCRIPTOR_HANDLE {
		let native_format = Self::dxgi_format(format).expect(
			"Unsupported DX12 attachment format. The most likely cause is that the attachment uses a format without a native RTV mapping.",
		);
		if let Some(&handle) = self.null_render_target_views.get(&native_format.0) {
			return handle;
		}
		let descriptor = self.allocate_attachment_cpu_descriptor(false);
		let handle = self.descriptor_cpu_handle(&descriptor.heap, D3D12_DESCRIPTOR_HEAP_TYPE_RTV, descriptor.slot);
		let desc = Self::render_target_view_desc(format, 1, 0, 1);
		unsafe {
			self.device
				.CreateRenderTargetView(None::<&ID3D12Resource>, Some(&desc), handle);
		}
		self.null_render_target_views.insert(native_format.0, handle);
		handle
	}

	pub(crate) fn end_render_pass_native(&mut self, command_buffer_handle: CommandBufferHandle) {
		let command_list = &self.command_buffers[command_buffer_handle.index() as usize].command_list;
		unsafe {
			command_list.OMSetRenderTargets(0, None, false, None);
			// Rate state outlives the pass in a command list, so the next pass, and any with no shading-rate
			// attachment, starts at full rate again. Clearing it when no pass set it is harmless.
			if self.shading_rate.is_some() {
				command_list.RSSetShadingRateImage(None::<&ID3D12Resource>);
				command_list.RSSetShadingRate(d3d12::D3D12_SHADING_RATE_1X1, None);
			}
		}
	}

	/// Sets native DX12 viewport and scissor state for a render pass.
	pub(crate) fn set_render_area_native(&mut self, command_buffer_handle: CommandBufferHandle, extent: Extent) {
		let command_list = &self.command_buffers[command_buffer_handle.index() as usize].command_list;
		let viewport = D3D12_VIEWPORT {
			TopLeftX: 0.0,
			TopLeftY: 0.0,
			Width: extent.width() as f32,
			Height: extent.height() as f32,
			MinDepth: 0.0,
			MaxDepth: 1.0,
		};
		let scissor = RECT {
			left: 0,
			top: 0,
			right: extent.width() as i32,
			bottom: extent.height() as i32,
		};

		unsafe {
			command_list.RSSetViewports(&[viewport]);
			command_list.RSSetScissorRects(&[scissor]);
		}
	}

	/// Sets the native DX12 scissor rectangle inside an active render pass.
	pub(crate) fn set_scissor_native(&mut self, command_buffer_handle: CommandBufferHandle, origin: [u32; 2], extent: Extent) {
		let command_list = &self.command_buffers[command_buffer_handle.index() as usize].command_list;
		let scissor = RECT {
			left: origin[0] as i32,
			top: origin[1] as i32,
			right: (origin[0] + extent.width()) as i32,
			bottom: (origin[1] + extent.height()) as i32,
		};

		unsafe {
			command_list.RSSetScissorRects(&[scissor]);
		}
	}

	/// Binds a pipeline's root signature, pipeline state, and raster topology, skipping calls whose native state
	/// already matches the command list. Returns `true` if a `Set*RootSignature` call invalidated root constants.
	pub(crate) fn bind_pipeline_native_state(
		&mut self,
		command_buffer_handle: CommandBufferHandle,
		pipeline_handle: PipelineHandle,
		same_pipeline: bool,
		bound_graphics_root_signature: &mut Option<usize>,
		bound_compute_root_signature: &mut Option<usize>,
		bound_topology: &mut Option<crate::resources::pipelines::raster::PrimitiveTopology>,
	) -> bool {
		let Some(pipeline) = self.pipelines.get(pipeline_handle.index() as usize) else {
			return false;
		};
		let command_buffer = &mut self.command_buffers[command_buffer_handle.index() as usize];
		let mut root_sig_changed = false;

		if let Some(layout) = self.pipeline_layouts.get(pipeline.layout.index() as usize) {
			let sig_key = layout.root_signature.as_raw() as usize;
			match pipeline.kind {
				PipelineKind::Compute | PipelineKind::RayTracing => {
					if *bound_compute_root_signature != Some(sig_key) {
						unsafe { command_buffer.command_list.SetComputeRootSignature(&layout.root_signature) };
						*bound_compute_root_signature = Some(sig_key);
						root_sig_changed = true;
					}
				}
				PipelineKind::Raster => {
					if *bound_graphics_root_signature != Some(sig_key) {
						unsafe { command_buffer.command_list.SetGraphicsRootSignature(&layout.root_signature) };
						*bound_graphics_root_signature = Some(sig_key);
						root_sig_changed = true;
					}
				}
			}
		}
		if !same_pipeline {
			match &pipeline.native {
				NativePipeline::State(pipeline_state) => unsafe {
					command_buffer.command_list.SetPipelineState(pipeline_state)
				},
				NativePipeline::RayTracing(ray_tracing) => unsafe {
					command_buffer.command_list.SetPipelineState1(&ray_tracing.state_object)
				},
			}
		}
		if matches!(pipeline.kind, PipelineKind::Raster) {
			if *bound_topology != Some(pipeline.topology) {
				let topology = match pipeline.topology {
					crate::resources::pipelines::raster::PrimitiveTopology::TriangleList => D3D_PRIMITIVE_TOPOLOGY_TRIANGLELIST,
					crate::resources::pipelines::raster::PrimitiveTopology::LineList => D3D_PRIMITIVE_TOPOLOGY_LINELIST,
				};
				unsafe { command_buffer.command_list.IASetPrimitiveTopology(topology) };
				*bound_topology = Some(pipeline.topology);
			}
			// D3D12 reads vertex strides from the views, so vertex buffers bound before the pipeline take its strides now.
			if command_buffer.vertex_strides.as_slice() != pipeline.vertex_strides.as_slice() {
				command_buffer.vertex_strides.clone_from(&pipeline.vertex_strides);
				let mut restrided = false;
				for (slot, view) in command_buffer.vertex_buffer_views.iter_mut().enumerate() {
					let stride = pipeline.vertex_strides.get(slot).copied().unwrap_or(0);
					restrided |= view.StrideInBytes != stride;
					view.StrideInBytes = stride;
				}
				if restrided {
					unsafe {
						command_buffer
							.command_list
							.IASetVertexBuffers(0, Some(&command_buffer.vertex_buffer_views))
					};
				}
			}
		}
		root_sig_changed
	}
}

impl Context {
	pub(crate) fn dispatch_compute_native(&mut self, command_buffer_handle: CommandBufferHandle, dispatch: DispatchExtent) {
		let extent = dispatch.get_extent();
		let command_buffer = &mut self.command_buffers[command_buffer_handle.index() as usize];
		unsafe {
			command_buffer
				.command_list
				.Dispatch(extent.width(), extent.height(), extent.depth());
		}
		command_buffer.recorded_work = true;
	}

	/// Encodes a native DX12 indirect compute dispatch command.
	pub(crate) fn dispatch_compute_indirect_native<const N: usize>(
		&mut self,
		command_buffer_handle: CommandBufferHandle,
		base_buffer_handle: BaseBufferHandle,
		entry_index: usize,
		sequence_index: u8,
	) {
		self.execute_indirect_native(
			command_buffer_handle,
			base_buffer_handle,
			sequence_index,
			D3D12_INDIRECT_ARGUMENT_TYPE_DISPATCH,
			crate::submission::command_buffer::indirect_entry_range::<[u32; 3], N>(entry_index),
			true,
		);
	}

	/// Encodes one `ExecuteIndirect` of the `entry` byte range of a GPU buffer. Each argument type caches its own
	/// command signature, whose stride is one record.
	///
	/// When `transition` is false (inside a render pass whose inputs already transitioned the indirect buffer), no
	/// mid-pass barrier is emitted.
	pub(crate) fn execute_indirect_native(
		&mut self,
		command_buffer_handle: CommandBufferHandle,
		base_buffer_handle: BaseBufferHandle,
		sequence_index: u8,
		argument_type: D3D12_INDIRECT_ARGUMENT_TYPE,
		entry: std::ops::Range<usize>,
		transition: bool,
	) {
		let buffer_size = self.buffer(base_buffer_handle).size;
		assert!(
			entry.end <= buffer_size,
			"DX12 indirect entry exceeds the buffer. The most likely cause is that the typed buffer metadata does not match its native allocation. entry_end={}, buffer_size={buffer_size}",
			entry.end,
		);
		let resource = self.buffer_resource_for_sequence(base_buffer_handle, sequence_index).expect(
			"Missing DX12 indirect argument buffer. The most likely cause is that the buffer is empty. Build indirect buffers with at least one record.",
		);
		let command_signature = if argument_type == D3D12_INDIRECT_ARGUMENT_TYPE_DRAW {
			&mut self.indirect_draw_signature
		} else if argument_type == D3D12_INDIRECT_ARGUMENT_TYPE_DISPATCH_MESH {
			&mut self.indirect_mesh_dispatch_signature
		} else {
			&mut self.indirect_dispatch_signature
		};
		if command_signature.is_none() {
			let argument = D3D12_INDIRECT_ARGUMENT_DESC {
				Type: argument_type,
				Anonymous: D3D12_INDIRECT_ARGUMENT_DESC_0::default(),
			};
			let description = D3D12_COMMAND_SIGNATURE_DESC {
				ByteStride: entry.len() as u32,
				NumArgumentDescs: 1,
				pArgumentDescs: &argument,
				NodeMask: 0,
			};
			unsafe { self.device.CreateCommandSignature(&description, None, command_signature) }.unwrap_or_else(|error| {
				// Signature creation can be the first CPU call to see a fault in an earlier GPU submission.
				if unsafe { self.device.GetDeviceRemovedReason() }.is_err() {
					let report = device_removed_report(&self.device);
					panic!(
						"Failed to create a DX12 command signature ({argument_type:?}): {error}. The graphics device was removed. Use the device removal report to identify the GPU operation that failed.\n{report}"
					);
				}
				panic!(
					"Failed to create a DX12 command signature ({argument_type:?}): {error}. The most likely cause is an unsupported indirect command or insufficient memory. Check the HRESULT and enable DX12 validation to inspect the command signature."
				);
			});
		}
		if transition {
			let mut barriers = EnhancedBarrierBatch::default();
			self.transition_tracked_buffer_into(&resource, BufferBarrierState::INDIRECT_ARGUMENT, false, &mut barriers);
			if !barriers.is_empty() {
				barriers.submit(&self.command_buffers[command_buffer_handle.index() as usize].command_list);
			}
		}
		let command_signature = if argument_type == D3D12_INDIRECT_ARGUMENT_TYPE_DRAW {
			self.indirect_draw_signature.as_ref()
		} else if argument_type == D3D12_INDIRECT_ARGUMENT_TYPE_DISPATCH_MESH {
			self.indirect_mesh_dispatch_signature.as_ref()
		} else {
			self.indirect_dispatch_signature.as_ref()
		}
		.expect("The command signature was created above.");

		// Draw and dispatch records are 16 and 12 bytes, so every selected offset is on DX12's required four-byte boundary.
		let command_buffer = &mut self.command_buffers[command_buffer_handle.index() as usize];
		unsafe {
			command_buffer
				.command_list
				.ExecuteIndirect(command_signature, 1, &resource, entry.start as u64, None, 0);
		}
		command_buffer.recorded_work = true;
	}
}

impl Context {
	/// Returns the ray tracing state of `pipeline`, and panics, naming `operation`, when it is another kind of
	/// pipeline.
	pub(crate) fn ray_tracing_state(&self, pipeline: PipelineHandle, operation: &str) -> &RayTracingState {
		self.pipelines
			.get(pipeline.index() as usize)
			.and_then(|pipeline| match &pipeline.native {
				NativePipeline::RayTracing(state) => Some(state.as_ref()),
				NativePipeline::State(_) => None,
			})
			.unwrap_or_else(|| crate::resources::pipelines::ray_tracing::not_ray_tracing_pipeline("DX12", operation))
	}

	/// Launches the ray generation shader of `pipeline`, which the recording bound, once for each point of `extent`,
	/// with `table`'s callable region holding the closest hit of each hit record.
	pub(crate) fn trace_rays_native(
		&mut self,
		command_buffer_handle: CommandBufferHandle,
		pipeline: Option<PipelineHandle>,
		table: crate::ShaderBindingTableHandle,
		extent: Extent,
	) {
		let bound_pipeline = crate::resources::pipelines::ray_tracing::bound_pipeline("DX12", pipeline);
		let shader_binding_table = self
			.shader_binding_tables
			.get(table.index() as usize)
			.unwrap_or_else(|| crate::resources::pipelines::ray_tracing::unknown_table_trace("DX12"));
		crate::resources::pipelines::ray_tracing::check_table_pipeline(
			"DX12",
			shader_binding_table.name.as_deref(),
			shader_binding_table.written.as_ref().map(|written| written.pipeline),
			bound_pipeline,
		);
		// The check panics for a table that was never written.
		let Some(written) = &shader_binding_table.written else {
			unreachable!()
		};
		let Some(grid @ [width, height, depth]) = crate::resources::pipelines::ray_tracing::launch_grid(extent) else {
			return;
		};
		crate::resources::pipelines::ray_tracing::check_launch("DX12", grid, MAX_TRACE_INVOCATIONS);
		let desc = d3d12::D3D12_DISPATCH_RAYS_DESC {
			RayGenerationShaderRecord: written.ray_generation,
			// Rays come from ray queries, so the trace needs no miss or hit group table.
			MissShaderTable: Default::default(),
			HitGroupTable: Default::default(),
			CallableShaderTable: written.callable,
			Width: width,
			Height: height,
			Depth: depth,
		};
		let resource = written.resource.clone();
		let command_list = self.command_list(command_buffer_handle);
		// SAFETY: The bound pipeline's state object made the records, the recording keeps the table's buffer alive until
		// it completes, and the regions are aligned as D3D12 requires.
		unsafe { command_list.DispatchRays(&desc) };
		self.retain_command_buffer_resource(command_buffer_handle, &resource);
		self.mark_command_buffer_work(command_buffer_handle);
	}
}

