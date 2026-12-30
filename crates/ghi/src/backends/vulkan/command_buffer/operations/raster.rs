use super::*;

impl CommandBufferRecording<'_> {
	fn record_push_constant<T: crate::Pod>(&mut self, offset: u32, data: T) {
		let pipeline = self.bound_pipeline.expect(
			"No Vulkan pipeline is bound. The most likely cause is that write_push_constant was called before binding a pipeline.",
		);
		let size = std::mem::size_of::<T>();
		let end = (offset as usize).checked_add(size).expect(
			"Invalid Vulkan push-data range. The most likely cause is that the offset and data size overflow addressable memory.",
		);
		let layout = &self.device.pipelines[pipeline.index() as usize].layout;

		assert!(
			offset.is_multiple_of(4) && size.is_multiple_of(4) && end <= layout.push_constant_size as usize,
			"Invalid Vulkan push-data write. The most likely cause is that the offset or data size is not four-byte aligned or exceeds the pipeline's declared push-constant ranges.",
		);
		// The sets' base indices come first in the push data, and push constants after them.
		let push_info = vk::PushDataInfoEXT::default()
			.offset(crate::backends::vulkan::PUSH_CONSTANT_OFFSET + offset)
			.data(vk::HostAddressRangeConstEXT::default().address(bytemuck::bytes_of(&data)));
		unsafe {
			self.device
				.descriptor_heap
				.cmd_push_data(self.get_command_buffer().command_buffer, &push_info);
		}
	}

	fn record_descriptor_set_bind(&mut self, sets: &[graphics_hardware_interface::DescriptorSetHandle]) -> &mut Self {
		self.bound_pipeline.expect(
			"No Vulkan pipeline is bound. The most likely cause is that bind_descriptor_sets was called before binding a pipeline.",
		);
		// Binding replaces every bound set; the pipeline picks its sets from them by layout. A recording cannot write
		// descriptors or acquire images, so rebinding the same sets keeps their base indices; their read-only
		// resources are still consumed again before the next compute or ray-tracing dispatch.
		if self.bound_descriptor_set_handles.as_slice() != sets {
			self.bound_descriptor_set_handles.clear();
			self.bound_descriptor_set_handles.extend_from_slice(sets);
			self.descriptor_bindings_dirty = true;
		}
		self.descriptor_resources_initialized = false;
		self
	}

	/// Pushes dirty descriptor-set base indices and returns the command buffer for an in-pass draw (no barriers).
	fn prepare_pass_draw(&mut self) -> vk::CommandBuffer {
		self.ensure_descriptor_bindings();
		self.get_command_buffer().command_buffer
	}
}

impl<'p> crate::submission::command_buffer::RasterizationRenderPassMode<'p> for CommandBufferRecording<'_> {
	fn bind_raster_pipeline(
		&mut self,
		pipeline_handle: graphics_hardware_interface::PipelineHandle,
	) -> &mut impl crate::submission::command_buffer::BoundRasterizationPipelineMode<'p> {
		self.record_pipeline_bind(vk::PipelineBindPoint::GRAPHICS, pipeline_handle)
	}

	fn bind_screen_pipeline(
		&mut self,
		pipeline_handle: graphics_hardware_interface::PipelineHandle,
	) -> &mut impl crate::submission::command_buffer::BoundScreenPipelineMode<'p> {
		if !self.device.pipelines[pipeline_handle.index() as usize].screen {
			crate::resources::pipelines::screen::not_a_screen_pipeline(pipeline_handle);
		}
		self.record_pipeline_bind(vk::PipelineBindPoint::GRAPHICS, pipeline_handle)
	}

	fn bind_vertex_buffers(&mut self, buffers: &[crate::PassVertexBuffer<'p>]) {
		let (vk_buffers, offsets): (SmallVec<[_; 8]>, SmallVec<[_; 8]>) = buffers
			.iter()
			.map(|buffer| {
				let handle = self.get_internal_buffer_handle(buffer.descriptor.buffer);
				(self.get_buffer(handle).buffer, buffer.descriptor.offset as vk::DeviceSize)
			})
			.unzip();

		// TODO: implement slot splitting
		unsafe {
			self.device
				.cmd_bind_vertex_buffers(self.get_command_buffer().command_buffer, 0, &vk_buffers, &offsets);
		}
	}

	fn bind_index_buffer(&mut self, buffer: crate::PassIndexBuffer<'p>) {
		let buffer_handle = self.get_internal_buffer_handle(buffer.descriptor.buffer);
		let index_type = match buffer.descriptor.index_type {
			Some(crate::DataTypes::U16) => vk::IndexType::UINT16,
			Some(crate::DataTypes::U32) => vk::IndexType::UINT32,
			Some(_) => panic!(
				"Unsupported index buffer type. The most likely cause is that bind_index_buffer was given a DataTypes value other than U16 or U32."
			),
			None => panic!(
				"Missing index buffer type. The most likely cause is that bind_index_buffer was called with a BufferDescriptor that did not specify index_type(DataTypes::U16) or index_type(DataTypes::U32)."
			),
		};

		unsafe {
			self.device.cmd_bind_index_buffer(
				self.get_command_buffer().command_buffer,
				self.get_buffer(buffer_handle).buffer,
				buffer.descriptor.offset as _,
				index_type,
			);
		}
	}

	fn set_scissor(&mut self, origin: [u32; 2], extent: Extent) {
		let (origin, extent) = crate::clamp_scissor(origin, extent, self.active_render_extent);
		let rect = vk::Rect2D::default()
			.offset(vk::Offset2D::default().x(origin[0] as i32).y(origin[1] as i32))
			.extent(vk::Extent2D::default().width(extent.width()).height(extent.height()));
		let command_buffer = self.get_command_buffer().command_buffer;
		unsafe {
			self.device.cmd_set_scissor(command_buffer, 0, &[rect]);
		}
	}

	fn read_attachments(&mut self, attachments: &[u8]) {
		let (_, pass_attachments) = self.render_pass.as_ref().expect(
			"No Vulkan render pass is open. The most likely cause is that read_attachments was called outside render_pass().begin() and end_render_pass(). Call it between two draws of a render pass.",
		);
		// One by-region barrier makes the color writes of the draws so far visible to the input attachment reads of
		// the draws after it, at each fragment's own pixel. The attachments are in the local-read layout, which a
		// barrier inside dynamic rendering keeps.
		let barriers = attachments
			.iter()
			.map(|&index| {
				let attachment = pass_attachments.get(index as usize).expect(
					"Invalid Vulkan attachment read. The most likely cause is an attachment index past the render pass's attachments. Name attachments by their index in render_pass.",
				);
				assert!(
					self.attachment_layout(attachment) == vk::ImageLayout::RENDERING_LOCAL_READ,
					"Invalid Vulkan attachment read. The most likely cause is a read of a depth attachment, an attachment without the input attachment use, or one outside the render-target layout. Read only color attachments created with Uses::InputAttachment and attached in Layouts::RenderTarget.",
				);
				vk::ImageMemoryBarrier2::default()
					.src_stage_mask(vk::PipelineStageFlags2::COLOR_ATTACHMENT_OUTPUT)
					.src_access_mask(vk::AccessFlags2::COLOR_ATTACHMENT_WRITE)
					.dst_stage_mask(vk::PipelineStageFlags2::FRAGMENT_SHADER)
					.dst_access_mask(vk::AccessFlags2::INPUT_ATTACHMENT_READ)
					.old_layout(vk::ImageLayout::RENDERING_LOCAL_READ)
					.new_layout(vk::ImageLayout::RENDERING_LOCAL_READ)
					.src_queue_family_index(vk::QUEUE_FAMILY_IGNORED)
					.dst_queue_family_index(vk::QUEUE_FAMILY_IGNORED)
					.image(self.get_image(self.get_attachment_image_handle(attachment)).image)
					.subresource_range(
						vk::ImageSubresourceRange::default()
							.aspect_mask(vk::ImageAspectFlags::COLOR)
							.level_count(vk::REMAINING_MIP_LEVELS)
							.layer_count(vk::REMAINING_ARRAY_LAYERS),
					)
			})
			.collect::<SmallVec<[_; 8]>>();
		let dependency_info = vk::DependencyInfo::default()
			.image_memory_barriers(&barriers)
			.dependency_flags(vk::DependencyFlags::BY_REGION);
		// SAFETY: Rendering is active with the dynamic rendering local read feature, and the barriers keep the
		// attachments' layout and name only framebuffer-space stages, as a barrier inside dynamic rendering must.
		unsafe {
			self.device
				.cmd_pipeline_barrier2(self.get_command_buffer().command_buffer, &dependency_info)
		};
	}

	fn end_render_pass(&mut self) {
		assert!(
			self.active_rendering,
			"No Vulkan render pass is active. The most likely cause is that end_render_pass was called without render_pass().begin().",
		);
		unsafe {
			self.device.cmd_end_rendering(self.get_command_buffer().command_buffer);
		}
		self.active_rendering = false;
		self.render_pass = None;
	}
}

impl crate::submission::command_buffer::BoundPipelineLayoutMode for CommandBufferRecording<'_> {
	fn write_push_constant<T: crate::Pod>(&mut self, offset: u32, data: T) {
		self.record_push_constant(offset, data);
	}

	fn bind_descriptor_sets(&mut self, sets: &[graphics_hardware_interface::DescriptorSetHandle]) -> &mut Self {
		self.record_descriptor_set_bind(sets)
	}
}

impl<'p> crate::submission::command_buffer::BoundPassPipelineLayoutMode<'p> for CommandBufferRecording<'_> {
	fn write_push_constant<T: crate::Pod>(&mut self, offset: u32, data: T) {
		self.record_push_constant(offset, data);
	}

	fn bind_descriptor_sets(&mut self, sets: &[crate::PassDescriptorSet<'p>]) -> &mut Self {
		let handles: SmallVec<[graphics_hardware_interface::DescriptorSetHandle; 8]> =
			sets.iter().map(|set| set.handle).collect();
		self.record_descriptor_set_bind(&handles)
	}
}

impl<'p> crate::submission::command_buffer::BoundScreenPipelineMode<'p> for CommandBufferRecording<'_> {
	fn draw_screen(&mut self) {
		crate::submission::command_buffer::BoundRasterizationPipelineMode::draw(
			self,
			crate::resources::pipelines::screen::VERTEX_COUNT,
			1,
			0,
			0,
		);
	}
}

impl<'p> crate::submission::command_buffer::BoundRasterizationPipelineMode<'p> for CommandBufferRecording<'_> {
	fn dispatch_meshes(&mut self, x: u32, y: u32, z: u32) {
		let command_buffer = self.prepare_pass_draw();
		unsafe {
			self.device.mesh_shading.cmd_draw_mesh_tasks(command_buffer, x, y, z);
		}
	}

	fn dispatch_meshes_indirect<const N: usize>(
		&mut self,
		buffer: crate::PassIndirectBuffer<'p, [u32; 3], N>,
		entry_index: usize,
	) {
		let command_buffer = self.prepare_pass_draw();
		let entry = crate::submission::command_buffer::indirect_entry_range::<[u32; 3], N>(entry_index);
		let buffer_handle = self.get_internal_buffer_handle(buffer.handle.into());
		let vk_buffer = self.get_buffer(buffer_handle).buffer;
		// SAFETY: The stride is one record, which is the entry's size, and the indirect buffer was transitioned in open_render_pass.
		unsafe {
			self.device.mesh_shading.cmd_draw_mesh_tasks_indirect(
				command_buffer,
				vk_buffer,
				entry.start as vk::DeviceSize,
				1,
				entry.len() as u32,
			)
		};
	}

	fn draw_indirect<const N: usize>(
		&mut self,
		buffer: crate::PassIndirectBuffer<'p, [u32; 4], N>,
		entry_index: usize,
	) {
		let command_buffer = self.prepare_pass_draw();
		let entry = crate::submission::command_buffer::indirect_entry_range::<[u32; 4], N>(entry_index);
		let buffer_handle = self.get_internal_buffer_handle(buffer.handle.into());
		let vk_buffer = self.get_buffer(buffer_handle).buffer;
		// SAFETY: The stride is one record, which is the entry's size, and the indirect buffer was transitioned in open_render_pass.
		unsafe {
			self.device
				.cmd_draw_indirect(command_buffer, vk_buffer, entry.start as vk::DeviceSize, 1, entry.len() as u32)
		};
	}

	fn draw(&mut self, vertex_count: u32, instance_count: u32, first_vertex: u32, first_instance: u32) {
		let command_buffer = self.prepare_pass_draw();
		unsafe {
			self.device
				.cmd_draw(command_buffer, vertex_count, instance_count, first_vertex, first_instance);
		}
	}

	fn draw_indexed(
		&mut self,
		index_count: u32,
		instance_count: u32,
		first_index: u32,
		vertex_offset: i32,
		first_instance: u32,
	) {
		let command_buffer = self.prepare_pass_draw();
		unsafe {
			self.device.cmd_draw_indexed(
				command_buffer,
				index_count,
				instance_count,
				first_index,
				vertex_offset,
				first_instance,
			);
		}
	}
}
