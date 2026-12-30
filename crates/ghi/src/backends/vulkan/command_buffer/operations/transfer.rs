use super::*;

fn subresource_layers(aspect_mask: vk::ImageAspectFlags, mip_level: u32, layer_count: u32) -> vk::ImageSubresourceLayers {
	vk::ImageSubresourceLayers::default()
		.aspect_mask(aspect_mask)
		.mip_level(mip_level)
		.layer_count(layer_count)
}

impl CommandBufferRecording<'_> {
	/// Transitions the render pass's attachments and declared resources in one barrier batch, then begins dynamic rendering.
	fn open_render_pass(&mut self, inputs: crate::submission::command_buffer::RenderPassInputs<'_>) -> &mut Self {
		let extent = inputs.extent;
		let attachments = inputs.attachments;
		assert!(
			!self.active_rendering && self.render_pass.is_none(),
			"A Vulkan render pass is already active. The most likely cause is that render_pass().begin() was called twice without end_render_pass.",
		);
		graphics_hardware_interface::AttachmentInformation::render_pass_layer_count(attachments);
		assert!(
			self.device.shading_rate.is_some()
				|| graphics_hardware_interface::AttachmentInformation::shading_rate_attachment(attachments).is_none(),
			"Vulkan render pass received a shading-rate attachment on a device without variable rate shading. The most likely cause is attaching a rate image without checking Context::shading_rate_support, which is None when the device was created without Features::variable_rate_shading or its GPU lacks VK_KHR_fragment_shading_rate attachments.",
		);
		for attachment in attachments {
			// A pass that clears or discards an attachment gives an image-group member new contents.
			if let (graphics_hardware_interface::ImageOrSwapchain::Image(image), false) =
				(attachment.target, attachment.loads())
			{
				self.initialize_group_member(image);
			}
		}

		// Collect attachments, declared descriptor sets, and indirect/vertex/index buffers into one barrier batch so
		// nothing needs a barrier after dynamic rendering begins.
		let mut pass_local_attachments = SmallVec::<[Handles; 8]>::new();
		let mut consumptions = SmallVec::<[VulkanConsumption; 32]>::new();
		for attachment in attachments {
			let handle = self.get_attachment_image_handle(attachment);
			let access = if attachment.read_only {
				crate::AccessPolicies::READ
			} else if attachment.loads() {
				crate::AccessPolicies::READ_WRITE
			} else {
				crate::AccessPolicies::WRITE
			};
			let mut consumption = self.to_vulkan_consumption(Consumption {
				handle: Handles::Image(handle),
				stages: crate::Stages::FRAGMENT,
				access,
				layout: attachment.layout,
			});
			// A read-only depth attachment stays in DEPTH_STENCIL_READ_ONLY_OPTIMAL with both depth-test and
			// shader-sampled read accesses so shaders can sample it alongside hardware depth testing without a transition.
			let layout = self.attachment_layout(attachment);
			if attachment.role() == graphics_hardware_interface::AttachmentRole::ShadingRate {
				// The rasterizer reads the rates before any fragment shades, in their own layout and stage.
				consumption.layout = layout;
				consumption.stages = vk::PipelineStageFlags2::FRAGMENT_SHADING_RATE_ATTACHMENT_KHR;
				consumption.access = vk::AccessFlags2::FRAGMENT_SHADING_RATE_ATTACHMENT_READ_KHR;
			} else if attachment.read_only {
				consumption.layout = layout;
				consumption.stages = vk::PipelineStageFlags2::EARLY_FRAGMENT_TESTS
					| vk::PipelineStageFlags2::LATE_FRAGMENT_TESTS
					| vk::PipelineStageFlags2::FRAGMENT_SHADER;
				consumption.access =
					vk::AccessFlags2::DEPTH_STENCIL_ATTACHMENT_READ | vk::AccessFlags2::SHADER_SAMPLED_READ;
				pass_local_attachments.push(Handles::Image(handle));
			} else if layout == vk::ImageLayout::RENDERING_LOCAL_READ {
				// An attachment that draws read back through input attachments takes the local-read layout for the
				// whole pass, and the fragment shader's input attachment reads join its accesses, so neither an
				// attachment read nor the descriptors that read it need a layout transition inside rendering.
				consumption.layout = layout;
				consumption.stages |= vk::PipelineStageFlags2::FRAGMENT_SHADER;
				consumption.access |= vk::AccessFlags2::INPUT_ATTACHMENT_READ;
				pass_local_attachments.push(Handles::Image(handle));
			}
			consumptions.push(consumption);
		}

		let graphics_stages = if self.device.settings.mesh_shading {
			crate::Stages::VERTEX | crate::Stages::TASK | crate::Stages::MESH | crate::Stages::FRAGMENT
		} else {
			crate::Stages::VERTEX | crate::Stages::FRAGMENT
		};
		let copy_index = self.copy_key().index();
		for set in inputs.sets {
			let set = &self.device.descriptor_sets[set.index() as usize];
			for consumption in &set.copies[copy_index].consumptions {
				// Attachments in read-only depth or local-read layouts keep the layout and access planned above.
				if pass_local_attachments.contains(&consumption.handle) {
					continue;
				}
				let mut access = crate::AccessPolicies::empty();
				let mut resources = consumption.resources;
				while resources != 0 {
					access |= set.layout.resources()[resources.trailing_zeros() as usize].access();
					resources &= resources - 1;
				}
				consumptions.push(self.to_vulkan_consumption(Consumption {
					handle: consumption.handle,
					stages: graphics_stages,
					access,
					layout: consumption.layout,
				}));
			}
		}

		for &buffer in inputs.indirect_buffers {
			let internal = self.get_internal_buffer_handle(buffer);
			consumptions.push(vulkan_consumption(
				Handles::Buffer(internal),
				vk::PipelineStageFlags2::DRAW_INDIRECT,
				vk::AccessFlags2::INDIRECT_COMMAND_READ,
			));
		}
		for &buffer in inputs.vertex_buffers {
			let internal = self.get_internal_buffer_handle(buffer);
			consumptions.push(vulkan_consumption(
				Handles::Buffer(internal),
				vk::PipelineStageFlags2::VERTEX_INPUT,
				vk::AccessFlags2::VERTEX_ATTRIBUTE_READ,
			));
		}
		for &buffer in inputs.index_buffers {
			let internal = self.get_internal_buffer_handle(buffer);
			consumptions.push(vulkan_consumption(
				Handles::Buffer(internal),
				vk::PipelineStageFlags2::INDEX_INPUT,
				vk::AccessFlags2::INDEX_READ,
			));
		}

		let transition_scratch = std::mem::take(&mut self.planned_transitions);
		self.vulkan_consume_resources(transition_scratch, consumptions).apply(self);

		let viewports = [vk::Viewport {
			x: 0.0,
			y: extent.height() as f32,
			width: extent.width() as f32,
			height: -(extent.height() as f32),
			min_depth: 0.0,
			max_depth: 1.0,
		}];
		let render_area = vk::Rect2D::default().extent(vk::Extent2D {
			width: extent.width(),
			height: extent.height(),
		});
		let command_buffer = self.get_command_buffer().command_buffer;
		unsafe {
			self.device.cmd_set_viewport(command_buffer, 0, &viewports);
			self.device.cmd_set_scissor(command_buffer, 0, &[render_area]);
		}
		self.active_render_extent = extent;
		self.render_pass = Some((extent, attachments.iter().copied().collect()));
		self.begin_rendering();
		self
	}

	fn record_buffer_to_image_copy(&self, buffer: vk::Buffer, image: vk::Image, region: vk::BufferImageCopy2) {
		let regions = [region];
		let copy = vk::CopyBufferToImageInfo2::default()
			.src_buffer(buffer)
			.dst_image(image)
			.dst_image_layout(vk::ImageLayout::TRANSFER_DST_OPTIMAL)
			.regions(&regions);
		unsafe {
			self.device
				.cmd_copy_buffer_to_image2(self.get_command_buffer().command_buffer, &copy);
		}
	}
}

impl crate::submission::command_buffer::TransferRecording for CommandBufferRecording<'_> {
	fn frame_key(&self) -> FrameKey {
		self.frame_key.expect(
			"Command buffer recording has no frame key. The most likely cause is that it was created from a command buffer instead of a frame.",
		)
	}

	fn discard_images(&mut self, images: &[graphics_hardware_interface::BaseImageHandle]) {
		for &image in images {
			if !self.initialize_group_member(image) {
				// An image outside a group only loses its contents: its next barrier starts from an undefined layout.
				let handle = Handles::Image(self.get_internal_base_image_handle(image));
				if let Some(state) = self.device.states.get_mut(&handle) {
					let previous = *state;
					state.layout = vk::ImageLayout::UNDEFINED;
					self.undo_states.push((handle, Some(previous)));
				}
			}
		}
	}

	fn clear_images(
		&mut self,
		textures: &[(
			graphics_hardware_interface::BaseImageHandle,
			graphics_hardware_interface::ClearValue,
		)],
	) {
		for (image_handle, _) in textures {
			self.initialize_group_member(*image_handle);
		}
		let transition_scratch = std::mem::take(&mut self.planned_transitions);
		self.consume_resources(
			transition_scratch,
			textures.iter().map(|(image_handle, _)| {
				transfer_consumption(self.image_resource(*image_handle), crate::AccessPolicies::WRITE)
			}),
		)
		.apply(self);

		for (image_handle, clear_value) in textures {
			let image = self.get_image(self.get_internal_base_image_handle(*image_handle));
			// Skip unset textures.
			if image.image.is_null() {
				continue;
			}

			let command_buffer = self.get_command_buffer().command_buffer;
			let range = vk::ImageSubresourceRange::default()
				.aspect_mask(image_aspect_mask(image.format))
				.level_count(vk::REMAINING_MIP_LEVELS)
				.layer_count(vk::REMAINING_ARRAY_LAYERS);
			let layout = vk::ImageLayout::TRANSFER_DST_OPTIMAL;
			let clear = to_clear_value(*clear_value);
			if image.format_.is_depth() {
				assert!(
					matches!(
						clear_value,
						graphics_hardware_interface::ClearValue::None | graphics_hardware_interface::ClearValue::Depth(_)
					),
					"Invalid Vulkan depth image clear. The most likely cause is that a color or integer clear value was given for a depth image. Clear depth images with ClearValue::Depth.",
				);
				// SAFETY: Every clear value sets all of its bytes, so either view of it is initialized.
				unsafe {
					(self.device).cmd_clear_depth_stencil_image(
						command_buffer,
						image.image,
						layout,
						&clear.depth_stencil,
						&[range],
					);
				}
			} else {
				unsafe {
					(self.device).cmd_clear_color_image(command_buffer, image.image, layout, &clear.color, &[range]);
				}
			}
		}
	}

	fn copy_buffers(&mut self, copies: &[crate::BufferCopyDescriptor]) {
		let copies = copies.iter().filter(|copy| copy.size > 0);
		let transition_scratch = std::mem::take(&mut self.planned_transitions);
		let consumption = |buffer, offset: usize, size: usize, access| {
			let handle = self.get_internal_buffer_handle(buffer);
			// A copy that reaches the buffer's end covers the rest of it, so tracking keeps no range past the end, where a
			// later barrier would start outside the buffer.
			let size = if offset + size >= self.get_buffer(handle).size {
				vk::WHOLE_SIZE
			} else {
				size as vk::DeviceSize
			};
			VulkanConsumption {
				range: Some(BufferRange::new(offset as vk::DeviceSize, size)),
				..vulkan_consumption(Handles::Buffer(handle), vk::PipelineStageFlags2::COPY, access)
			}
		};
		let sources = copies.clone().map(|copy| {
			consumption(
				copy.source_buffer,
				copy.source_offset,
				copy.size,
				vk::AccessFlags2::TRANSFER_READ,
			)
		});
		let destinations = copies.clone().map(|copy| {
			consumption(
				copy.destination_buffer,
				copy.destination_offset,
				copy.size,
				vk::AccessFlags2::TRANSFER_WRITE,
			)
		});
		self.vulkan_consume_resources(transition_scratch, sources.chain(destinations))
			.apply(self);

		let command_buffer = self.get_command_buffer().command_buffer;
		for copy in copies {
			let regions = [vk::BufferCopy2::default()
				.src_offset(copy.source_offset as vk::DeviceSize)
				.dst_offset(copy.destination_offset as vk::DeviceSize)
				.size(copy.size as vk::DeviceSize)];
			let copy_buffer_info = vk::CopyBufferInfo2::default()
				.src_buffer(self.get_buffer(self.get_internal_buffer_handle(copy.source_buffer)).buffer)
				.dst_buffer(
					self.get_buffer(self.get_internal_buffer_handle(copy.destination_buffer))
						.buffer,
				)
				.regions(&regions);
			unsafe { self.device.cmd_copy_buffer2(command_buffer, &copy_buffer_info) };
		}
	}

	fn copy_buffer_to_images(&mut self, copies: &[crate::BufferImageCopyDescriptor]) {
		let transition_scratch = std::mem::take(&mut self.planned_transitions);
		self.consume_resources(
			transition_scratch,
			copies.iter().flat_map(|copy| {
				[
					transfer_consumption(self.buffer_resource(copy.source_buffer), crate::AccessPolicies::READ),
					transfer_consumption(self.image_resource(copy.destination_image), crate::AccessPolicies::WRITE),
				]
			}),
		)
		.apply(self);

		for copy in copies {
			let source = self.get_buffer(self.get_internal_buffer_handle(copy.source_buffer));
			let (source_buffer, source_size) = (source.buffer, source.size);
			let destination_image = self.get_image(self.get_internal_base_image_handle(copy.destination_image));
			let layers = destination_image.layers.map_or(1, std::num::NonZeroU32::get);
			let resolved = copy.resolve(
				"Vulkan",
				destination_image.extent,
				destination_image.format_,
				destination_image.mip_levels(),
				layers,
				source_size,
			);
			let (destination_extent, origin) = (resolved.extent, resolved.origin);
			let source_row_count = copy.source_bytes_per_image / copy.source_bytes_per_row;
			let subresource = subresource_layers(image_aspect_mask(destination_image.format), copy.destination_mip_level, layers);
			let region = vk::BufferImageCopy2::default()
				.buffer_offset(copy.source_offset as _)
				.buffer_row_length(buffer_row_length(destination_image.format_, copy.source_bytes_per_row))
				.buffer_image_height(buffer_image_height(destination_image.format_, source_row_count))
				.image_subresource(subresource)
				.image_offset(vk::Offset3D::default().x(origin[0] as i32).y(origin[1] as i32))
				.image_extent(extent_into_vk_extent(destination_extent));
			self.record_buffer_to_image_copy(source_buffer, destination_image.image, region);
		}

		let transition_scratch = std::mem::take(&mut self.planned_transitions);
		self.consume_resources(
			transition_scratch,
			copies.iter().map(|copy| Consumption {
				handle: self.image_resource(copy.destination_image),
				stages: crate::Stages::COMPUTE | crate::Stages::FRAGMENT,
				access: crate::AccessPolicies::READ,
				layout: crate::Layouts::Read,
			}),
		)
		.apply(self);
	}

	fn clear_buffers(&mut self, buffer_handles: &[graphics_hardware_interface::BaseBufferHandle]) {
		let handles = buffer_handles
			.iter()
			.map(|buffer_handle| self.get_internal_buffer_handle(*buffer_handle))
			.collect::<SmallVec<[_; 8]>>();
		self.clear_internal_buffers(&handles);
	}
}

impl crate::submission::command_buffer::ComputeRecording for CommandBufferRecording<'_> {
	fn unordered(&mut self, f: impl FnOnce(&mut Self)) {
		self.unordered_group = Some(SmallVec::new());
		f(self);
		self.unordered_group = None;
	}

	fn build_top_level_acceleration_structure(
		&mut self,
		structure: crate::TopLevelAccelerationStructureHandle,
		instances: &[crate::resources::rt::Instance],
	) {
		self.record_top_level_build(structure, instances);
	}

	fn build_bottom_level_acceleration_structures(&mut self, structures: &[crate::BottomLevelAccelerationStructureHandle]) {
		self.record_bottom_level_builds(structures);
	}
}

impl<'a> crate::submission::command_buffer::CommandBufferRecording for CommandBufferRecording<'a> {
	fn transfer_texture(
		&mut self,
		source: graphics_hardware_interface::ImageOrSwapchain,
	) -> Result<graphics_hardware_interface::TextureCopyHandle, crate::TextureTransferError> {
		match source {
			graphics_hardware_interface::ImageOrSwapchain::Image(handle) => {
				if self.device.images.get(handle.index() as usize).is_none() {
					return Err(crate::TextureTransferError::InvalidSource);
				}
				let source_handle = self.get_internal_base_image_handle(handle);
				self.record_texture_transfer(source_handle, None, None)
			}
			graphics_hardware_interface::ImageOrSwapchain::Swapchain(handle) => {
				let swapchain = self
					.device
					.swapchains
					.get(handle.index() as usize)
					.ok_or(crate::TextureTransferError::InvalidSource)?;
				let image_index = usize::from(swapchain.acquired_image_indices[self.sequence_index as usize]);
				let source_handle = *swapchain
					.images
					.get(image_index)
					.ok_or(crate::TextureTransferError::InvalidSource)?;
				// Native swapchain images keep no extent, and proxied swapchains were declared with the requested uses.
				let extent = Extent::rectangle(swapchain.extent.width, swapchain.extent.height);
				let declared_uses = swapchain.uses_proxy_images.then_some(swapchain.uses);
				self.record_texture_transfer(source_handle, Some(extent), declared_uses)
			}
		}
	}

	fn transfer_texture_with_frame(
		&mut self,
		handle: graphics_hardware_interface::BaseImageHandle,
		frame_offset: i32,
	) -> Result<graphics_hardware_interface::TextureCopyHandle, crate::TextureTransferError> {
		let Some(stored) = self.device.images.get(handle.index() as usize) else {
			return Err(crate::TextureTransferError::InvalidSource);
		};
		crate::resources::descriptors::assert_frame_offset(stored.copies.count(self.device.frames) as usize, frame_offset);
		// Descriptor writes select other frames' copies the same way, so both paths agree on which copy is "previous".
		let source_handle = self.device.resolve_descriptor_image_handle(
			graphics_hardware_interface::ImageHandle(handle),
			self.sequence_index as usize,
			frame_offset,
		);
		self.record_texture_transfer(source_handle, None, None)
	}

	fn begin_render_pass<'p>(
		&'p mut self,
		inputs: crate::submission::command_buffer::RenderPassInputs<'_>,
	) -> &'p mut (impl crate::submission::command_buffer::RasterizationRenderPassMode<'p> + use<'a, 'p>) {
		self.open_render_pass(inputs)
	}

	fn blit_image(
		&mut self,
		source_image: graphics_hardware_interface::BaseImageHandle,
		source_layout: crate::Layouts,
		destination_image: graphics_hardware_interface::BaseImageHandle,
		destination_layout: crate::Layouts,
	) {
		let source = self.get_internal_base_image_handle(source_image);
		let destination = self.get_internal_base_image_handle(destination_image);
		self.record_blit(source, source_layout, destination, destination_layout);
	}
}

impl CommandBufferRecording<'_> {
	/// Zero-fills whole buffer copies, each by its private handle, and leaves them written by a transfer.
	///
	/// [`crate::submission::command_buffer::CommandBufferRecording::clear_buffers`] clears this frame's copy of public buffers
	/// through it, and every recording first clears the new buffers [`Context::queue_buffer_clear`] queued.
	pub(crate) fn clear_internal_buffers(&mut self, handles: &[BufferHandle]) {
		self.transition(
			handles
				.iter()
				.map(|&handle| transfer_consumption(Handles::Buffer(handle), crate::AccessPolicies::WRITE)),
		);

		for &handle in handles {
			let buffer = self.get_buffer(handle).buffer;
			if buffer.is_null() {
				continue;
			}

			unsafe {
				self.device
					.cmd_fill_buffer(self.get_command_buffer().command_buffer, buffer, 0, vk::WHOLE_SIZE, 0);
			}
			self.set_state(
				Handles::Buffer(handle),
				TransitionState::new(
					vk::PipelineStageFlags2::TRANSFER,
					vk::AccessFlags2::TRANSFER_WRITE,
					vk::ImageLayout::UNDEFINED,
				),
			);
		}
	}

	/// Ends a recording that belongs to no frame and submits it on its queue, signaling `synchronizer`'s fence.
	///
	/// [`Context::record_workload`] calls it, then waits for the fence, so the workload is complete when that returns.
	pub(crate) fn submit_workload(mut self, synchronizer_handle: crate::resources::synchronizer::SynchronizerHandle) {
		let completion = crate::backends::vulkan::Completion::Synchronizer(synchronizer_handle);
		self.finish(completion);

		let command_buffer = self.get_command_buffer();
		let command_buffer_infos = [vk::CommandBufferSubmitInfo::default().command_buffer(command_buffer.command_buffer)];
		let submit_info = vk::SubmitInfo2::default().command_buffer_infos(&command_buffer_infos);
		let synchronizer = &self.device.synchronizers[synchronizer_handle.index() as usize];

		unsafe {
			self.device.reset_fences(&[synchronizer.fence]).expect(
				"Failed to reset the Vulkan workload synchronizer. The most likely cause is that the fence is invalid or still in use. Wait for the previous workload before recording another.",
			);
			let vk_queue = self.device.device.vk_queues[command_buffer.vk_queue_index]
				.lock()
				.expect("Failed to lock Vulkan queue for workload submission. The most likely cause is that another thread panicked while holding the queue lock. Fix the panic on that thread.");
			self.device
				.queue_submit2(*vk_queue, &[submit_info], synchronizer.fence)
				.expect("Failed to submit a Vulkan workload. The most likely cause is that the command buffer was not recorded for this queue, or the device was lost. Check the validation layers' output.");
		}
		self.device.synchronizers[synchronizer_handle.index() as usize].armed = true;
		self.device.settle_recording_reads(completion);
		for handle in &self.texture_readbacks {
			self.device
				.texture_readbacks
				.mark_submitted(*handle, Some(synchronizer_handle));
		}
	}
}

impl CommandBufferRecording<'_> {
	/// Records one copy of a resolved image into CPU-readable staging.
	///
	/// Swapchains override the image's `extent`, and proxied swapchains its `declared_uses`, which are the uses the
	/// public source was created with.
	fn record_texture_transfer(
		&mut self,
		source_handle: ImageHandle,
		extent: Option<Extent>,
		declared_uses: Option<crate::Uses>,
	) -> Result<graphics_hardware_interface::TextureCopyHandle, crate::TextureTransferError> {
		let image = self
			.device
			.images
			.get(source_handle.index() as usize)
			.ok_or(crate::TextureTransferError::InvalidSource)?;
		let format = image.format_;
		let extent = extent.unwrap_or(image.extent);
		let declared_uses = declared_uses.unwrap_or(image.uses);
		let array_layers = image.layers.map_or(1, std::num::NonZeroU32::get);
		let source_image = image.image;
		let aspect_mask = image_aspect_mask(image.format);
		if image.format == vk::Format::UNDEFINED {
			return Err(crate::TextureTransferError::UnsupportedFormat(format));
		}
		let layout = crate::context::texture_transfer_layout(format, extent, array_layers, declared_uses)?;
		let size = layout
			.bytes_per_image
			.checked_mul(layout.depth_slices)
			.ok_or(crate::TextureTransferError::UnsupportedLayout)?;
		let (staging, allocation, _, pointer) = self.device.create_dedicated_buffer(
			None,
			size,
			vk::BufferUsageFlags::TRANSFER_DST | vk::BufferUsageFlags::SHADER_DEVICE_ADDRESS,
			crate::HostAccess::Read,
		);
		let staging = staging.resource;

		// Register staging before state tracking so unwinding the recording can reclaim every native object.
		let handle = self.device.texture_readbacks.insert(TextureReadbackStorage {
			buffer: staging,
			allocation,
			pointer: crate::backends::vulkan::MappedMemoryPointer(pointer),
			extent,
			format,
			bytes_per_row: layout.bytes_per_row,
			bytes_per_image: layout.bytes_per_image,
			size,
		});
		self.texture_readbacks.push(handle);

		self.transition([transfer_consumption(
			Handles::Image(source_handle),
			crate::AccessPolicies::READ,
		)]);
		let regions = [vk::BufferImageCopy2::default()
			.image_subresource(subresource_layers(aspect_mask, 0, 1))
			.image_extent(extent_into_vk_extent(extent))];
		let copy = vk::CopyImageToBufferInfo2::default()
			.src_image(source_image)
			.src_image_layout(vk::ImageLayout::TRANSFER_SRC_OPTIMAL)
			.dst_buffer(staging)
			.regions(&regions);
		// Waiting on the fence only makes the copy available; mapped host reads also need it made visible to the host.
		let host_read_barriers = [vk::BufferMemoryBarrier2::default()
			.src_stage_mask(vk::PipelineStageFlags2::TRANSFER)
			.src_access_mask(vk::AccessFlags2::TRANSFER_WRITE)
			.dst_stage_mask(vk::PipelineStageFlags2::HOST)
			.dst_access_mask(vk::AccessFlags2::HOST_READ)
			.src_queue_family_index(vk::QUEUE_FAMILY_IGNORED)
			.dst_queue_family_index(vk::QUEUE_FAMILY_IGNORED)
			.buffer(staging)
			.size(vk::WHOLE_SIZE)];
		let command_buffer = self.get_command_buffer().command_buffer;
		unsafe {
			self.device.cmd_copy_image_to_buffer2(command_buffer, &copy);
			self.device.cmd_pipeline_barrier2(
				command_buffer,
				&vk::DependencyInfo::default().buffer_memory_barriers(&host_read_barriers),
			);
		}

		Ok(handle)
	}
}
