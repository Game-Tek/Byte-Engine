use super::super::*;

impl Device {
	/// Binds native DX12 vertex buffer views for raster input assembly.
	pub(crate) fn bind_vertex_buffers_native(
		&mut self,
		command_buffer_handle: CommandBufferHandle,
		buffer_descriptors: &[BufferDescriptor],
		sequence_index: u8,
	) {
		let command_list = self.command_list(command_buffer_handle);

		let mut views = SmallVec::<[D3D12_VERTEX_BUFFER_VIEW; 8]>::new();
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
			self.transition_tracked_buffer(&command_list, &resource, BufferBarrierState::VERTEX_BUFFER);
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

		unsafe {
			command_list.IASetVertexBuffers(0, Some(&views));
		}
		self.mark_command_buffer_work(command_buffer_handle);
	}

	/// Binds a native DX12 index buffer view for raster input assembly.
	pub(crate) fn bind_index_buffer_native(
		&mut self,
		command_buffer_handle: CommandBufferHandle,
		buffer_descriptor: &BufferDescriptor,
		sequence_index: u8,
	) {
		let command_list = self.command_list(command_buffer_handle);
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

		unsafe {
			self.transition_tracked_buffer(&command_list, &resource, BufferBarrierState::INDEX_BUFFER);
			command_list.IASetIndexBuffer(Some(&view));
		}
		self.mark_command_buffer_work(command_buffer_handle);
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
		let command_list = self.command_list(command_buffer_handle);
		unsafe {
			command_list.DrawInstanced(vertex_count, instance_count, first_vertex, first_instance);
		}
		self.mark_command_buffer_work(command_buffer_handle);
	}

	/// Encodes a native DX12 non-indexed draw whose counts come from one record of a GPU buffer.
	pub(crate) fn draw_indirect_native<const N: usize>(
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
			D3D12_INDIRECT_ARGUMENT_TYPE_DRAW,
			crate::submission::command_buffer::indirect_entry_range::<[u32; 4], N>(entry_index),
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
		let command_list = self.command_list(command_buffer_handle);
		unsafe {
			command_list.DrawIndexedInstanced(index_count, instance_count, first_index, vertex_offset, first_instance);
		}
		self.mark_command_buffer_work(command_buffer_handle);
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
		let command_list = self.command_list(command_buffer_handle);
		unsafe {
			command_list.DispatchMesh(x, y, z);
		}
		self.mark_command_buffer_work(command_buffer_handle);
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
		);
	}

	/// Returns a stable RTV, or DSV for a depth format, over some layers of one native resource, and keeps its heap
	/// alive with the recording.
	pub(crate) fn retained_attachment_view(
		&mut self,
		command_buffer_handle: CommandBufferHandle,
		resource: &ID3D12Resource,
		format: Formats,
		array_layers: u32,
		first_layer: u32,
		layer_count: u32,
		read_only: bool,
	) -> D3D12_CPU_DESCRIPTOR_HANDLE {
		let view = self.materialize_attachment_views(resource, format, array_layers, read_only);
		// Mapping the selection to its slot also validates the requested layers.
		let slot = Self::attachment_descriptor_slot(array_layers, first_layer, layer_count);
		let handle = self.descriptor_cpu_handle(&view, Self::attachment_heap_type(format), slot);
		self.retain_descriptor_heap(command_buffer_handle, &view);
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

	/// Returns the heap holding every attachment view of one image, one for each layer range, creating them on first
	/// use.
	pub(crate) fn materialize_attachment_views(
		&mut self,
		resource: &ID3D12Resource,
		format: Formats,
		array_layers: u32,
		read_only: bool,
	) -> DescriptorHeap {
		let native_format = Self::dxgi_format(format).expect(
			"Unsupported DX12 attachment format. The most likely cause is that the attachment uses a format without a native RTV or DSV mapping.",
		);
		let key = AttachmentViewKey {
			resource: Self::native_resource_key(resource),
			format: native_format.0,
			read_only: format.is_depth() && read_only,
		};
		if let Some(view) = self.attachment_views.get(&key) {
			return view.clone();
		}

		let heap_type = Self::attachment_heap_type(format);
		let descriptor_count = Self::attachment_descriptor_count(array_layers);
		let heap = self.create_cpu_descriptor_heap(heap_type, descriptor_count);
		for slot in 0..descriptor_count {
			let (first_layer, layer_count) = Self::attachment_descriptor_layers(array_layers, slot);
			let handle = self.descriptor_cpu_handle(&heap, heap_type, slot);
			unsafe {
				if format.is_depth() {
					let descriptor = Self::depth_stencil_view_desc(format, array_layers, first_layer, layer_count, read_only);
					self.device.CreateDepthStencilView(resource, Some(&descriptor), handle);
				} else {
					let descriptor = Self::render_target_view_desc(format, array_layers, first_layer, layer_count);
					self.device.CreateRenderTargetView(resource, Some(&descriptor), handle);
				}
			}
		}
		self.attachment_views.insert(key, heap.clone());
		heap
	}

	/// Creates the attachment views of a newly created image resource that render targets or depth targets use.
	pub(crate) fn materialize_image_attachment_views(
		&mut self,
		resource: &ID3D12Resource,
		format: Formats,
		uses: Uses,
		array_layers: u32,
	) {
		if uses.intersects(Uses::RenderTarget | Uses::DepthStencil) {
			self.materialize_attachment_views(resource, format, array_layers, false);
		}
	}

	/// Returns the value an attachment is cleared to when its pass starts, or `None` when it loads or discards.
	fn attachment_clear(attachment: &AttachmentInformation) -> Option<ClearValue> {
		match attachment.load {
			crate::LoadOp::Clear(clear) => Some(clear),
			crate::LoadOp::Load | crate::LoadOp::Discard => None,
		}
	}

	/// Binds native DX12 render target views for the color and depth attachments of a render pass of `extent`, and
	/// sets its shading-rate attachment as the screen-space rate image.
	pub(crate) fn bind_render_targets_native(
		&mut self,
		command_buffer_handle: CommandBufferHandle,
		extent: Extent,
		attachments: &[AttachmentInformation],
		sequence_index: u8,
	) {
		AttachmentInformation::render_pass_layer_count(attachments);
		let command_list = self.command_list(command_buffer_handle);
		// A pass that clears or discards an attachment gives an image-group member new contents.
		for attachment in attachments {
			if let (crate::ImageOrSwapchain::Image(image), false) = (attachment.target, attachment.loads()) {
				if self.image_groups.member(image).is_some() {
					self.initialize_image_contents(image, sequence_index);
				}
			}
		}

		let mut targets = SmallVec::<[RenderTargetAttachment; 8]>::new();
		let mut shading_rate_image = None;
		for attachment in attachments {
			let format = self.attachment_format(attachment);
			attachment.check_format(format);
			let Some((image_handle, resource)) =
				self.attachment_render_target_resource(command_buffer_handle, attachment, sequence_index)
			else {
				continue;
			};
			if attachment.role() == crate::AttachmentRole::ShadingRate {
				// The shading-rate constructor only takes images, so the attachment always has an image handle.
				let image_handle = image_handle.expect("A shading-rate attachment targets an image.");
				let image = &self.images[image_handle.index() as usize];
				AttachmentInformation::check_shading_rate_image(self.shading_rate, extent, image.extent, image.uses);
				shading_rate_image = Some((image_handle, resource));
				continue;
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
				depth: attachment.role() == crate::AttachmentRole::Depth,
			});
		}
		if targets.is_empty() && shading_rate_image.is_none() {
			return;
		}
		// Integer images clear through a UAV; every other color target clears as a float render target.
		let integer_clear = |target: &RenderTargetAttachment| {
			target
				.image_handle
				.filter(|_| matches!(target.clear, Some(ClearValue::Integer(..))) && target.format == Formats::U32)
		};

		// Plan attachment transitions before recording any clears so independent attachments share one native
		// Barrier call. Integer render targets transition through UAV for their clear.
		let mut attachment_barriers = EnhancedBarrierBatch::default();
		for target in &targets {
			let (state, writes) = if target.depth && target.read_only {
				(TextureBarrierState::DEPTH_READ, false)
			} else if target.depth {
				(TextureBarrierState::DEPTH_WRITE, true)
			} else if integer_clear(target).is_some() {
				(TextureBarrierState::unordered_access(D3D12_BARRIER_SYNC_CLEAR_UNORDERED_ACCESS_VIEW), true)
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
		// The rasterizer reads the rate image at draw time, which validates its state, so it moves with the targets.
		if let Some((image_handle, resource)) = &shading_rate_image {
			self.transition_tracked_image_into(
				*image_handle,
				resource,
				TextureBarrierState::SHADING_RATE_SOURCE,
				false,
				&mut attachment_barriers,
			);
		}
		attachment_barriers.submit(&command_list);
		if let Some((_, resource)) = &shading_rate_image {
			// The pipeline's 1 × 1 base rate passes through the per-primitive stage, which draws never set, and the
			// image's rate overrides it. `end_render_pass_native` restores full-rate shading.
			let combiners = [
				d3d12::D3D12_SHADING_RATE_COMBINER_PASSTHROUGH,
				d3d12::D3D12_SHADING_RATE_COMBINER_OVERRIDE,
			];
			unsafe {
				command_list.RSSetShadingRate(d3d12::D3D12_SHADING_RATE_1X1, Some(combiners.as_ptr()));
				command_list.RSSetShadingRateImage(resource);
			}
		}

		let mut handles = SmallVec::<[D3D12_CPU_DESCRIPTOR_HANDLE; 8]>::new();
		let mut depth_handle = None;
		let mut post_clear_barriers = EnhancedBarrierBatch::default();
		for target in &targets {
			let handle = self.retained_attachment_view(
				command_buffer_handle,
				&target.resource,
				target.format,
				target.array_layers,
				target.first_layer,
				target.layer_count,
				target.read_only,
			);
			match (target.clear, integer_clear(target)) {
				(Some(clear), _) if target.depth => unsafe {
					command_list.ClearDepthStencilView(handle, D3D12_CLEAR_FLAG_DEPTH, clear.depth_or(1.0), 0, None);
				},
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
				(Some(clear), None) => unsafe {
					command_list.ClearRenderTargetView(handle, &clear.to_rgba_f32(), None);
				},
				(None, _) => {}
			}
			if target.depth {
				depth_handle = Some(handle);
			} else {
				handles.push(handle);
			}
		}
		post_clear_barriers.submit(&command_list);

		unsafe {
			command_list.OMSetRenderTargets(
				handles.len() as u32,
				(!handles.is_empty()).then_some(handles.as_ptr()),
				false,
				depth_handle
					.as_ref()
					.map(|handle| handle as *const D3D12_CPU_DESCRIPTOR_HANDLE),
			);
		}
		self.mark_command_buffer_work(command_buffer_handle);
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
		let command_list = self.command_list(command_buffer_handle);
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
					command_buffer_handle,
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
		barriers.submit(&command_list);

		unsafe {
			command_list.OMSetRenderTargets(
				handles.len() as u32,
				(!handles.is_empty()).then_some(handles.as_ptr()),
				false,
				depth_handle
					.as_ref()
					.map(|handle| handle as *const D3D12_CPU_DESCRIPTOR_HANDLE),
			);
		}
		self.mark_command_buffer_work(command_buffer_handle);
	}

	/// Returns a null RTV of `format`, which reads and writes nothing, creating it on first use.
	///
	/// `OMSetRenderTargets` copies the descriptor when it's called, so the view needs no retaining by recordings.
	fn null_render_target_view(&mut self, format: Formats) -> D3D12_CPU_DESCRIPTOR_HANDLE {
		let native_format = Self::dxgi_format(format).expect(
			"Unsupported DX12 attachment format. The most likely cause is that the attachment uses a format without a native RTV mapping.",
		);
		if let Some(heap) = self.null_render_target_views.get(&native_format.0) {
			return heap.cpu_start;
		}
		let heap = self.create_cpu_descriptor_heap(D3D12_DESCRIPTOR_HEAP_TYPE_RTV, 1);
		let descriptor = Self::render_target_view_desc(format, 1, 0, 1);
		unsafe {
			self.device
				.CreateRenderTargetView(None::<&ID3D12Resource>, Some(&descriptor), heap.cpu_start);
		}
		let handle = heap.cpu_start;
		self.null_render_target_views.insert(native_format.0, heap);
		handle
	}

	pub(crate) fn end_render_pass_native(&mut self, command_buffer_handle: CommandBufferHandle) {
		let command_list = self.command_list(command_buffer_handle);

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
		let command_list = self.command_list(command_buffer_handle);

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
		let command_list = self.command_list(command_buffer_handle);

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

	/// Binds a pipeline's root signature, its pipeline state or ray-tracing state object, and its raster topology.
	pub(crate) fn bind_pipeline_native_state(
		&mut self,
		command_buffer_handle: CommandBufferHandle,
		pipeline_handle: PipelineHandle,
	) {
		let command_list = self.command_list(command_buffer_handle);
		let Some(pipeline) = self.pipelines.get(pipeline_handle.index() as usize) else {
			return;
		};

		if let Some(layout) = self.pipeline_layouts.get(pipeline.layout.index() as usize) {
			unsafe {
				match pipeline.kind {
					PipelineKind::Compute | PipelineKind::RayTracing => {
						command_list.SetComputeRootSignature(&layout.root_signature)
					}
					PipelineKind::Raster => command_list.SetGraphicsRootSignature(&layout.root_signature),
				}
			}
		}
		match &pipeline.native {
			NativePipeline::State(pipeline_state) => unsafe { command_list.SetPipelineState(pipeline_state) },
			NativePipeline::RayTracing(ray_tracing) => unsafe { command_list.SetPipelineState1(&ray_tracing.state_object) },
		}
		if matches!(pipeline.kind, PipelineKind::Raster) {
			let topology = match pipeline.topology {
				crate::resources::pipelines::raster::PrimitiveTopology::TriangleList => D3D_PRIMITIVE_TOPOLOGY_TRIANGLELIST,
				crate::resources::pipelines::raster::PrimitiveTopology::LineList => D3D_PRIMITIVE_TOPOLOGY_LINELIST,
			};
			unsafe { command_list.IASetPrimitiveTopology(topology) };
			// D3D12 reads vertex strides from the views, so vertex buffers bound before the pipeline take its strides now.
			let command_buffer = &mut self.command_buffers[command_buffer_handle.index() as usize];
			command_buffer.vertex_strides.clone_from(&pipeline.vertex_strides);
			let mut restrided = false;
			for (slot, view) in command_buffer.vertex_buffer_views.iter_mut().enumerate() {
				let stride = pipeline.vertex_strides.get(slot).copied().unwrap_or(0);
				restrided |= view.StrideInBytes != stride;
				view.StrideInBytes = stride;
			}
			if restrided {
				unsafe { command_list.IASetVertexBuffers(0, Some(&command_buffer.vertex_buffer_views)) };
			}
		}
	}
}
