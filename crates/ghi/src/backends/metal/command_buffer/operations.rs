use objc2_metal::{MTLComputePipelineState as _, MTLVisibleFunctionTable as _};

use super::*;
use crate::backends::metal::resources::acceleration_structures::{self as structures, BottomLevel, INSTANCE_DESCRIPTOR_SIZE};
use crate::resources::rt::BuildState;

/// Validates the tile size and threadgroup memory reservation passed to `start_tiled_render_pass`.
fn validate_tiled_render_pass_config(tile: u32, threadgroup_memory: u32) -> Result<TilePassConfig, String> {
	if !matches!(tile, 16 | 32) {
		return Err(format!(
			"Invalid Metal render-pass tile size {tile}. The most likely cause is a tile size Metal render passes do not accept. Pass 16 or 32 to start_tiled_render_pass."
		));
	}
	if !threadgroup_memory.is_multiple_of(16) {
		return Err(format!(
			"Invalid Metal render-pass threadgroup memory reservation {threadgroup_memory}. The most likely cause is a byte count not rounded up to Metal's 16-byte alignment. Round threadgroup_memory up to a multiple of 16."
		));
	}
	Ok(TilePassConfig {
		tile,
		threadgroup_memory_bytes: threadgroup_memory,
	})
}

/// Validates that a tile pipeline matches the open render pass's tile configuration and color attachment formats.
fn validate_in_pass_tile_pipeline(
	pass_tile_config: Option<TilePassConfig>,
	pass_color_formats: &[crate::Formats],
	tile_size: u32,
	threadgroup_memory: &[u32],
	pipeline_outputs: &[crate::Formats],
) -> Result<(), String> {
	let Some(config) = pass_tile_config else {
		return Err(format!(
			"Metal in-pass tile dispatch requires a tiled render pass. The most likely cause is calling bind_tile_pipeline inside a pass opened with start_render_pass instead of start_tiled_render_pass. Start the pass with start_tiled_render_pass(..., {tile_size}, ...)."
		));
	};
	if config.tile != tile_size {
		return Err(format!(
			"Metal in-pass tile pipeline expects {tile_size}x{tile_size} tiles, but the render pass was started with {}x{} tiles. The most likely cause is a mismatch between the tile shader's tile size and start_tiled_render_pass. Pass {tile_size} as the tile size to start_tiled_render_pass.",
			config.tile, config.tile,
		));
	}
	let required_memory: u32 = threadgroup_memory.iter().sum();
	if required_memory > config.threadgroup_memory_bytes {
		return Err(format!(
			"Metal in-pass tile pipeline requires {required_memory} bytes of threadgroup memory, but the render pass reserved only {} bytes. The most likely cause is under-sizing the reservation passed to start_tiled_render_pass. Reserve at least {required_memory} bytes in start_tiled_render_pass.",
			config.threadgroup_memory_bytes,
		));
	}
	if pass_color_formats != pipeline_outputs {
		return Err(format!(
			"Metal in-pass tile pipeline color formats {pipeline_outputs:?} do not match the open render pass color attachments {pass_color_formats:?}. The most likely cause is omitting an attachment format or ordering them differently from start_tiled_render_pass. Create the tile pipeline with every color attachment format of the render pass in attachment order."
		));
	}
	Ok(())
}

impl CommandBufferRecording<'_> {
	/// Opens a render pass, optionally locking tile dimensions and reserving threadgroup memory for tile dispatches.
	fn open_render_pass(
		&mut self,
		operation: &str,
		label: &str,
		extent: Extent,
		attachments: &[graphics_hardware_interface::AttachmentInformation],
		tile_config: Option<TilePassConfig>,
		set_viewport: bool,
	) -> &mut Self {
		self.end_encoder_outside_render_pass(operation);

		let render_target_array_length =
			graphics_hardware_interface::AttachmentInformation::render_pass_layer_count(attachments);
		assert!(
			graphics_hardware_interface::AttachmentInformation::shading_rate_attachment(attachments).is_none(),
			"Metal render pass received a shading-rate attachment. The most likely cause is attaching a rate image without checking Context::shading_rate_support, which is None on Metal. Shade raster passes at full rate on Metal."
		);
		let layered = attachments.first().is_some_and(|attachment| attachment.is_layered());
		let attachments = attachments
			.iter()
			.map(|attachment| {
				// A swapchain resolves to its image for this frame, which presentation copies to the drawable.
				let surface = self.surface(attachment.target, 0).expect(MISSING_SURFACE);
				if let Some(layer) = attachment.layer {
					assert!(
						layer < surface.array_layers,
						"Render-pass attachment layer is out of bounds. The most likely cause is that the selected layer does not exist in the target image. layer={layer}, available_layers={}",
						surface.array_layers,
					);
				}
				let layer_count = attachment.layer_count();
				assert!(
					attachment.first_layer + layer_count <= surface.array_layers,
					"Render-pass attachment layer range is out of bounds. The most likely cause is that layered rendering requested layers the target image does not provide. first_layer={}, requested_layers={layer_count}, available_layers={}",
					attachment.first_layer,
					surface.array_layers,
				);
				// A layer of an array image is rendered through a 2D view of that layer, and a layer range that does not start
				// at the first layer through a 2D array view of that range.
				let (texture, format, first) = (&surface.texture, surface.format, attachment.first_layer);
				let view = match attachment.layer {
					Some(layer) if surface.array_layers > 1 => Some(texture_view(texture, format, 0, layer..layer + 1, false)),
					None if first > 0 => Some(texture_view(texture, format, 0, first..first + layer_count, true)),
					_ => None,
				};
				(attachment, surface, view)
			})
			.collect::<SmallVec<[_; 8]>>();

		let rpd = mtl::MTL4RenderPassDescriptor::new();
		if layered {
			rpd.setRenderTargetArrayLength(render_target_array_length as _);
		}
		// A pass without attachments rasterizes at the extent the caller gives, with one sample per pixel. Its fragments
		// write only through storage resources, such as image atomics.
		if attachments.is_empty() {
			rpd.setRenderTargetWidth(extent.width() as _);
			rpd.setRenderTargetHeight(extent.height() as _);
			// SAFETY: one sample per pixel is a count every Metal device supports.
			unsafe { rpd.setDefaultRasterSampleCount(1) };
		}

		let mut color_index = 0;
		let mut has_read_only_depth = false;
		let mut color_formats = SmallVec::<[crate::Formats; 8]>::new();
		for (attachment, surface, view) in &attachments {
			attachment.check_format(surface.format);
			let depth = attachment.role() == graphics_hardware_interface::AttachmentRole::Depth;
			has_read_only_depth |= attachment.read_only;
			if !depth {
				color_formats.push(surface.format);
			}
			let target = view.as_ref().unwrap_or(&surface.texture);
			// Direct drawables are not tracked by `retain_tracked_use`, so retain them on this command buffer now.
			self.retain_surface_drawable(surface.resource);
			// Attachment tracking retains managed images, but a layer view is a separate object nothing else retains.
			if let Some(view) = view {
				self.command_buffer.retain_allocation(&**view);
			}
			attach(
				&rpd,
				&mut color_index,
				target,
				depth,
				attachment.clear_value(),
				utils::load_action(attachment.load),
				utils::store_action(attachment.store),
			);
		}

		if let Some(config) = tile_config {
			rpd.setTileWidth(config.tile as _);
			rpd.setTileHeight(config.tile as _);
			if config.threadgroup_memory_bytes > 0 {
				rpd.setThreadgroupMemoryLength(config.threadgroup_memory_bytes as _);
			}
		}

		let rce = self.command_buffer.renderCommandEncoderWithDescriptor(&rpd).expect(
			"Metal 4 render command encoder creation failed. The most likely cause is that the command buffer could not start the render pass.",
		);
		let mut render_pass = RenderPass::new(rce, extent);
		render_pass.has_read_only_depth = has_read_only_depth;
		render_pass.color_formats = color_formats;
		render_pass.tile_config = tile_config;
		self.begin_encoder(
			ActiveEncoder::Render(render_pass),
			label,
			attachments.iter().map(|(_, surface, _)| surface.resource),
		);

		let stages = if tile_config.is_some() {
			mtl::MTLStages::Fragment | mtl::MTLStages::Tile
		} else {
			mtl::MTLStages::Fragment
		};
		self.track_render_attachments(
			attachments
				.iter()
				.map(|(attachment, surface, _)| (*attachment, surface)),
			stages,
		);

		if set_viewport {
			let rce = self.render_encoder(operation);
			rce.setViewport(mtl::MTLViewport {
				originX: 0.0,
				originY: 0.0,
				width: extent.width() as f64,
				height: extent.height() as f64,
				znear: 0.0,
				zfar: 1.0,
			});
			rce.setScissorRect(mtl::MTLScissorRect {
				x: 0,
				y: 0,
				width: extent.width() as _,
				height: extent.height() as _,
			});
		}

		self
	}

	/// Binds the open pass's extent and the bound tile pipeline's threadgroup memory arguments, then dispatches one
	/// threadgroup per tile without ending the render encoder.
	fn encode_tile_dispatch(&mut self, operation: &str) {
		self.note_command();
		self.prepare_draw(operation, []);
		let pipeline_handle = self.bound_pipeline.unwrap_or_else(|| {
			panic!(
				"No pipeline bound. The most likely cause is that {operation} was called before binding a tile pipeline."
			)
		});
		// The pipelines outlive the recording, so the tile state does not borrow `self`.
		let pipelines = self.device.pipelines;
		let tile = pipelines[pipeline_handle.index() as usize].tile().unwrap_or_else(|| {
			panic!(
				"Metal {operation} found no tile pipeline bound. The most likely cause is that a non-tile pipeline was bound before dispatching tiles. Bind a tile pipeline with bind_tile_pipeline or start_tile_pass."
			)
		});
		let threads = tile.threads;
		let extent = self.active_render_pass(operation).extent;
		let extent = [extent.width(), extent.height()];
		let (page, offset) = self
			.commit
			.upload_arena
			.upload(self.device.metal_device, bytemuck::bytes_of(&extent));
		let address = page.gpu_address + offset as u64;
		self.command_buffer.retain_allocation(&*page.buffer);
		self.set_stage_buffer_address(ArgumentTableStage::Tile, TILE_EXTENT_BINDING_INDEX, address);

		let encoder = self.render_encoder(operation);
		// Threadgroup arguments follow one another in the memory the pass reserved.
		let mut tg_offset = 0;
		for (index, &length) in tile.threadgroup_memory.iter().enumerate() {
			// SAFETY: Every length and so every offset is a multiple of 16, and they sum within the pass's reservation.
			unsafe { encoder.setThreadgroupMemoryLength_offset_atIndex(length as _, tg_offset as _, index as _) };
			tg_offset += length;
		}
		encoder.dispatchThreadsPerTile(utils::mtl_size(threads));
	}

	/// Records one copy of a transfer source, or another frame's copy of a per-frame image, into shared staging.
	fn record_texture_transfer(
		&mut self,
		source: graphics_hardware_interface::ImageOrSwapchain,
		frame_offset: i32,
	) -> Result<graphics_hardware_interface::TextureCopyHandle, crate::TextureTransferError> {
		// A swapchain's surface reports the swapchain's uses, which the layout checks for a transfer source.
		let surface = self
			.surface(source, frame_offset)
			.ok_or(crate::TextureTransferError::InvalidSource)?;
		let resource_use = surface.resource_use(None, mtl::MTLStages::Blit, crate::AccessPolicies::READ);
		let Surface {
			resource,
			texture: source_texture,
			format,
			extent,
			array_layers,
			uses,
		} = surface;
		let layout = crate::context::texture_transfer_layout(format, extent, array_layers, uses)?;
		let (native_bytes_per_row, native_bytes_per_image) =
			crate::resources::image::aligned_copy_pitches(layout.bytes_per_row, layout.row_count)
				.ok_or(crate::TextureTransferError::UnsupportedLayout)?;
		let size = native_bytes_per_image
			.checked_mul(layout.depth_slices)
			.ok_or(crate::TextureTransferError::UnsupportedLayout)?;
		let compact_size = layout
			.bytes_per_image
			.checked_mul(layout.depth_slices)
			.ok_or(crate::TextureTransferError::UnsupportedLayout)?;
		// Mapping fills every reserved byte, so the vector is only reserved here.
		let mut bytes = Vec::new();
		bytes
			.try_reserve_exact(compact_size)
			.map_err(|_| crate::TextureTransferError::AllocationFailed)?;
		let staging = self
			.device
			.metal_device
			.newBufferWithLength_options(size, mtl::MTLResourceOptions::StorageModeShared)
			.ok_or(crate::TextureTransferError::AllocationFailed)?;
		if let Some(label) = source_texture.label() {
			staging.setLabel(Some(&NSString::from_str(&format!("{label} Readback"))));
		}

		let transfer_encoder = self.ensure_compute_encoder().clone();
		self.retain_surface_drawable(resource);
		self.consume_resources([resource_use]);
		// Hazard tracking never sees the staging buffer, so the command retains it here.
		self.command_buffer.retain_allocation(&*staging);
		// SAFETY: The layout admits only single-layer sources, and the readback buffer holds every depth slice of the
		// source's base level.
		unsafe {
			transfer_encoder.copyFromTexture_sourceSlice_sourceLevel_sourceOrigin_sourceSize_toBuffer_destinationOffset_destinationBytesPerRow_destinationBytesPerImage(
				source_texture.as_ref(),
				0,
				0,
				mtl::MTLOrigin { x: 0, y: 0, z: 0 },
				utils::mtl_size(extent),
				staging.as_ref(),
				0,
				native_bytes_per_row as _,
				native_bytes_per_image as _,
			);
		}

		let handle = self.commit.texture_readbacks.insert(context::TextureReadbackStorage {
			buffer: staging,
			bytes,
			extent,
			format,
			layout,
			native_bytes_per_row,
		});
		self.texture_readbacks.push(handle);
		Ok(handle)
	}

	/// Resolves `size` bytes of one acceleration-structure build input to a Metal address range and its tracked access.
	///
	/// Metal 4 reads build inputs by GPU address, so consuming the returned use is what makes the buffer resident.
	fn resolve_acceleration_structure_buffer(
		&self,
		buffer: &crate::BufferDescriptor,
		size: usize,
		access: crate::AccessPolicies,
	) -> (mtl::MTL4BufferRange, synchronization::MetalResourceUse) {
		let offset = buffer.offset;
		let handle = self.get_internal_buffer_handle(buffer.buffer);
		let buffer = self.device.buffers.resource(handle);

		// The offset and size come from the caller's build description, so the end is checked before it is compared.
		let range_end = offset.checked_add(size).expect(
			"Metal acceleration structure build range overflowed. The most likely cause is an out-of-range buffer offset in the build description. Pass an offset inside the buffer.",
		);
		assert!(
			range_end <= buffer.size,
			"Metal acceleration structure build range exceeds its buffer. The most likely cause is that the build description declares more geometry than the buffer holds. range_end={range_end}, buffer_size={}",
			buffer.size,
		);

		(
			mtl::MTL4BufferRange {
				bufferAddress: buffer.gpu_address + offset as u64,
				length: size as u64,
			},
			synchronization::MetalResourceUse::buffer(handle, offset, size, mtl::MTLStages::AccelerationStructure, access),
		)
	}

	/// Resolves one indirect argument record to its GPU address and the read `stages` make of it.
	fn resolve_indirect_record(
		&self,
		buffer_handle: graphics_hardware_interface::BaseBufferHandle,
		entry: std::ops::Range<usize>,
		stages: mtl::MTLStages,
	) -> (mtl::MTLGPUAddress, synchronization::MetalResourceUse) {
		let handle = self.get_internal_buffer_handle(buffer_handle);
		let buffer = self.device.buffers.resource(handle);
		assert!(
			entry.end <= buffer.size,
			"Metal indirect entry exceeds the buffer. The most likely cause is that the typed buffer metadata does not match its native allocation. entry_end={}, buffer_size={}",
			entry.end,
			buffer.size,
		);
		let record_use =
			synchronization::MetalResourceUse::buffer(handle, entry.start, entry.len(), stages, crate::AccessPolicies::READ);
		(buffer.gpu_address + entry.start as u64, record_use)
	}

	/// Returns the Metal draw primitive type of the currently bound raster pipeline.
	fn bound_primitive_type(&self) -> mtl::MTLPrimitiveType {
		let pipeline = self.bound_pipeline.expect(
			"No pipeline bound. The most likely cause is that a draw was recorded before bind_raster_pipeline.",
		);
		utils::primitive_type(self.device.pipelines[pipeline.index() as usize].raster().topology)
	}

	/// Returns the threads of one object and one mesh threadgroup of the mesh pipeline a prepared draw bound.
	fn mesh_threadgroup_sizes(&self) -> (mtl::MTLSize, mtl::MTLSize) {
		let pipeline = self.bound_pipeline.expect(
			"No pipeline bound. The most likely cause is that a mesh dispatch was recorded before bind_raster_pipeline.",
		);
		let raster = self.device.pipelines[pipeline.index() as usize].raster();
		let mesh = raster.mesh_threadgroup_size.expect(
			"Metal mesh dispatch requires mesh threadgroup metadata. The most likely cause is that the mesh shader was not generated with Metal mesh threadgroup size metadata.",
		);
		(
			utils::mtl_size(raster.object_threadgroup_size.unwrap_or(Extent::new(1, 1, 1))),
			utils::mtl_size(mesh),
		)
	}

	/// Encodes the copies that compact bottom-level structures into the storage that replaced theirs.
	///
	/// Each copy writes its structure's slot, so the top-level builds recorded after it on the queue wait for it.
	pub(in crate::backends::metal) fn compact_acceleration_structures(&mut self, copies: &[structures::CompactionCopy]) {
		for copy in copies {
			let encoder = self.ensure_compute_encoder().clone();
			self.consume_resources([synchronization::MetalResourceUse::bottom_level(
				copy.slot,
				crate::AccessPolicies::WRITE,
			)]);
			self.command_buffer.retain_allocation(&*copy.source);
			self.command_buffer.retain_allocation(&*copy.destination);
			// SAFETY: Both structures are retained and pinned resident, they do not overlap, and the destination was
			// sized for the compacted size Metal reported once the source's build completed.
			unsafe {
				encoder.copyAndCompactAccelerationStructure_toAccelerationStructure(&copy.source, &copy.destination);
			}
			self.note_bottom_level_work();
		}
	}
}

impl TransferRecordingTrait for CommandBufferRecording<'_> {
	fn frame_key(&self) -> graphics_hardware_interface::FrameKey {
		self.frame_key.expect(
			"Command buffer recording has no frame key. The most likely cause is that it was created from a command buffer instead of a frame.",
		)
	}

	fn discard_images(&mut self, images: &[graphics_hardware_interface::BaseImageHandle]) {
		// Metal has no image layouts, and hazard tracking already orders a member's next access after every access to
		// the heap bytes it shares, so discarding only records that the member holds new contents.
		for &image in images {
			self.commit.image_groups.initialize(image);
		}
	}

	fn clear_images(
		&mut self,
		textures: &[(
			graphics_hardware_interface::BaseImageHandle,
			graphics_hardware_interface::ClearValue,
		)],
	) {
		if textures.is_empty() {
			return;
		}

		self.end_encoder_outside_render_pass("clear_images");

		let mut batch = SmallVec::<[(ImageHandle, graphics_hardware_interface::ClearValue); 9]>::new();
		for (handle, clear_value) in textures {
			let image_handle = self.get_internal_image_handle(*handle);
			self.commit.image_groups.initialize(*handle);
			let images = self.device.images;
			let description = |handle| &images.resource(handle).description;
			let is_depth = description(image_handle).format.is_depth();
			// A batch shares the extent and layer count of its first image, and has at most one depth and eight color
			// attachments.
			let in_kind = batch
				.iter()
				.filter(|&&(other, _)| description(other).format.is_depth() == is_depth);
			let compatible = batch.first().is_none_or(|&(first, _)| {
				description(first).extent == description(image_handle).extent
					&& description(first).array_layers == description(image_handle).array_layers
					&& !batch.iter().any(|(other, _)| *other == image_handle)
					&& in_kind.count() < if is_depth { 1 } else { 8 }
			});

			if !compatible {
				self.encode_image_clear_batch(&batch);
				batch.clear();
			}
			batch.push((image_handle, *clear_value));
		}

		self.encode_image_clear_batch(&batch);
	}

	fn clear_buffers(&mut self, buffer_handles: &[graphics_hardware_interface::BaseBufferHandle]) {
		for &buffer_handle in buffer_handles {
			self.clear_buffer(self.get_internal_buffer_handle(buffer_handle));
		}
	}

	fn copy_buffers(&mut self, copies: &[crate::BufferCopyDescriptor]) {
		for copy in copies.iter().filter(|copy| copy.size > 0) {
			let transfer_encoder = self.ensure_compute_encoder().clone();
			let source_handle = self.get_internal_buffer_handle(copy.source_buffer);
			let destination_handle = self.get_internal_buffer_handle(copy.destination_buffer);
			let source = &self.device.buffers.resource(source_handle).buffer;
			let destination = &self.device.buffers.resource(destination_handle).buffer;

			self.consume_resources([
				synchronization::MetalResourceUse::buffer(
					source_handle,
					copy.source_offset,
					copy.size,
					mtl::MTLStages::Blit,
					crate::AccessPolicies::READ,
				),
				synchronization::MetalResourceUse::buffer(
					destination_handle,
					copy.destination_offset,
					copy.size,
					mtl::MTLStages::Blit,
					crate::AccessPolicies::WRITE,
				),
			]);
			// SAFETY: Source and destination ranges were bounds-checked above and reference distinct transfer regions.
			unsafe {
				transfer_encoder.copyFromBuffer_sourceOffset_toBuffer_destinationOffset_size(
					source,
					copy.source_offset as _,
					destination,
					copy.destination_offset as _,
					copy.size as _,
				);
			}
		}
	}

	fn copy_buffer_to_images(&mut self, copies: &[crate::BufferImageCopyDescriptor]) {
		for copy in copies {
			let transfer_encoder = self.ensure_compute_encoder().clone();
			let source_handle = self.get_internal_buffer_handle(copy.source_buffer);
			let destination_handle = self.get_internal_image_handle(copy.destination_image);
			let source = self.device.buffers.resource(source_handle);
			let destination = self.device.images.resource(destination_handle);
			let description = destination.description;

			let resolved = copy.resolve(
				"Metal",
				description.extent,
				description.format,
				description.mip_levels(),
				description.array_layers,
				source.size,
			);
			let (copy_extent, origin) = (resolved.extent, resolved.origin);
			assert_eq!(
				copy.source_offset % crate::TEXTURE_COPY_PITCH_ALIGNMENT,
				0,
				"Metal texture copy source offset alignment mismatch. The most likely cause is that the staging allocator did not provide a 256-byte aligned texture upload offset. format={:?}, extent={copy_extent:?}",
				description.format,
			);
			assert_eq!(
				(copy.source_bytes_per_row, copy.source_bytes_per_image),
				(resolved.layout.padded_bytes_per_row, resolved.layout.padded_bytes_per_image),
				"Metal texture copy pitch mismatch. The most likely cause is that upload preparation and Metal copy recording disagree about BC block row padding or padded rows per image. format={:?}, extent={copy_extent:?}",
				description.format,
			);
			let (bytes_per_layer, source_size) = (resolved.bytes_per_layer, resolved.total_bytes);
			assert!(
				copy.source_offset.saturating_add(source_size) <= source.size,
				"Metal texture copy source buffer is too small. The most likely cause is that the staging buffer allocation is smaller than the recorded texture copy. source_size={}, source_offset={}, format={:?}, extent={copy_extent:?}",
				source.size,
				copy.source_offset,
				description.format,
			);
			self.consume_resources([
				synchronization::MetalResourceUse::buffer(
					source_handle,
					copy.source_offset,
					source_size,
					mtl::MTLStages::Blit,
					crate::AccessPolicies::READ,
				),
				synchronization::MetalResourceUse::image(
					destination_handle,
					Some(copy.destination_mip_level),
					None,
					mtl::MTLStages::Blit,
					crate::AccessPolicies::WRITE,
				),
			]);

			let source_extent = utils::mtl_size(copy_extent);
			let destination_origin = mtl::MTLOrigin {
				x: origin[0] as _,
				y: origin[1] as _,
				z: 0,
			};

			for slice in 0..description.array_layers as usize {
				let source_offset = copy.source_offset + slice * bytes_per_layer;

				// SAFETY: The source layout and destination subresource were validated before recording this copy.
				unsafe {
					transfer_encoder.copyFromBuffer_sourceOffset_sourceBytesPerRow_sourceBytesPerImage_sourceSize_toTexture_destinationSlice_destinationLevel_destinationOrigin(
						&source.buffer,
						source_offset as _,
						copy.source_bytes_per_row as _,
						copy.source_bytes_per_image as _,
						source_extent,
						&destination.texture,
						slice,
						copy.destination_mip_level as _,
						destination_origin,
					);
				}
			}
		}
	}
}

impl ComputeRecordingTrait for CommandBufferRecording<'_> {
	fn unordered(&mut self, f: impl FnOnce(&mut Self)) {
		// Metal 4 orders nothing inside an encoder by itself, so leaving out the barriers is all the group needs.
		self.resource_tracker.begin_unordered();
		f(self);
		self.resource_tracker.end_unordered();
	}

	fn build_top_level_acceleration_structure(
		&mut self,
		structure: crate::TopLevelAccelerationStructureHandle,
		instances: &[crate::resources::rt::Instance],
	) {
		let frame_key = self.frame_key.unwrap_or_else(|| crate::resources::rt::outside_frame("Metal"));
		let copy = frame_key.sequence_index;
		// Phase 1 reads the structures while it writes the instance records. The structures and the upload pages are
		// separate fields of the commit, so both stay borrowed until the records are written.
		let structures = &*self.commit.acceleration_structures;
		let top_level = structures.top_level(structure);
		crate::resources::rt::check_instance_count("Metal", instances.len(), top_level.max_instance_count);
		if copy as usize >= top_level.copies.len() {
			crate::resources::rt::missing_frame_copy("Metal");
		}
		let build_scratch_size = top_level.build_scratch_size as usize;
		let epoch = structures.epoch;

		// Metal reads the instance records while the build runs, so they live in the frame's upload pages, which stay
		// untouched until the frame completes.
		let (page, offset) = self
			.commit
			.upload_arena
			.allocate(self.device.metal_device, instances.len().max(1) * INSTANCE_DESCRIPTOR_SIZE);
		for (index, instance) in instances.iter().enumerate() {
			let bottom_level = structures.bottom_level(instance.bottom_level);
			crate::resources::rt::check_instance("Metal", instance, bottom_level.build_state != BuildState::Unbuilt);
			let record = structures::instance_record(instance, bottom_level.resource_id);
			// SAFETY: The allocation holds a record for every instance, and upload pages are CPU-visible shared memory.
			unsafe {
				page.contents
					.add(offset + index * INSTANCE_DESCRIPTOR_SIZE)
					.cast::<mtl::MTLIndirectAccelerationStructureInstanceDescriptor>()
					.write_unaligned(record);
			}
		}
		let descriptor = structures::instance_descriptor(
			mtl::MTL4BufferRange {
				bufferAddress: page.gpu_address + offset as u64,
				length: (instances.len() * INSTANCE_DESCRIPTOR_SIZE) as u64,
			},
			instances.len(),
		);
		self.command_buffer.retain_allocation(&*page.buffer);
		let (scratch, scratch_range) = self
			.commit
			.scratch_arena
			.allocate(self.device.metal_device, build_scratch_size);
		self.command_buffer.retain_allocation(&**scratch);

		// Phase 2 encodes the build, which needs the whole recording.
		let encoder = self.ensure_compute_encoder().clone();
		// Reading every bottom-level slot orders the build after the bottom-level builds and compactions before it.
		self.consume_resources([
			synchronization::MetalResourceUse::every_bottom_level(),
			synchronization::MetalResourceUse::top_level(
				structure,
				copy,
				mtl::MTLStages::AccelerationStructure,
				crate::AccessPolicies::WRITE,
			),
		]);
		let target = self.commit.acceleration_structures.top_level_copy(structure, copy);
		// SAFETY: The copy was sized for the structure's maximum instance count, which bounds this build; the scratch
		// range covers the size Metal reported for it; the records name bottom-level structures that stay pinned
		// resident; and the copy and every buffer are retained.
		unsafe {
			encoder.buildAccelerationStructure_descriptor_scratchBuffer(target, &descriptor, scratch_range);
		}
		self.builds.top_levels.push((structure, copy, epoch));
	}

	fn build_bottom_level_acceleration_structures(&mut self, handles: &[crate::BottomLevelAccelerationStructureHandle]) {
		if handles.is_empty() {
			return;
		}
		// Each build writes only its structure's slot, so the builds run without barriers between them.
		for &handle in handles {
			// Phase 1 claims the build and copies what encoding reads, so encoding can borrow the whole recording.
			let bottom_level = self.commit.acceleration_structures.bottom_level_mut(handle);
			crate::resources::rt::check_unbuilt("Metal", bottom_level.build_state == BuildState::Unbuilt);
			bottom_level.build_state = BuildState::Recorded;
			let geometries = bottom_level
				.geometries
				.iter()
				.copied()
				.collect::<SmallVec<[crate::resources::rt::TriangleGeometry; 4]>>();
			let build_scratch_size = bottom_level.build_scratch_size;
			self.command_buffer.retain_allocation(&*bottom_level.structure);

			// Phase 2 resolves the geometry and encodes the build.
			let mut uses = SmallVec::<[synchronization::MetalResourceUse; 8]>::new();
			let descriptor = structures::primitive_descriptor(&geometries, |buffer, size| {
				let (range, resource_use) =
					self.resolve_acceleration_structure_buffer(buffer, size, crate::AccessPolicies::READ);
				uses.push(resource_use);
				range
			});
			let (scratch, scratch_range) = self
				.commit
				.scratch_arena
				.allocate(self.device.metal_device, build_scratch_size);
			self.command_buffer.retain_allocation(&**scratch);

			let encoder = self.ensure_compute_encoder().clone();
			let slot = crate::graphics_hardware_interface::slots::Slots::<BottomLevel>::index(handle.bits());
			self.consume_resources(uses.into_iter().chain([synchronization::MetalResourceUse::bottom_level(
				slot,
				crate::AccessPolicies::WRITE,
			)]));
			let bottom_level = self.commit.acceleration_structures.bottom_level(handle);
			// SAFETY: The structure was sized for this geometry at creation, the scratch range covers the size Metal
			// reported for it, and the structure and every buffer are retained and resident.
			unsafe {
				encoder.buildAccelerationStructure_descriptor_scratchBuffer(
					&bottom_level.structure,
					&descriptor,
					scratch_range,
				);
			}
			self.note_bottom_level_work();
		}

		// The compacted sizes read what the builds wrote, so they follow all of them after one barrier. They land in
		// the upload pages, which stay untouched until the recording completes and the context reads them.
		let size_bytes = size_of::<u64>();
		let (page, offset) = self
			.commit
			.upload_arena
			.allocate(self.device.metal_device, handles.len() * size_bytes);
		let size_buffer = page.buffer.clone();
		let size_address = page.gpu_address + offset as u64;
		self.command_buffer.retain_allocation(&*size_buffer);
		for (index, &handle) in handles.iter().enumerate() {
			let encoder = self.ensure_compute_encoder().clone();
			self.consume_resources([synchronization::MetalResourceUse::bottom_level(
				crate::graphics_hardware_interface::slots::Slots::<BottomLevel>::index(handle.bits()),
				crate::AccessPolicies::READ,
			)]);
			let bottom_level = self.commit.acceleration_structures.bottom_level(handle);
			let size_offset = offset + index * size_bytes;
			// SAFETY: The structure is retained and resident, and the range is eight bytes of a retained shared page.
			unsafe {
				encoder.writeCompactedAccelerationStructureSize_toBuffer(
					&bottom_level.structure,
					mtl::MTL4BufferRange {
						bufferAddress: size_address + (index * size_bytes) as u64,
						length: size_bytes as u64,
					},
				);
			}
			self.note_bottom_level_work();
			self.builds.bottom_levels.push(structures::RecordedBuild {
				handle,
				size_buffer: size_buffer.clone(),
				size_offset,
			});
		}
	}
}

impl<'a> CommandBufferRecordingTrait for CommandBufferRecording<'a> {
	fn upscale(&mut self, upscaler: crate::upscaler::TemporalUpscalerHandle, inputs: &crate::upscaler::Inputs) {
		use objc2_metal::{MTL4CommandEncoder as _, MTLTexture as _};
		use objc2_metal_fx::{MTL4FXTemporalScaler as _, MTLFXTemporalScalerBase as _};

		// The context's upscalers and images outlive the recording, so holding them does not borrow it.
		let (upscalers, images) = (self.device.upscalers, self.device.images);
		let state = upscalers.get(upscaler.index() as usize).expect(
			"Temporal upscaler is missing. The most likely cause is that the handle came from another context. Build the upscaler with the context that records it.",
		);
		assert_eq!(
			inputs.reactive.is_some(),
			state.reactive,
			"Temporal upscaler '{}' got a reactive mask it wasn't built for, or lacks one it was. The most likely cause is a mismatch between `upscaler::Builder::reactive_format` and `upscaler::Inputs::reactive`. Pass a reactive image exactly when the upscaler was built with a reactive format.",
			state.name
		);
		let scaler = &state.scaler;
		let color = self.get_internal_image_handle(inputs.color);
		let depth = self.get_internal_image_handle(inputs.depth);
		let motion = self.get_internal_image_handle(inputs.motion);
		let reactive = inputs.reactive.map(|image| self.get_internal_image_handle(image));
		let output = self.get_internal_image_handle(inputs.output);
		let texture = |image: ImageHandle| &*images.resource(image).texture;

		// MetalFX rejects textures without the usage it reports, so name the GHI use that adds it.
		// SAFETY: The usage queries only read the scaler's fixed configuration.
		let required = unsafe {
			[
				(color, scaler.colorTextureUsage(), "color"),
				(depth, scaler.depthTextureUsage(), "depth"),
				(motion, scaler.motionTextureUsage(), "motion"),
				(output, scaler.outputTextureUsage(), "output"),
			]
		};
		for (image, usage, role) in required {
			let actual = texture(image).usage();
			assert!(
				actual.contains(usage),
				"Temporal upscaler '{}' can't use the {role} image '{}': it has texture usage {actual:?} and MetalFX needs {usage:?}. The most likely cause is an image built without the `ghi::Uses` MetalFX reads or writes through. Add `Uses::Storage` to an output image and `Uses::Image` to an input image.",
				state.name,
				images.resource(image).name.as_deref().unwrap_or_default()
			);
		}

		let read = |image: ImageHandle, stages: mtl::MTLStages| {
			synchronization::MetalResourceUse::image(image, None, None, stages, crate::AccessPolicies::READ)
		};
		let uses = |stages: mtl::MTLStages| {
			let mut uses = SmallVec::<[synchronization::MetalResourceUse; 5]>::new();
			uses.extend([color, depth, motion].map(|image| read(image, stages)));
			uses.extend(reactive.map(|image| read(image, stages)));
			uses.push(synchronization::MetalResourceUse::image(
				output,
				None,
				None,
				stages,
				crate::AccessPolicies::WRITE,
			));
			uses
		};

		// MetalFX encodes its own encoders, and the textures sit in untracked heaps, so it can't see the barriers
		// GHI plans. Plan them on a compute encoder of our own instead, then update the scaler's fence after that
		// encoder's work: the barrier holds the encoder's stages until the inputs' writers finish, and MetalFX waits
		// for the fence before it reads them.
		let encoder = self.ensure_compute_encoder().clone();
		let stages = mtl::MTLStages::Dispatch | mtl::MTLStages::Blit;
		self.consume_resources(uses(stages));
		encoder.updateFence_afterEncoderStages(&state.fence, stages);
		self.end_encoder_outside_render_pass("a temporal upscale");

		let command_buffer: &ProtocolObject<dyn mtl::MTL4CommandBuffer> = &self.command_buffer;
		// SAFETY: Every texture is retained by the recording through the uses consumed above, the scaler was built
		// for these formats and extents, and no encoder of this command buffer is open.
		unsafe {
			scaler.setColorTexture(Some(texture(color)));
			scaler.setDepthTexture(Some(texture(depth)));
			scaler.setMotionTexture(Some(texture(motion)));
			scaler.setReactiveMaskTexture(reactive.map(texture));
			scaler.setOutputTexture(Some(texture(output)));
			scaler.setInputContentWidth(inputs.content_extent.width() as usize);
			scaler.setInputContentHeight(inputs.content_extent.height() as usize);
			scaler.setJitterOffsetX(inputs.jitter[0]);
			scaler.setJitterOffsetY(inputs.jitter[1]);
			scaler.setMotionVectorScaleX(inputs.motion_scale[0]);
			scaler.setMotionVectorScaleY(inputs.motion_scale[1]);
			scaler.setPreExposure(inputs.pre_exposure);
			scaler.setReset(inputs.reset);
			scaler.setFence(Some(&state.fence));
			scaler.encodeToCommandBuffer(command_buffer);
		}

		// Record the scaler's accesses as an encoder of their own, so later commands order after it with a queue
		// barrier, and later writes to its inputs, such as a target sharing their memory, wait for its reads.
		let scope = self.next_encoder_scope();
		let mut scaler_uses = uses(mtl::MTLStages::All);
		for resource_use in scaler_uses.iter_mut() {
			*resource_use = resource_use.in_group_memory(images);
		}
		synchronization::MetalResourceTracker::consolidate_in_place(&mut scaler_uses);
		// MetalFX already waits for the fence, so the barrier this plans has nowhere to go and isn't needed.
		let _ = self.resource_tracker.consume_consolidated(scope, &scaler_uses);
	}

	fn begin_render_pass<'p>(
		&'p mut self,
		inputs: RenderPassInputs<'_>,
	) -> &'p mut (impl RasterizationRenderPassMode<'p> + use<'a, 'p>) {
		match inputs.tile {
			Some((tile, threadgroup_memory)) => {
				let config = validate_tiled_render_pass_config(tile, threadgroup_memory)
					.unwrap_or_else(|message| panic!("{message}"));
				self.open_render_pass(
					"tiled_render_pass",
					"Render",
					inputs.extent,
					inputs.attachments,
					Some(config),
					true,
				)
			}
			None => self.open_render_pass("render_pass", "Render", inputs.extent, inputs.attachments, None, true),
		}
	}

	/// Starts a render pass whose tile size is the pipeline's tile, with the pipeline's threadgroup memory reserved,
	/// and binds the pipeline.
	///
	/// The pass draws nothing, so attachment accesses happen at the tile stage and its load and store actions.
	fn start_tile_pass(
		&mut self,
		pipeline_handle: graphics_hardware_interface::PipelineHandle,
		extent: Extent,
		outputs: &[graphics_hardware_interface::AttachmentInformation],
	) -> &mut Self
	where
		Self: BoundTilePipelineMode,
	{
		// The pipelines outlive the recording, so the tile state does not borrow it.
		let pipelines = self.device.pipelines;
		let tile = pipelines[pipeline_handle.index() as usize].tile().unwrap_or_else(|| {
			panic!(
				"Metal start_tile_pass received pipeline {pipeline_handle:?}, which is not a tile pipeline. The most likely cause is that a compute or raster pipeline handle was passed. Create the pipeline with create_tile_pipeline."
			)
		});
		assert!(
			outputs.len() == tile.outputs.len(),
			"Metal start_tile_pass received {} outputs for a tile pipeline that writes {}. The most likely cause is an output left out or added. Pass one attachment per pipeline output, in output order.",
			outputs.len(),
			tile.outputs.len(),
		);
		for (index, output) in outputs.iter().enumerate() {
			let surface = self.surface(output.target, 0).expect(MISSING_SURFACE);
			assert!(
				surface.format == tile.outputs[index],
				"Metal start_tile_pass output {index} is {:?}, and the tile pipeline writes {:?} there. The most likely cause is an image of another format than the pipeline was created for. Create the pipeline for the outputs' formats.",
				surface.format,
				tile.outputs[index],
			);
			assert!(
				output.role() == graphics_hardware_interface::AttachmentRole::Color,
				"Metal start_tile_pass output {index} isn't a color attachment. The most likely cause is a depth or shading-rate attachment passed as a tile output. Attach every output with AttachmentInformation::color."
			);
		}
		let config = TilePassConfig {
			tile: tile.tile,
			threadgroup_memory_bytes: tile.threadgroup_memory.iter().sum(),
		};
		self.open_render_pass("start_tile_pass", "Tile", extent, outputs, Some(config), false);
		self.bind_pipeline(pipeline_handle)
	}

	fn transfer_texture(
		&mut self,
		source: graphics_hardware_interface::ImageOrSwapchain,
	) -> Result<graphics_hardware_interface::TextureCopyHandle, crate::TextureTransferError> {
		self.record_texture_transfer(source, 0)
	}

	fn transfer_texture_with_frame(
		&mut self,
		image: graphics_hardware_interface::BaseImageHandle,
		frame_offset: i32,
	) -> Result<graphics_hardware_interface::TextureCopyHandle, crate::TextureTransferError> {
		let copies = self.device.images.chain(image).count();
		crate::resources::descriptors::assert_frame_offset(copies, frame_offset);
		self.record_texture_transfer(image.into(), frame_offset)
	}

	fn blit_image(
		&mut self,
		source_image: graphics_hardware_interface::BaseImageHandle,
		_source_layout: crate::Layouts,
		destination_image: graphics_hardware_interface::BaseImageHandle,
		_destination_layout: crate::Layouts,
	) {
		let source_internal = self.get_internal_image_handle(source_image);
		let destination_internal = self.get_internal_image_handle(destination_image);

		let source_texture = &self.device.images.resource(source_internal).texture;
		let destination_texture = &self.device.images.resource(destination_internal).texture;
		let transfer_encoder = self.ensure_compute_encoder().clone();
		self.consume_resources([
			synchronization::MetalResourceUse::image(
				source_internal,
				None,
				None,
				mtl::MTLStages::Blit,
				crate::AccessPolicies::READ,
			),
			synchronization::MetalResourceUse::image(
				destination_internal,
				None,
				None,
				mtl::MTLStages::Blit,
				crate::AccessPolicies::WRITE,
			),
		]);

		// SAFETY: Both textures are retained, format-compatible, and tracked for opposing copy accesses.
		unsafe {
			transfer_encoder.copyFromTexture_toTexture(source_texture, destination_texture);
		}
	}
}

impl CommonCommandBufferMode for CommandBufferRecording<'_> {
	fn bind_compute_pipeline(
		&mut self,
		pipeline_handle: graphics_hardware_interface::PipelineHandle,
	) -> &mut impl BoundComputePipelineMode {
		self.bind_pipeline(pipeline_handle)
	}

	fn bind_ray_tracing_pipeline(
		&mut self,
		pipeline_handle: graphics_hardware_interface::PipelineHandle,
	) -> &mut impl BoundRayTracingPipelineMode {
		self.bind_pipeline(pipeline_handle)
	}

	fn start_region(&mut self, _write_label: impl FnOnce(&mut crate::submission::command_buffer::DebugLabelWriter) -> std::fmt::Result) {
		if self.device.debug_labels {
			let mut label = crate::submission::command_buffer::DebugLabelWriter::new();
			_write_label(&mut label).expect("Invalid debug label. The label closure most likely failed while formatting.");
			let name = NSString::from_str(label.as_str());

			if let Some(state) = self.encoder.as_mut() {
				state.encoder.common().pushDebugGroup(&name);
				state.debug_region_depth += 1;
			}
			self.debug_regions.push(name);
		}
	}

	fn end_region(&mut self) {
		if self.device.debug_labels {
			self.debug_regions.pop().expect(
				"Unbalanced Metal debug region. The most likely cause is that end_region was called without start_region.",
			);

			if let Some(state) = self.encoder.as_mut() {
				state.encoder.common().popDebugGroup();
				state.debug_region_depth -= 1;
			}
		}
	}

	fn start_counter(&mut self, counter: crate::CounterHandle) {
		if let Some(slot) = self
			.commit
			.counters
			.start(crate::submission::counters::frame_sequence(self.frame_key), counter)
		{
			self.write_timestamp(slot);
		}
	}

	fn end_counter(&mut self, counter: crate::CounterHandle) {
		if let Some(slot) = self
			.commit
			.counters
			.end(crate::submission::counters::frame_sequence(self.frame_key), counter)
		{
			self.write_timestamp(slot);
		}
	}
}

impl<'p> RasterizationRenderPassMode<'p> for CommandBufferRecording<'_> {
	fn bind_raster_pipeline(
		&mut self,
		pipeline_handle: graphics_hardware_interface::PipelineHandle,
	) -> &mut impl BoundRasterizationPipelineMode<'p> {
		self.bind_pipeline(pipeline_handle)
	}

	fn bind_screen_pipeline(
		&mut self,
		pipeline_handle: graphics_hardware_interface::PipelineHandle,
	) -> &mut impl BoundScreenPipelineMode<'p> {
		let pipeline = &self.device.pipelines[pipeline_handle.index() as usize].pipeline;
		if !matches!(pipeline, PipelineState::Raster(raster) if raster.screen) {
			crate::resources::pipelines::screen::not_a_screen_pipeline(pipeline_handle);
		}
		self.bind_pipeline(pipeline_handle)
	}

	fn bind_tile_pipeline(
		&mut self,
		pipeline_handle: graphics_hardware_interface::PipelineHandle,
	) -> &mut (impl BoundPassPipelineLayoutMode<'p> + RasterizationRenderPassMode<'p>) {
		let tile = self.device.pipelines[pipeline_handle.index() as usize].tile().unwrap_or_else(|| {
			panic!(
				"Metal bind_tile_pipeline received pipeline {pipeline_handle:?}, which is not a tile pipeline. The most likely cause is that a raster or compute pipeline handle was passed. Create the pipeline with create_tile_pipeline."
			)
		});
		let pass = self.active_render_pass("bind_tile_pipeline");
		if let Err(message) = validate_in_pass_tile_pipeline(
			pass.tile_config,
			&pass.color_formats,
			tile.tile,
			&tile.threadgroup_memory,
			&tile.outputs,
		) {
			panic!("{message}");
		}
		self.bind_pipeline(pipeline_handle)
	}

	fn dispatch_tile_threads(&mut self) {
		self.encode_tile_dispatch("dispatch_tile_threads");
		self.record_render_attachment_writes();
	}

	fn bind_vertex_buffers(&mut self, buffers: &[crate::PassVertexBuffer<'p>]) {
		assert!(
			buffers.len() <= PUSH_CONSTANT_BINDING_INDEX as usize,
			"Too many Metal vertex buffers were bound. The most likely cause is that ordinary vertex bindings overlap the reserved push-constant or argument-buffer slots."
		);
		let bindings = buffers
			.iter()
			.map(|buffer| (buffer.descriptor.buffer, buffer.descriptor.offset))
			.collect::<SmallVec<[_; 8]>>();
		if self.bound_vertex_buffers != bindings {
			self.bound_vertex_buffers = bindings;
			// An open pass applies them before its next draw; a pass that begins later applies them as it begins.
			if let Some(EncoderState {
				encoder: ActiveEncoder::Render(pass),
				..
			}) = &mut self.encoder
			{
				pass.vertex_buffers_dirty = true;
			}
		}
	}

	fn bind_index_buffer(&mut self, buffer: crate::PassIndexBuffer<'p>) {
		let index_type = buffer.descriptor.index_type.expect(
			"Missing index buffer type. The most likely cause is that bind_index_buffer was called with a BufferDescriptor that did not specify index_type(DataTypes::U16) or index_type(DataTypes::U32).",
		);

		self.bound_index_buffer = Some((buffer.descriptor.buffer, buffer.descriptor.offset, index_type));
	}

	fn set_scissor(&mut self, origin: [u32; 2], extent: Extent) {
		let pass = self.active_render_pass("set_scissor");
		// Metal rejects scissors outside the render target, so clamp to the pass extent.
		let (origin, extent) = crate::clamp_scissor(origin, extent, pass.extent);
		pass.encoder.setScissorRect(mtl::MTLScissorRect {
			x: origin[0] as _,
			y: origin[1] as _,
			width: extent.width() as _,
			height: extent.height() as _,
		});
	}

	fn read_attachments(&mut self, _attachments: &[u8]) {
		// Programmable blending orders a pixel's fragments in submission order, so a later draw's `[[color(N)]]` read
		// already sees what earlier draws of the pass wrote there.
		self.active_render_pass("read_attachments");
	}

	fn end_render_pass(&mut self) {
		self.end_encoder();
	}
}

impl BoundPipelineLayoutMode for CommandBufferRecording<'_> {
	fn bind_descriptor_sets(&mut self, sets: &[graphics_hardware_interface::DescriptorSetHandle]) -> &mut Self {
		self.bound_pipeline.expect(
			"No pipeline is bound. The most likely cause is that bind_descriptor_sets was called before binding a pipeline.",
		);
		// Binding replaces the complete flat set union; native argument-buffer work is deferred until execution.
		if self.bound_descriptor_set_roots.as_slice() != sets {
			self.bound_descriptor_set_roots.clear();
			self.bound_descriptor_set_roots.extend_from_slice(sets);
			self.bound_descriptor_sets.clear();
			for &descriptor_set_handle in sets {
				let resolved = self
					.commit
					.descriptor_sets
					.nth_handle(descriptor_set_handle, self.sequence_index as usize);
				// The version is read before each command, since writes can follow the bind.
				self.bound_descriptor_sets.push((resolved, 0));
			}
		}
		self
	}

	fn write_push_constant<T: crate::Pod>(&mut self, offset: u32, data: T) {
		self.bound_pipeline.expect(
			"No pipeline bound. The most likely cause is that write_push_constant was called before binding a pipeline.",
		);
		let end = offset as usize + std::mem::size_of::<T>();

		// Binding a pipeline sizes the push-constant storage to its layout.
		assert!(
			end <= self.push_constant_data.len(),
			"Push constant write exceeds the Metal pipeline layout push constant storage. The most likely cause is that the write offset or type size does not match the pipeline's declared push constant ranges.",
		);

		self.push_constant_data[offset as usize..end].copy_from_slice(bytemuck::bytes_of(&data));

		if let Some(state) = self.encoder.as_mut() {
			state.push_constants_dirty = true;
		}
	}
}

impl<'p> BoundPassPipelineLayoutMode<'p> for CommandBufferRecording<'_> {
	fn bind_descriptor_sets(&mut self, sets: &[crate::PassDescriptorSet<'p>]) -> &mut Self {
		let handles: SmallVec<[graphics_hardware_interface::DescriptorSetHandle; 8]> =
			sets.iter().map(|set| set.handle).collect();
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
		self.note_command();
		self.use_bound_vertex_buffers();
		self.prepare_draw("draw", []);
		self.apply_bound_vertex_buffers();
		let primitive_type = self.bound_primitive_type();
		// SAFETY: An active render encoder exists and the validated vertex range belongs to the bound pipeline.
		unsafe {
			self.render_encoder("draw")
				.drawPrimitives_vertexStart_vertexCount_instanceCount_baseInstance(
					primitive_type,
					first_vertex as _,
					vertex_count as _,
					instance_count as _,
					first_instance as _,
				);
		}
		self.record_render_attachment_writes();
	}

	fn draw_indexed(
		&mut self,
		index_count: u32,
		instance_count: u32,
		first_index: u32,
		vertex_offset: i32,
		first_instance: u32,
	) {
		self.note_command();
		let (buffer_handle, offset, index_type) = self
			.bound_index_buffer
			.expect("No index buffer bound. The most likely cause is that draw_indexed was called before bind_index_buffer.");
		let internal_buffer = self.get_internal_buffer_handle(buffer_handle);
		let buffer = self.device.buffers.resource(internal_buffer);
		let index_size = index_type.size();
		// The bound offset comes from the caller unchecked, so the range is computed with checked arithmetic: a wrapped
		// sum could pass the bounds assertion below and reach the native draw.
		let index_buffer_offset = (first_index as usize)
			.checked_mul(index_size)
			.and_then(|first_index_offset| offset.checked_add(first_index_offset))
			.expect(
				"Metal indexed draw offset overflowed. The most likely cause is that the bound offset and first_index exceed the host address range. Bind the index buffer at an offset inside it.",
			);
		let index_data_size = index_count as usize * index_size;
		let index_data_end = index_buffer_offset.checked_add(index_data_size).expect(
			"Metal indexed draw range overflowed. The most likely cause is that the index offset and count exceed the host address range. Bind the index buffer at an offset inside it.",
		);

		assert!(
			index_data_end <= buffer.size,
			"Metal indexed draw exceeds the index buffer. The most likely cause is that the bound offset, first index, or index count exceeds the buffer size. range_end={index_data_end}, buffer_size={}",
			buffer.size,
		);
		// Metal 4 measures the accessible index range from the shifted GPU address, not from the buffer allocation's start.
		let index_buffer_length = buffer.size - index_buffer_offset;
		let index_buffer_address = buffer.gpu_address + index_buffer_offset as u64;
		self.use_bound_vertex_buffers();
		if index_data_size > 0 {
			self.command_uses.push(synchronization::MetalResourceUse::buffer(
				internal_buffer,
				index_buffer_offset,
				index_data_size,
				mtl::MTLStages::Vertex,
				crate::AccessPolicies::READ,
			));
		} else {
			// An empty index range is not tracked, but the draw still names the buffer, so the command retains it.
			self.command_buffer.retain_allocation(&*buffer.buffer);
		}
		self.prepare_draw("draw_indexed", []);
		self.apply_bound_vertex_buffers();

		let primitive_type = self.bound_primitive_type();
		// SAFETY: An active render encoder exists and the index-buffer address and draw ranges were validated above.
		unsafe {
			self.render_encoder("draw_indexed")
				.drawIndexedPrimitives_indexCount_indexType_indexBuffer_indexBufferLength_instanceCount_baseVertex_baseInstance(
					primitive_type,
					index_count as _,
					utils::to_index_type(index_type),
					index_buffer_address,
					index_buffer_length as _,
					instance_count as _,
					vertex_offset as _,
					first_instance as _,
				);
		}
		self.record_render_attachment_writes();
	}

	fn dispatch_meshes(&mut self, x: u32, y: u32, z: u32) {
		self.note_command();
		self.prepare_draw("dispatch_meshes", []);
		let (object_threads, mesh_threads) = self.mesh_threadgroup_sizes();
		self.render_encoder("dispatch_meshes")
			.drawMeshThreadgroups_threadsPerObjectThreadgroup_threadsPerMeshThreadgroup(
				mtl::MTLSize {
					width: x as _,
					height: y as _,
					depth: z as _,
				},
				object_threads,
				mesh_threads,
			);
		self.record_render_attachment_writes();
	}

	fn dispatch_meshes_indirect<const N: usize>(
		&mut self,
		buffer: crate::PassIndirectBuffer<'p, [u32; 3], N>,
		entry_index: usize,
	) {
		self.note_command();
		let entry = crate::submission::command_buffer::indirect_entry_range::<[u32; 3], N>(entry_index);
		// The object stage starts as many threadgroups as the record says, so it must wait for whichever GPU work
		// wrote the counts.
		let (indirect_buffer_address, record_use) =
			self.resolve_indirect_record(buffer.handle.into(), entry, mtl::MTLStages::Object);
		self.prepare_draw("dispatch_meshes_indirect", [record_use]);
		let (object_threads, mesh_threads) = self.mesh_threadgroup_sizes();
		self.render_encoder("dispatch_meshes_indirect")
			.drawMeshThreadgroupsWithIndirectBuffer_threadsPerObjectThreadgroup_threadsPerMeshThreadgroup(
				indirect_buffer_address,
				object_threads,
				mesh_threads,
			);
		self.record_render_attachment_writes();
	}

	fn draw_indirect<const N: usize>(
		&mut self,
		buffer: crate::PassIndirectBuffer<'p, [u32; 4], N>,
		entry_index: usize,
	) {
		self.note_command();
		let entry = crate::submission::command_buffer::indirect_entry_range::<[u32; 4], N>(entry_index);
		// The vertex stage consumes the draw record, so it must wait for whichever GPU work wrote the counts.
		let (indirect_buffer_address, record_use) =
			self.resolve_indirect_record(buffer.handle.into(), entry, mtl::MTLStages::Vertex);
		self.use_bound_vertex_buffers();
		self.prepare_draw("draw_indirect", [record_use]);
		self.apply_bound_vertex_buffers();

		let primitive_type = self.bound_primitive_type();
		self.render_encoder("draw_indirect")
			.drawPrimitives_indirectBuffer(primitive_type, indirect_buffer_address);
		self.record_render_attachment_writes();
	}
}

impl BoundComputePipelineMode for CommandBufferRecording<'_> {
	fn dispatch(&mut self, dispatch: graphics_hardware_interface::DispatchExtent) {
		self.prepare_dispatch([]);
		// `get_extent` rounds every dimension up to at least one threadgroup, so `mtl_size` keeps it unchanged.
		self.ensure_compute_encoder().dispatchThreadgroups_threadsPerThreadgroup(
			utils::mtl_size(dispatch.get_extent()),
			utils::mtl_size(dispatch.get_workgroup_extent()),
		);
	}

	fn indirect_dispatch<const N: usize>(
		&mut self,
		buffer_handle: graphics_hardware_interface::BufferHandle<[[u32; 3]; N]>,
		entry_index: usize,
	) {
		let entry = crate::submission::command_buffer::indirect_entry_range::<[u32; 3], N>(entry_index);
		let (indirect_buffer_address, record_use) =
			self.resolve_indirect_record(buffer_handle.into(), entry, mtl::MTLStages::Dispatch);
		self.prepare_dispatch([record_use]);

		let bound_pipeline = self.bound_pipeline.expect(
			"No pipeline bound. The most likely cause is that indirect_dispatch was called before bind_compute_pipeline.",
		);
		let threadgroup_extent = self.device.pipelines[bound_pipeline.index() as usize]
			.compute_threadgroup_size()
			.unwrap_or(Extent::line(128));

		// SAFETY: The indirect buffer address is retained, aligned, and valid for one Metal dispatch argument record.
		unsafe {
			self.ensure_compute_encoder()
				.dispatchThreadgroupsWithIndirectBuffer_threadsPerThreadgroup(
					indirect_buffer_address,
					utils::mtl_size(threadgroup_extent),
				);
		}
	}
}

impl BoundTilePipelineMode for CommandBufferRecording<'_> {
	/// Binds the outputs' extent for the tile function's edge checks, then dispatches its threads for every tile.
	fn dispatch_tiles(&mut self) {
		self.encode_tile_dispatch("dispatch_tiles");
		// Ending the pass records its attachment writes.
		self.end_encoder();
	}
}

impl BoundRayTracingPipelineMode for CommandBufferRecording<'_> {
	/// Binds the visible function table that holds the table's records and dispatches one thread of the ray
	/// generation kernel for each launch point.
	fn trace_rays(&mut self, table: graphics_hardware_interface::ShaderBindingTableHandle, extent: Extent) {
		let bound_pipeline = crate::resources::pipelines::ray_tracing::bound_pipeline("Metal", self.bound_pipeline);
		// The tables outlive the recording, so the records do not borrow it.
		let tables = self.device.shader_binding_tables;
		let shader_binding_table = tables
			.get(table.index() as usize)
			.unwrap_or_else(|| crate::resources::pipelines::ray_tracing::unknown_table_trace("Metal"));
		crate::resources::pipelines::ray_tracing::check_table_pipeline(
			"Metal",
			shader_binding_table.name.as_deref(),
			shader_binding_table.written.as_ref().map(|(pipeline, _)| *pipeline),
			bound_pipeline,
		);
		// The check panics for a table that was never written.
		let Some((_, functions)) = &shader_binding_table.written else {
			unreachable!()
		};
		let PipelineState::RayTracing { state, .. } = &self.device.pipelines[bound_pipeline.index() as usize].pipeline else {
			unreachable!(
				"Metal trace_rays found a table written for a pipeline that isn't a ray tracing pipeline. The most likely cause is that table writes stopped checking the pipeline kind. Restore the check in build_shader_binding_table."
			);
		};

		let Some([width, height, depth]) = crate::resources::pipelines::ray_tracing::launch_grid(extent) else {
			return;
		};
		let grid = mtl::MTLSize {
			width: width as usize,
			height: height as usize,
			depth: depth as usize,
		};
		self.prepare_dispatch([]);
		self.command_buffer.retain_allocation(&**functions);
		self.set_stage_resource(
			ArgumentTableStage::Compute,
			SHADER_BINDING_TABLE_BINDING_INDEX,
			functions.gpuResourceID(),
		);

		// Rays share no workgroup memory, so the threadgroup only decides which launch points run side by side: a row
		// of a one-dimensional launch, which keeps rays the application sorted together, or a square tile otherwise.
		let max_threads = state.maxTotalThreadsPerThreadgroup();
		let (width, height) = if grid.height == 1 && grid.depth == 1 {
			(64, 1)
		} else {
			(8, 8)
		};
		let width = width.min(max_threads);
		let threadgroup = mtl::MTLSize {
			width,
			height: height.min(max_threads / width),
			depth: 1,
		};
		// Metal ends the threadgroups at the grid's edges early, so exactly one thread runs for each launch point.
		self.ensure_compute_encoder()
			.dispatchThreads_threadsPerThreadgroup(grid, threadgroup);
	}
}

impl CommandBufferRecording<'_> {
	/// Ends and submits a workload, or the context's pending uploads, as a one-command Metal 4 batch that
	/// `synchronizer`, one frame sequence's synchronizer, signals.
	pub(crate) fn submit(mut self, synchronizer: crate::resources::synchronizer::SynchronizerHandle) {
		self.end_encoder();
		self.publish_resource_states();
		for handle in self.texture_readbacks.drain(..) {
			self.commit.texture_readbacks.mark_submitted(handle, Some(synchronizer));
		}
		std::mem::take(&mut self.builds).submit(
			self.commit.acceleration_structures,
			synchronizer,
			self.commit.pending_compactions,
		);

		let commands = SmallVec::<[queue::NativeCommand; 4]>::from_iter([self.command_buffer.take()]);
		let submitted = self.commit.queue.submit_batch(self.commit.queue_handle, commands);
		// The synchronizer owns the submitted batch until its completion message arrives.
		self.commit.synchronizers.resource_mut(synchronizer).signal(submitted);
	}
}

impl TransferRecordingTrait for ComputeCommandBufferRecording<'_> {
	fn frame_key(&self) -> graphics_hardware_interface::FrameKey {
		self.0.frame_key()
	}

	fn clear_images(
		&mut self,
		textures: &[(
			graphics_hardware_interface::BaseImageHandle,
			graphics_hardware_interface::ClearValue,
		)],
	) {
		self.0.clear_images(textures);
	}

	fn discard_images(&mut self, images: &[graphics_hardware_interface::BaseImageHandle]) {
		self.0.discard_images(images);
	}

	fn clear_buffers(&mut self, buffer_handles: &[graphics_hardware_interface::BaseBufferHandle]) {
		self.0.clear_buffers(buffer_handles);
	}

	fn copy_buffers(&mut self, copies: &[crate::BufferCopyDescriptor]) {
		self.0.copy_buffers(copies);
	}

	fn copy_buffer_to_images(&mut self, copies: &[crate::BufferImageCopyDescriptor]) {
		self.0.copy_buffer_to_images(copies);
	}
}

impl CommonCommandBufferMode for ComputeCommandBufferRecording<'_> {
	fn bind_compute_pipeline(
		&mut self,
		pipeline_handle: graphics_hardware_interface::PipelineHandle,
	) -> &mut impl BoundComputePipelineMode {
		self.0.bind_pipeline(pipeline_handle);
		self
	}

	fn bind_ray_tracing_pipeline(
		&mut self,
		pipeline_handle: graphics_hardware_interface::PipelineHandle,
	) -> &mut impl BoundRayTracingPipelineMode {
		self.0.bind_pipeline(pipeline_handle);
		self
	}

	fn start_region(&mut self, write_label: impl FnOnce(&mut crate::submission::command_buffer::DebugLabelWriter) -> std::fmt::Result) {
		self.0.start_region(write_label);
	}

	fn end_region(&mut self) {
		self.0.end_region();
	}

	fn start_counter(&mut self, counter: graphics_hardware_interface::CounterHandle) {
		self.0.start_counter(counter);
	}

	fn end_counter(&mut self, counter: graphics_hardware_interface::CounterHandle) {
		self.0.end_counter(counter);
	}
}

impl ComputeRecordingTrait for ComputeCommandBufferRecording<'_> {
	fn build_bottom_level_acceleration_structures(
		&mut self,
		handles: &[graphics_hardware_interface::BottomLevelAccelerationStructureHandle],
	) {
		self.0.build_bottom_level_acceleration_structures(handles);
	}

	fn build_top_level_acceleration_structure(
		&mut self,
		structure: crate::TopLevelAccelerationStructureHandle,
		instances: &[crate::resources::rt::Instance],
	) {
		self.0.build_top_level_acceleration_structure(structure, instances);
	}

	fn unordered(&mut self, f: impl FnOnce(&mut Self)) {
		self.0.resource_tracker.begin_unordered();
		f(self);
		self.0.resource_tracker.end_unordered();
	}
}

impl BoundPipelineLayoutMode for ComputeCommandBufferRecording<'_> {
	fn bind_descriptor_sets(&mut self, sets: &[graphics_hardware_interface::DescriptorSetHandle]) -> &mut Self {
		BoundPipelineLayoutMode::bind_descriptor_sets(&mut self.0, sets);
		self
	}

	fn write_push_constant<T: crate::Pod>(&mut self, offset: u32, data: T) {
		BoundPipelineLayoutMode::write_push_constant(&mut self.0, offset, data);
	}
}

impl BoundComputePipelineMode for ComputeCommandBufferRecording<'_> {
	fn dispatch(&mut self, dispatch: graphics_hardware_interface::DispatchExtent) {
		self.0.dispatch(dispatch);
	}

	fn indirect_dispatch<const N: usize>(
		&mut self,
		buffer_handle: graphics_hardware_interface::BufferHandle<[[u32; 3]; N]>,
		entry_index: usize,
	) {
		self.0.indirect_dispatch(buffer_handle, entry_index);
	}
}

impl BoundRayTracingPipelineMode for ComputeCommandBufferRecording<'_> {
	fn trace_rays(&mut self, table: graphics_hardware_interface::ShaderBindingTableHandle, extent: Extent) {
		self.0.trace_rays(table, extent);
	}
}

#[cfg(test)]
mod tests {
	use super::{TilePassConfig, validate_in_pass_tile_pipeline, validate_tiled_render_pass_config};
	use crate::Formats;

	#[test]
	fn tiled_render_pass_config_accepts_valid_tile_sizes_and_alignment() {
		assert_eq!(
			validate_tiled_render_pass_config(16, 0).expect("16x16 with 0 bytes should succeed"),
			TilePassConfig {
				tile: 16,
				threadgroup_memory_bytes: 0,
			},
		);
		assert_eq!(
			validate_tiled_render_pass_config(32, 256).expect("32x32 with 256 bytes should succeed"),
			TilePassConfig {
				tile: 32,
				threadgroup_memory_bytes: 256,
			},
		);
	}

	#[test]
	fn tiled_render_pass_config_rejects_invalid_tile_sizes_and_alignment() {
		assert!(validate_tiled_render_pass_config(8, 0).is_err());
		assert!(validate_tiled_render_pass_config(64, 0).is_err());
		assert!(validate_tiled_render_pass_config(16, 12).is_err());
		assert!(validate_tiled_render_pass_config(32, 24).is_err());
	}

	#[test]
	fn in_pass_tile_pipeline_validation_checks_pass_config_memory_and_formats() {
		let formats = [Formats::RGBA16F, Formats::RGBA16F, Formats::U32];
		let config = TilePassConfig {
			tile: 16,
			threadgroup_memory_bytes: 64,
		};

		validate_in_pass_tile_pipeline(Some(config), &formats, 16, &[32, 32], &formats)
			.expect("matching tile config, memory, and color formats should succeed");
		validate_in_pass_tile_pipeline(Some(config), &formats, 16, &[], &formats)
			.expect("pipeline using less than reserved threadgroup memory should succeed");

		let error = validate_in_pass_tile_pipeline(None, &formats, 16, &[], &formats)
			.expect_err("non-tiled render pass must be rejected");
		assert!(error.contains("start_tiled_render_pass"));

		let error = validate_in_pass_tile_pipeline(Some(config), &formats, 32, &[], &formats)
			.expect_err("tile size mismatch must be rejected");
		assert!(error.contains("32x32"));

		let error = validate_in_pass_tile_pipeline(Some(config), &formats, 16, &[48, 32], &formats)
			.expect_err("under-reserved threadgroup memory must be rejected");
		assert!(error.contains("80 bytes"));

		let error = validate_in_pass_tile_pipeline(Some(config), &formats, 16, &[], &[Formats::RGBA16F])
			.expect_err("mismatched color attachment formats must be rejected");
		assert!(error.contains("color formats"));
	}
}
