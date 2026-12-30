//! GPU buffer/image copies, clears, readbacks, and attachment target resolution.

use crate::Size as _;

use super::*;

/// The `NativeTextureCopyFootprint` struct keeps the driver-independent buffer layout for one texture subresource.
struct NativeTextureCopyFootprint {
	placed: D3D12_PLACED_SUBRESOURCE_FOOTPRINT,
	row_count: usize,
	row_size: usize,
	total_size: usize,
}

impl Context {
	/// Queries the exact staging-buffer layout required to copy one native texture subresource.
	fn native_texture_copy_footprint(&self, resource: &ID3D12Resource, subresource: u32) -> Option<NativeTextureCopyFootprint> {
		// SAFETY: `resource` is a live COM interface retained by the caller for this query.
		let descriptor = unsafe { resource.GetDesc() };
		let mut placed = D3D12_PLACED_SUBRESOURCE_FOOTPRINT::default();
		let mut row_count = 0;
		let mut row_size = 0;
		let mut total_size = 0;
		// SAFETY: Every output points to initialized storage for the one requested subresource.
		unsafe {
			self.device.GetCopyableFootprints(
				&descriptor,
				subresource,
				1,
				0,
				Some(&mut placed),
				Some(&mut row_count),
				Some(&mut row_size),
				Some(&mut total_size),
			);
		}
		if total_size == u64::MAX || placed.Offset != 0 || row_count == 0 || row_size == 0 || placed.Footprint.Depth == 0 {
			return None;
		}

		Some(NativeTextureCopyFootprint {
			placed,
			row_count: usize::try_from(row_count).ok()?,
			row_size: usize::try_from(row_size).ok()?,
			total_size: usize::try_from(total_size).ok()?,
		})
	}
}

impl Context {
	/// Records buffer-to-buffer copies on the GPU.
	pub(crate) fn copy_buffers(
		&mut self,
		command_buffer_handle: CommandBufferHandle,
		copies: &[crate::BufferCopyDescriptor],
		sequence_index: u8,
	) {
		for copy in copies {
			self.record_buffer_copy(command_buffer_handle, copy, sequence_index);
		}
	}

	/// Zeroes each buffer. The transitions of the buffers that clear through an unordered-access view go in one batch
	/// before the clears.
	pub(crate) fn clear_buffers(
		&mut self,
		command_buffer_handle: CommandBufferHandle,
		buffer_handles: &[BaseBufferHandle],
		sequence_index: u8,
	) {
		let command_list = self.command_list(command_buffer_handle);
		let buffers = buffer_handles
			.iter()
			.filter_map(|&buffer_handle| self.copy_buffer_info_for_sequence(buffer_handle, sequence_index))
			.collect::<SmallVec<[BufferCopyInfo; 16]>>();
		let mut clear_barriers = EnhancedBarrierBatch::default();
		for (index, buffer) in buffers.iter().enumerate() {
			// A buffer listed twice transitions once.
			if Self::clears_as_unordered_access(buffer.size)
				&& !buffers[..index].iter().any(|earlier| earlier.resource == buffer.resource)
			{
				self.transition_tracked_buffer_into(
					&buffer.resource,
					BufferBarrierState::unordered_access(D3D12_BARRIER_SYNC_CLEAR_UNORDERED_ACCESS_VIEW),
					true,
					&mut clear_barriers,
				);
			}
		}
		clear_barriers.submit(&command_list);

		for buffer in buffers {
			self.record_buffer_clear(command_buffer_handle, &command_list, buffer);
		}
	}

	/// Returns whether a buffer of `size` bytes clears through an unordered-access view, which clears whole 32-bit
	/// words. Other buffers clear by copying from zeroed memory.
	fn clears_as_unordered_access(size: usize) -> bool {
		size != 0 && size.is_multiple_of(std::mem::size_of::<u32>())
	}

	pub(crate) fn record_buffer_copy(
		&mut self,
		command_buffer_handle: CommandBufferHandle,
		copy: &crate::BufferCopyDescriptor,
		sequence_index: u8,
	) {
		let command_list = self.command_list(command_buffer_handle);
		let Some(source) = self.copy_buffer_info_for_sequence(copy.source_buffer, sequence_index) else {
			return;
		};
		let Some(destination) = self.copy_buffer_info_for_sequence(copy.destination_buffer, sequence_index) else {
			return;
		};
		let source_end = copy.source_offset.saturating_add(copy.size);
		let destination_end = copy.destination_offset.saturating_add(copy.size);
		if source_end > source.size || destination_end > destination.size {
			panic!(
				"Failed to record DX12 buffer copy from {:?} offset {} to {:?} offset {} for {} bytes. The most likely cause is that the requested source or destination range is outside the GPU buffer allocation. Source size: {} bytes. Destination size: {} bytes.",
				copy.source_buffer,
				copy.source_offset,
				copy.destination_buffer,
				copy.destination_offset,
				copy.size,
				source.size,
				destination.size
			);
		}

		let mut barriers = EnhancedBarrierBatch::default();
		self.transition_tracked_buffer_into(&source.resource, BufferBarrierState::COPY_SOURCE, false, &mut barriers);
		self.transition_tracked_buffer_into(
			&destination.resource,
			BufferBarrierState::COPY_DESTINATION,
			true,
			&mut barriers,
		);
		barriers.submit(&command_list);
		unsafe {
			command_list.CopyBufferRegion(
				&destination.resource,
				copy.destination_offset as u64,
				&source.resource,
				copy.source_offset as u64,
				copy.size as u64,
			);
		}
		self.mark_command_buffer_work(command_buffer_handle);
	}

	/// Zeroes one buffer: through an unordered-access view, which `clear_buffers` transitioned, when it holds whole
	/// 32-bit words, and otherwise by copying from zeroed upload memory.
	fn record_buffer_clear(
		&mut self,
		command_buffer_handle: CommandBufferHandle,
		command_list: &ID3D12GraphicsCommandList7,
		buffer: BufferCopyInfo,
	) {
		let BufferCopyInfo { resource, size } = buffer;
		if Self::clears_as_unordered_access(size) {
			let (gpu, cpu) =
				self.clear_uav_descriptors(command_buffer_handle, &resource, &Self::raw_buffer_clear_uav_desc(size));
			unsafe { command_list.ClearUnorderedAccessViewUint(gpu, cpu, &resource, &[0, 0, 0, 0], &[]) };
		} else {
			// D3D12 zeroes the committed resource, so the copy source needs no mapping or write.
			let (Some(upload), ..) = self.create_buffer_resource_with_mapping(size, crate::HostAccess::Write, false) else {
				return;
			};
			self.transition_tracked_buffer(command_list, &resource, BufferBarrierState::COPY_DESTINATION);
			unsafe { command_list.CopyBufferRegion(&resource, 0, &upload, 0, size as u64) };
			self.retain_command_buffer_resource(command_buffer_handle, &upload);
		}
		self.mark_command_buffer_work(command_buffer_handle);
	}

	pub(crate) fn copy_buffer_info_for_sequence(
		&mut self,
		buffer_handle: BaseBufferHandle,
		sequence_index: u8,
	) -> Option<BufferCopyInfo> {
		let resource = self.buffer_resource_for_sequence(buffer_handle, sequence_index)?;
		let buffer = self.buffer(buffer_handle);
		Some(BufferCopyInfo {
			resource,
			size: buffer.size,
		})
	}
}

impl Context {
	/// Records copies from buffers into images on the GPU, reading each source where the caller staged it.
	pub(crate) fn copy_buffer_to_images(
		&mut self,
		command_buffer_handle: CommandBufferHandle,
		copies: &[crate::BufferImageCopyDescriptor],
		sequence_index: u8,
	) {
		for copy in copies {
			self.record_buffer_to_image_copy(command_buffer_handle, copy, sequence_index);
		}
	}

	/// Records one buffer-to-image copy: one `CopyTextureRegion` for each array layer, reading a placed footprint at the
	/// source's offset and pitches.
	///
	/// The device's unrestricted copy pitches let the footprint start at any offset the GHI's staging alignment
	/// produces; see `require_modern_dx12_capabilities`.
	pub(crate) fn record_buffer_to_image_copy(
		&mut self,
		command_buffer_handle: CommandBufferHandle,
		copy: &crate::BufferImageCopyDescriptor,
		sequence_index: u8,
	) {
		let command_list = self.command_list(command_buffer_handle);
		let destination = self
			.ensure_image_resource_for_sequence(copy.destination_image, sequence_index)
			.expect("DX12 image copy destination has no native texture. The most likely cause is an image-group member whose group isn't placed yet. Place the group before copying into its members.");
		let source = self
			.buffer_resource_for_sequence(copy.source_buffer, sequence_index)
			.expect("DX12 image copy source has no native buffer. The most likely cause is an empty or stale source buffer. Copy from a buffer with the staged bytes.");
		let source_size = self.buffer(copy.source_buffer).size;
		let image = &self.images[copy.destination_image.index() as usize];
		let (format, array_layers, mip_levels) = (image.format, image.array_layers.max(1), image.mip_levels());
		let resolved = copy.resolve("DX12", image.extent, format, mip_levels, array_layers, source_size);
		let (copy_extent, origin) = (resolved.extent, resolved.origin);
		let (row_pitch, image_pitch) = (resolved.row_pitch, resolved.image_pitch);
		let depth = copy_extent.depth().max(1) as usize;

		let mut barriers = EnhancedBarrierBatch::default();
		self.transition_tracked_buffer_into(&source, BufferBarrierState::COPY_SOURCE, false, &mut barriers);
		self.transition_tracked_image_into(
			copy.destination_image,
			&destination,
			TextureBarrierState::COPY_DESTINATION,
			true,
			&mut barriers,
		);
		barriers.submit(&command_list);
		for layer in 0..array_layers {
			let subresource = layer * mip_levels + copy.destination_mip_level;
			let mut footprint = self
				.native_texture_copy_footprint(&destination, subresource)
				.expect("DX12 image copy has no copyable footprint. The most likely cause is a subresource the device can't copy into. Check the image's format and extent.")
				.placed;
			// The native footprint names the format and the whole mip's block-aligned size; the copy reads the caller's
			// rows, and only the region's size when it updates part of the mip.
			footprint.Offset = (copy.source_offset + layer as usize * image_pitch * depth) as u64;
			footprint.Footprint.RowPitch = row_pitch as u32;
			if copy.destination_region.is_some() {
				footprint.Footprint.Width = copy_extent.width();
				footprint.Footprint.Height = copy_extent.height();
			}
			let mut source_location = D3D12_TEXTURE_COPY_LOCATION {
				pResource: std::mem::ManuallyDrop::new(Some(source.clone())),
				Type: D3D12_TEXTURE_COPY_TYPE_PLACED_FOOTPRINT,
				Anonymous: D3D12_TEXTURE_COPY_LOCATION_0 {
					PlacedFootprint: footprint,
				},
			};
			let mut destination_location = D3D12_TEXTURE_COPY_LOCATION {
				pResource: std::mem::ManuallyDrop::new(Some(destination.clone())),
				Type: D3D12_TEXTURE_COPY_TYPE_SUBRESOURCE_INDEX,
				Anonymous: D3D12_TEXTURE_COPY_LOCATION_0 {
					SubresourceIndex: subresource,
				},
			};
			// SAFETY: Both resources stay retained by the command buffer through submission, and the checks above keep
			// the footprint inside the source buffer.
			unsafe {
				command_list.CopyTextureRegion(&destination_location, origin[0], origin[1], 0, &source_location, None);
				// The copy only borrows the locations; release their COM clones.
				std::mem::ManuallyDrop::drop(&mut source_location.pResource);
				std::mem::ManuallyDrop::drop(&mut destination_location.pResource);
			}
		}
		self.mark_command_buffer_work(command_buffer_handle);
	}

	pub(crate) fn begin_debug_region(&mut self, command_buffer_handle: CommandBufferHandle, name: &str) {
		if !self.settings.debug_labels {
			return;
		}

		let command_list = &self.command_buffers[command_buffer_handle.index() as usize].command_list;

		// Metadata version zero tells PIX to decode the payload as a null-terminated UTF-16 event
		// name. Keep the encoded name alive until BeginEvent has copied it into the command list.
		let mut encoded_name = name.encode_utf16().collect::<SmallVec<[u16; 128]>>();
		encoded_name.push(0);
		let encoded_size = u32::try_from(std::mem::size_of_val(encoded_name.as_slice())).expect(
			"PIX debug label is too long. The most likely cause is a generated label larger than the DX12 event-size limit.",
		);
		unsafe {
			command_list.BeginEvent(0, Some(encoded_name.as_ptr().cast()), encoded_size);
		}
	}

	pub(crate) fn end_debug_region(&mut self, command_buffer_handle: CommandBufferHandle) {
		if !self.settings.debug_labels {
			return;
		}

		let command_list = &self.command_buffers[command_buffer_handle.index() as usize].command_list;

		unsafe {
			command_list.EndEvent();
		}
	}

	pub(crate) fn record_image_copy(
		&mut self,
		command_buffer_handle: CommandBufferHandle,
		source_image: crate::BaseImageHandle,
		destination_image: crate::BaseImageHandle,
		sequence_index: u8,
	) {
		let command_list = self.command_list(command_buffer_handle);
		let (source, destination) = (
			&self.images[source_image.index() as usize],
			&self.images[destination_image.index() as usize],
		);
		if source.extent != destination.extent || source.is_3d != destination.is_3d || source.format != destination.format {
			return;
		}
		// Per-frame images keep separate native resources per frame, so copies must use the active frame resource.
		let Some(source_resource) = self.ensure_image_resource_for_sequence(source_image, sequence_index) else {
			return;
		};
		let Some(destination_resource) = self.ensure_image_resource_for_sequence(destination_image, sequence_index) else {
			return;
		};

		let mut barriers = EnhancedBarrierBatch::default();
		self.transition_tracked_image_into(
			source_image,
			&source_resource,
			TextureBarrierState::COPY_SOURCE,
			false,
			&mut barriers,
		);
		self.transition_tracked_image_into(
			destination_image,
			&destination_resource,
			TextureBarrierState::COPY_DESTINATION,
			true,
			&mut barriers,
		);
		barriers.submit(&command_list);
		unsafe {
			command_list.CopyResource(&destination_resource, &source_resource);
		}
		self.mark_command_buffer_work(command_buffer_handle);
	}
}

impl Context {
	/// Records a copy of an image's base mip into CPU-readable memory and returns the handle its bytes are read with
	/// once the recording completes.
	pub(crate) fn record_image_readback_for_copy(
		&mut self,
		command_buffer_handle: CommandBufferHandle,
		image_handle: ImageHandle,
		sequence_index: u8,
	) -> Result<TextureCopyHandle, crate::TextureTransferError> {
		let command_list = self.command_list(command_buffer_handle);
		let image = self
			.images
			.get(image_handle.0.index() as usize)
			.ok_or(crate::TextureTransferError::InvalidSource)?;
		let layout = crate::context::texture_transfer_layout(image.format, image.extent, image.array_layers, image.uses)?;
		let extent = image.extent;
		let image_format = image.format;
		Self::dxgi_format(image_format).ok_or(crate::TextureTransferError::UnsupportedFormat(image_format))?;
		let source = self
			.ensure_image_resource_for_sequence(image_handle.0, sequence_index)
			.ok_or(crate::TextureTransferError::MappingFailed)?;
		let footprint = self
			.native_texture_copy_footprint(&source, 0)
			.ok_or(crate::TextureTransferError::UnsupportedLayout)?;
		let readback_row_pitch =
			usize::try_from(footprint.placed.Footprint.RowPitch).map_err(|_| crate::TextureTransferError::UnsupportedLayout)?;
		let native_depth =
			usize::try_from(footprint.placed.Footprint.Depth).map_err(|_| crate::TextureTransferError::UnsupportedLayout)?;
		if footprint.row_size != layout.bytes_per_row
			|| footprint.row_count != layout.row_count
			|| native_depth != layout.depth_slices
		{
			return Err(crate::TextureTransferError::UnsupportedLayout);
		}
		let readback_size = footprint.total_size;
		let (Some(readback), ..) =
			self.create_buffer_resource_with_mapping(readback_size, crate::HostAccess::Read, false)
		else {
			return Err(crate::TextureTransferError::AllocationFailed);
		};

		let mut source_location = D3D12_TEXTURE_COPY_LOCATION {
			pResource: std::mem::ManuallyDrop::new(Some(source)),
			Type: D3D12_TEXTURE_COPY_TYPE_SUBRESOURCE_INDEX,
			Anonymous: D3D12_TEXTURE_COPY_LOCATION_0 { SubresourceIndex: 0 },
		};
		let mut destination_location = D3D12_TEXTURE_COPY_LOCATION {
			pResource: std::mem::ManuallyDrop::new(Some(readback.clone())),
			Type: D3D12_TEXTURE_COPY_TYPE_PLACED_FOOTPRINT,
			Anonymous: D3D12_TEXTURE_COPY_LOCATION_0 {
				PlacedFootprint: footprint.placed,
			},
		};

		self.transition_tracked_image(
			&command_list,
			image_handle.0,
			source_location.pResource.as_ref().unwrap(),
			TextureBarrierState::COPY_SOURCE,
		);
		// SAFETY: Both retained resources and their driver-provided subresource footprints remain valid through submission.
		unsafe {
			command_list.CopyTextureRegion(&destination_location, 0, 0, 0, &source_location, None);
		}
		// The copy call only borrows these descriptors. Release their COM clones while the image and readback registry own execution lifetimes.
		unsafe {
			std::mem::ManuallyDrop::drop(&mut source_location.pResource);
			std::mem::ManuallyDrop::drop(&mut destination_location.pResource);
		}
		self.mark_command_buffer_work(command_buffer_handle);

		let handle = self.texture_readbacks.insert(TextureReadback {
			completion: None,
			resource: Some(readback),
			sequence_index,
			row_pitch: readback_row_pitch,
			height: layout.row_count,
			depth: layout.depth_slices,
			size: readback_size,
			mapping_failed: false,
			data: MappedTextureReadback {
				bytes: Vec::new(),
				extent,
				format: image_format,
				bytes_per_row: layout.bytes_per_row,
				bytes_per_image: layout.bytes_per_image,
			},
		});
		self.command_buffers[command_buffer_handle.index() as usize]
			.recorded_readbacks
			.push(handle);
		Ok(handle)
	}

	/// Releases every unsubmitted readback associated with one discarded command-list recording.
	pub(crate) fn abandon_texture_readbacks_for_command_buffer(&mut self, command_buffer_handle: CommandBufferHandle) {
		let command_buffer_index = command_buffer_handle.index() as usize;
		let mut handles = std::mem::take(&mut self.command_buffers[command_buffer_index].recorded_readbacks);
		for handle in handles.drain(..) {
			self.texture_readbacks.abandon_recorded(handle);
		}
		self.command_buffers[command_buffer_index].recorded_readbacks = handles;
	}

	pub(crate) fn refresh_readback_texture_copies(&mut self, sequence_index: Option<u8>) {
		// Maps completed readback buffers and repacks DX12 row padding into compact owned bytes.
		for readback in self.texture_readbacks.values_mut() {
			if readback.resource.is_none()
				|| sequence_index.is_some_and(|sequence_index| readback.sequence_index != sequence_index)
			{
				continue;
			}
			let Some((synchronizer_handle, completion_value)) = readback.completion else {
				continue;
			};
			let Some(synchronizer) = self.synchronizers.get(synchronizer_handle.index() as usize) else {
				continue;
			};
			if !Self::fence_reached(&self.device, &synchronizer.fence, completion_value) {
				continue;
			}
			// Recording checked that the readback footprint holds every compact row at its row pitch.
			let compact_size = readback.data.bytes_per_image * readback.depth;
			let native_bytes_per_image = readback.row_pitch * readback.height;
			let resource = readback.resource.take().expect("Unconsumed readbacks hold their resource.");
			let mut mapped: *mut std::ffi::c_void = std::ptr::null_mut();
			let read_range = D3D12_RANGE {
				Begin: 0,
				End: readback.size,
			};
			// SAFETY: This retained readback resource is CPU-readable, and the requested range fits its allocation.
			if unsafe { resource.Map(0, Some(&read_range), Some(&mut mapped)) }.is_err() || mapped.is_null() {
				readback.mapping_failed = true;
				continue;
			}

			let mut compact = vec![0; compact_size];
			for depth_slice in 0..readback.depth {
				for row in 0..readback.height {
					let source_offset = depth_slice * native_bytes_per_image + row * readback.row_pitch;
					let destination_offset = depth_slice * readback.data.bytes_per_image + row * readback.data.bytes_per_row;
					// SAFETY: The native footprint and the compact allocation bound this row copy.
					unsafe {
						std::ptr::copy_nonoverlapping(
							(mapped as *const u8).add(source_offset),
							compact.as_mut_ptr().add(destination_offset),
							readback.data.bytes_per_row,
						);
					}
				}
			}
			// SAFETY: The successful map above remains active and the CPU did not modify the readback allocation.
			unsafe { resource.Unmap(0, Some(&D3D12_RANGE { Begin: 0, End: 0 })) };

			readback.data.bytes = compact;
		}
	}
}

impl Context {
	pub(crate) fn attachment_render_target_resource(
		&mut self,
		command_buffer_handle: CommandBufferHandle,
		attachment: &AttachmentInformation,
		sequence_index: u8,
	) -> Option<(Option<crate::BaseImageHandle>, ID3D12Resource)> {
		match attachment.target {
			ImageOrSwapchain::Image(image_handle) => {
				let resource = self.ensure_image_resource_for_sequence(image_handle, sequence_index)?;
				Some((Some(image_handle), resource))
			}
			ImageOrSwapchain::Swapchain(swapchain_handle) => {
				// Presentation copies the storage proxy over the backbuffer. Blend into that same frame copy so
				// the draw loads the scene and its result reaches both readback and presentation.
				if self.swapchains[swapchain_handle.index() as usize].proxy_uses.contains(Uses::Storage) {
					let image = self.get_swapchain_image(swapchain_handle, Uses::RenderTarget).0;
					let resource = self.ensure_image_resource_for_sequence(image.into(), sequence_index)?;
					return Some((Some(image.into()), resource));
				}
				let resource = self.swapchain_backbuffer_resource(swapchain_handle, sequence_index)?;
				let resource_key = Self::native_resource_key(&resource);
				let shown_state = self.swapchains[swapchain_handle.index() as usize].shown_state();
				let present_resources = &mut self.command_buffers[command_buffer_handle.index() as usize].present_resources;
				// Multiple render passes can target one backbuffer, but it needs only one terminal transition.
				if present_resources
					.iter()
					.all(|(scheduled, _)| Self::native_resource_key(scheduled) != resource_key)
				{
					present_resources.push((resource.clone(), shown_state));
				}
				Some((None, resource))
			}
		}
	}

	pub(crate) fn swapchain_backbuffer_resource(
		&mut self,
		swapchain_handle: SwapchainHandle,
		sequence_index: u8,
	) -> Option<ID3D12Resource> {
		let (resource, newly_cached) = {
			let swapchain = self.swapchains.get_mut(swapchain_handle.index() as usize)?;
			let sequence_index = usize::from(sequence_index);
			assert!(
				swapchain.acquired_sequences[sequence_index],
				"DX12 swapchain backbuffer was used without an acquisition. The most likely cause is that command recording omitted acquire_swapchain_image for this frame sequence."
			);
			let image_index = swapchain.acquired_image_indices[sequence_index] as usize;
			// An XR view's backbuffers are the runtime's images, kept since binding; a window's are fetched on first use.
			let Native::Window { swapchain: dxgi_swapchain, .. } = &swapchain.native else {
				return swapchain.backbuffers.get(image_index)?.clone();
			};
			let current_image_index = unsafe { dxgi_swapchain.GetCurrentBackBufferIndex() } as usize;
			assert_eq!(
				image_index, current_image_index,
				"DX12 acquired backbuffer is no longer current. The most likely cause is that the swapchain advanced outside its owning frame execution."
			);
			let image_index = image_index.min(swapchain.image_count.saturating_sub(1) as usize);
			let mut newly_cached = false;
			if swapchain.backbuffers[image_index].is_none() {
				let resource = unsafe { dxgi_swapchain.GetBuffer::<ID3D12Resource>(image_index as u32) }.ok()?;
				swapchain.backbuffers[image_index] = Some(resource);
				newly_cached = true;
			}
			(swapchain.backbuffers[image_index].clone()?, newly_cached)
		};
		if newly_cached {
			self.image_states
				.insert(Self::native_resource_key(&resource), TextureBarrierState::PRESENT);
		}
		Some(resource)
	}

	pub(crate) fn attachment_format(&self, attachment: &AttachmentInformation) -> Formats {
		match attachment.target {
			ImageOrSwapchain::Image(image) => {
				let image_format = self.images[image.index() as usize].format;
				if let Some(format) = attachment.format {
					assert_eq!(
						format, image_format,
						"Unsupported DX12 attachment format reinterpretation. The most likely cause is that a typed image was bound with an attachment format different from its allocation."
					);
				}
				image_format
			}
			ImageOrSwapchain::Swapchain(handle) => {
				let swapchain = &self.swapchains[handle.index() as usize];
				// Only a native XR image is sRGB. Windows and the storage proxy use the advertised UNORM format.
				let format = attachment.format.unwrap_or_else(|| match swapchain.native {
					Native::XrView(_) if !swapchain.proxy_uses.contains(Uses::Storage) => Formats::BGRAsRGB,
					_ => self.swapchain_format(),
				});
				assert!(
					matches!(format, Formats::BGRAu8 | Formats::BGRAsRGB),
					"Unsupported DX12 swapchain attachment format. The most likely cause is that the backbuffer view is not BGRA8 UNORM or BGRA8 sRGB. See https://learn.microsoft.com/en-us/windows-hardware/drivers/display/fully-typed-back-buffers-casting."
				);
				format
			}
		}
	}

	/// Clears each image to its value, after giving image-group members their memory and batching UAV transitions.
	pub(crate) fn clear_images(
		&mut self,
		command_buffer_handle: CommandBufferHandle,
		images: &[(crate::BaseImageHandle, crate::ClearValue)],
		sequence_index: u8,
	) {
		let command_list = self.command_list(command_buffer_handle);
		for &(image_handle, _) in images {
			if self.image_groups.member(image_handle).is_some() {
				self.initialize_image_contents(image_handle, sequence_index);
			}
		}
		let mut uav_barriers = EnhancedBarrierBatch::default();
		let mut transitioned = SmallVec::<[usize; 16]>::new();
		for &(image_handle, _) in images {
			let Some(destination) = self.ensure_image_resource_for_sequence(image_handle, sequence_index) else {
				continue;
			};
			let image = &self.images[image_handle.index() as usize];
			let clears_as_uav = Self::image_resource_flags(image.format, image.uses)
				.contains(D3D12_RESOURCE_FLAG_ALLOW_UNORDERED_ACCESS)
				&& Self::dxgi_shader_resource_format(image.format).is_some();
			if !clears_as_uav {
				continue;
			}
			let key = Self::native_resource_key(&destination);
			if transitioned.contains(&key) {
				continue;
			}
			transitioned.push(key);
			self.transition_tracked_image_into(
				image_handle,
				&destination,
				TextureBarrierState::unordered_access(D3D12_BARRIER_SYNC_CLEAR_UNORDERED_ACCESS_VIEW),
				true,
				&mut uav_barriers,
			);
		}
		uav_barriers.submit(&command_list);
		for &(image, clear) in images {
			self.record_image_clear(command_buffer_handle, image, clear, sequence_index, false);
		}
	}

	/// Records an image clear: through an unordered-access view when the image allows one, transitioning it first
	/// when `transition_before_clear` is set, and otherwise by copying the clear color from upload memory.
	pub(crate) fn record_image_clear(
		&mut self,
		command_buffer_handle: CommandBufferHandle,
		image_handle: crate::BaseImageHandle,
		clear: crate::ClearValue,
		sequence_index: u8,
		transition_before_clear: bool,
	) {
		let command_list = self.command_list(command_buffer_handle);
		let Some(destination) = self.ensure_image_resource_for_sequence(image_handle, sequence_index) else {
			return;
		};
		let image = &self.images[image_handle.index() as usize];
		let (image_format, extent, is_3d, array_layers) = (image.format, image.extent, image.is_3d, image.array_layers);
		let uav_format = Self::image_resource_flags(image_format, image.uses)
			.contains(D3D12_RESOURCE_FLAG_ALLOW_UNORDERED_ACCESS)
			.then(|| Self::dxgi_shader_resource_format(image_format))
			.flatten();
		let Some(uav_format) = uav_format else {
			self.record_image_clear_upload_fallback(
				command_buffer_handle,
				&command_list,
				image_handle,
				destination,
				image_format,
				extent,
				clear,
			);
			return;
		};
		let description = Self::image_clear_uav_desc(uav_format, extent, is_3d, array_layers);
		let (gpu, cpu) = self.clear_uav_descriptors(command_buffer_handle, &destination, &description);

		if transition_before_clear {
			self.transition_tracked_image(
				&command_list,
				image_handle,
				&destination,
				TextureBarrierState::unordered_access(D3D12_BARRIER_SYNC_CLEAR_UNORDERED_ACCESS_VIEW),
			);
		}
		unsafe {
			match clear {
				crate::ClearValue::Integer(r, g, b, a) => {
					command_list.ClearUnorderedAccessViewUint(gpu, cpu, &destination, &[r, g, b, a], &[]);
				}
				crate::ClearValue::Depth(_) => {}
				_ => command_list.ClearUnorderedAccessViewFloat(gpu, cpu, &destination, &clear.to_rgba_f32(), &[]),
			}
		}
		self.mark_command_buffer_work(command_buffer_handle);
	}

	/// Clears the first mip of a texture that can't be cleared through an unordered-access view by copying the clear
	/// color from a temporary upload buffer, which the command buffer keeps until it completes.
	pub(crate) fn record_image_clear_upload_fallback(
		&mut self,
		command_buffer_handle: CommandBufferHandle,
		command_list: &ID3D12GraphicsCommandList7,
		image_handle: crate::BaseImageHandle,
		destination: ID3D12Resource,
		format: Formats,
		extent: Extent,
		clear: crate::ClearValue,
	) {
		let (Some(_), Some(bytes_per_pixel)) = (Self::dxgi_format(format), format.bc_bytes_per_block().is_none().then(|| format.size())) else {
			return;
		};
		if bytes_per_pixel != std::mem::size_of::<RGBAu8>() {
			return;
		}
		let Some(footprint) = self.native_texture_copy_footprint(&destination, 0) else {
			return;
		};
		let (Some(upload), mapped, _) = self.create_buffer_resource(footprint.total_size, crate::HostAccess::Write) else {
			return;
		};
		let color = clear.to_rgba_u8();
		let row_pitch = footprint.placed.Footprint.RowPitch as usize;
		let row_count = footprint.row_count * extent.depth().max(1) as usize;
		// SAFETY: The mapping covers the footprint's total size, which holds `row_count` rows of `row_pitch` bytes, each
		// starting with the row's `width` texels.
		unsafe {
			for row in 0..row_count {
				let row_start = mapped.add(row * row_pitch);
				for texel in 0..extent.width() as usize {
					std::ptr::copy_nonoverlapping(color.as_ptr(), row_start.add(texel * bytes_per_pixel), bytes_per_pixel);
				}
			}
			upload.Unmap(0, None);
		}

		let mut source_location = D3D12_TEXTURE_COPY_LOCATION {
			pResource: std::mem::ManuallyDrop::new(Some(upload.clone())),
			Type: D3D12_TEXTURE_COPY_TYPE_PLACED_FOOTPRINT,
			Anonymous: D3D12_TEXTURE_COPY_LOCATION_0 {
				PlacedFootprint: footprint.placed,
			},
		};
		let mut destination_location = D3D12_TEXTURE_COPY_LOCATION {
			pResource: std::mem::ManuallyDrop::new(Some(destination.clone())),
			Type: D3D12_TEXTURE_COPY_TYPE_SUBRESOURCE_INDEX,
			Anonymous: D3D12_TEXTURE_COPY_LOCATION_0 { SubresourceIndex: 0 },
		};
		self.transition_tracked_image(
			command_list,
			image_handle,
			&destination,
			TextureBarrierState::COPY_DESTINATION,
		);
		// SAFETY: Both resources stay retained through submission, and the footprint describes the upload's layout.
		unsafe {
			command_list.CopyTextureRegion(&destination_location, 0, 0, 0, &source_location, None);
			std::mem::ManuallyDrop::drop(&mut source_location.pResource);
			std::mem::ManuallyDrop::drop(&mut destination_location.pResource);
		}
		self.mark_command_buffer_work(command_buffer_handle);
		self.retain_command_buffer_resource(command_buffer_handle, &upload);
	}
}
