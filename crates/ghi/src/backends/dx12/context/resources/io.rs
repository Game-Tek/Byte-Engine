//! DX12 resource metadata for native resource-IO requests.

use super::super::*;

impl Device {
	/// Returns the native device used to create DirectStorage queues and completion fences.
	pub(crate) fn resource_io_native_device(&self) -> &ID3D12Device10 {
		&self.device
	}

	/// Returns the DirectStorage runtime this device loaded lazily on first use, or the error explaining why it is
	/// unavailable.
	pub(crate) fn direct_storage_runtime(&mut self) -> Result<&crate::backends::dx12::io::DirectStorageRuntime, String> {
		self.direct_storage_runtime
			.get_or_insert_with(crate::backends::dx12::io::DirectStorageRuntime::load)
			.as_ref()
			.map_err(Clone::clone)
	}

	/// Resolves a static buffer and its current DirectStorage compatibility without changing resource state.
	pub(crate) fn resource_io_buffer_destination(
		&self,
		buffer_handle: BaseBufferHandle,
	) -> Option<ResourceIoBufferDestination> {
		let buffer = self.buffer(buffer_handle);
		if buffer.copies != crate::Copies::One {
			return None;
		}

		let resource = buffer.memory.resource.clone()?;
		let state = self
			.buffer_states
			.get(&Self::native_resource_key(&resource))
			.copied()
			.unwrap_or(BufferBarrierState::COMMON);
		let common_state = matches!(
			state,
			BufferBarrierState::COMMON | BufferBarrierState::COPY_SOURCE | BufferBarrierState::COPY_DESTINATION
		);

		Some(ResourceIoBufferDestination {
			resource,
			size: buffer.size,
			common_state,
			direct_storage_compatible: buffer.memory.heap_kind == BufferHeapKind::Default,
		})
	}

	/// Resolves a static image and its current DirectStorage compatibility without changing resource state.
	pub(crate) fn resource_io_image_destination(
		&self,
		image_handle: crate::BaseImageHandle,
	) -> Option<ResourceIoImageDestination> {
		let image = self.images.get(image_handle.index() as usize)?;
		if image.frame_resources.is_some() {
			return None;
		}

		let resource = image.resource.clone()?;
		let common_state = self
			.image_states
			.get(&Self::native_resource_key(&resource))
			.copied()
			.unwrap_or(TextureBarrierState::COMMON)
			.layout
			== D3D12_BARRIER_LAYOUT_COMMON;

		Some(ResourceIoImageDestination {
			resource,
			extent: image.extent,
			format: image.format,
			array_layers: image.array_layers,
			mip_levels: image.mip_levels(),
			common_state,
		})
	}
}
