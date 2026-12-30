//! Native CBV, SRV, UAV, and sampler view descriptions and shader-visible heap writes.

use super::*;

impl Context {
	/// Writes a null CBV, SRV, or UAV that matches one pipeline resource representation.
	pub(crate) fn write_null_cbv_srv_uav_descriptor(
		&self,
		descriptor: ShaderResourceDescriptor,
		cpu_handle: D3D12_CPU_DESCRIPTOR_HANDLE,
	) {
		match descriptor.kind() {
			ResourceKind::UniformBuffer => unsafe {
				self.device.CreateConstantBufferView(None, cpu_handle);
			},
			ResourceKind::StorageBuffer => unsafe {
				if descriptor.access().intersects(crate::AccessPolicies::WRITE) {
					self.device.CreateUnorderedAccessView(
						None::<&ID3D12Resource>,
						None::<&ID3D12Resource>,
						Some(&Self::structured_buffer_uav_desc(
							descriptor.buffer_element_stride().max(1),
							1,
						)),
						cpu_handle,
					);
				} else {
					self.device.CreateShaderResourceView(
						None::<&ID3D12Resource>,
						Some(&Self::structured_buffer_srv_desc(
							descriptor.buffer_element_stride().max(1),
							1,
						)),
						cpu_handle,
					);
				}
			},
			ResourceKind::StorageImage => unsafe {
				self.device.CreateUnorderedAccessView(
					None::<&ID3D12Resource>,
					None::<&ID3D12Resource>,
					Some(&Self::descriptor_texture_uav_desc(
						DXGI_FORMAT_R32_UINT,
						descriptor.texture_view(),
						Extent::square(1),
						descriptor.texture_view() == TextureViewTypes::Texture3D,
						1,
						None,
						None,
					)),
					cpu_handle,
				);
			},
			ResourceKind::AccelerationStructure => unsafe {
				self.device.CreateShaderResourceView(
					None::<&ID3D12Resource>,
					Some(&Self::null_acceleration_structure_srv_desc()),
					cpu_handle,
				);
			},
			ResourceKind::SampledImage | ResourceKind::CombinedImageSampler | ResourceKind::InputAttachment => unsafe {
				self.device.CreateShaderResourceView(
					None::<&ID3D12Resource>,
					Some(&Self::null_texture_srv_desc(descriptor.texture_view())),
					cpu_handle,
				);
			},
			ResourceKind::Sampler => {}
		}
	}

	/// Writes the default sampler used by unbound sampler slots.
	pub(crate) fn write_default_sampler_descriptor(&self, cpu_handle: D3D12_CPU_DESCRIPTOR_HANDLE) {
		let desc = D3D12_SAMPLER_DESC {
			Filter: D3D12_FILTER_MIN_MAG_MIP_LINEAR,
			AddressU: D3D12_TEXTURE_ADDRESS_MODE_CLAMP,
			AddressV: D3D12_TEXTURE_ADDRESS_MODE_CLAMP,
			AddressW: D3D12_TEXTURE_ADDRESS_MODE_CLAMP,
			MipLODBias: 0.0,
			MaxAnisotropy: 1,
			ComparisonFunc: D3D12_COMPARISON_FUNC_NEVER,
			BorderColor: [0.0, 0.0, 0.0, 0.0],
			MinLOD: 0.0,
			MaxLOD: 0.0,
		};
		unsafe {
			self.device.CreateSampler(&desc, cpu_handle);
		}
	}

	/// Describes a UAV over `element_count` structured elements of `stride` bytes from the start of a buffer.
	pub(crate) fn structured_buffer_uav_desc(stride: u32, element_count: u32) -> D3D12_UNORDERED_ACCESS_VIEW_DESC {
		D3D12_UNORDERED_ACCESS_VIEW_DESC {
			Format: DXGI_FORMAT_UNKNOWN,
			ViewDimension: D3D12_UAV_DIMENSION_BUFFER,
			Anonymous: D3D12_UNORDERED_ACCESS_VIEW_DESC_0 {
				Buffer: D3D12_BUFFER_UAV {
					FirstElement: 0,
					NumElements: element_count,
					StructureByteStride: stride,
					CounterOffsetInBytes: 0,
					Flags: D3D12_BUFFER_UAV_FLAG_NONE,
				},
			},
		}
	}

	pub(crate) fn raw_buffer_clear_uav_desc(size: usize) -> D3D12_UNORDERED_ACCESS_VIEW_DESC {
		D3D12_UNORDERED_ACCESS_VIEW_DESC {
			Format: DXGI_FORMAT_R32_TYPELESS,
			ViewDimension: D3D12_UAV_DIMENSION_BUFFER,
			Anonymous: D3D12_UNORDERED_ACCESS_VIEW_DESC_0 {
				Buffer: D3D12_BUFFER_UAV {
					FirstElement: 0,
					NumElements: (size / std::mem::size_of::<u32>()).max(1) as u32,
					StructureByteStride: 0,
					CounterOffsetInBytes: 0,
					Flags: D3D12_BUFFER_UAV_FLAG_RAW,
				},
			},
		}
	}

	/// Describes an SRV over `element_count` structured elements of `stride` bytes from the start of a buffer.
	pub(crate) fn structured_buffer_srv_desc(stride: u32, element_count: u32) -> D3D12_SHADER_RESOURCE_VIEW_DESC {
		D3D12_SHADER_RESOURCE_VIEW_DESC {
			Format: DXGI_FORMAT_UNKNOWN,
			ViewDimension: D3D12_SRV_DIMENSION_BUFFER,
			Shader4ComponentMapping: D3D12_DEFAULT_SHADER_4_COMPONENT_MAPPING,
			Anonymous: D3D12_SHADER_RESOURCE_VIEW_DESC_0 {
				Buffer: D3D12_BUFFER_SRV {
					FirstElement: 0,
					NumElements: element_count,
					StructureByteStride: stride,
					Flags: D3D12_BUFFER_SRV_FLAG_NONE,
				},
			},
		}
	}

	/// Resolves the native array slice range for a shader image view.
	pub(crate) fn descriptor_array_range(array_layers: u32, layer: Option<u32>) -> (u32, u32) {
		let array_layers = array_layers.max(1);
		if let Some(layer) = layer {
			assert!(
				layer < array_layers,
				"Invalid DX12 image descriptor layer. The most likely cause is that the selected layer exceeds the image array size."
			);
			(layer, 1)
		} else {
			(0, array_layers)
		}
	}

	/// Creates a UAV whose native dimension matches the shader resource declaration.
	pub(crate) fn descriptor_texture_uav_desc(
		format: DXGI_FORMAT,
		texture_view_type: TextureViewTypes,
		extent: Extent,
		is_3d: bool,
		array_layers: u32,
		layer: Option<u32>,
		mip_level: Option<u32>,
	) -> D3D12_UNORDERED_ACCESS_VIEW_DESC {
		let mip_level = mip_level.unwrap_or(0);

		assert!(
			layer.is_none() || texture_view_type == TextureViewTypes::Texture2DArray,
			"Invalid DX12 selected-layer descriptor. The most likely cause is that the shader resource declares Texture2D instead of Texture2DArray."
		);
		if texture_view_type == TextureViewTypes::Texture3D {
			assert!(
				is_3d && array_layers == 1 && layer.is_none(),
				"Invalid DX12 Texture3D UAV. The most likely cause is that the image is 2D or carries array-layer metadata."
			);
			return D3D12_UNORDERED_ACCESS_VIEW_DESC {
				Format: format,
				ViewDimension: D3D12_UAV_DIMENSION_TEXTURE3D,
				Anonymous: D3D12_UNORDERED_ACCESS_VIEW_DESC_0 {
					Texture3D: D3D12_TEX3D_UAV {
						MipSlice: mip_level,
						FirstWSlice: 0,
						WSize: crate::resources::image::mip_extent(extent, mip_level).depth().max(1),
					},
				},
			};
		}
		assert!(
			!is_3d,
			"Invalid DX12 2D UAV. The most likely cause is that a Texture3D image was bound to a 2D shader resource."
		);
		if matches!(
			texture_view_type,
			TextureViewTypes::TextureCube | TextureViewTypes::TextureCubeArray
		) {
			panic!("Unsupported DX12 cubemap UAV. The most likely cause is that a read-only cubemap was declared writable.");
		}
		if texture_view_type == TextureViewTypes::Texture2D && layer.is_none() {
			assert!(
				array_layers <= 1,
				"Invalid DX12 Texture2D descriptor view. The most likely cause is that an array image requires Texture2DArray metadata or a selected layer."
			);
			return D3D12_UNORDERED_ACCESS_VIEW_DESC {
				Format: format,
				ViewDimension: D3D12_UAV_DIMENSION_TEXTURE2D,
				Anonymous: D3D12_UNORDERED_ACCESS_VIEW_DESC_0 {
					Texture2D: D3D12_TEX2D_UAV {
						MipSlice: mip_level,
						PlaneSlice: 0,
					},
				},
			};
		}

		// DX12 represents a selected array layer as a one-slice Texture2DArray view.
		let (first_array_slice, array_size) = Self::descriptor_array_range(array_layers, layer);
		D3D12_UNORDERED_ACCESS_VIEW_DESC {
			Format: format,
			ViewDimension: D3D12_UAV_DIMENSION_TEXTURE2DARRAY,
			Anonymous: D3D12_UNORDERED_ACCESS_VIEW_DESC_0 {
				Texture2DArray: D3D12_TEX2D_ARRAY_UAV {
					MipSlice: mip_level,
					FirstArraySlice: first_array_slice,
					ArraySize: array_size,
					PlaneSlice: 0,
				},
			},
		}
	}

	/// Describes a UAV over every layer of an image's first mip, the subresources a clear writes.
	pub(crate) fn image_clear_uav_desc(
		format: DXGI_FORMAT,
		extent: Extent,
		is_3d: bool,
		array_layers: u32,
	) -> D3D12_UNORDERED_ACCESS_VIEW_DESC {
		let view = if is_3d {
			TextureViewTypes::Texture3D
		} else if array_layers > 1 {
			TextureViewTypes::Texture2DArray
		} else {
			TextureViewTypes::Texture2D
		};
		Self::descriptor_texture_uav_desc(format, view, extent, is_3d, array_layers.max(1), None, None)
	}

	/// Describes the null SRV of an unwritten texture slot: the declared view over one RGBA8 texel, with the six layers a
	/// cube needs.
	fn null_texture_srv_desc(texture_view_type: TextureViewTypes) -> D3D12_SHADER_RESOURCE_VIEW_DESC {
		let array_layers = match texture_view_type {
			TextureViewTypes::TextureCube | TextureViewTypes::TextureCubeArray => 6,
			_ => 1,
		};
		Self::descriptor_texture_srv_desc(
			DXGI_FORMAT_R8G8B8A8_UNORM,
			texture_view_type,
			texture_view_type == TextureViewTypes::Texture3D,
			array_layers,
			None,
			1,
			None,
		)
	}

	/// Creates an SRV whose native dimension matches the shader resource declaration.
	pub(crate) fn descriptor_texture_srv_desc(
		format: DXGI_FORMAT,
		texture_view_type: TextureViewTypes,
		is_3d: bool,
		array_layers: u32,
		layer: Option<u32>,
		mip_levels: u32,
		mip_level: Option<u32>,
	) -> D3D12_SHADER_RESOURCE_VIEW_DESC {
		let most_detailed_mip = mip_level.unwrap_or(0);
		let mip_count = mip_level.map_or(mip_levels, |_| 1);

		assert!(
			layer.is_none() || texture_view_type == TextureViewTypes::Texture2DArray,
			"Invalid DX12 selected-layer descriptor. The most likely cause is that the shader resource declares Texture2D instead of Texture2DArray."
		);
		if texture_view_type == TextureViewTypes::Texture3D {
			assert!(
				is_3d && array_layers == 1 && layer.is_none(),
				"Invalid DX12 Texture3D SRV. The most likely cause is that the image is 2D or carries array-layer metadata."
			);
			return D3D12_SHADER_RESOURCE_VIEW_DESC {
				Format: format,
				ViewDimension: D3D12_SRV_DIMENSION_TEXTURE3D,
				Shader4ComponentMapping: D3D12_DEFAULT_SHADER_4_COMPONENT_MAPPING,
				Anonymous: D3D12_SHADER_RESOURCE_VIEW_DESC_0 {
					Texture3D: D3D12_TEX3D_SRV {
						MostDetailedMip: most_detailed_mip,
						MipLevels: mip_count,
						ResourceMinLODClamp: 0.0,
					},
				},
			};
		}
		assert!(
			!is_3d,
			"Invalid DX12 2D SRV. The most likely cause is that a Texture3D image was bound to a 2D shader resource."
		);
		if texture_view_type == TextureViewTypes::TextureCube {
			assert!(
				layer.is_none() && array_layers == 6,
				"Invalid DX12 cubemap descriptor view. The most likely cause is that the image is not a six-layer cubemap."
			);
			return D3D12_SHADER_RESOURCE_VIEW_DESC {
				Format: format,
				ViewDimension: D3D12_SRV_DIMENSION_TEXTURECUBE,
				Shader4ComponentMapping: D3D12_DEFAULT_SHADER_4_COMPONENT_MAPPING,
				Anonymous: D3D12_SHADER_RESOURCE_VIEW_DESC_0 {
					TextureCube: D3D12_TEXCUBE_SRV {
						MostDetailedMip: most_detailed_mip,
						MipLevels: mip_count,
						ResourceMinLODClamp: 0.0,
					},
				},
			};
		}
		if texture_view_type == TextureViewTypes::TextureCubeArray {
			assert!(
				layer.is_none() && array_layers > 0 && array_layers.is_multiple_of(6),
				"Invalid DX12 cube-array descriptor view. The most likely cause is that the image layer count is not divisible by six."
			);
			return D3D12_SHADER_RESOURCE_VIEW_DESC {
				Format: format,
				ViewDimension: D3D12_SRV_DIMENSION_TEXTURECUBEARRAY,
				Shader4ComponentMapping: D3D12_DEFAULT_SHADER_4_COMPONENT_MAPPING,
				Anonymous: D3D12_SHADER_RESOURCE_VIEW_DESC_0 {
					TextureCubeArray: D3D12_TEXCUBE_ARRAY_SRV {
						MostDetailedMip: most_detailed_mip,
						MipLevels: mip_count,
						First2DArrayFace: 0,
						NumCubes: array_layers / 6,
						ResourceMinLODClamp: 0.0,
					},
				},
			};
		}
		if texture_view_type == TextureViewTypes::Texture2D && layer.is_none() {
			assert!(
				array_layers <= 1,
				"Invalid DX12 Texture2D descriptor view. The most likely cause is that an array image requires Texture2DArray metadata or a selected layer."
			);
			return D3D12_SHADER_RESOURCE_VIEW_DESC {
				Format: format,
				ViewDimension: D3D12_SRV_DIMENSION_TEXTURE2D,
				Shader4ComponentMapping: D3D12_DEFAULT_SHADER_4_COMPONENT_MAPPING,
				Anonymous: D3D12_SHADER_RESOURCE_VIEW_DESC_0 {
					Texture2D: D3D12_TEX2D_SRV {
						MostDetailedMip: most_detailed_mip,
						MipLevels: mip_count,
						PlaneSlice: 0,
						ResourceMinLODClamp: 0.0,
					},
				},
			};
		}

		// DX12 represents a selected array layer as a one-slice Texture2DArray view.
		let (first_array_slice, array_size) = Self::descriptor_array_range(array_layers, layer);
		D3D12_SHADER_RESOURCE_VIEW_DESC {
			Format: format,
			ViewDimension: D3D12_SRV_DIMENSION_TEXTURE2DARRAY,
			Shader4ComponentMapping: D3D12_DEFAULT_SHADER_4_COMPONENT_MAPPING,
			Anonymous: D3D12_SHADER_RESOURCE_VIEW_DESC_0 {
				Texture2DArray: D3D12_TEX2D_ARRAY_SRV {
					MostDetailedMip: most_detailed_mip,
					MipLevels: mip_count,
					FirstArraySlice: first_array_slice,
					ArraySize: array_size,
					PlaneSlice: 0,
					ResourceMinLODClamp: 0.0,
				},
			},
		}
	}

	pub(crate) fn null_acceleration_structure_srv_desc() -> D3D12_SHADER_RESOURCE_VIEW_DESC {
		D3D12_SHADER_RESOURCE_VIEW_DESC {
			Format: DXGI_FORMAT_UNKNOWN,
			ViewDimension: D3D12_SRV_DIMENSION_RAYTRACING_ACCELERATION_STRUCTURE,
			Shader4ComponentMapping: D3D12_DEFAULT_SHADER_4_COMPONENT_MAPPING,
			Anonymous: D3D12_SHADER_RESOURCE_VIEW_DESC_0 {
				RaytracingAccelerationStructure: D3D12_RAYTRACING_ACCELERATION_STRUCTURE_SRV { Location: 0 },
			},
		}
	}
}

impl Context {
	pub(crate) fn query_window_extent(handles: &window::Handles, fallback_extent: Extent) -> Extent {
		let mut rect = RECT::default();
		let ok = unsafe { GetClientRect(handles.hwnd, &mut rect) }.is_ok();

		if !ok {
			return fallback_extent;
		}

		let width = (rect.right - rect.left).max(0) as u32;
		let height = (rect.bottom - rect.top).max(0) as u32;

		if width == 0 || height == 0 {
			fallback_extent
		} else {
			Extent::rectangle(width, height)
		}
	}

	/// Resolves the frame sequence that a frame offset selects relative to `sequence_index`.
	pub(crate) fn frame_index_with_offset(&self, sequence_index: u8, frame_offset: i32) -> u8 {
		crate::submission::frame_resources::frame_index_with_offset(sequence_index as usize, frame_offset, self.frames as usize) as u8
	}

	/// Selects the shader synchronization scope for the active pipeline and command-list class.
	fn descriptor_sync(pipeline_kind: PipelineKind) -> D3D12_BARRIER_SYNC {
		match pipeline_kind {
			PipelineKind::Raster => D3D12_BARRIER_SYNC_ALL_SHADING,
			PipelineKind::Compute => D3D12_BARRIER_SYNC_COMPUTE_SHADING,
			PipelineKind::RayTracing => windows::Win32::Graphics::Direct3D12::D3D12_BARRIER_SYNC_RAYTRACING,
		}
	}

	pub(crate) fn descriptor_image_state(
		descriptor: ShaderResourceDescriptor,
		pipeline_kind: PipelineKind,
	) -> TextureBarrierState {
		let sync = Self::descriptor_sync(pipeline_kind);
		if descriptor.kind() == ResourceKind::StorageImage {
			TextureBarrierState::unordered_access(sync)
		} else {
			TextureBarrierState::shader_resource(sync)
		}
	}

	pub(crate) fn descriptor_buffer_state(
		descriptor: ShaderResourceDescriptor,
		pipeline_kind: PipelineKind,
	) -> BufferBarrierState {
		let sync = Self::descriptor_sync(pipeline_kind);
		match descriptor.kind() {
			ResourceKind::UniformBuffer => BufferBarrierState::constant_buffer(sync),
			ResourceKind::StorageBuffer if descriptor.access().intersects(crate::AccessPolicies::WRITE) => {
				BufferBarrierState::unordered_access(sync)
			}
			_ => BufferBarrierState::shader_resource(sync),
		}
	}

	/// Maps one image descriptor kind to the logical image capability its native view requires.
	pub(crate) fn descriptor_image_use(descriptor: ShaderResourceDescriptor) -> Uses {
		match descriptor.kind() {
			ResourceKind::StorageImage => Uses::Storage,
			ResourceKind::InputAttachment => Uses::InputAttachment,
			ResourceKind::SampledImage | ResourceKind::CombinedImageSampler => Uses::Image,
			_ => Uses::empty(),
		}
	}

	/// Creates the first copy of a per-frame image when an image descriptor first names it.
	pub(crate) fn materialize_descriptor_base_image_resource(&mut self, descriptor: WriteData) {
		let image_handle = match descriptor {
			WriteData::Image { handle, .. } => handle,
			WriteData::CombinedImageSampler { image_handle, .. } => image_handle,
			_ => return,
		};
		if self.images[image_handle.index() as usize].frame_resources.is_none() {
			return;
		}
		// Per-frame buffers keep sequence zero as the base resource; per-frame images need the same descriptor-visible anchor.
		let _ = self.ensure_image_resource_for_sequence(image_handle, 0);
	}

	pub(crate) fn write_native_buffer_descriptor(
		&mut self,
		descriptor: ShaderResourceDescriptor,
		handle: BaseBufferHandle,
		sequence_index: u8,
		slot: u32,
	) {
		let cpu_handle = self.shader_visible_cpu_handle(false, slot);
		let Some(resource) = self.buffer_resource_for_sequence(handle, sequence_index) else {
			// A buffer resized to zero has no backing allocation; overwrite any prior descriptor with a null view.
			self.write_null_cbv_srv_uav_descriptor(descriptor, cpu_handle);
			return;
		};
		let buffer = self.buffer(handle);
		let buffer_size = buffer.size;
		match descriptor.kind() {
			ResourceKind::UniformBuffer => {
				let size_in_bytes = Self::constant_buffer_view_size(buffer, &resource, buffer_size);
				let desc = D3D12_CONSTANT_BUFFER_VIEW_DESC {
					BufferLocation: unsafe { resource.GetGPUVirtualAddress() },
					SizeInBytes: size_in_bytes,
				};
				unsafe { self.device.CreateConstantBufferView(Some(&desc), cpu_handle) };
			}
			ResourceKind::StorageBuffer => {
				let stride = descriptor.buffer_element_stride().max(1);
				let Ok(native_size) = usize::try_from(unsafe { resource.GetDesc() }.Width) else {
					self.write_null_cbv_srv_uav_descriptor(descriptor, cpu_handle);
					return;
				};
				let stride_usize = stride as usize;
				let element_count = buffer_size.div_ceil(stride_usize).min(native_size / stride_usize);
				let Ok(element_count) = u32::try_from(element_count) else {
					self.write_null_cbv_srv_uav_descriptor(descriptor, cpu_handle);
					return;
				};
				if element_count == 0 {
					self.write_null_cbv_srv_uav_descriptor(descriptor, cpu_handle);
					return;
				}
				unsafe {
					if descriptor.access().intersects(crate::AccessPolicies::WRITE) {
						let desc = Self::structured_buffer_uav_desc(stride, element_count);
						self.device
							.CreateUnorderedAccessView(&resource, None::<&ID3D12Resource>, Some(&desc), cpu_handle);
					} else {
						let desc = Self::structured_buffer_srv_desc(stride, element_count);
						self.device.CreateShaderResourceView(&resource, Some(&desc), cpu_handle);
					}
				}
			}
			_ => (),
		}
	}

	/// Validates and rounds one logical uniform-buffer range for a native CBV.
	fn constant_buffer_view_size(buffer: &Buffer, resource: &ID3D12Resource, requested_size: usize) -> u32 {
		assert!(
			buffer.uses.intersects(Uses::Uniform),
			"Invalid DX12 uniform-buffer descriptor. The most likely cause is that the buffer was not created with uniform usage."
		);
		assert!(
			requested_size != 0,
			"Invalid DX12 constant-buffer view size. The most likely cause is that an empty logical buffer was bound as a uniform buffer. See https://learn.microsoft.com/en-us/windows/win32/direct3d12/creating-descriptors#constant-buffer-view."
		);
		let aligned_size = requested_size
			.checked_add(255)
			.map(|size| size & !255)
			.expect(
				"Invalid DX12 constant-buffer view size. The most likely cause is that 256-byte alignment overflowed the addressable range. See https://learn.microsoft.com/en-us/windows/win32/direct3d12/creating-descriptors#constant-buffer-view.",
			);
		assert!(
			aligned_size <= 64 * 1024,
			"Invalid DX12 constant-buffer view size. The most likely cause is that the requested range exceeds the 64-KiB shader-visible constant-buffer limit. See https://learn.microsoft.com/en-us/windows/win32/direct3d12/constants."
		);
		let native_width = usize::try_from(unsafe { resource.GetDesc() }.Width).expect(
			"Invalid DX12 constant-buffer allocation width. The most likely cause is that the native resource exceeds the process addressable range.",
		);
		assert!(
			aligned_size <= native_width,
			"Invalid DX12 constant-buffer view range. The most likely cause is that the 256-byte-aligned descriptor exceeds the native buffer allocation. See https://learn.microsoft.com/en-us/windows/win32/direct3d12/creating-descriptors#constant-buffer-view."
		);
		u32::try_from(aligned_size).expect(
			"Invalid DX12 constant-buffer view size. The most likely cause is that the aligned range exceeds the native 32-bit descriptor field.",
		)
	}

	/// Writes one native image descriptor using the active shader resource representation and returns its native resource.
	pub(crate) fn write_native_image_descriptor(
		&mut self,
		descriptor: ShaderResourceDescriptor,
		image_handle: crate::BaseImageHandle,
		sequence_index: u8,
		layer: Option<u32>,
		mip_level: Option<u32>,
		slot: u32,
	) -> Option<ID3D12Resource> {
		let cpu_handle = self.shader_visible_cpu_handle(false, slot);
		// An image without memory yet, such as a zero-sized image or an unplaced group member, gets a null view of its
		// format. Resizing or placing it marks its descriptors stale, so the view is written again when it has memory.
		let resource = self.ensure_image_resource_for_sequence(image_handle, sequence_index);
		let image = &self.images[image_handle.index() as usize];
		let format = Self::dxgi_shader_resource_format(image.format).unwrap_or_else(|| {
			panic!(
				"Unsupported DX12 descriptor image format. The most likely cause is that {:?} has no exact typed DXGI shader view. See https://learn.microsoft.com/en-us/windows/win32/api/dxgiformat/ne-dxgiformat-dxgi_format.",
				image.format,
			)
		});
		let uses = image.uses;
		let is_3d = image.is_3d;
		// Read dimensions from the concrete native resource when present: a per-frame dynamic image that was resized
		// on the current frame still keeps its previous dimensions on other sequences until their deferred resize runs.
		let (extent, array_layers, mip_levels) = match resource.as_ref() {
			Some(native) => {
				let desc = unsafe { native.GetDesc() };
				let extent = Extent::new(
					u32::try_from(desc.Width).unwrap_or(image.extent.width()),
					desc.Height,
					if is_3d { u32::from(desc.DepthOrArraySize).max(1) } else { 1 },
				);
				let array_layers = if is_3d { 1 } else { u32::from(desc.DepthOrArraySize).max(1) };
				let mip_levels = u32::from(desc.MipLevels).max(1);
				(extent, array_layers, mip_levels)
			}
			None => (image.extent, image.array_layers.max(1), image.mip_levels()),
		};
		// A write that names a layer or mip past this native copy's bounds clamps to the last valid slice.
		let layer = layer.map(|layer| layer.min(array_layers - 1));
		let mip_level = mip_level.map(|mip_level| mip_level.min(mip_levels - 1));
		unsafe {
			if descriptor.kind() == ResourceKind::StorageImage {
				assert!(
					uses.intersects(Uses::Storage),
					"Invalid DX12 storage-image descriptor. The most likely cause is that the image was not created with storage usage."
				);
				let desc = Self::descriptor_texture_uav_desc(
					format,
					descriptor.texture_view(),
					extent,
					is_3d,
					array_layers,
					layer,
					mip_level,
				);
				self.device
					.CreateUnorderedAccessView(resource.as_ref(), None::<&ID3D12Resource>, Some(&desc), cpu_handle);
			} else {
				let desc = Self::descriptor_texture_srv_desc(
					format,
					descriptor.texture_view(),
					is_3d,
					array_layers,
					layer,
					mip_levels,
					mip_level,
				);
				self.device
					.CreateShaderResourceView(resource.as_ref(), Some(&desc), cpu_handle);
			}
		}
		resource
	}

	/// Writes the native sampler of `sampler_handle` at `slot` of the shader-visible sampler heap.
	pub(crate) fn write_native_sampler_descriptor(&mut self, sampler_handle: SamplerHandle, slot: u32) {
		let cpu_handle = self.shader_visible_cpu_handle(true, slot);
		let sampler = self.samplers.get(sampler_handle.index() as usize).expect(
			"Invalid DX12 sampler descriptor. The most likely cause is that the sampler handle came from another device. Write samplers built by this device.",
		);
		let filter = Self::sampler_filter(
			sampler.filtering_mode,
			sampler.mip_map_mode,
			sampler.reduction_mode,
			sampler.anisotropy.is_some(),
		);
		let address_mode = Self::sampler_address_mode(sampler.addressing_mode);
		let max_anisotropy = sampler.anisotropy.unwrap_or(1.0).clamp(1.0, 16.0).round() as u32;
		let desc = D3D12_SAMPLER_DESC {
			Filter: filter,
			AddressU: address_mode,
			AddressV: address_mode,
			AddressW: address_mode,
			MipLODBias: 0.0,
			MaxAnisotropy: max_anisotropy,
			ComparisonFunc: D3D12_COMPARISON_FUNC_NEVER,
			BorderColor: [0.0, 0.0, 0.0, 0.0],
			MinLOD: sampler.min_lod,
			MaxLOD: sampler.max_lod,
		};
		unsafe {
			self.device.CreateSampler(&desc, cpu_handle);
		}
	}

	/// Encodes the D3D12 filter of a sampler, for the sampler heap and for the static samplers of a root signature.
	pub(crate) fn sampler_filter(
		filtering_mode: FilteringModes,
		mip_map_mode: FilteringModes,
		reduction_mode: SamplingReductionModes,
		anisotropic: bool,
	) -> D3D12_FILTER {
		if anisotropic {
			return match reduction_mode {
				SamplingReductionModes::WeightedAverage => D3D12_FILTER_ANISOTROPIC,
				SamplingReductionModes::Min => D3D12_FILTER_MINIMUM_ANISOTROPIC,
				SamplingReductionModes::Max => D3D12_FILTER_MAXIMUM_ANISOTROPIC,
			};
		}

		let min = match filtering_mode {
			FilteringModes::Closest => 0,
			FilteringModes::Linear => 1,
		};
		let mag = min;
		let mip = match mip_map_mode {
			FilteringModes::Closest => 0,
			FilteringModes::Linear => 1,
		};
		let reduction = match reduction_mode {
			SamplingReductionModes::WeightedAverage => 0,
			SamplingReductionModes::Min => 2,
			SamplingReductionModes::Max => 3,
		};

		D3D12_FILTER(
			(min << D3D12_MIN_FILTER_SHIFT)
				| (mag << D3D12_MAG_FILTER_SHIFT)
				| (mip << D3D12_MIP_FILTER_SHIFT)
				| (reduction << D3D12_FILTER_REDUCTION_TYPE_SHIFT),
		)
	}

	pub(crate) fn sampler_address_mode(addressing_mode: SamplerAddressingModes) -> D3D12_TEXTURE_ADDRESS_MODE {
		match addressing_mode {
			SamplerAddressingModes::Repeat => D3D12_TEXTURE_ADDRESS_MODE_WRAP,
			SamplerAddressingModes::Mirror => D3D12_TEXTURE_ADDRESS_MODE_MIRROR,
			SamplerAddressingModes::Clamp => D3D12_TEXTURE_ADDRESS_MODE_CLAMP,
			SamplerAddressingModes::Border { .. } => D3D12_TEXTURE_ADDRESS_MODE_BORDER,
		}
	}
}
