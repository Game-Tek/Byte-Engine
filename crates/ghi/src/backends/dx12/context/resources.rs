//! Buffer and image allocation, format support validation, dynamic resizing, image-group placement, and DirectStorage metadata.

use super::*;

impl Context {
	/// Creates every copy of a buffer up front and returns the buffer's index, so a buffer built mid-frame never shares
	/// a copy with another frame in flight.
	pub(crate) fn create_buffer(
		&mut self,
		layout: Layout,
		uses: Uses,
		host_access: crate::HostAccess,
		copies: crate::Copies,
		name: Option<&str>,
	) -> u64 {
		let name = self.debug_name(name);
		let mut storages = (0..copies.count(self.frames))
			.map(|_| self.create_buffer_memory(layout.size(), host_access, uses, name.as_deref()))
			.collect::<Vec<_>>();
		let memory = storages.remove(0);
		self.buffers.push(Buffer {
			memory,
			frame_copies: storages,
			size: layout.size(),
			align: layout.align(),
			uses,
			host_access,
			copies,
			name,
		});
		(self.buffers.len() - 1) as u64
	}

	pub(crate) fn buffer(&self, buffer_handle: BaseBufferHandle) -> &Buffer {
		&self.buffers[buffer_handle.index() as usize]
	}

	/// Returns the native resource of the copy `sequence_index` uses, and keeps it alive with the recording command
	/// buffer, which every native consumer goes through.
	pub(crate) fn buffer_resource_for_sequence(
		&mut self,
		buffer_handle: BaseBufferHandle,
		sequence_index: u8,
	) -> Option<ID3D12Resource> {
		let resource = self.buffer(buffer_handle).memory(sequence_index).resource.clone();
		if let (Some(command_buffer), Some(resource)) = (self.active_command_buffer, resource.as_ref()) {
			self.retain_command_buffer_resource(command_buffer, resource);
		}
		resource
	}

	/// Creates the native resource of one copy of a `size`-byte buffer, and maps it for its lifetime when the CPU
	/// accesses it.
	///
	/// # Panics
	///
	/// Panics when the device can't allocate the memory.
	pub(crate) fn create_buffer_memory(
		&self,
		size: usize,
		host_access: crate::HostAccess,
		uses: Uses,
		name: Option<&str>,
	) -> BufferMemory {
		let resource_size = Self::buffer_resource_size(size, uses);
		let (resource, mapped, heap_kind) = self.create_buffer_resource(resource_size, host_access);
		if let Some(resource) = resource.as_ref() {
			self.name_object(resource, name);
		}
		assert!(
			size == 0 || resource.is_some(),
			"Failed to allocate a {size}-byte DX12 buffer. The most likely cause is that the device is out of memory. Free resources or lower the memory settings that size this buffer."
		);
		BufferMemory {
			resource,
			mapped,
			heap_kind,
		}
	}

	/// Rounds native allocations to the full range exposed by DX12 buffer descriptors.
	pub(crate) fn buffer_resource_size(size: usize, uses: Uses) -> usize {
		if uses.intersects(Uses::Uniform) {
			size.max(1).next_multiple_of(256)
		} else if uses.intersects(Uses::Storage) {
			// HLSL packs flat u8 and u16 storage arrays into 32-bit words, so the final partial word needs backing memory.
			size.max(1).next_multiple_of(std::mem::size_of::<u32>())
		} else {
			size
		}
	}

	/// Returns the heap a buffer the CPU accesses as `host_access` lives in.
	pub(crate) fn buffer_heap_kind(host_access: crate::HostAccess) -> BufferHeapKind {
		match host_access {
			crate::HostAccess::None => BufferHeapKind::Default,
			crate::HostAccess::Write => BufferHeapKind::Upload,
			crate::HostAccess::Read => BufferHeapKind::Readback,
		}
	}

	/// Creates a committed buffer resource in the heap `host_access` selects, and maps it when the CPU accesses it.
	pub(crate) fn create_buffer_resource(
		&self,
		size: usize,
		host_access: crate::HostAccess,
	) -> (Option<ID3D12Resource>, *mut u8, BufferHeapKind) {
		self.create_buffer_resource_with_mapping(size, host_access, true)
	}

	/// Creates a committed buffer resource in the heap `host_access` selects, mapping it only when `map` is true and
	/// the heap is CPU-visible.
	pub(crate) fn create_buffer_resource_with_mapping(
		&self,
		size: usize,
		host_access: crate::HostAccess,
		map: bool,
	) -> (Option<ID3D12Resource>, *mut u8, BufferHeapKind) {
		let heap_kind = Self::buffer_heap_kind(host_access);
		if size == 0 {
			return (None, std::ptr::null_mut(), heap_kind);
		}

		let cpu_visible = heap_kind != BufferHeapKind::Default;
		// Every heap here takes shader writes, so any buffer can be cleared and written as an unordered-access view.
		let resource_flags = D3D12_RESOURCE_FLAG_ALLOW_UNORDERED_ACCESS;
		let heap_properties = match heap_kind {
			// CPU-cached system memory, the only memory both the CPU reads and shaders may write on a discrete GPU.
			BufferHeapKind::Readback => D3D12_HEAP_PROPERTIES {
				Type: d3d12::D3D12_HEAP_TYPE_CUSTOM,
				CPUPageProperty: d3d12::D3D12_CPU_PAGE_PROPERTY_WRITE_BACK,
				MemoryPoolPreference: d3d12::D3D12_MEMORY_POOL_L0,
				CreationNodeMask: 1,
				VisibleNodeMask: 1,
			},
			// Write-combined system memory, as an upload heap is on a discrete GPU, which shaders may also write.
			BufferHeapKind::Upload => D3D12_HEAP_PROPERTIES {
				Type: d3d12::D3D12_HEAP_TYPE_CUSTOM,
				CPUPageProperty: d3d12::D3D12_CPU_PAGE_PROPERTY_WRITE_COMBINE,
				MemoryPoolPreference: d3d12::D3D12_MEMORY_POOL_L0,
				CreationNodeMask: 1,
				VisibleNodeMask: 1,
			},
			BufferHeapKind::Default => D3D12_HEAP_PROPERTIES {
				Type: D3D12_HEAP_TYPE_DEFAULT,
				CPUPageProperty: D3D12_CPU_PAGE_PROPERTY_UNKNOWN,
				MemoryPoolPreference: D3D12_MEMORY_POOL_UNKNOWN,
				CreationNodeMask: 1,
				VisibleNodeMask: 1,
			},
		};
		let resource_desc = D3D12_RESOURCE_DESC1 {
			Dimension: D3D12_RESOURCE_DIMENSION_BUFFER,
			Alignment: 0,
			Width: size.max(1) as u64,
			Height: 1,
			DepthOrArraySize: 1,
			MipLevels: 1,
			Format: DXGI_FORMAT_UNKNOWN,
			SampleDesc: DXGI_SAMPLE_DESC { Count: 1, Quality: 0 },
			Layout: D3D12_TEXTURE_LAYOUT_ROW_MAJOR,
			Flags: resource_flags,
			SamplerFeedbackMipRegion: Default::default(),
		};

		let mut resource: Option<ID3D12Resource> = None;
		let result = unsafe {
			// Enhanced-barrier buffer creation requires UNDEFINED regardless of the heap type.
			self.device.CreateCommittedResource3(
				&heap_properties,
				D3D12_HEAP_FLAG_NONE,
				&resource_desc,
				D3D12_BARRIER_LAYOUT_UNDEFINED,
				None,
				None::<&ID3D12ProtectedResourceSession>,
				None,
				&mut resource,
			)
		};
		// A handle without memory would make later GPU work silently read and write nothing, so failure stops here.
		if let Err(error) = result {
			let report = device_removed_report(&self.device);
			panic!(
				"Failed to create a {size}-byte DX12 buffer in the {heap_kind:?} heap: {error:?}. The most likely cause is that the GPU ran out of memory or the device was removed. Free unused buffers or lower resource sizes.
{report}"
			);
		}
		let resource = resource.expect("A successful CreateCommittedResource3 returns the resource.");

		let mut mapped: *mut std::ffi::c_void = std::ptr::null_mut();
		if cpu_visible && map {
			let read_range = if heap_kind == BufferHeapKind::Readback {
				D3D12_RANGE { Begin: 0, End: size }
			} else {
				D3D12_RANGE { Begin: 0, End: 0 }
			};
			if let Err(error) = unsafe { resource.Map(0, Some(&read_range), Some(&mut mapped)) } {
				let report = device_removed_report(&self.device);
				panic!(
					"Failed to map a {size}-byte DX12 buffer in the {heap_kind:?} heap: {error:?}. The most likely cause is that the device was removed. Check the report below for the command that faulted.
{report}"
				);
			}
		}

		(Some(resource), mapped.cast::<u8>(), heap_kind)
	}

	/// Rejects image metadata that cannot describe one native 2D or 3D texture.
	pub(crate) fn validate_image_dimension(extent: Extent, is_3d: bool, array_layers: u32, cube_compatible: bool) {
		assert!(
			array_layers > 0,
			"Invalid DX12 image array size. The most likely cause is that the image builder supplied an empty array."
		);
		if is_3d {
			assert!(
				array_layers == 1 && !cube_compatible,
				"Invalid DX12 3D texture array. The most likely cause is that array or cubemap metadata was combined with a Texture3D extent. DX12 interprets DepthOrArraySize as depth for Texture3D resources. See https://learn.microsoft.com/en-us/windows/win32/api/d3d12/ns-d3d12-d3d12_resource_desc."
			);
		} else {
			assert!(
				extent.depth() <= 1,
				"Invalid DX12 2D texture depth. The most likely cause is that a 2D image was resized with a 3D extent."
			);
		}
	}

	pub(crate) fn create_image_resource(
		&self,
		extent: Extent,
		is_3d: bool,
		format: Formats,
		uses: Uses,
		array_layers: u32,
		mip_levels: u32,
		optimized_clear_value: Option<D3D12_CLEAR_VALUE>,
		name: Option<&str>,
	) -> Option<ID3D12Resource> {
		let resource_desc = Self::image_resource_desc(extent, is_3d, format, uses, array_layers, mip_levels)?;
		let heap_properties = D3D12_HEAP_PROPERTIES {
			Type: D3D12_HEAP_TYPE_DEFAULT,
			CPUPageProperty: D3D12_CPU_PAGE_PROPERTY_UNKNOWN,
			MemoryPoolPreference: D3D12_MEMORY_POOL_UNKNOWN,
			CreationNodeMask: 1,
			VisibleNodeMask: 1,
		};
		let mut resource = None;
		let result = unsafe {
			self.device.CreateCommittedResource3(
				&heap_properties,
				D3D12_HEAP_FLAG_NONE,
				&resource_desc,
				D3D12_BARRIER_LAYOUT_COMMON,
				optimized_clear_value.as_ref().map(|clear_value| clear_value as *const _),
				None::<&ID3D12ProtectedResourceSession>,
				None,
				&mut resource,
			)
		};
		let resource = self.expect_image_resource(result, resource, format, extent, is_3d, uses, array_layers);
		self.name_object(&resource, name);
		Some(resource)
	}

	/// Creates an image-group member at `offset` inside `heap`.
	///
	/// The member starts in the undefined layout, so its first barrier must discard its contents.
	pub(crate) fn create_placed_image_resource(
		&self,
		heap: &ID3D12Heap,
		offset: u64,
		resource_desc: &D3D12_RESOURCE_DESC1,
		(format, extent, is_3d, uses, array_layers): (Formats, Extent, bool, Uses, u32),
		optimized_clear_value: Option<D3D12_CLEAR_VALUE>,
		name: Option<&str>,
	) -> ID3D12Resource {
		let mut resource = None;
		let result = unsafe {
			self.device.CreatePlacedResource2(
				heap,
				offset,
				resource_desc,
				D3D12_BARRIER_LAYOUT_UNDEFINED,
				optimized_clear_value.as_ref().map(|clear_value| clear_value as *const _),
				None,
				&mut resource,
			)
		};
		let resource = self.expect_image_resource(result, resource, format, extent, is_3d, uses, array_layers);
		self.name_object(&resource, name);
		resource
	}

	/// Unwraps a native image creation result, logging the device state before a failure panics.
	fn expect_image_resource(
		&self,
		result: windows::core::Result<()>,
		resource: Option<ID3D12Resource>,
		format: Formats,
		extent: Extent,
		is_3d: bool,
		uses: Uses,
		array_layers: u32,
	) -> ID3D12Resource {
		if let Err(error) = result {
			let removed_reason = unsafe { self.device.GetDeviceRemovedReason() };
			self.log_dx12_error(format!(
				"Failed to create DX12 image resource. Format: {:?}. Extent: {:?}. Dimension: {}D. Uses: {:?}. Array layers: {}. Error: {error:?}. Device removed reason: {removed_reason:?}",
				format,
				extent,
				if is_3d { 3 } else { 2 },
				uses,
				array_layers
			));
			panic!(
				"Failed to create a DX12 image resource. The most likely cause is that the requested format/use combination is invalid, memory is exhausted, or the device was removed. Native error: {error:?}. Device removed reason: {removed_reason:?}."
			);
		}
		resource.expect(
			"Failed to create a DX12 image resource. The most likely cause is that the driver reported success without returning the requested native resource.",
		)
	}

	/// Describes a native texture for an image, or returns `None` when the image has no extent or native format.
	pub(crate) fn image_resource_desc(
		extent: Extent,
		is_3d: bool,
		format: Formats,
		uses: Uses,
		array_layers: u32,
		mip_levels: u32,
	) -> Option<D3D12_RESOURCE_DESC1> {
		Self::validate_image_dimension(extent, is_3d, array_layers, false);
		let dxgi_format = Self::dxgi_resource_format(format, uses)?;
		if extent.width() == 0 || extent.height() == 0 || (is_3d && extent.depth() == 0) {
			return None;
		}

		let flags = Self::image_resource_flags(format, uses);
		let depth_or_array_size = if is_3d {
			u16::try_from(extent.depth().max(1)).expect(
				"Invalid DX12 image depth. The most likely cause is that the 3D texture depth exceeds the native 16-bit limit.",
			)
		} else {
			u16::try_from(array_layers.max(1)).expect(
				"Invalid DX12 image array size. The most likely cause is that the layer count exceeds the native 16-bit limit.",
			)
		};
		let resource_desc = D3D12_RESOURCE_DESC1 {
			Dimension: if is_3d {
				D3D12_RESOURCE_DIMENSION_TEXTURE3D
			} else {
				D3D12_RESOURCE_DIMENSION_TEXTURE2D
			},
			Alignment: 0,
			Width: extent.width().max(1) as u64,
			Height: extent.height().max(1),
			DepthOrArraySize: depth_or_array_size,
			MipLevels: u16::try_from(mip_levels).expect(
				"Invalid DX12 mip count. The most likely cause is that the image metadata exceeds the native 16-bit limit.",
			),
			Format: dxgi_format,
			SampleDesc: DXGI_SAMPLE_DESC { Count: 1, Quality: 0 },
			Layout: D3D12_TEXTURE_LAYOUT_UNKNOWN,
			Flags: flags,
			SamplerFeedbackMipRegion: Default::default(),
		};
		Some(resource_desc)
	}

	/// Verifies every native view capability promised by an image before its logical handle is published.
	pub(crate) fn validate_image_format_support(&self, format: Formats, uses: Uses, is_3d: bool) {
		assert!(
			!uses.intersects(Uses::DepthStencil) || format.is_depth(),
			"Invalid DX12 depth-stencil image. The most likely cause is that depth-stencil usage was requested for a color format."
		);
		// A depth format with render-target use attaches as a depth target, so only storage use is invalid.
		assert!(
			!format.is_depth() || !uses.intersects(Uses::Storage),
			"Invalid DX12 depth image usage. The most likely cause is that a depth format was requested as a storage image, which D3D12 depth resources can't be. Read depth through a sampled view, or copy it into a color image. See https://learn.microsoft.com/en-us/windows/win32/api/d3d12/ne-d3d12-d3d12_resource_flags."
		);
		assert!(
			!is_3d || (!format.is_depth() && !uses.intersects(Uses::RenderTarget | Uses::DepthStencil)),
			"Invalid DX12 3D attachment image. The most likely cause is that the current attachment path requires a 2D render-target or depth-stencil view."
		);
		// D3D12 reads rate images only as 2D R8_UINT textures that are neither render targets nor depth targets.
		assert!(
			!uses.contains(Uses::ShadingRate)
				|| (format == Formats::U8
					&& !is_3d && !uses.intersects(Uses::RenderTarget | Uses::DepthStencil | Uses::Transient)),
			"Invalid DX12 shading-rate image. The most likely cause is a shading-rate image that isn't a 2D U8 image, or that is also a render target, depth target, or transient image. Create it as a 2D U8 image with Uses::ShadingRate and, to write it, Uses::Storage. See https://microsoft.github.io/DirectX-Specs/d3d/VariableRateShading.html."
		);
		let exact = |dxgi_format: Option<DXGI_FORMAT>, view: &str| {
			dxgi_format.unwrap_or_else(|| {
				panic!(
					"Unsupported DX12 {view} format. The most likely cause is that {format:?} has no exact DXGI representation. See https://learn.microsoft.com/en-us/windows/win32/api/dxgiformat/ne-dxgiformat-dxgi_format."
				)
			})
		};
		let resource_format = exact(Self::dxgi_resource_format(format, uses), "image");
		let attachment_format = exact(Self::dxgi_format(format), "image view");
		let shader_format = || exact(Self::dxgi_shader_resource_format(format), "shader view");

		// Each operation the image's uses promise, as the format it runs on and the support it needs.
		let none = d3d12::D3D12_FORMAT_SUPPORT2_NONE;
		let mut required =
			SmallVec::<[(DXGI_FORMAT, d3d12::D3D12_FORMAT_SUPPORT1, d3d12::D3D12_FORMAT_SUPPORT2, &str); 6]>::new();
		required.push(if is_3d {
			(resource_format, d3d12::D3D12_FORMAT_SUPPORT1_TEXTURE3D, none, "3D texture")
		} else {
			(resource_format, d3d12::D3D12_FORMAT_SUPPORT1_TEXTURE2D, none, "2D texture")
		});
		if uses.intersects(Uses::Image) {
			// Integer formats never filter, so D3D12 reports no sampling support for them. Shaders load them, or read
			// them through a point sampler, which Shader Model 6.7's advanced texture operations allow.
			let sample = if format.is_unsigned_integer() {
				d3d12::D3D12_FORMAT_SUPPORT1_NONE
			} else {
				d3d12::D3D12_FORMAT_SUPPORT1_SHADER_SAMPLE
			};
			let support = d3d12::D3D12_FORMAT_SUPPORT1_SHADER_LOAD | sample;
			required.push((shader_format(), support, none, "shader-resource load and sampling"));
		}
		if uses.intersects(Uses::InputAttachment) {
			required.push((
				shader_format(),
				d3d12::D3D12_FORMAT_SUPPORT1_SHADER_LOAD,
				none,
				"input-attachment shader load",
			));
		}
		if format.is_depth() {
			required.push((
				attachment_format,
				d3d12::D3D12_FORMAT_SUPPORT1_DEPTH_STENCIL,
				none,
				"depth-stencil view",
			));
		} else if uses.intersects(Uses::RenderTarget) {
			required.push((
				attachment_format,
				d3d12::D3D12_FORMAT_SUPPORT1_RENDER_TARGET,
				none,
				"render-target view",
			));
		}
		if uses.intersects(Uses::Storage) {
			required.push((
				shader_format(),
				d3d12::D3D12_FORMAT_SUPPORT1_TYPED_UNORDERED_ACCESS_VIEW,
				d3d12::D3D12_FORMAT_SUPPORT2_UAV_TYPED_STORE,
				"typed unordered-access view and store",
			));
		}
		for (dxgi_format, support1, support2, operation) in required {
			self.assert_format_support(dxgi_format, support1, support2, format, operation);
		}
	}

	/// Verifies optional typed-UAV reads required by one shader resource declaration.
	pub(crate) fn validate_typed_uav_format_support(&self, format: Formats, access: crate::AccessPolicies) {
		if !access.intersects(crate::AccessPolicies::READ) {
			return;
		}
		let native_format = Self::dxgi_shader_resource_format(format).unwrap_or_else(|| {
			panic!(
				"Unsupported DX12 storage-image format. The most likely cause is that {format:?} has no exact typed DXGI view. See https://learn.microsoft.com/en-us/windows/win32/api/dxgiformat/ne-dxgiformat-dxgi_format."
			)
		});
		self.assert_format_support(
			native_format,
			d3d12::D3D12_FORMAT_SUPPORT1_NONE,
			d3d12::D3D12_FORMAT_SUPPORT2_UAV_TYPED_LOAD,
			format,
			"typed unordered-access load",
		);
	}

	/// Queries device support for every DXGI format an image of any [`Formats`] variant creates or views, for the table
	/// [`Self::query_format_support`] reads. The result is sorted by format and holds each format once.
	pub(crate) fn query_format_supports(device: &ID3D12Device10) -> Box<[d3d12::D3D12_FEATURE_DATA_FORMAT_SUPPORT]> {
		// Depth formats map to a typeless resource, a typed shader view and a depth view; the rest map to one format.
		let mut formats = Formats::ALL
			.iter()
			.flat_map(|&format| {
				[
					Self::dxgi_format(format),
					Self::dxgi_shader_resource_format(format),
					Self::dxgi_resource_format(format, Uses::Image),
				]
			})
			.flatten()
			.collect::<Vec<_>>();
		formats.sort_unstable_by_key(|format| format.0);
		formats.dedup();
		formats
			.into_iter()
			.map(|format| {
				let unsupported = d3d12::D3D12_FEATURE_DATA_FORMAT_SUPPORT {
					Format: format,
					..Default::default()
				};
				// A format the driver rejects the query for supports nothing, so creating an image with it fails
				// validation with the operation it lacks instead of failing device creation for every application.
				crate::backends::dx12::Device::feature_support(device, d3d12::D3D12_FEATURE_FORMAT_SUPPORT, unsupported).unwrap_or(unsupported)
			})
			.collect()
	}

	/// Returns device support for one exact DXGI format from the table the device queried at creation.
	fn query_format_support(&self, format: DXGI_FORMAT) -> d3d12::D3D12_FEATURE_DATA_FORMAT_SUPPORT {
		let index = self
			.format_support
			.binary_search_by_key(&format.0, |support| support.Format.0)
			.unwrap_or_else(|_| {
				panic!(
					"DX12 format support is unknown for {format:?}. The most likely cause is that a Formats variant maps to this DXGI format but is missing from Formats::ALL, so device creation never queried it. Add the variant to Formats::ALL."
				)
			});
		self.format_support[index]
	}

	/// Rejects a format when its driver support does not cover every required resource operation.
	fn assert_format_support(
		&self,
		dxgi_format: DXGI_FORMAT,
		support1: d3d12::D3D12_FORMAT_SUPPORT1,
		support2: d3d12::D3D12_FORMAT_SUPPORT2,
		format: Formats,
		operation: &str,
	) {
		let support = self.query_format_support(dxgi_format);
		assert!(
			support.Support1.contains(support1) && support.Support2.contains(support2),
			"Unsupported DX12 image operation. The most likely cause is that {format:?} does not support {operation} on this device. Use another format for this image. See https://learn.microsoft.com/en-us/windows/win32/api/d3d12/ne-d3d12-d3d12_format_support1."
		);
	}

	pub(crate) fn image_resource_flags(format: Formats, uses: Uses) -> D3D12_RESOURCE_FLAGS {
		let mut flags = D3D12_RESOURCE_FLAG_NONE;
		if uses.intersects(Uses::RenderTarget) && !format.is_depth() {
			flags |= D3D12_RESOURCE_FLAG_ALLOW_RENDER_TARGET;
		}
		if uses.intersects(Uses::DepthStencil) || format.is_depth() {
			flags |= D3D12_RESOURCE_FLAG_ALLOW_DEPTH_STENCIL;
		}
		// Integer render targets clear through a UAV too: a float clear color can't hold every 32-bit pattern exactly.
		if uses.intersects(Uses::Storage) || (uses.intersects(Uses::RenderTarget) && format == Formats::U32) {
			flags |= D3D12_RESOURCE_FLAG_ALLOW_UNORDERED_ACCESS;
		}
		flags
	}

	pub(crate) fn optimized_image_clear_value(
		format: Formats,
		flags: D3D12_RESOURCE_FLAGS,
		clear: ClearValue,
	) -> Option<D3D12_CLEAR_VALUE> {
		if flags.contains(D3D12_RESOURCE_FLAG_ALLOW_DEPTH_STENCIL) && format.is_depth() {
			return Some(D3D12_CLEAR_VALUE {
				Format: Self::dxgi_format(format).expect("Depth formats require a DX12 DSV format."),
				Anonymous: D3D12_CLEAR_VALUE_0 {
					DepthStencil: D3D12_DEPTH_STENCIL_VALUE {
						Depth: clear.depth_or(0.0),
						Stencil: 0,
					},
				},
			});
		}

		if flags.contains(D3D12_RESOURCE_FLAG_ALLOW_RENDER_TARGET) {
			return Some(D3D12_CLEAR_VALUE {
				Format: Self::dxgi_format(format)?,
				Anonymous: D3D12_CLEAR_VALUE_0 {
					Color: clear.to_rgba_f32(),
				},
			});
		}

		None
	}

	/// Creates an RTV description for `layer_count` layers from `first_layer`: one selected layer, or a shader-selected
	/// layer range.
	pub(crate) fn render_target_view_desc(
		format: Formats,
		array_layers: u32,
		first_layer: u32,
		layer_count: u32,
	) -> D3D12_RENDER_TARGET_VIEW_DESC {
		let format = Self::dxgi_format(format).expect(
			"Unsupported DX12 render-target format. The most likely cause is that the attachment uses a format without a native RTV mapping.",
		);
		D3D12_RENDER_TARGET_VIEW_DESC {
			Format: format,
			ViewDimension: if array_layers > 1 {
				D3D12_RTV_DIMENSION_TEXTURE2DARRAY
			} else {
				D3D12_RTV_DIMENSION_TEXTURE2D
			},
			Anonymous: if array_layers > 1 {
				D3D12_RENDER_TARGET_VIEW_DESC_0 {
					Texture2DArray: D3D12_TEX2D_ARRAY_RTV {
						MipSlice: 0,
						FirstArraySlice: first_layer,
						ArraySize: layer_count,
						PlaneSlice: 0,
					},
				}
			} else {
				D3D12_RENDER_TARGET_VIEW_DESC_0 {
					Texture2D: D3D12_TEX2D_RTV {
						MipSlice: 0,
						PlaneSlice: 0,
					},
				}
			},
		}
	}

	/// Creates a DSV description for `layer_count` layers from `first_layer`: one selected layer, or a shader-selected
	/// layer range. Sets `D3D12_DSV_FLAG_READ_ONLY_DEPTH` when `read_only` is true.
	pub(crate) fn depth_stencil_view_desc(
		format: Formats,
		array_layers: u32,
		first_layer: u32,
		layer_count: u32,
		read_only: bool,
	) -> D3D12_DEPTH_STENCIL_VIEW_DESC {
		D3D12_DEPTH_STENCIL_VIEW_DESC {
			Format: Self::dxgi_format(format).expect(
				"Unsupported DX12 depth-stencil format. The most likely cause is that the attachment uses a format without a native DSV mapping.",
			),
			ViewDimension: if array_layers > 1 {
				D3D12_DSV_DIMENSION_TEXTURE2DARRAY
			} else {
				D3D12_DSV_DIMENSION_TEXTURE2D
			},
			Flags: if read_only {
				D3D12_DSV_FLAG_READ_ONLY_DEPTH
			} else {
				D3D12_DSV_FLAG_NONE
			},
			Anonymous: if array_layers > 1 {
				D3D12_DEPTH_STENCIL_VIEW_DESC_0 {
					Texture2DArray: D3D12_TEX2D_ARRAY_DSV {
						MipSlice: 0,
						FirstArraySlice: first_layer,
						ArraySize: layer_count,
					},
				}
			} else {
				D3D12_DEPTH_STENCIL_VIEW_DESC_0 {
					Texture2D: D3D12_TEX2D_DSV { MipSlice: 0 },
				}
			},
		}
	}

	pub(crate) fn dxgi_resource_format(format: Formats, uses: Uses) -> Option<DXGI_FORMAT> {
		if format.is_depth() && uses.intersects(Uses::Image | Uses::InputAttachment) {
			match format {
				Formats::Depth16 => Some(DXGI_FORMAT_R16_TYPELESS),
				Formats::Depth32 => Some(DXGI_FORMAT_R32_TYPELESS),
				_ => unreachable!("Depth format check accepted a non-depth format."),
			}
		} else {
			Self::dxgi_format(format)
		}
	}

	pub(crate) fn dxgi_shader_resource_format(format: Formats) -> Option<DXGI_FORMAT> {
		if format.is_depth() {
			match format {
				Formats::Depth16 => Some(DXGI_FORMAT_R16_UNORM),
				Formats::Depth32 => Some(DXGI_FORMAT_R32_FLOAT),
				_ => unreachable!("Depth format check accepted a non-depth format."),
			}
		} else {
			Self::dxgi_format(format)
		}
	}

	pub(crate) fn dxgi_format(format: Formats) -> Option<DXGI_FORMAT> {
		match format {
			Formats::R8UNORM => Some(DXGI_FORMAT_R8_UNORM),
			Formats::R8SNORM => Some(DXGI_FORMAT_R8_SNORM),
			Formats::R16F => Some(DXGI_FORMAT_R16_FLOAT),
			Formats::R16UNORM => Some(DXGI_FORMAT_R16_UNORM),
			Formats::R16SNORM => Some(DXGI_FORMAT_R16_SNORM),
			Formats::R32F => Some(DXGI_FORMAT_R32_FLOAT),
			Formats::U32 => Some(DXGI_FORMAT_R32_UINT),
			Formats::U16 => Some(DXGI_FORMAT_R16_UINT),
			Formats::U8 => Some(DXGI_FORMAT_R8_UINT),
			Formats::RG8UNORM => Some(DXGI_FORMAT_R8G8_UNORM),
			Formats::RG8SNORM => Some(DXGI_FORMAT_R8G8_SNORM),
			Formats::RG16F => Some(DXGI_FORMAT_R16G16_FLOAT),
			Formats::RG16UNORM => Some(DXGI_FORMAT_R16G16_UNORM),
			Formats::RG16SNORM => Some(DXGI_FORMAT_R16G16_SNORM),
			Formats::RGBA8UNORM => Some(DXGI_FORMAT_R8G8B8A8_UNORM),
			Formats::RGBA8SNORM => Some(DXGI_FORMAT_R8G8B8A8_SNORM),
			Formats::RGBA8sRGB => Some(DXGI_FORMAT_R8G8B8A8_UNORM_SRGB),
			Formats::RGBA16F => Some(DXGI_FORMAT_R16G16B16A16_FLOAT),
			Formats::RGBA16UNORM => Some(DXGI_FORMAT_R16G16B16A16_UNORM),
			Formats::RGBA16SNORM => Some(DXGI_FORMAT_R16G16B16A16_SNORM),
			Formats::RGBu11u11u10 => Some(DXGI_FORMAT_R11G11B10_FLOAT),
			Formats::BGRAu8 => Some(DXGI_FORMAT_B8G8R8A8_UNORM),
			Formats::BGRAsRGB => Some(DXGI_FORMAT_B8G8R8A8_UNORM_SRGB),
			Formats::Depth16 => Some(DXGI_FORMAT_D16_UNORM),
			Formats::Depth32 => Some(DXGI_FORMAT_D32_FLOAT),
			Formats::BC5 => Some(DXGI_FORMAT_BC5_UNORM),
			Formats::BC5SNORM => Some(DXGI_FORMAT_BC5_SNORM),
			Formats::BC7 => Some(DXGI_FORMAT_BC7_UNORM),
			Formats::BC7SRGB => Some(DXGI_FORMAT_BC7_UNORM_SRGB),
			_ => None,
		}
	}
}

impl Context {
	/// Resizes the active sequence immediately and schedules every other dynamic sequence after its fence completes.
	///
	/// `new_array_layers` replaces the image's layer count, or keeps it when `None`. Every sequence shares the
	/// image record, so the deferred sequences rebuild with the new count too.
	pub(crate) fn resize_image_internal(
		&mut self,
		image_handle: ImageHandle,
		extent: Extent,
		new_array_layers: Option<u32>,
		sequence_index: u8,
	) {
		assert!(
			sequence_index < self.frames,
			"Invalid DX12 image sequence. The most likely cause is that the frame predates a frames-in-flight change."
		);
		let image = &self.images[image_handle.0.index() as usize];
		let (is_3d, dynamic) = (image.is_3d, image.frame_resources.is_some());
		let array_layers = new_array_layers.unwrap_or(image.array_layers);
		if image.extent == extent && image.array_layers == array_layers {
			return;
		}
		Self::validate_image_dimension(extent, is_3d, array_layers, false);

		let image = &mut self.images[image_handle.0.index() as usize];
		image.extent = extent;
		image.array_layers = array_layers;
		self.resize_image_resource_for_sequence(image_handle, extent, sequence_index);
		if dynamic {
			for offset in 1..self.frames {
				let target_sequence = (sequence_index + offset) % self.frames;
				self.defer_task(
					target_sequence,
					DeferredTask::ResizeImage {
						handle: image_handle,
						extent,
					},
				);
			}
		}
	}

	/// Recreates every member of an image group as placed resources in heaps that members with disjoint lifetimes share.
	///
	/// Does nothing when the group is already placed from the same requests. Replaced member resources and heaps are
	/// retired once every in-flight frame completes, avoiding a full-queue stall. Members keep their handles.
	pub(crate) fn place_image_group(&mut self, group: crate::ImageGroupHandle, requests: &[crate::ImageGroupMember]) {
		let Some(requests) = self.image_groups.requests_in_member_order(group, requests) else {
			return;
		};

		let separate_render_targets = self.resource_heap_tier == D3D12_RESOURCE_HEAP_TIER_1;
		let members = requests
			.iter()
			.map(|request| {
				let index = request.image.index() as usize;
				let image = &self.images[index];
				let desc = Self::image_resource_desc(
					request.extent,
					image.is_3d,
					image.format,
					image.uses,
					image.array_layers,
					crate::resources::image::mip_count(request.extent, image.requested_mip_levels),
				)
				.expect(
					"Image-group member has no native texture description. The most likely cause is a zero extent or a format the member's uses cannot be created with.",
				);
				(index, desc)
			})
			.collect::<Vec<_>>();
		let requirements = members
			.iter()
			.zip(&requests)
			.map(|((_, desc), request)| {
				let info = unsafe { self.device.GetResourceAllocationInfo2(0, 1, desc, None) };
				// D3D12 reports a description it rejects with the largest size instead of an error.
				assert_ne!(
					info.SizeInBytes,
					u64::MAX,
					"D3D12 rejected an image-group member's texture description: {}x{}x{}, {} mips, format {:?}, flags {:?}. The most likely cause is a format that doesn't support the member's uses on this device.",
					desc.Width,
					desc.Height,
					desc.DepthOrArraySize,
					desc.MipLevels,
					desc.Format,
					desc.Flags
				);
				let render_target_flags = D3D12_RESOURCE_FLAG_ALLOW_RENDER_TARGET.0 | D3D12_RESOURCE_FLAG_ALLOW_DEPTH_STENCIL.0;
				// Resource heap tier 1 keeps render-target and depth textures in heaps of their own.
				let category = u32::from(separate_render_targets && desc.Flags.0 & render_target_flags != 0);
				(
					crate::resources::image_group::MemoryRequirements {
						size: info.SizeInBytes,
						alignment: info.Alignment,
						category,
					},
					request.lifetime.clone(),
				)
			})
			.collect::<Vec<_>>();
		let placement = crate::resources::image_group::pack(&requirements);

		const HEAP_ALIGNMENT: u64 = D3D12_DEFAULT_RESOURCE_PLACEMENT_ALIGNMENT as u64;
		let heaps = placement
			.heaps
			.iter()
			.map(|layout| {
				// D3D12 takes no deny flag, or all but one: tier 2 heaps hold both texture kinds, so they deny nothing.
				let flags = match (separate_render_targets, layout.category) {
					(false, _) => D3D12_HEAP_FLAG_ALLOW_ALL_BUFFERS_AND_TEXTURES,
					(true, 1) => D3D12_HEAP_FLAG_ALLOW_ONLY_RT_DS_TEXTURES,
					(true, _) => D3D12_HEAP_FLAG_ALLOW_ONLY_NON_RT_DS_TEXTURES,
				};
				let heap_desc = D3D12_HEAP_DESC {
					SizeInBytes: layout.size.next_multiple_of(HEAP_ALIGNMENT),
					Properties: D3D12_HEAP_PROPERTIES {
						Type: D3D12_HEAP_TYPE_DEFAULT,
						CPUPageProperty: D3D12_CPU_PAGE_PROPERTY_UNKNOWN,
						MemoryPoolPreference: D3D12_MEMORY_POOL_UNKNOWN,
						CreationNodeMask: 1,
						VisibleNodeMask: 1,
					},
					// Zero selects the 64 KiB default. Only multisampled textures need the larger 4 MiB alignment.
					Alignment: if layout.alignment > HEAP_ALIGNMENT {
						D3D12_DEFAULT_MSAA_RESOURCE_PLACEMENT_ALIGNMENT as u64
					} else {
						0
					},
					Flags: flags,
				};
				let mut heap: Option<ID3D12Heap> = None;
				unsafe { self.device.CreateHeap(&heap_desc, &mut heap) }.unwrap_or_else(|error| {
					// The debug layer says which parameter it rejected.
					self.drain_debug_messages();
					panic!(
						"Failed to create a {} byte DX12 heap with alignment {} and flags {:?} for an image group. The most likely cause is that device memory is exhausted. {error}",
						heap_desc.SizeInBytes, heap_desc.Alignment, heap_desc.Flags
					)
				});
				heap.expect(
					"Failed to create a DX12 heap for an image group. The most likely cause is that the driver reported success without returning the heap.",
				)
			})
			.collect::<SmallVec<[_; 2]>>();

		for (((index, desc), slot), request) in members.into_iter().zip(&placement.slots).zip(&requests) {
			let image = &self.images[index];
			let (format, uses, array_layers, is_3d, optimized_clear_value, name) = (
				image.format,
				image.uses,
				image.array_layers,
				image.is_3d,
				image.optimized_clear_value,
				image.name.clone(),
			);
			let resource = self.create_placed_image_resource(
				&heaps[slot.heap],
				slot.offset,
				&desc,
				(format, request.extent, is_3d, uses, array_layers),
				optimized_clear_value,
				name.as_deref(),
			);
			if let Some(old_resource) = self.images[index].resource.take() {
				let key = Self::native_resource_key(&old_resource);
				self.forget_native_resources(&[key]);
				// Retire placed resources before their owning heaps so D3D12 drops resources ahead of the heap.
				self.retire_resource(&old_resource);
			}
			// The member starts in the undefined layout, so the barrier that first initializes it discards its contents.
			self.image_states.insert(
				Self::native_resource_key(&resource),
				TextureBarrierState::new(
					D3D12_BARRIER_SYNC_NONE,
					D3D12_BARRIER_ACCESS_NO_ACCESS,
					D3D12_BARRIER_LAYOUT_UNDEFINED,
				),
			);

			let image = &mut self.images[index];
			image.extent = request.extent;
			image.resource = Some(resource);
			let handle = crate::BaseImageHandle::from_index(index as u64);
			self.invalidate_descriptor_reference(DescriptorReferenceKey::Image(handle));
		}

		// Retire replaced heaps after their placed resources so in-flight frames keep both alive until completion.
		let previous_heaps = std::mem::replace(&mut self.image_group_heaps[group.index() as usize], heaps);
		for heap in previous_heaps {
			self.retire_heap(&heap);
		}
		self.image_groups.commit(group, requests, placement);
	}

	/// Replaces one sequence's native image. Dynamic copies drop immediately after their sequence fence completed;
	/// static copies defer retirement until all in-flight frames complete.
	fn resize_image_resource_for_sequence(&mut self, image_handle: ImageHandle, extent: Extent, sequence_index: u8) {
		let image_index = image_handle.0.index() as usize;
		let image = &self.images[image_index];
		let (is_3d, format, uses, array_layers, mip_levels, optimized_clear_value, dynamic, name) = (
			image.is_3d,
			image.format,
			image.uses,
			image.array_layers,
			crate::resources::image::mip_count(extent, image.requested_mip_levels),
			image.optimized_clear_value,
			image.frame_resources.is_some(),
			image.name.clone(),
		);
		let old_resource = if dynamic {
			self.images[image_index]
				.frame_resources
				.as_mut()
				.and_then(|resources| resources.get_mut(sequence_index as usize))
				.and_then(Option::take)
		} else {
			self.images[image_index].resource.take()
		};
		if let Some(old_resource) = old_resource.as_ref() {
			let key = Self::native_resource_key(old_resource);
			self.forget_native_resources(&[key]);
			if !dynamic {
				// Keep the old resource alive until every in-flight frame finishes and before creating the new resource
				// so the new resource cannot reuse the old COM address.
				self.retire_resource(old_resource);
			}
		}
		// Each frame copy rewrites its descriptors of the image when it next binds.
		self.invalidate_descriptor_reference(DescriptorReferenceKey::Image(image_handle.0));

		let resource = self.create_image_resource(
			extent,
			is_3d,
			format,
			uses,
			array_layers,
			mip_levels,
			optimized_clear_value,
			name.as_deref(),
		);
		if dynamic {
			let resources = self.images[image_index].frame_resources.as_mut().unwrap();
			if resources.len() <= sequence_index as usize {
				resources.resize(self.frames as usize, None);
			}
			resources[sequence_index as usize] = resource;
		} else {
			self.images[image_index].resource = resource;
		}
		drop(old_resource);
	}

	/// Adds work directly to the sequence that owns its lifetime.
	pub(crate) fn defer_task(&mut self, sequence_index: u8, task: DeferredTask) {
		let tasks = self.deferred_tasks.get_mut(sequence_index as usize).expect(
			"Invalid DX12 deferred-task sequence. The most likely cause is that a task outlived a frames-in-flight change.",
		);
		let DeferredTask::ResizeImage { handle, extent } = &task;
		if let Some(pending_extent) = tasks.iter_mut().rev().find_map(|pending| {
			let DeferredTask::ResizeImage {
				handle: pending_handle,
				extent,
			} = pending;
			(pending_handle == handle).then_some(extent)
		}) {
			// Only the newest extent matters before this sequence can use the image again.
			*pending_extent = *extent;
			return;
		}
		tasks.push(task);
	}

	/// Executes only tasks owned by a sequence whose frame fence has just completed.
	pub(crate) fn process_tasks(&mut self, sequence_index: u8) {
		let index = sequence_index as usize;
		let mut ready = std::mem::take(self.deferred_tasks.get_mut(index).expect(
			"Invalid DX12 deferred-task sequence. The most likely cause is that a frame predates a frames-in-flight change.",
		));
		for task in ready.drain(..) {
			self.execute_task(task, sequence_index);
		}

		// Reuse the allocation and preserve tasks scheduled while the detached snapshot was executing.
		ready.append(&mut self.deferred_tasks[index]);
		self.deferred_tasks[index] = ready;
	}

	/// Drains every deferred operation after a global queue-idle boundary proves all sequence resources are unused.
	pub(crate) fn process_all_tasks_after_idle(&mut self) {
		while self.deferred_tasks.iter().any(|tasks| !tasks.is_empty()) {
			for sequence_index in 0..crate::MAX_FRAMES_IN_FLIGHT as u8 {
				self.process_tasks(sequence_index);
			}
		}
	}

	/// Applies one deferred operation without recursively consuming tasks created by that operation.
	fn execute_task(&mut self, task: DeferredTask, sequence_index: u8) {
		match task {
			DeferredTask::ResizeImage { handle, extent } => {
				self.resize_image_resource_for_sequence(handle, extent, sequence_index);
			}
		}
	}
}

impl Context {
	/// Returns how many copies of an image exist: one per frame in flight for an image with a copy per frame.
	pub(crate) fn image_copy_count(&self, image: crate::BaseImageHandle) -> usize {
		match self.images[image.index() as usize].frame_resources {
			Some(_) => self.frames as usize,
			None => 1,
		}
	}

	/// Returns the native texture for a frame, creating a per-frame image's copy for that frame on first use, and keeps
	/// it alive with the recording command buffer. Returns `None` for an image without memory yet.
	pub(crate) fn ensure_image_resource_for_sequence(
		&mut self,
		image_handle: crate::BaseImageHandle,
		sequence_index: u8,
	) -> Option<ID3D12Resource> {
		let index = image_handle.index() as usize;
		let frame = sequence_index as usize;
		let image = &self.images[index];
		let existing = match &image.frame_resources {
			None => Some(image.resource.clone()),
			Some(resources) => resources.get(frame).cloned().flatten().map(Some),
		};
		let resource = match existing {
			Some(resource) => resource,
			None => {
				let (extent, is_3d, format, uses, array_layers, mip_levels, optimized_clear_value, name) = (
					image.extent,
					image.is_3d,
					image.format,
					image.uses,
					image.array_layers,
					image.mip_levels(),
					image.optimized_clear_value,
					image.name.clone(),
				);
				let resource = self.create_image_resource(
					extent,
					is_3d,
					format,
					uses,
					array_layers,
					mip_levels,
					optimized_clear_value,
					name.as_deref(),
				);
				let resources = self.images[index]
					.frame_resources
					.as_mut()
					.expect("Only an image with a copy per frame lacks a sequence's texture.");
				if resources.len() <= frame {
					resources.resize(frame + 1, None);
				}
				resources[frame] = resource.clone();
				resource
			}
		};
		if let (Some(command_buffer), Some(resource)) = (self.active_command_buffer, resource.as_ref()) {
			self.retain_command_buffer_resource(command_buffer, resource);
		}
		resource
	}
}


impl Context {
	/// Returns the copy of a buffer the CPU writes that frame sequence `sequence_index` uses; see
	/// [`crate::submission::frame::Frame::map`].
	pub(crate) fn map_for_sequence<T: ?Sized + crate::resources::buffer::BufferContents>(
		&mut self,
		buffer_handle: BufferHandle<T>,
		sequence_index: u8,
	) -> &mut T {
		let buffer = self.buffer(buffer_handle.into());
		crate::resources::buffer::assert_frame_mappable(buffer.host_access, buffer.copies);
		// SAFETY: Starting the frame waited for the last frame of this sequence, so no GPU work uses the copy, and
		// `&mut self` keeps CPU access exclusive.
		unsafe { &mut *buffer.typed_pointer::<T>(sequence_index) }
	}

	/// Returns the copy of a buffer the CPU reads that frame sequence `sequence_index` uses, or `None` before a frame
	/// of that sequence completed; see [`crate::submission::frame::Frame::read`].
	pub(crate) fn read_for_sequence<T: ?Sized + crate::resources::buffer::BufferContents>(
		&self,
		buffer_handle: BufferHandle<T>,
		sequence_index: u8,
		completed: bool,
	) -> Option<&T> {
		let buffer = self.buffer(buffer_handle.into());
		crate::resources::buffer::assert_frame_readable(buffer.host_access, buffer.copies);
		// SAFETY: The completed frame's GPU writes reached the cached mapping, and nothing writes it until this frame's
		// commands run.
		completed.then(|| unsafe { &*buffer.typed_pointer::<T>(sequence_index) })
	}
}


impl Context {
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
