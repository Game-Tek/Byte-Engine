use super::*;
use crate::Next as _;
use crate::resources::rt;
use crate::backends::vulkan::acceleration_structures::{
	BOTTOM_LEVEL_FLAGS, BottomLevel, INSTANCE_SIZE, InstanceBuffer, TOP_LEVEL_FLAGS, TopLevel, TopLevelCopy, instance_geometry,
	triangle_geometry,
};
use crate::backends::vulkan::ray_tracing::{ShaderBindingTable, TableLayout, WrittenTable, fill_shader_binding_table};

impl std::ops::Deref for Context {
	type Target = InnerDevice;

	fn deref(&self) -> &Self::Target {
		&self.device
	}
}

impl std::ops::DerefMut for Context {
	fn deref_mut(&mut self) -> &mut Self::Target {
		&mut self.device
	}
}

/// Returns the last handle of the chain that follows every resource with a successor.
fn chain_tails<H: HandleLike>(collection: &[H::Item]) -> Vec<H> {
	collection
		.iter()
		.filter_map(|item| item.next()?.get_all(collection).last().copied())
		.collect()
}

impl crate::context::Context for Context {
	type Queue<'a>
		= crate::backends::vulkan::queue::Queue<'a>
	where
		Self: 'a;
	type Recording<'a> = crate::backends::vulkan::CommandBufferRecording<'a>;

	fn has_errors(&self) -> bool {
		self.device.has_errors()
	}

	fn supports_ray_tracing(&self) -> bool {
		self.device.ray_tracing.is_some()
	}

	fn shading_rate_support(&self) -> Option<crate::ShadingRateSupport> {
		self.device.shading_rate
	}

	fn swapchain_format(&self) -> crate::Formats {
		crate::backends::vulkan::swapchain::SWAPCHAIN_FORMAT
	}

	fn bottom_level_acceleration_structure_size(
		&self,
		handle: graphics_hardware_interface::BottomLevelAccelerationStructureHandle,
	) -> usize {
		self.acceleration_structures.bottom_level(handle).storage.size as usize
	}

	fn load_pipeline_cache(&self, data: Vec<u8>) {
		if let Some(pipeline_binaries) = &self.device.pipeline_binaries {
			pipeline_binaries.load(data);
		}
	}

	fn pipeline_cache_data<R>(&self, read: impl FnOnce(crate::resources::pipelines::CacheData<'_>) -> R) -> R {
		match &self.device.pipeline_binaries {
			Some(pipeline_binaries) => pipeline_binaries.data(read),
			None => read(crate::resources::pipelines::CacheData { loaded: &[], added: &[] }),
		}
	}

	fn counter_duration(&self, counter: graphics_hardware_interface::CounterHandle) -> Option<std::time::Duration> {
		self.counters.duration(counter)
	}

	fn supports_pipeline_statistics(&self) -> bool {
		false
	}

	fn counter_statistics(&self, counter: graphics_hardware_interface::CounterHandle) -> Option<crate::PipelineStatistics> {
		// No statistics are written here, so this checks the handle and reads `None`.
		self.counters.pipeline_statistics(counter)
	}

	fn queue<'a>(&'a mut self, queue_handle: graphics_hardware_interface::QueueHandle) -> Self::Queue<'a> {
		crate::backends::vulkan::queue::Queue {
			device: self,
			queue_handle,
		}
	}

	fn record<'a, R>(
		&'a mut self,
		queue: graphics_hardware_interface::QueueHandle,
		name: Option<&str>,
		record: impl FnOnce(&mut Self::Recording<'a>) -> R,
	) -> R {
		self.record_workload(queue, name, record)
	}

	fn set_frames_in_flight(&mut self, frames: u8) {
		if self.frames == frames {
			return;
		}

		assert!(
			frames <= MAX_FRAMES_IN_FLIGHT as u8,
			"Cannot set frames in flight to more than {MAX_FRAMES_IN_FLIGHT}"
		);
		assert!(
			frames > self.frames,
			"Failed to reduce the frames in flight. The most likely cause is that shrinking per-frame resources is not implemented."
		);

		for image_handle in chain_tails::<ImageHandle>(&self.images) {
			let builder = self.images[image_handle.index() as usize].builder();
			self.create_image_internal(Some(image_handle), &builder);
		}

		for synchronizer_handle in chain_tails::<SynchronizerHandle>(&self.synchronizers) {
			let root = synchronizer_handle.root(&self.synchronizers);
			let name =
				self.get_object_debug_name(graphics_hardware_interface::SynchronizerHandle::from_index(root.index()).into());
			let signaled = self.synchronizers[synchronizer_handle.index() as usize].signaled;
			let new_synchronizer = self.create_synchronizer_internal(name.as_deref(), signaled);
			self.synchronizers[synchronizer_handle.index() as usize].next = Some(new_synchronizer);
		}

		for i in 0..self.command_buffers.len() {
			let queue_handle = self.command_buffers[i].queue_handle;
			let frame = self.create_command_buffer_frame(queue_handle, None);
			self.command_buffers[i].frames.push(frame);
		}

		let first_new_sequence = self.frames;
		self.frames = frames;
		self.add_descriptor_set_copies(first_new_sequence);
	}

	fn get_buffer_address(&self, buffer_handle: graphics_hardware_interface::BaseBufferHandle) -> u64 {
		self.buffers.get_single(buffer_handle).unwrap().device_address
	}

	unsafe fn map_unsynchronized<T: ?Sized + crate::resources::buffer::BufferContents>(
		&mut self,
		buffer_handle: graphics_hardware_interface::BufferHandle<T>,
	) -> crate::resources::buffer::Mapping {
		let buffer = self.buffers.get_single(buffer_handle.into()).expect(
			"Missing Vulkan buffer. The most likely cause is that the buffer handle came from another context. Use the buffer only with the context that built it.",
		);
		crate::resources::buffer::assert_unsynchronized_mappable(buffer.host_access, buffer.copies);
		let pointer = self.typed_buffer_pointer(buffer_handle, 0);
		// SAFETY: The caller accepts the lifetime and exclusivity requirements documented by this method.
		unsafe { crate::resources::buffer::Mapping::from_raw_parts(pointer.cast::<u8>(), T::byte_count(pointer)) }
	}

	/// Retains descriptor writes in their sets. Each copy of a set writes them into the heaps when commands of its
	/// frame sequence next bind it.
	fn write(&mut self, descriptor_set_writes: &[crate::resources::descriptors::DescriptorWrite]) {
		self.write_descriptors(descriptor_set_writes);
	}

	fn bind(&mut self, target: crate::context::SwapchainTarget<'_>, uses: crate::Uses) -> crate::SwapchainHandle {
		let crate::context::SwapchainTarget::Window {
			handles: window_os_handles,
			presentation_mode,
			desired_image_count,
			fallback_extent,
		} = target
		else {
			return self.bind_xr_view(target, uses);
		};
		let vk_surface = self.create_vulkan_surface(window_os_handles);
		let vk_present_mode = self.surface_present_mode(vk_surface, presentation_mode);
		let feedback = self.display_feedback(vk_surface, vk_present_mode);
		let capabilities = self.query_swapchain_surface_capabilities(vk_surface, vk_present_mode);

		// Native images that cannot take the requested uses are written through proxy images and copied before present.
		let requested_image_usage = into_vk_image_usage_flags(uses, crate::backends::vulkan::swapchain::SWAPCHAIN_FORMAT);
		let supported_image_usage = capabilities.supported_usage_flags;
		let uses_proxy_images = !supported_image_usage.contains(requested_image_usage);
		assert!(
			!uses.contains(crate::Uses::Storage) || self.swapchain_supports_formatless_storage_write,
			"Failed to create a swapchain for storage writes. The most likely cause is that the selected Vulkan device does not support storage writes without format for the swapchain format."
		);
		assert!(
			!uses_proxy_images || supported_image_usage.contains(vk::ImageUsageFlags::TRANSFER_DST),
			"Failed to create swapchain fallback copy path. The most likely cause is that the surface does not support transfer destination usage for swapchain images."
		);

		// Only the live prefixes are accessed; inactive entries retain an out-of-range index.
		let mut acquire_synchronizers = [SynchronizerHandle::from_index(u64::MAX - 1); MAX_FRAMES_IN_FLIGHT];
		for synchronizer in &mut acquire_synchronizers[..self.frames as usize] {
			*synchronizer = self.create_synchronizer_internal(Some("Swapchain Acquire Sync"), true);
		}

		let swapchain_handle = graphics_hardware_interface::SwapchainHandle::from_index(self.swapchains.len() as u64);
		// The swapchain starts without images, and recreating it for its surface creates them.
		self.swapchains.push(Swapchain {
			surface: vk_surface,
			swapchain: vk::SwapchainKHR::null(),
			acquire_synchronizers,
			submit_synchronizers: [SynchronizerHandle::from_index(u64::MAX - 1); MAX_SWAPCHAIN_IMAGES],
			extent: vk::Extent2D::default(),
			images: [ImageHandle::from_index(u64::MAX - 1); MAX_SWAPCHAIN_IMAGES],
			native_images: [ImageHandle::from_index(u64::MAX - 1); MAX_SWAPCHAIN_IMAGES],
			uses_proxy_images,
			uses,
			native_image_usage: if uses_proxy_images {
				vk::ImageUsageFlags::TRANSFER_DST
			} else {
				requested_image_usage
			},
			// A surface without area yet gets its images from the first acquisition that finds some.
			needs_recreation: true,
			acquired_image_indices: [0; MAX_FRAMES_IN_FLIGHT],
			acquire_wait_stages: [vk::PipelineStageFlags2::NONE; MAX_FRAMES_IN_FLIGHT],
			min_image_count: capabilities.min_image_count,
			max_image_count: 0,
			desired_image_count,
			vk_present_mode,
			present_interval: None,
			next_present_slot: None,
			feedback,
			present_id: 0,
			present_time_domain: None,
			shown_present: None,
			// A surface that reports no size takes the window's, which the caller passes as the fallback.
			window_extent: vk::Extent2D::default()
				.width(fallback_extent.width())
				.height(fallback_extent.height()),
			xr_view: None,
		});
		self.recreate_swapchain(swapchain_handle, &capabilities);
		swapchain_handle
	}

	/// Acquires the swapchain image that `frame` will present before the frame is started.
	///
	/// The sequence fence is waited (not reset) first: the acquire semaphore of this sequence was last waited by the
	/// submission `frames_in_flight` frames ago, and that wait must have executed before the semaphore can be signaled
	/// again. [`crate::submission::queue::Queue::start_frame`] later sees the same fence signaled, so its wait returns at once before
	/// the reset.
	fn acquire_swapchain_image(
		&mut self,
		frame: crate::submission::queue::FrameRequest<'_>,
		swapchain_handle: graphics_hardware_interface::SwapchainHandle,
	) -> Option<crate::submission::frame::SwapchainAcquisition> {
		let sequence_index = (frame.index % u64::from(self.frames)) as u8;
		self.wait_for_private_synchronizer(self.get_syncronizer_handles(frame.synchronizer)[sequence_index as usize]);
		if let Some(view) = self.swapchains[swapchain_handle.index() as usize].xr_view {
			return self.acquire_xr_view(frame.index, sequence_index, swapchain_handle, view);
		}
		self.acquire_swapchain_image_for_sequence(sequence_index, swapchain_handle)
	}

	fn xr_display(&mut self) -> Option<crate::platform::xr::Display> {
		#[cfg(feature = "xr")]
		return self.xr_session().map(|session| session.display().clone());
		#[cfg(not(feature = "xr"))]
		None
	}

	fn xr_controls(&self) -> &[crate::platform::xr::Control] {
		#[cfg(feature = "xr")]
		return self.xr.controls();
		#[cfg(not(feature = "xr"))]
		&[]
	}

	#[cfg_attr(not(feature = "xr"), allow(unused_variables))]
	fn set_xr_output(&mut self, output: &str, value: crate::platform::xr::ControlValue) -> bool {
		#[cfg(feature = "xr")]
		return self.xr.set_output(output, value);
		#[cfg(not(feature = "xr"))]
		false
	}

	#[cfg_attr(not(feature = "xr"), allow(unused_variables))]
	fn poll_xr(&mut self, events: &mut Vec<crate::platform::xr::Event>) {
		#[cfg(feature = "xr")]
		self.xr.poll(events);
	}

	fn destroy_swapchain(&mut self, swapchain_handle: graphics_hardware_interface::SwapchainHandle) {
		let index = swapchain_handle.index() as usize;
		if self.swapchains.get(index).is_none() {
			return;
		}
		// No submitted frame may still acquire or present the swapchain's images.
		self.device.wait();
		let Some(swapchain) = self.swapchains.remove(index) else {
			return;
		};
		// An XR view's images belong to the runtime, which destroys them with the view's swapchain.
		if let Some(view) = swapchain.xr_view {
			#[cfg(feature = "xr")]
			if let Some(session) = self.xr.running() {
				session.destroy_view_swapchain(view);
			}
			let _ = view;
			for &image in &swapchain.native_images[..swapchain.max_image_count as usize] {
				self.destroy_swapchain_image_views(image);
			}
			return;
		}
		// The native images belong to the swapchain; only their views are the context's to destroy.
		for &native in &swapchain.native_images[..swapchain.max_image_count as usize] {
			self.destroy_swapchain_image_views(native);
		}
		unsafe {
			self.swapchain.destroy_swapchain(swapchain.swapchain, None);
			self.surface.destroy_surface(swapchain.surface, None);
		}
	}

	fn set_present_interval(
		&mut self,
		swapchain_handle: graphics_hardware_interface::SwapchainHandle,
		interval: Option<std::time::Duration>,
	) {
		self.swapchains[swapchain_handle.index() as usize].present_interval = interval;
	}

	fn set_window_extent(&mut self, swapchain_handle: graphics_hardware_interface::SwapchainHandle, extent: Extent) {
		// A destroyed swapchain's window may still report a resize before it closes.
		if let Some(swapchain) = self.swapchains.get_mut(swapchain_handle.index() as usize) {
			swapchain.window_extent = vk::Extent2D::default().width(extent.width()).height(extent.height());
		}
	}

	/// Waits for the transfer's submission, copies one mapped transfer result, and releases its dedicated staging resources.
	fn get_image_data(
		&mut self,
		texture_copy_handle: graphics_hardware_interface::TextureCopyHandle,
	) -> Result<crate::TextureReadback, crate::TextureTransferError> {
		// Only the transfer's own submission has to finish; other work in flight on this context keeps running.
		let (_, synchronizer) = self.texture_readbacks.submitted(texture_copy_handle)?;
		match synchronizer {
			Some(synchronizer) => self.wait_for_private_synchronizer(synchronizer),
			None => self.device.wait(),
		}
		let readback = self.texture_readbacks.take_submitted(texture_copy_handle)?;
		// SAFETY: The submission completed, its recording made the copy visible to host reads, and the memory is
		// coherent.
		let bytes = unsafe { std::slice::from_raw_parts(readback.pointer.0, readback.size) }.to_vec();
		// The transfer slot has been consumed, so retire its dedicated native resources before returning owned bytes.
		self.release_texture_readback(&readback);
		Ok(crate::TextureReadback {
			bytes,
			extent: readback.extent,
			format: readback.format,
			bytes_per_row: readback.bytes_per_row,
			bytes_per_image: readback.bytes_per_image,
		})
	}

	/// Replaces every copy of an array buffer with zero-initialized copies of `length` elements.
	///
	/// Replaced storage is destroyed only after the frames that may still read it have completed, so the resize is
	/// safe while earlier frames are in flight.
	fn resize_buffer<T: ?Sized + crate::resources::buffer::BufferContents>(
		&mut self,
		buffer_handle: graphics_hardware_interface::BufferHandle<T>,
		length: usize,
	) {
		let size = T::layout(Some(length)).size();
		let master_handle: graphics_hardware_interface::BaseBufferHandle = buffer_handle.into();
		let name = self.get_object_debug_name(master_handle.into());
		let name = name.as_deref();

		let frame_copies = self
			.buffers
			.chain(master_handle)
			.collect::<SmallVec<[BufferHandle; MAX_FRAMES_IN_FLIGHT]>>();
		for handle in frame_copies {
			let current = *self.buffers.resource(handle);
			let replacement = self.build_buffer_internal(name, current.uses, size, current.host_access, current.copies);
			self.retire_buffer_storage(handle);
			*self.buffers.resource_mut(handle) = replacement;
			self.queue_buffer_clear(handle);

			// The replacement has no GPU history; stale ranges would only add barriers against the retired buffer.
			self.states.remove(&crate::backends::vulkan::Handles::Buffer(handle));
			self.buffer_states.remove(&crate::backends::vulkan::Handles::Buffer(handle));
		}

		// Every set element that names the buffer writes its new storage before commands bind it again.
		self.invalidate_descriptors(crate::backends::vulkan::Handles::Buffer(BufferHandle::from_index(
			master_handle.index(),
		)));
	}

	fn wait_for_synchronizer(&mut self, synchronizer_handle: graphics_hardware_interface::SynchronizerHandle) {
		for handle in self.get_syncronizer_handles(synchronizer_handle) {
			self.wait_for_private_synchronizer(handle);
		}
	}

	fn wait(&mut self) {
		self.device.wait();
	}
}

impl crate::context::ContextCreate for Context {
	fn add_mesh_from_vertices_and_indices(
		&mut self,
		vertex_count: u32,
		index_count: u32,
		vertices: &[u8],
		indices: &[u8],
		vertex_layout: &[crate::resources::pipelines::VertexElement],
	) -> graphics_hardware_interface::MeshHandle {
		let index_offset = vertices.len().next_multiple_of(16);
		let (buffer, _, _, pointer) = self.create_dedicated_buffer(
			None,
			index_offset + indices.len(),
			vk::BufferUsageFlags::VERTEX_BUFFER
				| vk::BufferUsageFlags::INDEX_BUFFER
				| vk::BufferUsageFlags::SHADER_DEVICE_ADDRESS,
			crate::HostAccess::Write,
		);

		unsafe {
			std::ptr::copy_nonoverlapping(vertices.as_ptr(), pointer, vertices.len());
			std::ptr::copy_nonoverlapping(indices.as_ptr(), pointer.add(index_offset), indices.len());
		}

		self.meshes.push(Mesh {
			buffer: buffer.resource,
			vertex_count,
			index_count,
			vertex_size: vertex_layout.iter().map(|element| element.format.size()).sum(),
		});
		graphics_hardware_interface::MeshHandle::from_index(self.meshes.len() as u64 - 1)
	}

	fn create_shader(
		&mut self,
		name: Option<&str>,
		shader_source_type: crate::resources::shader::Sources,
		stage: crate::ShaderTypes,
		descriptor_sets: impl IntoIterator<Item = crate::resources::shader::ShaderDescriptorSet>,
	) -> Result<graphics_hardware_interface::ShaderHandle, ()> {
		crate::device::Device::create_shader(&mut self.factory, name, shader_source_type, stage, descriptor_sets)
	}

	/// Creates a set for `layout`, with a range of the descriptor heaps for each frame in flight.
	fn create_descriptor_set(
		&mut self,
		name: Option<&str>,
		layout: &crate::resources::shader::DescriptorSetLayout,
	) -> graphics_hardware_interface::DescriptorSetHandle {
		let handle = self.create_descriptor_set_internal(layout);
		self.set_object_debug_name(name, graphics_hardware_interface::Handles::DescriptorSet(handle));
		handle
	}

	fn create_raster_pipeline(
		&mut self,
		builder: crate::resources::pipelines::raster::Builder,
	) -> graphics_hardware_interface::PipelineHandle {
		let pipeline = build_raster_pipeline(&self.factory, builder);
		self.add_pipeline(pipeline.pipeline, pipeline.layout)
	}

	fn create_compute_pipeline(
		&mut self,
		builder: crate::resources::pipelines::compute::Builder,
	) -> graphics_hardware_interface::PipelineHandle {
		let pipeline = build_compute_pipeline(&self.factory, builder);
		self.add_pipeline(pipeline.pipeline, pipeline.layout)
	}

	fn create_ray_tracing_pipeline(
		&mut self,
		builder: crate::resources::pipelines::ray_tracing::Builder,
	) -> graphics_hardware_interface::PipelineHandle {
		let pipeline = crate::backends::vulkan::ray_tracing::build_ray_tracing_pipeline(&mut self.factory, builder);
		self.add_ray_tracing_pipeline(pipeline)
	}

	/// Creates a shader binding table that holds no records.
	fn create_shader_binding_table(&mut self, name: Option<&str>) -> graphics_hardware_interface::ShaderBindingTableHandle {
		self.ray_tracing("create a shader binding table");
		self.shader_binding_tables.push(ShaderBindingTable {
			name: name.map(str::to_owned),
			written: None,
		});
		graphics_hardware_interface::ShaderBindingTableHandle::from_index(self.shader_binding_tables.len() as u64 - 1)
	}

	/// Fills a new buffer with one record per entry of `hit_groups` for `pipeline`, and makes it the table's.
	///
	/// The buffer the table had lives on until the frames recorded before this call complete, so their traces keep
	/// their records.
	fn write_shader_binding_table(
		&mut self,
		table: graphics_hardware_interface::ShaderBindingTableHandle,
		pipeline: graphics_hardware_interface::PipelineHandle,
		hit_groups: &[u32],
	) {
		let layout = TableLayout::new(self.ray_tracing("write a shader binding table"), hit_groups.len());
		if table.index() as usize >= self.shader_binding_tables.len() {
			crate::resources::pipelines::ray_tracing::unknown_table_write("Vulkan");
		}
		crate::resources::pipelines::ray_tracing::check_records(
			"Vulkan",
			self.ray_tracing_pipeline_state(pipeline, "write_shader_binding_table")
				.hit_group_count(),
			hit_groups,
		);

		// The GPU reads a record every time a closest hit runs, so the table goes in device memory the CPU can write
		// when the device has it. The table lends the buffer its name for the call.
		let name = std::mem::take(&mut self.shader_binding_tables[table.index() as usize].name);
		let (buffer, allocation, address, pointer) = self.create_dedicated_buffer(
			name.as_deref(),
			layout.size as usize,
			vk::BufferUsageFlags::SHADER_BINDING_TABLE_KHR | vk::BufferUsageFlags::SHADER_DEVICE_ADDRESS,
			crate::HostAccess::Write,
		);
		self.shader_binding_tables[table.index() as usize].name = name;
		// SAFETY: The buffer is mapped coherent memory of `layout.size` bytes that only this write uses so far.
		let memory = unsafe { std::slice::from_raw_parts_mut(pointer, layout.size as usize) };
		let state = self.ray_tracing_pipeline_state(pipeline, "write_shader_binding_table");
		let (ray_generation, callable) = fill_shader_binding_table(state, &layout, hit_groups, memory, address);

		let written = WrittenTable {
			pipeline,
			buffer: buffer.resource,
			allocation,
			ray_generation,
			callable,
		};
		if let Some(replaced) = self.shader_binding_tables[table.index() as usize].written.replace(written) {
			self.retire_dedicated_buffer(replaced.buffer, replaced.allocation);
		}
	}

	fn build_image(&mut self, builder: image::Builder) -> graphics_hardware_interface::ImageHandle {
		if builder.group.is_some() {
			crate::resources::image_group::ImageGroups::validate_member(&builder);
		}

		// Every frame sequence gets its copy up front, so frames in flight never share one.
		let root_image_handle = self.create_image_internal(None, &builder);
		let instances = builder.copies.count(self.frames);
		let mut previous = root_image_handle;
		for _ in 1..instances {
			previous = self.create_image_internal(Some(previous), &builder);
		}

		let handle = graphics_hardware_interface::ImageHandle(graphics_hardware_interface::BaseImageHandle::new(
			root_image_handle.index(),
		));
		self.set_object_debug_name(builder.name, handle.into());
		// A member built without an extent has no memory until its group is placed.
		if let Some(group) = builder.group {
			self.image_groups.add_member(group, handle.into());
		}
		handle
	}

	fn create_image_group(&mut self, name: Option<&str>) -> crate::ImageGroupHandle {
		self.image_group_heaps.push(smallvec::SmallVec::new());
		self.image_groups.create(name)
	}

	fn build_sampler(&mut self, builder: sampler::Builder) -> crate::SamplerHandle {
		let filtering_mode = crate::backends::vulkan::utils::filter(builder.filtering_mode);
		let handle = graphics_hardware_interface::SamplerHandle::from_index(self.samplers.len() as u64);
		self.samplers.push(Sampler {
			mag_filter: filtering_mode,
			min_filter: filtering_mode,
			mipmap_mode: crate::backends::vulkan::utils::mipmap_mode(builder.mip_map_mode),
			address_mode: crate::backends::vulkan::utils::address_mode(builder.addressing_mode),
			border_color: crate::backends::vulkan::utils::border_color(builder.addressing_mode),
			reduction_mode: crate::backends::vulkan::utils::reduction_mode(builder.reduction_mode),
			anisotropy: builder.anisotropy,
			min_lod: builder.min_lod,
			max_lod: builder.max_lod,
		});
		handle
	}

	/// Creates a bottom-level structure over `geometries`, sized for their build, after validating each geometry.
	fn create_bottom_level_acceleration_structure(
		&mut self,
		name: Option<&str>,
		geometries: &[rt::TriangleGeometry],
	) -> crate::BottomLevelAccelerationStructureHandle {
		self.ray_tracing("create a bottom-level acceleration structure");
		rt::check_bottom_level_geometries("Vulkan", geometries);
		// Builds resolve the same ranges later, so only creation checks that each lies in a buffer geometry may be
		// built from, at a multiple of its alignment.
		let check_range = |buffer: &crate::BufferDescriptor, size, alignment| {
			let resource = self.buffers.get_single(buffer.buffer);
			let resource = resource.map(|resource| (resource.uses, resource.size));
			rt::check_geometry_range("Vulkan", buffer, size, alignment, resource);
		};
		for geometry in geometries {
			check_range(&geometry.positions.buffer_offset, geometry.positions.size, 4);
			check_range(
				&geometry.indices,
				rt::index_bytes(geometry),
				rt::index_size(geometry.index_format),
			);
		}

		// Sizing ignores addresses, so the descriptions name none.
		let descriptions = geometries
			.iter()
			.map(|geometry| triangle_geometry(geometry, 0, 0))
			.collect::<SmallVec<[_; 8]>>();
		let triangle_counts = geometries
			.iter()
			.map(|geometry| geometry.triangle_count)
			.collect::<SmallVec<[_; 8]>>();
		let sizes = self.build_sizes(
			vk::AccelerationStructureTypeKHR::BOTTOM_LEVEL,
			BOTTOM_LEVEL_FLAGS,
			&descriptions,
			&triangle_counts,
		);
		let (structure, address, storage) = self.create_structure(
			name,
			vk::AccelerationStructureTypeKHR::BOTTOM_LEVEL,
			sizes.acceleration_structure_size,
		);
		let handle = self.acceleration_structures.bottom_levels.insert(BottomLevel {
			structure,
			address,
			storage,
			geometries: geometries.into(),
			build_scratch_size: sizes.build_scratch_size,
			build_state: rt::BuildState::Unbuilt,
		});
		crate::BottomLevelAccelerationStructureHandle::from_bits(handle)
	}

	/// Creates a top-level structure with one copy for each frame in flight, each sized for `max_instance_count`
	/// instances and with instance records of its own.
	fn create_top_level_acceleration_structure(
		&mut self,
		name: Option<&str>,
		max_instance_count: u32,
	) -> crate::TopLevelAccelerationStructureHandle {
		self.ray_tracing("create a top-level acceleration structure");
		rt::check_max_instance_count("Vulkan", max_instance_count);
		// Sizing ignores the address of the instance records; builds name their own.
		let sizes = self.build_sizes(
			vk::AccelerationStructureTypeKHR::TOP_LEVEL,
			TOP_LEVEL_FLAGS,
			&[instance_geometry(0)],
			&[max_instance_count],
		);
		let mut copies = SmallVec::new();
		for _ in 0..self.frames {
			let (structure, address, storage) = self.create_structure(
				name,
				vk::AccelerationStructureTypeKHR::TOP_LEVEL,
				sizes.acceleration_structure_size,
			);
			let (buffer, allocation, instances_address, pointer) = self.create_dedicated_buffer(
				name,
				(u64::from(max_instance_count) * INSTANCE_SIZE) as usize,
				vk::BufferUsageFlags::ACCELERATION_STRUCTURE_BUILD_INPUT_READ_ONLY_KHR
					| vk::BufferUsageFlags::SHADER_DEVICE_ADDRESS,
				crate::HostAccess::Write,
			);
			copies.push(TopLevelCopy {
				structure,
				address,
				storage,
				instances: InstanceBuffer {
					buffer: buffer.resource,
					allocation,
					address: instances_address,
					pointer: crate::backends::vulkan::MappedMemoryPointer(pointer),
				},
				built_epoch: None,
				recorded_frame: None,
			});
		}
		let handle = self.acceleration_structures.top_levels.insert(TopLevel {
			copies,
			max_instance_count,
			build_scratch_size: sizes.build_scratch_size,
		});
		crate::TopLevelAccelerationStructureHandle::from_bits(handle)
	}

	/// Destroys the bottom-level structure `handle` names once the frames recorded before this call complete.
	fn destroy_bottom_level_acceleration_structure(&mut self, handle: crate::BottomLevelAccelerationStructureHandle) {
		let bottom_level = (self.acceleration_structures.bottom_levels.remove(handle.bits()))
			.unwrap_or_else(|| rt::stale_handle("bottom-level"));
		self.defer_destruction(Tasks::DeleteAccelerationStructure {
			handle: bottom_level.structure,
			storage: bottom_level.storage,
		});
	}

	/// Destroys the top-level structure `handle` names, and every copy, once the frames recorded before this call
	/// complete.
	fn destroy_top_level_acceleration_structure(&mut self, handle: crate::TopLevelAccelerationStructureHandle) {
		let top_level =
			(self.acceleration_structures.top_levels.remove(handle.bits())).unwrap_or_else(|| rt::stale_handle("top-level"));
		for copy in top_level.copies {
			self.defer_destruction(Tasks::DeleteAccelerationStructure {
				handle: copy.structure,
				storage: copy.storage,
			});
			self.retire_dedicated_buffer(copy.instances.buffer, copy.instances.allocation);
		}
	}

	/// Builds every copy of a buffer up front, so a buffer built mid-frame never shares a copy with another frame in
	/// flight, which the CPU could rewrite while that frame still reads it.
	fn build_buffer<T: ?Sized + crate::resources::buffer::BufferContents>(
		&mut self,
		builder: crate::resources::buffer::Builder,
	) -> graphics_hardware_interface::BufferHandle<T> {
		let size = T::layout(builder.length).size();
		let mut previous = None;
		let mut root = None;
		for _ in 0..builder.copies.count(self.frames) {
			let handle = self.create_buffer_internal(
				previous,
				builder.name,
				builder.resource_uses,
				size,
				builder.host_access,
				builder.copies,
			);
			root.get_or_insert(handle);
			previous = Some(handle);
		}
		let root = root.expect("A buffer has at least one copy.");

		let handle = graphics_hardware_interface::BufferHandle(
			graphics_hardware_interface::BaseBufferHandle::new(root.index()),
			std::marker::PhantomData,
		);
		self.set_object_debug_name(
			builder.name,
			graphics_hardware_interface::BaseBufferHandle::from(handle).into(),
		);
		handle
	}

	fn build_buffer_with<T: ?Sized + crate::resources::buffer::BufferContents>(
		&mut self,
		builder: crate::resources::buffer::Builder,
		initialize: impl Fn(&mut T),
	) -> graphics_hardware_interface::BufferHandle<T> {
		crate::resources::buffer::assert_initializable(builder.host_access);
		let handle = self.build_buffer::<T>(builder);
		for copy in 0..self.buffers.chain(handle.into()).count() {
			// SAFETY: The copy is mapped storage of `T`'s layout, and no command has used the new buffer yet.
			initialize(unsafe { &mut *self.typed_buffer_pointer::<T>(handle, copy as u8) });
		}
		handle
	}

	fn create_synchronizer(&mut self, name: Option<&str>, signaled: bool) -> graphics_hardware_interface::SynchronizerHandle {
		let synchronizer_handle = graphics_hardware_interface::SynchronizerHandle::from_index(self.synchronizers.len() as u64);

		let mut previous: Option<SynchronizerHandle> = None;
		for _ in 0..self.frames {
			let handle = self.create_synchronizer_internal(name, signaled);
			if let Some(previous) = previous {
				self.synchronizers[previous.index() as usize].next = Some(handle);
			}
			previous = Some(handle);
		}

		self.set_object_debug_name(name, synchronizer_handle.into());
		synchronizer_handle
	}

	/// Vulkan counters share one timestamp query pool, so a counter is only a slot owner and needs no native object.
	fn create_counter(&mut self, _name: Option<&str>, kind: crate::CounterKind) -> graphics_hardware_interface::CounterHandle {
		self.counters.create(kind)
	}
}
