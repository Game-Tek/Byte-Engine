//! The `context` module owns one DX12 timeline's GPU resources, descriptor heaps, command lists, barriers, and swapchains.

use std::alloc::Layout;

use ::utils::{
	Extent,
	hash::{HashMap, HashSet},
};
use smallvec::SmallVec;
use windows::Win32::Foundation::{HANDLE, RECT};
use windows::Win32::Graphics::Direct3D::{
	D3D_PRIMITIVE_TOPOLOGY_LINELIST, D3D_PRIMITIVE_TOPOLOGY_TRIANGLELIST,
};
use windows::Win32::Graphics::Direct3D12::{self as d3d12, *};
use windows::Win32::Graphics::Dxgi::Common::*;
use windows::Win32::Graphics::Dxgi::*;
use windows::Win32::Graphics::Gdi::{HMONITOR, MONITOR_DEFAULTTONEAREST, MonitorFromWindow};
use windows::Win32::UI::WindowsAndMessaging::GetClientRect;
use windows::core::Interface;

use super::device::StoredQueue;
use super::dred::device_removed_report;
use super::factory::{CompiledPipeline, Factory, NativePipeline, NativePipelineLayout, PipelineKind};
use super::ray_tracing::{
	CALLABLE_OFFSET, IDENTIFIER_SIZE, RECORD_STRIDE, ShaderBindingTable, WrittenTable, fill_shader_binding_table,
	table_size,
};
use crate::context::{Context as _, ContextCreate as _};
use crate::resources::rt;
use crate::{
	AttachmentInformation, BaseBufferHandle, BottomLevelAccelerationStructureHandle, BufferDescriptor, BufferHandle,
	ClearValue, CommandBufferHandle, DescriptorSetHandle, DispatchExtent, FilteringModes, Formats, HandleLike as _,
	ImageHandle, ImageOrSwapchain, PipelineHandle, PipelineLayoutHandle, PresentKey, PresentationModes, QueueHandle,
	RGBAu8, SamplerAddressingModes, SamplerHandle, SamplingReductionModes, ShaderHandle, ShaderTypes, SwapchainHandle,
	SynchronizerHandle, TextureCopyHandle, TextureReadback as MappedTextureReadback, TextureViewTypes,
	TopLevelAccelerationStructureHandle, Uses, WorkloadTypes,
	device::Features,
	platform::window,
	resources::buffer,
	resources::descriptors::{DescriptorWrite, WriteData},
	resources::image,
	resources::pipelines,
	resources::sampler::{self, FIXED_SAMPLER_COUNT},
	resources::shader::{ResourceKind, ShaderResourceDescriptor, Sources},
};

mod acceleration_structures;
mod commands;
mod counters;
mod descriptor_heaps;
mod descriptor_sets;
mod descriptor_views;
mod resources;
mod submission;
mod synchronization;
mod transfers;
mod types;
mod xr;

use acceleration_structures::{BottomLevel, BuildState, INSTANCE_SIZE, TopLevel, TopLevelCopy, build_inputs, triangle_geometry};
use counters::QueryStorage;
use submission::supports_tearing;
pub(crate) use types::{
	Buffer, BufferBarrierState, BufferHeapKind, BufferMemory, DescriptorReferenceKey, Image, Pipeline,
	ResourceIoBufferDestination, ResourceIoImageDestination, SetCopyKey, Synchronizer, TextureBarrierState,
};
use types::*;

/// The `Context` struct owns one DX12 timeline's resources, descriptor heaps, command lists, barriers, and swapchains.
pub struct Context {
	/// Lazily started XR session; declared first so it drops before the device and queues.
	#[cfg(feature = "xr")]
	pub(crate) xr_session: crate::backends::openxr::LazySession<openxr::D3D12>,
	/// The runtime the device was created for, when `Features::xr` found one; see [`Self::xr_session`].
	#[cfg(feature = "xr")]
	pub(crate) xr_connection: Option<crate::backends::openxr::Connection<openxr::D3D12>>,
	pub(crate) device: ID3D12Device10,
	/// Compiles this context's shaders, root signatures, and pipeline states, and owns validation/debug logging.
	pub(crate) factory: Factory,
	/// DirectStorage is optional and loaded lazily when the first resource I/O queue is created.
	direct_storage_runtime: Option<Result<super::io::DirectStorageRuntime, String>>,
	/// Descriptor strides are immutable for the lifetime of an `ID3D12Device`.
	descriptor_handle_increment_sizes: [u32; 4],
	/// Immutable per-device DXGI format support table, sorted by format for binary search.
	format_support: Box<[d3d12::D3D12_FEATURE_DATA_FORMAT_SUPPORT]>,
	/// Resource heap tier is immutable for the lifetime of an `ID3D12Device`.
	resource_heap_tier: D3D12_RESOURCE_HEAP_TIER,
	pub(crate) settings: Features,
	pub(crate) frames: u8,

	queues: Vec<StoredQueue>,
	command_buffers: Vec<CommandBuffer>,
	/// Pooled command buffers reused across frames by [`super::FramePlan`], indexed by queue and batch position.
	plan_command_buffers: SmallVec<[(QueueHandle, SmallVec<[CommandBufferHandle; 4]>); 2]>,
	/// Set when any command buffer entered [`CommandBufferLifecycle::Poisoned`]; cleared on topology reset.
	poisoned_command_buffers: bool,
	active_command_buffer: Option<CommandBufferHandle>,
	/// The command buffer each queue records workloads into; see [`Context::record_workload`].
	workload_command_buffers: SmallVec<[(QueueHandle, CommandBufferHandle); 2]>,
	/// The synchronizer every workload signals and waits for, created by the first workload.
	workload_synchronizer: Option<SynchronizerHandle>,
	/// Monotonic epoch incremented by each `start_frame` so retirements and descriptor readers never depend on caller frame indices.
	current_frame_epoch: u64,
	/// Active in-flight frame epoch for each frame sequence, cleared once that sequence's fence completes.
	in_flight_epochs: [Option<u64>; crate::MAX_FRAMES_IN_FLIGHT],
	/// Native objects and descriptor heap ranges retired once every frame up to their epoch completes.
	retired_objects: Vec<(u64, RetiredObject)>,
	deferred_tasks: [Vec<DeferredTask>; crate::MAX_FRAMES_IN_FLIGHT],
	pub(crate) buffers: Vec<Buffer>,
	pub(crate) images: Vec<Image>,
	samplers: Vec<sampler::Builder>,
	descriptor_sets: Vec<DescriptorSet>,
	/// Reverse index from a resource to the `(set_index, element)` entries that name it, for O(references) invalidation.
	descriptor_references: HashMap<DescriptorReferenceKey, SmallVec<[(u32, u32); 2]>>,
	/// The resource and sampler heaps shaders index directly, created lazily on first descriptor set, UAV clear, or pipeline bind.
	shader_visible_heaps: Option<ShaderVisibleHeaps>,
	pipeline_layouts: Vec<NativePipelineLayout>,
	pub(crate) pipelines: Vec<Pipeline>,
	indirect_dispatch_signature: Option<ID3D12CommandSignature>,
	indirect_draw_signature: Option<ID3D12CommandSignature>,
	indirect_mesh_dispatch_signature: Option<ID3D12CommandSignature>,
	pub(crate) swapchains: crate::resources::swapchain::Swapchains<Swapchain>,
	synchronizers: Vec<Synchronizer>,
	synchronizer_masters: Vec<SynchronizerHandle>,
	last_frame_synchronizers: [Option<SynchronizerHandle>; crate::MAX_FRAMES_IN_FLIGHT],
	texture_readbacks: crate::context::TextureReadbackRegistry<TextureReadback>,
	counters: crate::submission::counters::Counters,
	counter_storage: Option<QueryStorage>,
	statistics_storage: Option<QueryStorage>,
	open_statistics: SmallVec<[(crate::CounterHandle, CommandBufferHandle); 4]>,
	counter_frequencies: [u64; crate::MAX_FRAMES_IN_FLIGHT],
	untracked_present_work: bool,
	/// Lazily created RTVs/DSVs per `(resource, format, first_layer, layer_count, read_only)` in pooled CPU descriptor arenas.
	attachment_views: HashMap<AttachmentViewKey, RetainedCpuDescriptor>,
	rtv_descriptor_pages: Vec<DescriptorHeapArena>,
	free_rtv_descriptor_slots: Vec<(usize, u32)>,
	dsv_descriptor_pages: Vec<DescriptorHeapArena>,
	free_dsv_descriptor_slots: Vec<(usize, u32)>,
	null_render_target_views: HashMap<i32, D3D12_CPU_DESCRIPTOR_HANDLE>,
	retained_clear_uav_descriptors: HashMap<usize, RetainedCpuDescriptor>,
	clear_uav_descriptor_pages: Vec<DescriptorHeapArena>,
	free_clear_uav_descriptor_slots: Vec<(usize, u32)>,
	buffer_states: HashMap<usize, BufferBarrierState>,
	pub(crate) image_states: HashMap<usize, TextureBarrierState>,
	pub(crate) image_groups: crate::resources::image_group::ImageGroups,
	image_deactivations: HashMap<usize, SmallVec<[ID3D12Resource; 4]>>,
	pub(super) unordered_group: Option<SmallVec<[usize; 16]>>,
	pub(super) unordered_writes: HashMap<usize, bool>,
	image_group_heaps: Vec<SmallVec<[ID3D12Heap; 2]>>,
	shading_rate: Option<crate::ShadingRateSupport>,
	acceleration_structures: acceleration_structures::AccelerationStructures,
	shader_binding_tables: Vec<ShaderBindingTable>,
}

impl Drop for Context {
	fn drop(&mut self) {
		for index in (0..self.command_buffers.len()).rev() {
			let command_buffer_handle = CommandBufferHandle::from_index(index as u64);
			let frame_count = self.command_buffers[index].frames.len();
			for sequence_index in (0..frame_count).rev() {
				self.command_buffers[index].activate_sequence(sequence_index as u8);
				self.discard_command_buffer_recording(command_buffer_handle);
			}
		}
		if self.wait_for_all_queues_idle().is_err() {
			self.factory.log_debug_message(
				"Failed to prove that the DX12 queues stopped during context destruction. The most likely cause is that the device was removed or rejected the terminal fence signal.",
			);
			self.retain_gpu_state_after_failed_shutdown();
		}
	}
}

impl Context {
	/// Creates an empty DX12 context sharing `device`'s native device, queues, and cached capabilities.
	pub(crate) fn from_device(device: &super::Device) -> Self {
		let factory = device.factory.clone_empty();
		Self {
			#[cfg(feature = "xr")]
			xr_session: Default::default(),
			#[cfg(feature = "xr")]
			xr_connection: device.xr_connection.clone(),
			device: factory.device.clone(),
			settings: factory.settings,
			factory,
			direct_storage_runtime: None,
			descriptor_handle_increment_sizes: device.descriptor_handle_increment_sizes,
			format_support: device.format_support.clone(),
			resource_heap_tier: device.resource_heap_tier,
			frames: 2,
			queues: device.queues.clone(),
			command_buffers: Vec::new(),
			plan_command_buffers: SmallVec::new(),
			poisoned_command_buffers: false,
			active_command_buffer: None,
			workload_command_buffers: SmallVec::new(),
			workload_synchronizer: None,
			current_frame_epoch: 0,
			in_flight_epochs: [None; crate::MAX_FRAMES_IN_FLIGHT],
			retired_objects: Vec::new(),
			deferred_tasks: std::array::from_fn(|_| Vec::new()),
			buffers: Vec::new(),
			images: Vec::new(),
			samplers: Vec::new(),
			descriptor_sets: Vec::new(),
			descriptor_references: HashMap::default(),
			shader_visible_heaps: None,
			pipeline_layouts: Vec::new(),
			pipelines: Vec::new(),
			indirect_dispatch_signature: None,
			indirect_draw_signature: None,
			indirect_mesh_dispatch_signature: None,
			swapchains: Default::default(),
			synchronizers: Vec::new(),
			synchronizer_masters: Vec::new(),
			last_frame_synchronizers: [None; crate::MAX_FRAMES_IN_FLIGHT],
			texture_readbacks: crate::context::TextureReadbackRegistry::new(),
			counters: crate::submission::counters::Counters::new(device.factory.settings.counters),
			counter_storage: None,
			statistics_storage: None,
			open_statistics: SmallVec::new(),
			counter_frequencies: [0; crate::MAX_FRAMES_IN_FLIGHT],
			untracked_present_work: false,
			attachment_views: HashMap::default(),
			rtv_descriptor_pages: Vec::new(),
			free_rtv_descriptor_slots: Vec::new(),
			dsv_descriptor_pages: Vec::new(),
			free_dsv_descriptor_slots: Vec::new(),
			null_render_target_views: HashMap::default(),
			retained_clear_uav_descriptors: HashMap::default(),
			clear_uav_descriptor_pages: Vec::new(),
			free_clear_uav_descriptor_slots: Vec::new(),
			buffer_states: HashMap::default(),
			image_states: HashMap::default(),
			image_groups: crate::resources::image_group::ImageGroups::default(),
			image_deactivations: HashMap::default(),
			unordered_group: None,
			unordered_writes: HashMap::default(),
			image_group_heaps: Vec::new(),
			shading_rate: device.shading_rate,
			acceleration_structures: Default::default(),
			shader_binding_tables: Vec::new(),
		}
	}

	/// Compiles HLSL source to DXIL using this context's DXC compiler (used by tests compiling specialized DXIL variants).
	pub fn compile_hlsl(
		&mut self,
		name: Option<&str>,
		source: &str,
		entry_point: &str,
		stage: ShaderTypes,
	) -> Result<Vec<u8>, ()> {
		self.factory.compile_hlsl(name, source, entry_point, stage)
	}

	/// Adds a compiled pipeline to this context and returns the handle recordings bind it with.
	pub(crate) fn intern_pipeline(&mut self, pipeline: CompiledPipeline) -> PipelineHandle {
		let CompiledPipeline {
			layout,
			kind,
			native,
			has_mesh_shader,
			screen,
			topology,
			vertex_strides,
		} = pipeline;
		self.pipeline_layouts.push(layout);
		let layout = PipelineLayoutHandle::from_index((self.pipeline_layouts.len() - 1) as u64);
		self.pipelines.push(Pipeline {
			layout,
			kind,
			native,
			has_mesh_shader,
			screen,
			topology,
			vertex_strides,
		});
		PipelineHandle::from_index((self.pipelines.len() - 1) as u64)
	}

	pub(super) fn drain_debug_messages(&self) {
		self.factory.drain_debug_messages();
	}

	pub(super) fn log_dx12_error(&self, message: impl AsRef<str>) {
		self.factory.log_dx12_error(message);
	}

	pub(super) fn debug_name(&self, name: Option<&str>) -> Option<Box<str>> {
		self.factory.debug_name(name)
	}

	pub(super) fn name_object<'a>(&self, object: impl Into<&'a d3d12::ID3D12Object>, name: Option<&str>) {
		self.factory.name_object(object, name);
	}

	pub(super) fn require_ray_tracing(&self, operation: &str) {
		self.factory.require_ray_tracing(operation);
	}

	/// Leaks device and live GPU allocations on failed idle-wait to avoid GPU use-after-free before process exit.
	fn retain_gpu_state_after_failed_shutdown(&mut self) {
		std::mem::forget(self.device.clone());

		macro_rules! retain_fields {
			($($field:ident),+ $(,)?) => {
				$(std::mem::forget(std::mem::take(&mut self.$field));)+
			};
		}

		retain_fields!(
			queues, command_buffers, deferred_tasks, retired_objects, buffers, images, samplers,
			descriptor_sets, pipeline_layouts, pipelines,
			indirect_dispatch_signature, indirect_draw_signature, indirect_mesh_dispatch_signature,
			swapchains, synchronizers, attachment_views, rtv_descriptor_pages, dsv_descriptor_pages,
			null_render_target_views, retained_clear_uav_descriptors, clear_uav_descriptor_pages,
			image_group_heaps, counter_storage, statistics_storage,
		);
		std::mem::forget(self.shader_visible_heaps.take());

		let readbacks = std::mem::replace(&mut self.texture_readbacks, crate::context::TextureReadbackRegistry::new());
		std::mem::forget(readbacks);
	}
}

impl crate::context::ContextCreate for Context {
	fn create_shader(
		&mut self,
		name: Option<&str>,
		shader_source_type: Sources,
		stage: ShaderTypes,
		descriptor_sets: impl IntoIterator<Item = crate::resources::shader::ShaderDescriptorSet>,
	) -> Result<ShaderHandle, ()> {
		self.factory.create_shader(name, shader_source_type, stage, descriptor_sets)
	}

	fn create_descriptor_set(
		&mut self,
		_name: Option<&str>,
		layout: &crate::resources::shader::DescriptorSetLayout,
	) -> DescriptorSetHandle {
		self.create_descriptor_set_internal(layout)
	}

	fn create_raster_pipeline(&mut self, builder: pipelines::raster::Builder) -> PipelineHandle {
		let pipeline = self.factory.compile_raster_pipeline(builder);
		self.intern_pipeline(pipeline)
	}

	fn create_screen_pipeline(&mut self, builder: pipelines::screen::Builder) -> PipelineHandle {
		let pipeline = self.factory.compile_screen_pipeline(builder);
		self.intern_pipeline(pipeline)
	}

	fn create_compute_pipeline(&mut self, builder: pipelines::compute::Builder) -> PipelineHandle {
		let pipeline = self.factory.compile_compute_pipeline(builder);
		self.intern_pipeline(pipeline)
	}

	fn create_ray_tracing_pipeline(&mut self, builder: pipelines::ray_tracing::Builder) -> PipelineHandle {
		let pipeline = self.factory.compile_ray_tracing_pipeline(builder);
		self.intern_pipeline(pipeline)
	}

	fn create_shader_binding_table(&mut self, name: Option<&str>) -> crate::ShaderBindingTableHandle {
		self.require_ray_tracing("create a shader binding table");
		self.shader_binding_tables.push(ShaderBindingTable {
			name: name.map(str::to_owned),
			written: None,
		});
		crate::ShaderBindingTableHandle::from_index(self.shader_binding_tables.len() as u64 - 1)
	}

	fn write_shader_binding_table(
		&mut self,
		table: crate::ShaderBindingTableHandle,
		pipeline: PipelineHandle,
		hit_groups: &[u32],
	) {
		self.require_ray_tracing("write a shader binding table");
		if table.index() as usize >= self.shader_binding_tables.len() {
			crate::resources::pipelines::ray_tracing::unknown_table_write("DX12");
		}
		crate::resources::pipelines::ray_tracing::check_records(
			"DX12",
			self.ray_tracing_state(pipeline, "write_shader_binding_table")
				.hit_groups
				.len(),
			hit_groups,
		);
		let size = table_size(hit_groups.len());
		let name = self.shader_binding_tables[table.index() as usize].name.clone();
		let resource = self.create_ray_tracing_buffer(name.as_deref(), size, D3D12_HEAP_TYPE_UPLOAD, D3D12_RESOURCE_FLAG_NONE);
		let mapped = map_upload_write_only(
			&resource,
			"DX12 shader binding table mapping failed. The most likely cause is that the device was removed. Check the device removed reason.",
		);
		let memory = unsafe { std::slice::from_raw_parts_mut(mapped.cast::<u8>(), size as usize) };
		fill_shader_binding_table(
			self.ray_tracing_state(pipeline, "write_shader_binding_table"),
			hit_groups,
			memory,
		);
		unsafe { resource.Unmap(0, None) };
		let address = unsafe { resource.GetGPUVirtualAddress() };
		self.shader_binding_tables[table.index() as usize].written = Some(WrittenTable {
			pipeline,
			resource,
			ray_generation: d3d12::D3D12_GPU_VIRTUAL_ADDRESS_RANGE {
				StartAddress: address,
				SizeInBytes: IDENTIFIER_SIZE as u64,
			},
			callable: d3d12::D3D12_GPU_VIRTUAL_ADDRESS_RANGE_AND_STRIDE {
				StartAddress: address + CALLABLE_OFFSET,
				SizeInBytes: RECORD_STRIDE * hit_groups.len() as u64,
				StrideInBytes: RECORD_STRIDE,
			},
		});
	}

	fn build_buffer<T: ?Sized + crate::resources::buffer::BufferContents>(&mut self, builder: buffer::Builder) -> BufferHandle<T> {
		let handle = self.create_buffer(
			T::layout(builder.length),
			builder.resource_uses,
			builder.host_access,
			builder.copies,
			builder.name,
		);
		BufferHandle(BaseBufferHandle::from_index(handle), std::marker::PhantomData)
	}

	fn build_buffer_with<T: ?Sized + crate::resources::buffer::BufferContents>(
		&mut self,
		builder: buffer::Builder,
		initialize: impl Fn(&mut T),
	) -> BufferHandle<T> {
		crate::resources::buffer::assert_initializable(builder.host_access);
		let handle = self.build_buffer::<T>(builder);
		let buffer = self.buffer(handle.into());
		for copy in 0..buffer.copies.count(self.frames) {
			initialize(unsafe { &mut *buffer.typed_pointer::<T>(copy) });
		}
		handle
	}

	fn build_image(&mut self, builder: image::Builder) -> ImageHandle {
		if builder.group.is_some() {
			crate::resources::image_group::ImageGroups::validate_member(&builder);
		}
		let array_layers = builder.array_layers.map(|layers| layers.get()).unwrap_or(1);
		let is_3d = builder.extent.depth() > 1;
		Self::validate_image_dimension(
			builder.extent,
			is_3d,
			array_layers,
			builder.cube_compatible || builder.cube_array_compatible,
		);
		self.validate_image_format_support(builder.format, builder.resource_uses, is_3d);
		let per_frame = builder.copies == crate::Copies::PerFrame;
		let flags = Self::image_resource_flags(builder.format, builder.resource_uses);
		let optimized_clear_value = builder
			.optimized_clear_value
			.and_then(|clear| Self::optimized_image_clear_value(builder.format, flags, clear));
		let resource = if per_frame {
			None
		} else {
			self.create_image_resource(
				builder.extent,
				is_3d,
				builder.format,
				builder.resource_uses,
				array_layers,
				crate::resources::image::mip_count(builder.extent, builder.mip_levels),
				optimized_clear_value,
				builder.name,
			)
		};
		let frame_resources = per_frame.then(|| vec![None; self.frames as usize]);

		self.images.push(Image {
			extent: builder.extent,
			is_3d,
			format: builder.format,
			uses: builder.resource_uses,
			array_layers,
			requested_mip_levels: builder.mip_levels,
			resource,
			frame_resources,
			optimized_clear_value,
			name: self.debug_name(builder.name),
		});

		let handle = crate::BaseImageHandle::from_index((self.images.len() - 1) as u64);
		if let Some(group) = builder.group {
			self.image_groups.add_member(group, handle);
		}

		ImageHandle(handle)
	}

	fn create_image_group(&mut self, name: Option<&str>) -> crate::ImageGroupHandle {
		self.image_group_heaps.push(SmallVec::new());
		self.image_groups.create(name)
	}

	fn build_sampler(&mut self, builder: sampler::Builder) -> SamplerHandle {
		self.samplers.push(builder);
		SamplerHandle::from_index((self.samplers.len() - 1) as u64)
	}

	fn create_bottom_level_acceleration_structure(
		&mut self,
		name: Option<&str>,
		geometries: &[rt::TriangleGeometry],
	) -> BottomLevelAccelerationStructureHandle {
		self.require_ray_tracing("create a bottom-level acceleration structure");
		rt::check_bottom_level_geometries("DX12", geometries);
		for geometry in geometries {
			self.check_geometry_range(&geometry.positions.buffer_offset, geometry.positions.size, 4);
			self.check_geometry_range(
				&geometry.indices,
				rt::index_bytes(geometry),
				rt::index_size(geometry.index_format),
			);
		}
		let descriptions = geometries
			.iter()
			.map(|geometry| triangle_geometry(geometry, 0, 0))
			.collect::<SmallVec<[_; 8]>>();
		let info = self.prebuild_info(&build_inputs(&descriptions, 0, 0));
		let (resource, address) = self.create_structure_storage(name, info.ResultDataMaxSizeInBytes);
		let handle = self.acceleration_structures.bottom_levels.insert(BottomLevel {
			resource,
			address,
			size: info.ResultDataMaxSizeInBytes,
			geometries: geometries.into(),
			build_scratch_size: info.ScratchDataSizeInBytes,
			build_state: BuildState::Unbuilt,
		});
		BottomLevelAccelerationStructureHandle::from_bits(handle)
	}

	fn create_top_level_acceleration_structure(
		&mut self,
		name: Option<&str>,
		max_instance_count: u32,
	) -> TopLevelAccelerationStructureHandle {
		self.require_ray_tracing("create a top-level acceleration structure");
		rt::check_max_instance_count("DX12", max_instance_count);
		let info = self.prebuild_info(&build_inputs(&[], 0, max_instance_count));
		let mut copies = SmallVec::new();
		for _ in 0..self.frames {
			let (resource, address) = self.create_structure_storage(name, info.ResultDataMaxSizeInBytes);
			let instances = self.create_ray_tracing_buffer(
				name,
				u64::from(max_instance_count) * INSTANCE_SIZE,
				D3D12_HEAP_TYPE_UPLOAD,
				D3D12_RESOURCE_FLAG_NONE,
			);
			let mapped = map_upload_write_only(
				&instances,
				"DX12 instance buffer mapping failed. The most likely cause is that the device was removed. Check the device removed reason.",
			);
			copies.push(TopLevelCopy {
				resource,
				address,
				instances,
				instance_records: mapped.cast(),
				recorded_frame: None,
				built_epoch: None,
			});
		}
		let handle = self.acceleration_structures.top_levels.insert(TopLevel {
			copies,
			max_instance_count,
			build_scratch_size: info.ScratchDataSizeInBytes,
		});
		TopLevelAccelerationStructureHandle::from_bits(handle)
	}

	fn destroy_bottom_level_acceleration_structure(&mut self, handle: BottomLevelAccelerationStructureHandle) {
		let bottom_level = self.acceleration_structures.bottom_levels.remove(handle.bits()).expect(
			"The bottom-level acceleration structure handle is stale. The most likely cause is that the structure was destroyed twice. Destroy each structure once.",
		);
		self.retire_after_recorded_frames(bottom_level.resource);
	}

	fn destroy_top_level_acceleration_structure(&mut self, handle: TopLevelAccelerationStructureHandle) {
		let top_level = self.acceleration_structures.top_levels.remove(handle.bits()).expect(
			"The top-level acceleration structure handle is stale. The most likely cause is that the structure was destroyed twice. Destroy each structure once.",
		);
		for copy in top_level.copies {
			self.retire_after_recorded_frames(copy.resource);
			self.retire_after_recorded_frames(copy.instances);
		}
	}

	fn create_counter(&mut self, _name: Option<&str>, kind: crate::CounterKind) -> crate::CounterHandle {
		self.counters.create(kind)
	}

	fn create_synchronizer(&mut self, _name: Option<&str>, signaled: bool) -> SynchronizerHandle {
		let master = SynchronizerHandle::from_index(self.synchronizers.len() as u64);
		let mut previous: Option<crate::resources::synchronizer::SynchronizerHandle> = None;
		for _ in 0..self.frames {
			let handle = self.create_synchronizer_internal(signaled);
			if let Some(previous) = previous {
				self.synchronizers[previous.index() as usize].next = Some(handle);
			}
			previous = Some(handle);
		}
		self.synchronizer_masters.push(master);
		master
	}
}

impl crate::context::Context for Context {
	type Queue<'a> = super::queue::Queue<'a>;
	type FramePlan<'a> = super::queue::FramePlan<'a>;
	type Recording<'a> = super::CommandBufferRecording<'a>;

	fn has_errors(&self) -> bool {
		self.factory.has_errors()
	}

	fn counter_duration(&self, counter: crate::CounterHandle) -> Option<std::time::Duration> {
		self.counters.duration(counter)
	}

	fn supports_pipeline_statistics(&self) -> bool {
		true
	}

	fn counter_statistics(&self, counter: crate::CounterHandle) -> Option<crate::PipelineStatistics> {
		self.counters.pipeline_statistics(counter)
	}

	fn supports_ray_tracing(&self) -> bool {
		self.factory.ray_tracing_supported
	}

	fn shading_rate_support(&self) -> Option<crate::ShadingRateSupport> {
		self.shading_rate
	}

	fn swapchain_format(&self) -> Formats {
		Formats::BGRAu8
	}

	fn bottom_level_acceleration_structure_size(&self, handle: BottomLevelAccelerationStructureHandle) -> usize {
		self.acceleration_structures.bottom_level(handle).size as usize
	}

	fn queue<'a>(&'a mut self, queue_handle: QueueHandle) -> Self::Queue<'a> {
		super::queue::Queue {
			device: self,
			queue_handle,
		}
	}

	fn execute_frame<'a, P>(
		&'a mut self,
		request: crate::submission::queue::FrameRequest<'a>,
		primary_queue: QueueHandle,
		execute: impl FnOnce(&mut Self::FramePlan<'a>) -> P,
	) where
		P: AsRef<[PresentKey]>,
	{
		super::queue::FramePlan::execute(self, request, primary_queue, execute);
	}

	fn record<'a, R>(
		&'a mut self,
		queue: QueueHandle,
		name: Option<&str>,
		record: impl FnOnce(&mut Self::Recording<'a>) -> R,
	) -> R {
		self.record_workload(queue, name, record)
	}

	fn set_frames_in_flight(&mut self, frames: u8) {
		assert!(
			(1..=crate::MAX_FRAMES_IN_FLIGHT as u8).contains(&frames),
			"Invalid frames-in-flight count. The most likely cause is that the requested count is zero or exceeds the engine maximum."
		);
		let previous_frames = self.frames;
		if frames == previous_frames {
			return;
		}
		assert!(
			self.swapchains
				.iter()
				.all(|swapchain| swapchain.acquired_sequences.iter().all(|acquired| !acquired)),
			"DX12 frame topology cannot change while a swapchain image is acquired. The most likely cause is that a present key was retained across set_frames_in_flight."
		);
		self.idle_for_topology_change("changing frames in flight");
		self.resize_command_buffer_frames(frames);
		self.resize_descriptor_set_chains(frames);
		self.frames = frames;
		self.last_frame_synchronizers = [None; crate::MAX_FRAMES_IN_FLIGHT];

		for master_index in 0..self.synchronizer_masters.len() {
			let master = self.synchronizer_masters[master_index];
			let handles = self.all_synchronizer_handles(master);
			if frames as usize > handles.len() {
				let mut tail = *handles.last().expect(
					"Missing DX12 synchronizer master. The most likely cause is that its sequence chain was corrupted.",
				);
				for _ in handles.len()..frames as usize {
					let next = self.create_synchronizer_internal(false);
					self.synchronizers[tail.index() as usize].next = Some(next);
					tail = next;
				}
			}
		}

		let mut retired_backbuffer_keys = SmallVec::<[usize; 8]>::new();
		for swapchain in &mut self.swapchains {
			#[cfg(feature = "xr")]
			if matches!(swapchain.native, Native::XrView(_)) {
				continue;
			}
			let image_count = swapchain_image_count(frames, swapchain.desired_image_count);
			if swapchain.image_count != image_count && swapchain.extent.width() > 0 && swapchain.extent.height() > 0 {
				retired_backbuffer_keys.extend(swapchain.backbuffers.iter().flatten().map(Self::native_resource_key));
				let extent = swapchain.extent;
				swapchain.resize_buffers(image_count, extent);
			}
		}
		self.forget_native_resources(&retired_backbuffer_keys);

		let retired_image_keys = self
			.images
			.iter()
			.filter_map(|image| image.frame_resources.as_ref())
			.flat_map(|resources| {
				resources
					.iter()
					.skip(frames as usize)
					.flatten()
					.map(Self::native_resource_key)
			})
			.collect::<SmallVec<[usize; 8]>>();
		self.forget_native_resources(&retired_image_keys);
		for image in &mut self.images {
			if let Some(frame_resources) = image.frame_resources.as_mut() {
				frame_resources.resize(frames as usize, None);
			}
		}

		let mut retired_buffer_keys = SmallVec::<[usize; 8]>::new();
		for index in 0..self.buffers.len() {
			let buffer = &self.buffers[index];
			if buffer.copies != crate::Copies::PerFrame {
				continue;
			}
			let wanted = frames as usize - 1;
			let (size, host_access, uses, name) = (buffer.size, buffer.host_access, buffer.uses, buffer.name.clone());
			let added = (buffer.frame_copies.len()..wanted)
				.map(|_| self.create_buffer_memory(size, host_access, uses, name.as_deref()))
				.collect::<Vec<_>>();
			let frame_copies = &mut self.buffers[index].frame_copies;
			retired_buffer_keys.extend(
				frame_copies
					.drain(wanted.min(frame_copies.len())..)
					.filter_map(|memory| memory.resource.as_ref().map(Self::native_resource_key)),
			);
			frame_copies.extend(added);
		}
		self.forget_native_resources(&retired_buffer_keys);
		self.mark_all_descriptors_stale();
	}

	fn get_buffer_address(&self, buffer_handle: BaseBufferHandle) -> u64 {
		let buffer = self.buffer(buffer_handle);
		buffer
			.memory
			.resource
			.as_ref()
			.map(|resource| unsafe { resource.GetGPUVirtualAddress() })
			.unwrap_or(0)
	}

	unsafe fn map_unsynchronized<T: ?Sized + crate::resources::buffer::BufferContents>(
		&mut self,
		buffer_handle: BufferHandle<T>,
	) -> crate::resources::buffer::Mapping {
		let buffer = self.buffer(buffer_handle.into());
		crate::resources::buffer::assert_unsynchronized_mappable(buffer.host_access, buffer.copies);
		let pointer = buffer.typed_pointer::<T>(0);
		unsafe { crate::resources::buffer::Mapping::from_typed(pointer) }
	}

	fn write(&mut self, descriptor_set_writes: &[DescriptorWrite]) {
		self.write_descriptors(descriptor_set_writes);
	}

	fn bind(&mut self, target: crate::context::SwapchainTarget<'_>, uses: crate::Uses) -> crate::SwapchainHandle {
		let (window_os_handles, presentation_mode, desired_image_count, fallback_extent) = match target {
			crate::context::SwapchainTarget::Window {
				handles,
				presentation_mode,
				desired_image_count,
				fallback_extent,
			} => (handles, presentation_mode, desired_image_count, fallback_extent),
			crate::context::SwapchainTarget::XrView(view) => return self.bind_xr_view(view, uses),
		};
		let extent = Self::query_window_extent(window_os_handles, fallback_extent);
		let image_count = swapchain_image_count(self.frames, desired_image_count);

		let (queue_index, queue) = self
			.queues
			.iter()
			.enumerate()
			.find(|(_, queue)| queue.workloads.intersects(WorkloadTypes::RASTER))
			.or_else(|| self.queues.first().map(|queue| (0, queue)))
			.expect("Failed to create a DXGI swapchain. The most likely cause is that no graphics queue was created.");
		let queue_handle = QueueHandle::from_index(queue_index as u64);

		let factory: IDXGIFactory4 = unsafe { CreateDXGIFactory2(DXGI_CREATE_FACTORY_FLAGS(0)) }
			.expect("Failed to create a DXGI factory. The most likely cause is that the DXGI runtime is unavailable.");

		let allows_tearing = matches!(presentation_mode, PresentationModes::Inmediate) && supports_tearing(&factory);
		let flags = DXGI_SWAP_CHAIN_FLAG_FRAME_LATENCY_WAITABLE_OBJECT
			| if allows_tearing {
				DXGI_SWAP_CHAIN_FLAG_ALLOW_TEARING
			} else {
				DXGI_SWAP_CHAIN_FLAG(0)
			};

		let swapchain_desc = DXGI_SWAP_CHAIN_DESC1 {
			Width: extent.width(),
			Height: extent.height(),
			Format: DXGI_FORMAT_B8G8R8A8_UNORM,
			Stereo: false.into(),
			SampleDesc: DXGI_SAMPLE_DESC { Count: 1, Quality: 0 },
			BufferUsage: DXGI_USAGE_RENDER_TARGET_OUTPUT,
			BufferCount: image_count as u32,
			Scaling: DXGI_SCALING_STRETCH,
			SwapEffect: DXGI_SWAP_EFFECT_FLIP_DISCARD,
			AlphaMode: DXGI_ALPHA_MODE_IGNORE,
			Flags: flags.0 as u32,
		};

		let swapchain = unsafe { factory.CreateSwapChainForHwnd(&queue.queue, window_os_handles.hwnd, &swapchain_desc, None, None) }.unwrap_or_else(|error| {
			panic!("Failed to create a DXGI swapchain ({error}). The most likely cause is that the window handle is invalid, the device does not support the swapchain format, or the process runs without an interactive desktop, as a service or SSH session does. Create the window from a process in an interactive session.");
		});

		let swapchain: IDXGISwapChain3 = swapchain.cast().expect(
			"Failed to upgrade the DXGI swapchain. The most likely cause is that the DXGI runtime does not support IDXGISwapChain3.",
		);

		let _ = unsafe { factory.MakeWindowAssociation(window_os_handles.hwnd, DXGI_MWA_NO_ALT_ENTER) };
		let latency_waitable = unsafe { windows::core::Owned::new(swapchain.GetFrameLatencyWaitableObject()) };

		self.swapchains.push(Swapchain {
			native: Native::Window {
				handles: window::Handles {
					hinstance: window_os_handles.hinstance,
					hwnd: window_os_handles.hwnd,
				},
				swapchain,
				latency_waitable,
			},
			extent,
			image_count,
			desired_image_count,
			next_image_index: 0,
			present_mode: presentation_mode,
			image: None,
			proxy_uses: uses,
			proxy_resource_uses: Uses::empty(),
			backbuffers: std::array::from_fn(|_| None),
			acquired_image_indices: [0; 8],
			acquired_sequences: [false; 8],
			queue_handle,
			present_interval: None,
			next_present_slot: None,
			flags,
			allows_tearing,
			frame_latency: 0,
			sync_interval: 1,
			refresh: None,
			shown_instant: None,
			last_target: None,
		});

		SwapchainHandle::from_index((self.swapchains.len() - 1) as u64)
	}

	fn acquire_swapchain_image(
		&mut self,
		frame: crate::submission::queue::FrameRequest<'_>,
		swapchain_handle: SwapchainHandle,
	) -> Option<crate::submission::frame::SwapchainAcquisition> {
		let sequence_index = (frame.index % u64::from(self.frames)) as u8;
		if let Some(previous) = self.last_frame_synchronizers[sequence_index as usize] {
			self.wait_for_synchronizer_sequence(previous, sequence_index);
		}
		self.wait_for_synchronizer_sequence(frame.synchronizer, sequence_index);
		if let Some(view) = self.xr_view_of(swapchain_handle) {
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
		return self.xr_session.controls();
		#[cfg(not(feature = "xr"))]
		&[]
	}

	#[cfg_attr(not(feature = "xr"), allow(unused_variables))]
	fn poll_xr(&mut self, events: &mut Vec<crate::platform::xr::Event>) {
		#[cfg(feature = "xr")]
		self.xr_session.poll(events);
	}

	#[cfg_attr(not(feature = "xr"), allow(unused_variables))]
	fn set_xr_output(&mut self, output: &str, value: crate::platform::xr::ControlValue) -> bool {
		#[cfg(feature = "xr")]
		return self.xr_session.set_output(output, value);
		#[cfg(not(feature = "xr"))]
		false
	}

	fn destroy_swapchain(&mut self, swapchain_handle: SwapchainHandle) {
		let index = swapchain_handle.index() as usize;
		if self.swapchains.get(index).is_none() {
			return;
		}
		self.idle_for_topology_change("destroying a swapchain");
		let retired_backbuffers = self.swapchains[index]
			.backbuffers
			.iter()
			.flatten()
			.map(Self::native_resource_key)
			.collect::<SmallVec<[usize; 8]>>();
		self.forget_native_resources(&retired_backbuffers);
		#[cfg(feature = "xr")]
		if let Native::XrView(view) = self.swapchains[index].native
			&& let Some(session) = self.xr_session.running()
		{
			session.destroy_view_swapchain(view);
		}
		self.swapchains.remove(index);
	}

	fn set_present_interval(&mut self, swapchain: SwapchainHandle, interval: Option<std::time::Duration>) {
		self.swapchains[swapchain.index() as usize].present_interval = interval;
	}

	fn set_window_extent(&mut self, _swapchain: SwapchainHandle, _extent: Extent) {}

	fn get_image_data(
		&mut self,
		texture_copy_handle: TextureCopyHandle,
	) -> Result<crate::TextureReadback, crate::TextureTransferError> {
		self.wait_for_texture_copy_readback(texture_copy_handle);
		self.refresh_readback_texture_copies(None);
		if self.texture_readbacks.submitted(texture_copy_handle)?.0.resource.is_some() {
			return Err(crate::TextureTransferError::MappingFailed);
		}
		let readback = self.texture_readbacks.take_submitted(texture_copy_handle)?;
		if readback.mapping_failed {
			return Err(crate::TextureTransferError::MappingFailed);
		}
		Ok(readback.data)
	}

	fn resize_buffer<T: ?Sized + crate::resources::buffer::BufferContents>(&mut self, buffer_handle: BufferHandle<T>, length: usize) {
		let size = T::layout(Some(length)).size();
		let buffer_handle: BaseBufferHandle = buffer_handle.into();
		let buffer = self.buffer(buffer_handle);
		let (host_access, uses, name, count) = (
			buffer.host_access,
			buffer.uses,
			buffer.name.clone(),
			buffer.copies.count(self.frames),
		);
		let mut storages = (0..count)
			.map(|_| self.create_buffer_memory(size, host_access, uses, name.as_deref()))
			.collect::<Vec<_>>();
		let buffer = &mut self.buffers[buffer_handle.index() as usize];
		let first = storages.remove(0);
		let retired = std::iter::once(std::mem::replace(&mut buffer.memory, first))
			.chain(std::mem::replace(&mut buffer.frame_copies, storages))
			.collect::<SmallVec<[BufferMemory; crate::MAX_FRAMES_IN_FLIGHT]>>();
		buffer.size = size;

		let mut retired_state_keys = SmallVec::<[usize; crate::MAX_FRAMES_IN_FLIGHT]>::new();
		for storage in retired {
			if let Some(resource) = storage.resource.as_ref() {
				retired_state_keys.push(Self::native_resource_key(resource));
				self.retire_resource(resource);
			}
		}
		self.forget_native_resources(&retired_state_keys);
		self.invalidate_descriptor_reference(DescriptorReferenceKey::Buffer(buffer_handle));
	}

	fn wait_for_synchronizer(&mut self, synchronizer_handle: SynchronizerHandle) {
		for handle in self.synchronizer_handles(synchronizer_handle) {
			self.wait_for_private_synchronizer(handle);
		}
		self.refresh_readback_texture_copies(None);
	}

	fn wait(&mut self) {
		for index in 0..self.synchronizers.len() {
			self.wait_for_private_synchronizer(crate::resources::synchronizer::SynchronizerHandle::from_index(index as u64));
		}
		self.mark_all_epochs_completed();
		self.reap_retired_objects();
	}
}
