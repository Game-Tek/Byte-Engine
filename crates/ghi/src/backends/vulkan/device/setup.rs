use super::*;

impl Device {
	pub fn new(
		settings: crate::device::Features,
		instance: &Instance,
		queues: &mut [(
			graphics_hardware_interface::QueueSelection,
			&mut Option<graphics_hardware_interface::QueueHandle>,
		)],
	) -> Result<Self, &'static str> {
		let inner = InnerDevice::new(settings, instance, queues)?;
		let mut device = Self::detached(&inner);
		device.inner = Some(inner);
		Ok(device)
	}

	/// Creates a device that compiles shaders and pipelines on `device` without owning it, for a [`Context`] or a
	/// [`crate::backends::vulkan::Factory`].
	pub(crate) fn detached(device: &InnerDevice) -> Self {
		Self {
			inner: None,
			device: device.device.clone(),
			descriptor_heap_properties: device.descriptor_heap_properties,
			pipeline_binaries: device.pipeline_binaries.clone(),
			ray_tracing: device.ray_tracing.clone(),
			shading_rate: device.shading_rate,
			shaders: Vec::new(),
			screen_vertex: None,
			ray_tracing_libraries: Default::default(),
		}
	}
}

impl InnerDevice {
	pub fn new(
		settings: crate::device::Features,
		instance: &Instance,
		queues: &mut [(
			graphics_hardware_interface::QueueSelection,
			&mut Option<graphics_hardware_interface::QueueHandle>,
		)],
	) -> Result<Self, &'static str> {
		let vk_entry = &instance.entry;
		let vk_instance = &instance.instance;

		// An XR runtime names the GPU its headset is connected to, and that GPU must still meet the requirements below.
		#[cfg(feature = "xr")]
		let xr_physical_device = instance.xr.as_ref().map(|xr| xr.physical_device(vk_instance)).transpose()?;
		#[cfg(not(feature = "xr"))]
		let xr_physical_device: Option<vk::PhysicalDevice> = None;

		let physical_devices = unsafe { vk_instance.enumerate_physical_devices() }
			.or(Err("Failed to enumerate physical devices"))?
			.into_iter()
			.filter(|&physical_device| xr_physical_device.is_none_or(|xr_device| xr_device == physical_device))
			.filter(|&physical_device| {
				settings.gpu.is_none_or(|gpu_name| {
					let properties = unsafe { vk_instance.get_physical_device_properties(physical_device) };
					properties.device_name_as_c_str().ok().and_then(|name| name.to_str().ok()) == Some(gpu_name)
				})
			})
			.collect::<Vec<_>>();

		if settings.gpu.is_some() && physical_devices.is_empty() {
			return Err("Failed to find physical device");
		}

		// Prefer the best-scoring suitable device. When none is suitable, report why the best-scoring one was rejected.
		// Ray tracing is optional, so a GPU without it is still suitable.
		let required = crate::device::Features {
			ray_tracing: false,
			..settings
		};
		let (physical_device, suitability) = physical_devices
			.into_iter()
			.map(|physical_device| {
				let suitability = Self::check_physical_device(vk_instance, physical_device, &required);
				(physical_device, suitability)
			})
			.max_by_key(|&(physical_device, suitability)| {
				(suitability.is_ok(), Self::physical_device_score(vk_instance, physical_device))
			})
			.ok_or("Failed to choose a best physical device")?;
		suitability?;

		let queue_family_properties = unsafe { vk_instance.get_physical_device_queue_family_properties(physical_device) };

		// Graphics and compute families also transfer, whether or not they report the flag.
		let family_supports = |family: u32, required: vk::QueueFlags| {
			let flags = queue_family_properties[family as usize].queue_flags;
			let implied = flag_if(
				flags.intersects(vk::QueueFlags::GRAPHICS | vk::QueueFlags::COMPUTE),
				vk::QueueFlags::TRANSFER,
			);
			(flags | implied).contains(required)
		};

		let mut queue_family_indices = Vec::<u32>::with_capacity(queues.len());
		for (selection, _) in queues.iter() {
			use crate::types::WorkloadTypes;

			let workloads = selection.r#type;
			if workloads.is_empty() || workloads.intersects(WorkloadTypes::VIDEO | WorkloadTypes::IO) {
				return Err(
					"Failed to find a compatible queue family. The most likely cause is a queue selection with no workload type, or with video or IO work, which this backend's queues don't run. Select raster, compute, ray tracing, or transfer work.",
				);
			}

			let compute_workloads = WorkloadTypes::COMPUTE | WorkloadTypes::RAY_TRACING;
			let required_queue_flags = flag_if(workloads.intersects(WorkloadTypes::RASTER), vk::QueueFlags::GRAPHICS)
				| flag_if(workloads.intersects(compute_workloads), vk::QueueFlags::COMPUTE)
				| flag_if(workloads.intersects(WorkloadTypes::TRANSFER), vk::QueueFlags::TRANSFER);

			// Resources are exclusive to one queue family and never change owner, and a transfer-only family rejects
			// the shader stages that barriers on rendered resources name. A selection therefore reuses a family an
			// earlier selection picked whenever that family can run it, so resources can move between the contexts
			// that submit on those queues.
			let family = queue_family_indices
				.iter()
				.copied()
				.find(|&family| family_supports(family, required_queue_flags))
				.or_else(|| {
					(0..queue_family_properties.len() as u32)
						.filter(|&family| family_supports(family, required_queue_flags))
						.min_by_key(|&family| queue_family_properties[family as usize].queue_flags.as_raw().count_ones())
				})
				.ok_or(
					"Failed to find a compatible queue family. The requested workload requires queue flags that no queue family exposes.",
				)?;
			queue_family_indices.push(family);
		}

		// Each selection gets a Vulkan queue of its own while its family has queues left, so the timelines that submit
		// on them do not serialize on one queue lock. Selections beyond the family's queue count share its queues.
		let mut vk_queue_keys = Vec::<(u32, u32)>::with_capacity(queues.len());
		let stored_queues = queue_family_indices
			.iter()
			.enumerate()
			.map(|(index, &queue_family_index)| {
				let earlier = queue_family_indices[..index]
					.iter()
					.filter(|&&family| family == queue_family_index)
					.count() as u32;
				let key = (
					queue_family_index,
					earlier % queue_family_properties[queue_family_index as usize].queue_count,
				);
				let vk_queue_index = vk_queue_keys.iter().position(|&existing| existing == key).unwrap_or_else(|| {
					vk_queue_keys.push(key);
					vk_queue_keys.len() - 1
				});
				StoredQueue {
					vk_queue_index,
					queue_family_index,
				}
			})
			.collect::<Vec<_>>();

		let mut queue_families = Vec::new();
		for &(queue_family_index, _) in &vk_queue_keys {
			if !queue_families.contains(&queue_family_index) {
				queue_families.push(queue_family_index);
			}
		}

		// A family creates as many queues as it has distinct keys, since its queue indices are assigned from zero.
		let queue_priorities = [1.0f32; 16];
		let queue_create_infos = queue_families
			.iter()
			.map(|&queue_family_index| {
				let queue_count = vk_queue_keys
					.iter()
					.filter(|(family, _)| *family == queue_family_index)
					.count();
				assert!(
					queue_count <= queue_priorities.len(),
					"Too many Vulkan queues were requested from one family. The most likely cause is more than 16 queue selections."
				);
				vk::DeviceQueueCreateInfo::default()
					.queue_family_index(queue_family_index)
					.queue_priorities(&queue_priorities[..queue_count])
			})
			.collect::<Vec<_>>();

		// Ray tracing is optional: a GPU without its extensions and features still creates the device, which then
		// reports no ray tracing.
		let settings = crate::device::Features {
			ray_tracing: settings.ray_tracing && Self::check_physical_device(vk_instance, physical_device, &settings).is_ok(),
			..settings
		};

		let mut descriptor_heap_properties = vk::PhysicalDeviceDescriptorHeapPropertiesEXT::default();
		let mut ray_tracing_pipeline_properties = vk::PhysicalDeviceRayTracingPipelinePropertiesKHR::default();
		let mut acceleration_structure_properties = vk::PhysicalDeviceAccelerationStructurePropertiesKHR::default();
		let mut physical_device_properties = vk::PhysicalDeviceProperties2::default().push(&mut descriptor_heap_properties);
		if settings.ray_tracing {
			physical_device_properties = physical_device_properties
				.push(&mut ray_tracing_pipeline_properties)
				.push(&mut acceleration_structure_properties);
		}
		unsafe { vk_instance.get_physical_device_properties2(physical_device, &mut physical_device_properties) };
		// Counters convert ticks with the device period.
		let timestamp_period = physical_device_properties.properties.limits.timestamp_period;
		// Shaders index every image and buffer descriptor by its 64-byte slot of the resource heap.
		let slot = crate::backends::vulkan::RESOURCE_DESCRIPTOR_SIZE;
		let fits_slot = |size: u64, alignment: u64| size <= slot && alignment <= slot && slot.is_multiple_of(alignment.max(1));
		if !fits_slot(
			descriptor_heap_properties.image_descriptor_size,
			descriptor_heap_properties.image_descriptor_alignment,
		) || !fits_slot(
			descriptor_heap_properties.buffer_descriptor_size,
			descriptor_heap_properties.buffer_descriptor_alignment,
		) {
			return Err(
				"Failed to create a Vulkan device because the GPU's image or buffer descriptors don't fit in 64 bytes. The most likely cause is a GPU whose descriptors are larger than the heap slots this backend indexes shaders' descriptors by. Select a GPU whose image and buffer descriptors take at most 64 bytes.",
			);
		}
		// Acceleration structures take resource heap slots too. Their descriptor size has no property of its own.
		// SAFETY: The physical device belongs to the instance, which enables the descriptor heap extension's queries.
		if settings.ray_tracing
			&& unsafe {
				ash::ext::descriptor_heap::Instance::load(vk_entry, vk_instance)
					.get_physical_device_descriptor_size(physical_device, vk::DescriptorType::ACCELERATION_STRUCTURE_KHR)
			} > slot
		{
			return Err(
				"Failed to create a Vulkan device because the GPU's acceleration structure descriptors don't fit in 64 bytes. The most likely cause is a GPU whose descriptors are larger than the heap slots this backend indexes shaders' descriptors by. Create the device without ray tracing, or select a GPU whose acceleration structure descriptors take at most 64 bytes.",
			);
		}

		let available_device_extensions = available_device_extensions(vk_instance, physical_device)?;
		let mut device_extension_names = required_device_extensions(&settings)
			.into_iter()
			.map(|(name, _)| name.as_ptr())
			.collect::<Vec<_>>();

		// Implementations that expose the portability subset require applications to enable it. ash only names this
		// provisional extension behind a feature flag, so it is spelled out here.
		const PORTABILITY_SUBSET: &std::ffi::CStr = c"VK_KHR_portability_subset";
		if has_extension(&available_device_extensions, PORTABILITY_SUBSET) {
			device_extension_names.push(PORTABILITY_SUBSET.as_ptr());
		}

		let mut features = DeviceFeatures::default();
		for (_, feature) in feature_requirements(&settings) {
			*feature(&mut features) = vk::TRUE;
		}
		let mut enabled_features = features.chain(&settings);

		// The pipeline cache is an optimization, so a driver without it still creates the device.
		let pipeline_binary_properties = settings
			.pipeline_cache
			.then(|| pipeline_binary_properties(vk_instance, physical_device, &available_device_extensions))
			.flatten();
		if pipeline_binary_properties.is_some() {
			device_extension_names.push(ash::khr::pipeline_binary::NAME.as_ptr());
		}
		// Identifiers let the cache find a pipeline without its shaders' code, so they only matter with a cache.
		let available = &available_device_extensions;
		let shader_identifiers = pipeline_binary_properties.is_some()
			&& supports(
				vk_instance,
				physical_device,
				available,
				&[ash::ext::shader_module_identifier::NAME],
				|features: &vk::PhysicalDeviceShaderModuleIdentifierFeaturesEXT| features.shader_module_identifier == vk::TRUE,
			);
		if shader_identifiers {
			device_extension_names.push(ash::ext::shader_module_identifier::NAME.as_ptr());
		}
		// Waiting for presents paces windows by the display, so a driver without it still creates the device and
		// windows fall back to the presentation engine's own blocking.
		let present_wait = supports(
			vk_instance,
			physical_device,
			available,
			&[ash::khr::present_id2::NAME, ash::khr::present_wait2::NAME],
			|features: &vk::PhysicalDevicePresentId2FeaturesKHR| features.present_id2 == vk::TRUE,
		) && supports(
			vk_instance,
			physical_device,
			available,
			&[],
			|features: &vk::PhysicalDevicePresentWait2FeaturesKHR| features.present_wait2 == vk::TRUE,
		);
		if present_wait {
			device_extension_names.extend([ash::khr::present_id2::NAME.as_ptr(), ash::khr::present_wait2::NAME.as_ptr()]);
		}
		// Presentation timestamps tell the frame clock when frames reached the display. They name presents by their
		// identifiers, so they need present waits too.
		let present_timing = present_wait
			&& supports(
				vk_instance,
				physical_device,
				available,
				&[ash::ext::present_timing::NAME, ash::khr::calibrated_timestamps::NAME],
				|features: &vk::PhysicalDevicePresentTimingFeaturesEXT| features.present_timing == vk::TRUE,
			);
		if present_timing {
			// Present timing reports times in domains that calibrated timestamps define.
			device_extension_names.extend([
				ash::ext::present_timing::NAME.as_ptr(),
				ash::khr::calibrated_timestamps::NAME.as_ptr(),
			]);
		}
		// Variable rate shading is optional too: a GPU without attachment rates still creates the device, whose contexts
		// then report no shading-rate support.
		let shading_rate = settings
			.variable_rate_shading
			.then(|| shading_rate_support(vk_entry, vk_instance, physical_device, available))
			.flatten();
		if shading_rate.is_some() {
			device_extension_names.push(ash::khr::fragment_shading_rate::NAME.as_ptr());
		}
		let settings = crate::device::Features {
			variable_rate_shading: shading_rate.is_some(),
			..settings
		};
		// Draws take their rate from the pipeline and the attachment only; per-primitive rates stay off.
		let mut shading_rate_features = vk::PhysicalDeviceFragmentShadingRateFeaturesKHR::default()
			.pipeline_fragment_shading_rate(true)
			.attachment_fragment_shading_rate(true);
		let mut present_timing_features = vk::PhysicalDevicePresentTimingFeaturesEXT::default().present_timing(true);
		let mut present_id_features = vk::PhysicalDevicePresentId2FeaturesKHR::default().present_id2(true);
		let mut present_wait_features = vk::PhysicalDevicePresentWait2FeaturesKHR::default().present_wait2(true);
		let mut shader_identifier_features =
			vk::PhysicalDeviceShaderModuleIdentifierFeaturesEXT::default().shader_module_identifier(true);
		let mut pipeline_binary_features = vk::PhysicalDevicePipelineBinaryFeaturesKHR::default().pipeline_binaries(true);
		// The application persists the binaries, so a driver cache of the same data would only repeat the work. Not
		// every driver lets its cache be turned off.
		let mut internal_cache_control = vk::DevicePipelineBinaryInternalCacheControlKHR::default().disable_internal_cache(
			pipeline_binary_properties.is_some_and(|properties| properties.pipeline_binary_internal_cache_control == vk::TRUE),
		);

		// SAFETY: The chain links only live structures of `features`, and its last structure is writable.
		let mut device_create_info = unsafe { vk::DeviceCreateInfo::default().extend(&mut enabled_features) }
			.queue_create_infos(&queue_create_infos)
			.enabled_extension_names(&device_extension_names);
		if pipeline_binary_properties.is_some() {
			device_create_info = device_create_info
				.push(&mut pipeline_binary_features)
				.push(&mut internal_cache_control);
		}
		if shader_identifiers {
			device_create_info = device_create_info.push(&mut shader_identifier_features);
		}
		if present_wait {
			device_create_info = device_create_info
				.push(&mut present_id_features)
				.push(&mut present_wait_features);
		}
		if present_timing {
			device_create_info = device_create_info.push(&mut present_timing_features);
		}
		if shading_rate.is_some() {
			device_create_info = device_create_info.push(&mut shading_rate_features);
		}

		// An XR runtime adds the device extensions it needs to the ones above.
		#[cfg(feature = "xr")]
		let device = match &instance.xr {
			Some(xr) => xr.create_device(vk_entry, vk_instance, physical_device, &device_create_info)?,
			None => unsafe { vk_instance.create_device(physical_device, &device_create_info, None) }
				.map_err(|result| crate::backends::vulkan::instance::creation_error(result, "Failed to create a device"))?,
		};
		#[cfg(not(feature = "xr"))]
		let device = unsafe { vk_instance.create_device(physical_device, &device_create_info, None) }
			.map_err(|result| crate::backends::vulkan::instance::creation_error(result, "Failed to create a device"))?;

		// Several GHI queues can resolve to one Vulkan queue, and every context of the device submits on these queues,
		// so each distinct queue has one lock that the device and all its contexts share.
		let vk_queues = vk_queue_keys
			.iter()
			.map(|&(family, index)| std::sync::Mutex::new(unsafe { device.get_device_queue(family, index) }))
			.collect::<std::sync::Arc<[_]>>();
		for ((_, queue_handle), index) in queues.iter_mut().zip(0u64..) {
			**queue_handle = Some(graphics_hardware_interface::QueueHandle::from_index(index));
		}

		// Counters trust only the timestamp bits every used family writes.
		let timestamp_valid_bits = queue_families
			.iter()
			.map(|&family| queue_family_properties[family as usize].timestamp_valid_bits)
			.min()
			.unwrap_or(0);

		// The XR session submits on the first queue selection's queue, which renders.
		#[cfg(feature = "xr")]
		let xr = instance.xr.clone().zip(stored_queues.first()).map(|(connection, queue)| {
			let (queue_family_index, queue_index) = vk_queue_keys[queue.vk_queue_index];
			(
				connection,
				crate::backends::vulkan::openxr::GraphicsBinding {
					instance: vk_instance.handle(),
					physical_device,
					device: device.handle(),
					queue_family_index,
					queue_index,
					vk_queue_index: queue.vk_queue_index,
				},
			)
		});

		Ok(InnerDevice {
			#[cfg(feature = "xr")]
			xr,
			debug_utils: settings
				.validation
				.then(|| ash::ext::debug_utils::Device::load(vk_instance, &device)),
			debug_data: super::DebugDataRef::new(&instance.debug_data),
			vk_queues,
			physical_device,
			swapchain: ash::khr::swapchain::Device::load(vk_instance, &device),
			surface: ash::khr::surface::Instance::load(vk_entry, vk_instance),
			mesh_shading: ash::ext::mesh_shader::Device::load(vk_instance, &device),
			descriptor_heap: ash::ext::descriptor_heap::Device::load(vk_instance, &device),
			descriptor_heap_properties,
			pipeline_binaries: pipeline_binary_properties
				.and_then(|_| PipelineBinaries::new(vk_instance, &device, shader_identifiers))
				.map(std::sync::Arc::new),
			ray_tracing: settings.ray_tracing.then(|| {
				std::sync::Arc::new(RayTracing {
					acceleration_structure: ash::khr::acceleration_structure::Device::load(vk_instance, &device),
					pipeline: ash::khr::ray_tracing_pipeline::Device::load(vk_instance, &device),
					shader_group_handle_size: ray_tracing_pipeline_properties.shader_group_handle_size,
					shader_group_handle_alignment: ray_tracing_pipeline_properties.shader_group_handle_alignment,
					shader_group_base_alignment: ray_tracing_pipeline_properties.shader_group_base_alignment,
					max_ray_dispatch_invocation_count: ray_tracing_pipeline_properties.max_ray_dispatch_invocation_count,
					scratch_alignment: u64::from(
						acceleration_structure_properties.min_acceleration_structure_scratch_offset_alignment,
					),
				})
			}),
			shading_rate,
			present_wait: present_wait.then(|| ash::khr::present_wait2::Device::load(vk_instance, &device)),
			present_timing: present_timing.then(|| super::PresentTiming {
				timing: ash::ext::present_timing::Device::load(vk_instance, &device),
				calibration: ash::khr::calibrated_timestamps::Device::load(vk_instance, &device),
			}),
			surface_capabilities: ash::khr::get_surface_capabilities2::Instance::load(vk_entry, vk_instance),
			wayland_surface: ash::khr::wayland_surface::Instance::load(vk_entry, vk_instance),
			headless_surface: ash::ext::headless_surface::Instance::load(vk_entry, vk_instance),
			memory_properties: unsafe { vk_instance.get_physical_device_memory_properties(physical_device) },
			timestamp_period,
			timestamp_valid_bits,
			settings,
			queues: stored_queues,
			swapchain_supports_formatless_storage_write: {
				let mut format_properties_3 = vk::FormatProperties3::default();
				let mut format_properties = vk::FormatProperties2::default().push(&mut format_properties_3);
				let format = vk::Format::B8G8R8A8_UNORM;
				unsafe { vk_instance.get_physical_device_format_properties2(physical_device, format, &mut format_properties) };
				(format_properties_3.optimal_tiling_features)
					.contains(vk::FormatFeatureFlags2::STORAGE_IMAGE | vk::FormatFeatureFlags2::STORAGE_WRITE_WITHOUT_FORMAT)
			},
			device,
		})
	}
}

impl InnerDevice {
	/// Checks every capability the device must offer, returning the first one that is missing.
	fn check_physical_device(
		vk_instance: &ash::Instance,
		physical_device: vk::PhysicalDevice,
		settings: &crate::device::Features,
	) -> Result<(), &'static str> {
		let properties = unsafe { vk_instance.get_physical_device_properties(physical_device) };
		if properties.api_version < vk::API_VERSION_1_4 {
			return Err(
				"Vulkan 1.4 is unavailable. The most likely cause is that the GPU driver predates Vulkan 1.4, which descriptor heaps require.",
			);
		}

		let memory_properties = unsafe { vk_instance.get_physical_device_memory_properties(physical_device) };
		if memory_properties.memory_heaps[..memory_properties.memory_heap_count as usize]
			.iter()
			.any(|heap| heap.size == 0)
		{
			return Err("Vulkan device reports an empty memory heap. The most likely cause is a misconfigured virtual GPU.");
		}

		let available_extensions = available_device_extensions(vk_instance, physical_device)?;
		if let Some((_, error)) = required_device_extensions(settings)
			.into_iter()
			.find(|(name, _)| !has_extension(&available_extensions, name))
		{
			return Err(error);
		}

		// Only structures of available extensions may be queried, so features are checked after extensions.
		let mut available = DeviceFeatures::default();
		let mut chain = available.chain(settings);
		unsafe { vk_instance.get_physical_device_features2(physical_device, &mut chain) };
		available.core = chain.features;
		if let Some((error, _)) = feature_requirements(settings)
			.into_iter()
			.find(|(_, feature)| *feature(&mut available) == vk::FALSE)
		{
			return Err(error);
		}

		let mut subgroup_properties = vk::PhysicalDeviceSubgroupProperties::default();
		let mut subgroup_device_properties = vk::PhysicalDeviceProperties2::default().push(&mut subgroup_properties);
		unsafe { vk_instance.get_physical_device_properties2(physical_device, &mut subgroup_device_properties) };
		let required_subgroup_operations = vk::SubgroupFeatureFlags::BASIC | vk::SubgroupFeatureFlags::BALLOT;
		if !subgroup_properties.supported_stages.contains(vk::ShaderStageFlags::COMPUTE)
			|| !subgroup_properties
				.supported_operations
				.contains(required_subgroup_operations)
			|| !(1..=128).contains(&subgroup_properties.subgroup_size)
		{
			return Err(
				"Vulkan compute subgroups with ballot support are unavailable. The most likely cause is that the selected GPU or driver does not support the required Material Count subgroup operations.",
			);
		}

		Ok(())
	}

	fn physical_device_score(vk_instance: &ash::Instance, physical_device: vk::PhysicalDevice) -> u64 {
		match unsafe { vk_instance.get_physical_device_properties(physical_device) }.device_type {
			vk::PhysicalDeviceType::DISCRETE_GPU => 1000,
			vk::PhysicalDeviceType::INTEGRATED_GPU => 500,
			vk::PhysicalDeviceType::VIRTUAL_GPU => 250,
			vk::PhysicalDeviceType::CPU => 100,
			_ => 0,
		}
	}
}

fn available_device_extensions(
	vk_instance: &ash::Instance,
	physical_device: vk::PhysicalDevice,
) -> Result<Vec<vk::ExtensionProperties>, &'static str> {
	unsafe { vk_instance.enumerate_device_extension_properties(physical_device) }.map_err(
		|_| "Failed to enumerate Vulkan device extensions. The most likely cause is that the GPU driver ran out of host memory.",
	)
}

/// Returns the device's `VK_KHR_pipeline_binary` properties, or `None` when it should not have an application-owned
/// pipeline cache.
///
/// A driver that asks applications to use its internal cache counts as unsupported, because capturing binaries there
/// would duplicate the cache the driver insists on keeping.
fn pipeline_binary_properties(
	vk_instance: &ash::Instance,
	physical_device: vk::PhysicalDevice,
	available_extensions: &[vk::ExtensionProperties],
) -> Option<vk::PhysicalDevicePipelineBinaryPropertiesKHR<'static>> {
	if !has_extension(available_extensions, ash::khr::pipeline_binary::NAME) {
		return None;
	}

	let mut features = vk::PhysicalDevicePipelineBinaryFeaturesKHR::default();
	let mut device_features = vk::PhysicalDeviceFeatures2::default().push(&mut features);
	unsafe { vk_instance.get_physical_device_features2(physical_device, &mut device_features) };

	let mut properties = vk::PhysicalDevicePipelineBinaryPropertiesKHR::default();
	let mut device_properties = vk::PhysicalDeviceProperties2::default().push(&mut properties);
	unsafe { vk_instance.get_physical_device_properties2(physical_device, &mut device_properties) };

	(features.pipeline_binaries == vk::TRUE && properties.pipeline_binary_prefers_internal_cache == vk::FALSE)
		.then_some(properties)
}

/// Returns how render passes on `physical_device` read a shading-rate attachment, or `None` when they can't.
///
/// The device needs `VK_KHR_fragment_shading_rate` with pipeline and attachment rates, and an attachment texel size of 8
/// or 16, preferring 8. The coarsest rate is the largest single-sample fragment size of at most 4 × 4 the device lists.
fn shading_rate_support(
	vk_entry: &ash::Entry,
	vk_instance: &ash::Instance,
	physical_device: vk::PhysicalDevice,
	available_extensions: &[vk::ExtensionProperties],
) -> Option<crate::ShadingRateSupport> {
	if !supports(
		vk_instance,
		physical_device,
		available_extensions,
		&[ash::khr::fragment_shading_rate::NAME],
		|features: &vk::PhysicalDeviceFragmentShadingRateFeaturesKHR| {
			features.pipeline_fragment_shading_rate == vk::TRUE && features.attachment_fragment_shading_rate == vk::TRUE
		},
	) {
		return None;
	}

	let mut properties = vk::PhysicalDeviceFragmentShadingRatePropertiesKHR::default();
	let mut device_properties = vk::PhysicalDeviceProperties2::default().push(&mut properties);
	unsafe { vk_instance.get_physical_device_properties2(physical_device, &mut device_properties) };
	let (min, max) = (
		properties.min_fragment_shading_rate_attachment_texel_size,
		properties.max_fragment_shading_rate_attachment_texel_size,
	);
	// Texel sizes are powers of two, and a square one always meets the aspect-ratio limit.
	let tile_size = [8u32, 16]
		.into_iter()
		.find(|&size| min.width.max(min.height) <= size && size <= max.width.min(max.height))?;

	// The supported rates come as a list the size of which is queried first. The device is being created, so this
	// allocation happens once.
	let functions = ash::khr::fragment_shading_rate::Instance::load(vk_entry, vk_instance);
	let get_rates = functions.fp().get_physical_device_fragment_shading_rates_khr;
	let mut count = 0;
	unsafe { get_rates(physical_device, &mut count, std::ptr::null_mut()) }
		.result()
		.ok()?;
	let mut rates = vec![vk::PhysicalDeviceFragmentShadingRateKHR::default(); count as usize];
	unsafe { get_rates(physical_device, &mut count, rates.as_mut_ptr()) }
		.result()
		.ok()?;
	let coarsest = rates[..count as usize]
		.iter()
		.filter(|rate| rate.sample_counts.contains(vk::SampleCountFlags::TYPE_1))
		.map(|rate| rate.fragment_size)
		.filter(|size| size.width <= 4 && size.height <= 4)
		.max_by_key(|size| size.width * size.height)?;
	// The rate encoding is the attachment's own: log2 width in bits 2 and 3, log2 height in bits 0 and 1.
	let coarsest_rate = (coarsest.width.trailing_zeros() << 2 | coarsest.height.trailing_zeros()) as u8;

	Some(crate::ShadingRateSupport {
		tile_size,
		coarsest_rate,
	})
}

/// Returns whether the device offers every one of `extensions` and its feature structure `T` reports `supported`.
fn supports<T>(
	vk_instance: &ash::Instance,
	physical_device: vk::PhysicalDevice,
	available_extensions: &[vk::ExtensionProperties],
	extensions: &[&std::ffi::CStr],
	supported: impl FnOnce(&T) -> bool,
) -> bool
where
	T: Default + for<'a> vk::Extends<vk::PhysicalDeviceFeatures2<'a>> + vk::TaggedStructure<'static>,
{
	if !extensions.iter().all(|name| has_extension(available_extensions, name)) {
		return false;
	}
	let mut features = T::default();
	let mut device_features = vk::PhysicalDeviceFeatures2::default().push(&mut features);
	unsafe { vk_instance.get_physical_device_features2(physical_device, &mut device_features) };
	supported(&features)
}

/// The extensions a device that traces rays enables: acceleration structures, inline ray queries, ray tracing
/// pipelines, and the libraries those pipelines are linked from, so each closest hit compiles once.
const RAY_TRACING_EXTENSIONS: [&std::ffi::CStr; 5] = [
	ash::khr::acceleration_structure::NAME,
	ash::khr::deferred_host_operations::NAME,
	ash::khr::ray_query::NAME,
	ash::khr::ray_tracing_pipeline::NAME,
	ash::khr::pipeline_library::NAME,
];

fn has_extension(available_extensions: &[vk::ExtensionProperties], name: &std::ffi::CStr) -> bool {
	available_extensions
		.iter()
		.any(|extension| extension.extension_name_as_c_str() == Ok(name))
}

macro_rules! extension {
	($name:expr, $label:literal) => {
		(
			$name,
			concat!(
				"Vulkan device extension ",
				$label,
				" is unavailable. The most likely cause is that the GPU driver does not support it."
			),
		)
	};
}

/// Every device extension the backend enables for `settings`, with the error reported when it is missing.
fn required_device_extensions(settings: &crate::device::Features) -> Vec<(&'static std::ffi::CStr, &'static str)> {
	let mut extensions = vec![
		extension!(ash::khr::swapchain::NAME, "VK_KHR_swapchain"),
		extension!(ash::ext::swapchain_maintenance1::NAME, "VK_EXT_swapchain_maintenance1"),
		extension!(ash::ext::descriptor_heap::NAME, "VK_EXT_descriptor_heap"),
		// Shaders reach heap descriptors through untyped pointers.
		extension!(ash::khr::shader_untyped_pointers::NAME, "VK_KHR_shader_untyped_pointers"),
		extension!(ash::ext::shader_atomic_float::NAME, "VK_EXT_shader_atomic_float"),
		// Sets name images that have no memory until first used, such as shadow maps, through null descriptors.
		extension!(ash::khr::robustness2::NAME, "VK_KHR_robustness2"),
	];

	if settings.mesh_shading {
		extensions.push(extension!(ash::ext::mesh_shader::NAME, "VK_EXT_mesh_shader"));
	}

	// Device creation enables ray tracing only when `check_physical_device` finds these, so their error is never
	// reported.
	if settings.ray_tracing {
		extensions.extend(RAY_TRACING_EXTENSIONS.map(|name| extension!(name, "for ray tracing")));
	}

	extensions
}

/// The feature structures the backend enables, shared by the support query and device creation.
#[derive(Default)]
struct DeviceFeatures {
	core: vk::PhysicalDeviceFeatures,
	vulkan_11: vk::PhysicalDeviceVulkan11Features<'static>,
	vulkan_12: vk::PhysicalDeviceVulkan12Features<'static>,
	vulkan_13: vk::PhysicalDeviceVulkan13Features<'static>,
	vulkan_14: vk::PhysicalDeviceVulkan14Features<'static>,
	descriptor_heap: vk::PhysicalDeviceDescriptorHeapFeaturesEXT<'static>,
	shader_untyped_pointers: vk::PhysicalDeviceShaderUntypedPointersFeaturesKHR<'static>,
	swapchain_maintenance1: vk::PhysicalDeviceSwapchainMaintenance1FeaturesEXT<'static>,
	shader_atomic_float: vk::PhysicalDeviceShaderAtomicFloatFeaturesEXT<'static>,
	robustness2: vk::PhysicalDeviceRobustness2FeaturesKHR<'static>,
	mesh_shader: vk::PhysicalDeviceMeshShaderFeaturesEXT<'static>,
	acceleration_structure: vk::PhysicalDeviceAccelerationStructureFeaturesKHR<'static>,
	ray_query: vk::PhysicalDeviceRayQueryFeaturesKHR<'static>,
	ray_tracing_pipeline: vk::PhysicalDeviceRayTracingPipelineFeaturesKHR<'static>,
}

impl DeviceFeatures {
	/// Links the structures into one chain. Structures of extensions that `settings` leaves disabled stay out of it.
	fn chain(&mut self, settings: &crate::device::Features) -> vk::PhysicalDeviceFeatures2<'_> {
		let mut chain = vk::PhysicalDeviceFeatures2::default()
			.features(self.core)
			.push(&mut self.vulkan_11)
			.push(&mut self.vulkan_12)
			.push(&mut self.vulkan_13)
			.push(&mut self.vulkan_14)
			.push(&mut self.descriptor_heap)
			.push(&mut self.shader_untyped_pointers)
			.push(&mut self.swapchain_maintenance1)
			.push(&mut self.shader_atomic_float)
			.push(&mut self.robustness2);

		if settings.mesh_shading {
			chain = chain.push(&mut self.mesh_shader);
		}

		if settings.ray_tracing {
			chain = chain
				.push(&mut self.acceleration_structure)
				.push(&mut self.ray_query)
				.push(&mut self.ray_tracing_pipeline);
		}

		chain
	}
}

type FeatureField = fn(&mut DeviceFeatures) -> &mut vk::Bool32;

macro_rules! feature {
	($($field:ident).+) => {{
		fn field(features: &mut DeviceFeatures) -> &mut vk::Bool32 {
			&mut features.$($field).+
		}

		(
			concat!(
				"Vulkan device feature ",
				stringify!($($field).+),
				" is unavailable. The most likely cause is that the GPU or driver does not support it."
			),
			field as FeatureField,
		)
	}};
}

/// Every device feature the backend enables for `settings`, with the error reported when it is unsupported.
fn feature_requirements(settings: &crate::device::Features) -> Vec<(&'static str, FeatureField)> {
	let mut features = vec![
		feature!(core.shader_int16),
		feature!(core.shader_int64),
		feature!(core.shader_uniform_buffer_array_dynamic_indexing),
		feature!(core.shader_sampled_image_array_dynamic_indexing),
		feature!(core.shader_storage_buffer_array_dynamic_indexing),
		feature!(core.shader_storage_image_array_dynamic_indexing),
		feature!(core.shader_storage_image_read_without_format),
		feature!(core.shader_storage_image_write_without_format),
		feature!(core.texture_compression_bc),
		// Cube map arrays back the environment probes that shaders sample.
		feature!(core.image_cube_array),
		feature!(core.fill_mode_non_solid),
		// Samplers filter anisotropically when their builder asks for it.
		feature!(core.sampler_anisotropy),
		// Fragment shaders write storage images and update them with image atomics, such as a render pass without
		// attachments that keeps each pixel's depth.
		feature!(core.fragment_stores_and_atomics),
		// Multi-attachment passes mix written and unwritten attachments and per-attachment blend modes (e.g. deferred
		// G-buffer surface and lighting draws), which Vulkan permits only with independentBlend enabled.
		feature!(core.independent_blend),
		feature!(vulkan_11.storage_buffer16_bit_access),
		feature!(vulkan_11.uniform_and_storage_buffer16_bit_access),
		feature!(vulkan_12.descriptor_indexing),
		feature!(vulkan_12.descriptor_binding_partially_bound),
		feature!(vulkan_12.descriptor_binding_variable_descriptor_count),
		feature!(vulkan_12.runtime_descriptor_array),
		feature!(vulkan_12.shader_sampled_image_array_non_uniform_indexing),
		feature!(vulkan_12.shader_storage_image_array_non_uniform_indexing),
		feature!(vulkan_12.scalar_block_layout),
		feature!(vulkan_12.buffer_device_address),
		feature!(vulkan_12.separate_depth_stencil_layouts),
		feature!(vulkan_12.shader_float16),
		feature!(vulkan_12.shader_int8),
		feature!(vulkan_12.storage_buffer8_bit_access),
		feature!(vulkan_12.uniform_and_storage_buffer8_bit_access),
		// Packed `bool` members are bytes, and push constants hold them too.
		feature!(vulkan_12.storage_push_constant8),
		feature!(vulkan_12.vulkan_memory_model),
		feature!(vulkan_12.vulkan_memory_model_device_scope),
		feature!(vulkan_12.timeline_semaphore),
		feature!(vulkan_12.host_query_reset),
		// Min and max samplers reduce in hardware, through runtime samplers and the samplers shaders fix.
		feature!(vulkan_12.sampler_filter_minmax),
		// Vertex shaders pick the render target array layer they rasterize into, such as a shadow cascade, through
		// the BESL `render_target_array_index` output, which lowers to the SPIR-V `ShaderLayer` capability.
		feature!(vulkan_12.shader_output_layer),
		feature!(vulkan_13.pipeline_creation_cache_control),
		feature!(vulkan_13.subgroup_size_control),
		feature!(vulkan_13.compute_full_subgroups),
		feature!(vulkan_13.synchronization2),
		// Shaders target SPIR-V 1.6, where glslang lowers `discard` to demoting the invocation to a helper.
		feature!(vulkan_13.shader_demote_to_helper_invocation),
		feature!(vulkan_13.dynamic_rendering),
		feature!(vulkan_13.maintenance4),
		// Pipelines take each shader's SPIR-V inline instead of from a shader module.
		feature!(vulkan_14.maintenance5),
		// Attachment reads: later draws of a render pass read earlier draws' color attachments as input attachments,
		// which dynamic rendering allows only with local read.
		feature!(vulkan_14.dynamic_rendering_local_read),
		feature!(descriptor_heap.descriptor_heap),
		feature!(shader_untyped_pointers.shader_untyped_pointers),
		feature!(swapchain_maintenance1.swapchain_maintenance1),
		feature!(shader_atomic_float.shader_buffer_float32_atomics),
		feature!(robustness2.null_descriptor),
	];

	if settings.geometry_shader {
		features.push(feature!(core.geometry_shader));
	}

	if settings.mesh_shading {
		features.extend([feature!(mesh_shader.task_shader), feature!(mesh_shader.mesh_shader)]);
	}

	if settings.ray_tracing {
		features.extend([
			feature!(acceleration_structure.acceleration_structure),
			feature!(ray_query.ray_query),
			feature!(ray_tracing_pipeline.ray_tracing_pipeline),
		]);
	}

	features
}
