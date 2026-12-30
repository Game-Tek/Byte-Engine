//! The `device` module owns the root DX12 GPU device, its command queues, and immutable capability tables.

use windows::Win32::Graphics::Direct3D::D3D_FEATURE_LEVEL_12_2;
use windows::Win32::Graphics::Direct3D12::{
	self as d3d12, CLSID_D3D12Debug, CLSID_D3D12SDKConfiguration, D3D12_COMMAND_LIST_TYPE_DIRECT,
	D3D12_COMMAND_QUEUE_DESC, D3D12_DESCRIPTOR_HEAP_TYPE_CBV_SRV_UAV, D3D12_DESCRIPTOR_HEAP_TYPE_DSV,
	D3D12_DESCRIPTOR_HEAP_TYPE_RTV, D3D12_DESCRIPTOR_HEAP_TYPE_SAMPLER, D3D12_FEATURE_D3D12_OPTIONS,
	D3D12_FEATURE_D3D12_OPTIONS4, D3D12_FEATURE_D3D12_OPTIONS12, D3D12_FEATURE_DATA_D3D12_OPTIONS,
	D3D12_FEATURE_DATA_D3D12_OPTIONS4, D3D12_FEATURE_DATA_D3D12_OPTIONS12, D3D12_FEATURE_DATA_SHADER_MODEL,
	D3D12_FEATURE_SHADER_MODEL, D3D12_GPU_BASED_VALIDATION_FLAGS_NONE, D3D12_RESOURCE_HEAP_TIER,
	D3D12_RESOURCE_HEAP_TIER_1, D3D12GetInterface, ID3D12CommandQueue, ID3D12Debug, ID3D12Debug3, ID3D12Device10,
	ID3D12DeviceConfiguration, ID3D12DeviceFactory, ID3D12InfoQueue, ID3D12SDKConfiguration1,
};
use windows::Win32::Graphics::Dxgi::{CreateDXGIFactory2, DXGI_CREATE_FACTORY_FLAGS};
use windows::core::{IUnknown, Interface as _, PCSTR};

use super::factory::{ComputePipeline, DxcCompiler, Factory, RasterPipeline, RayTracingPipeline};
use crate::{
	QueueHandle, QueueSelection, ShaderHandle, ShaderTypes, WorkloadTypes, device::Features, resources::pipelines,
	resources::shader::Sources,
};

/// The `StoredQueue` struct preserves a native queue and the workloads requested for its GHI handle.
#[derive(Clone)]
pub(crate) struct StoredQueue {
	pub(crate) queue: ID3D12CommandQueue,
	pub(crate) workloads: WorkloadTypes,
	/// GPU timestamp ticks per second on this queue, which converts counter slots into durations.
	pub(crate) timestamp_frequency: u64,
}

/// Validates that `requested` fits the unified DIRECT command-list path (raster, RT, compute, transfer).
pub(crate) fn validate_d3d12_workloads(requested: WorkloadTypes) -> Result<(), &'static str> {
	if requested.is_empty() {
		Err("Invalid DX12 workload selection. The most likely cause is that the queue was created without a workload.")
	} else if requested.intersects(WorkloadTypes::VIDEO) {
		Err(
			"DX12 video workloads are unavailable. The most likely cause is that this backend's command-buffer path does not expose video queues.",
		)
	} else if requested.intersects(WorkloadTypes::IO) {
		Err(
			"DX12 IO workloads are unavailable. The most likely cause is that this backend's command-buffer path does not expose IO queues.",
		)
	} else {
		Ok(())
	}
}

/// The `Device` struct owns the selected DX12 GPU, its queues, and immutable capability metadata from which
/// [`Context`](super::Context)s are created.
pub struct Device {
	pub(crate) factory: Factory,
	pub(crate) format_support: Box<[d3d12::D3D12_FEATURE_DATA_FORMAT_SUPPORT]>,
	pub(crate) resource_heap_tier: D3D12_RESOURCE_HEAP_TIER,
	pub(crate) descriptor_handle_increment_sizes: [u32; 4],
	pub(crate) shading_rate: Option<crate::ShadingRateSupport>,
	pub(crate) queues: Vec<StoredQueue>,
	/// The XR runtime the device was created for, when `Features::xr` found one.
	#[cfg(feature = "xr")]
	pub(crate) xr_connection: Option<crate::backends::openxr::Connection<openxr::D3D12>>,
}

impl Device {
	const NATIVE_16_BIT_SHADER_OPS_UNAVAILABLE: &str = "DX12 native 16-bit shader types are unavailable. The most likely cause is a GPU or driver that does not report Native16BitShaderOpsSupported.";
	const SHADER_MODEL_6_9_UNAVAILABLE: &str =
		"DX12 Shader Model 6.9 is unavailable. The most likely cause is an outdated DirectX runtime, GPU driver, or GPU.";
	const ENHANCED_BARRIERS_UNAVAILABLE: &str = "DX12 enhanced barriers are unavailable. The most likely cause is that the DirectX runtime, GPU driver, or selected GPU does not report D3D12_OPTIONS12::EnhancedBarriersSupported.";
	const ROOT_SIGNATURE_1_2_UNAVAILABLE: &str = "DX12 root signature version 1.2 is unavailable. The most likely cause is that the DirectX runtime, GPU driver, or selected GPU reports an older D3D12 root signature version.";
	const TYPED_AND_GROUP_SHARED_INT64_ATOMICS_UNAVAILABLE: &str = "DX12 typed-resource and groupshared 64-bit atomics are unavailable. The most likely cause is that the selected GPU or driver does not report both required D3D12_OPTIONS9 atomic capabilities.";
	const UNRESTRICTED_COPY_PITCH_UNAVAILABLE: &str = "DX12 unrestricted buffer-texture copy pitches are unavailable. The most likely cause is a GPU driver or DirectX runtime older than the D3D12 Agility SDK 1.610 features, which doesn't report D3D12_OPTIONS13::UnrestrictedBufferTextureCopyPitchSupported. Update the GPU driver.";
	const DESCRIPTOR_HEAP_INT64_ATOMICS_UNAVAILABLE: &str = "DX12 descriptor-heap 64-bit atomics are unavailable. The most likely cause is that the selected GPU or driver does not report D3D12_OPTIONS11::AtomicInt64OnDescriptorHeapResourceSupported.";
	const AGILITY_SDK_UNAVAILABLE: &str = "Failed to activate DirectX 12 Agility SDK 1.619.5. The most likely cause is that the Microsoft.Direct3D.D3D12 1.619.5 app-local payload is missing from '.\\D3D12\\' or BYTE_ENGINE_D3D12_SDK_PATH, or Windows does not meet the Agility SDK minimum version. See https://devblogs.microsoft.com/directx/gettingstarted-dx12agility/.";
	const AGILITY_SDK_PATH_INVALID: &str = "Invalid DirectX 12 Agility SDK path. The most likely cause is that BYTE_ENGINE_D3D12_SDK_PATH is empty, is not valid Unicode, or contains an embedded NUL byte.";
	const AGILITY_DEBUG_LAYER_UNAVAILABLE: &str = "Failed to configure the DirectX 12 Agility SDK debug layer. The most likely cause is that D3D12SDKLayers.dll from Microsoft.Direct3D.D3D12 1.619.5 is missing from the app-local SDK directory. See https://devblogs.microsoft.com/directx/gettingstarted-dx12agility/.";
	const DEVICE_CONFIGURATION_UNAVAILABLE: &str = "Failed to acquire the DX12 independent-device configuration. The most likely cause is that the loaded Agility SDK does not expose device-scoped root-signature serialization.";
	const NAMED_GPU_UNAVAILABLE: &str = "No DX12 adapter has the requested GPU name. The most likely cause is that Features::gpu names a GPU that isn't installed, or doesn't match the adapter description DXGI reports. Pass the exact adapter name shown in Device Manager, or leave Features::gpu unset.";
	const DXC_UNAVAILABLE: &str = "Failed to initialize DirectX Shader Compiler 1.9.2607.13. The most likely cause is that dxcompiler.dll is missing, cannot be loaded, or predates retail Shader Model 6.9 commit 5402. See https://github.com/microsoft/DirectXShaderCompiler/releases/tag/v1.9.2607.";
	const AGILITY_SDK_VERSION: u32 = 619;
	const DEFAULT_AGILITY_SDK_PATH: &str = ".\\D3D12\\";
	const AGILITY_SDK_PATH_ENVIRONMENT_VARIABLE: &str = "BYTE_ENGINE_D3D12_SDK_PATH";

	/// Creates a DX12 device and initializes command queues for the requested queue types.
	pub(crate) fn new(
		settings: Features,
		queues: &mut [(QueueSelection, &mut Option<QueueHandle>)],
	) -> Result<Self, &'static str> {
		let device_factory = Self::create_agility_device_factory(settings)?;
		// The headset is connected to one GPU, which the runtime names before any device exists.
		#[cfg(feature = "xr")]
		let xr_connection = settings
			.xr
			.then(crate::backends::openxr::Connection::<openxr::D3D12>::new)
			.flatten();
		#[cfg(feature = "xr")]
		let adapter = match &xr_connection {
			Some(connection) => Some(super::Context::xr_adapter(connection)?),
			None => Self::select_adapter(settings.gpu)?,
		};
		#[cfg(not(feature = "xr"))]
		let adapter = Self::select_adapter(settings.gpu)?;
		let mut device: Option<ID3D12Device10> = None;
		unsafe { device_factory.CreateDevice(adapter.as_ref(), D3D_FEATURE_LEVEL_12_2, &mut device) }.map_err(|_| {
			"Failed to create a DX12 feature level 12_2 ID3D12Device10. The most likely cause is that the selected GPU lacks feature level 12_2 or the loaded Agility SDK does not expose the required modern device interface."
		})?;
		let device = device.ok_or(
			"Failed to acquire a D3D12 device. The most likely cause is that the independent device factory returned no device instance.",
		)?;
		let device_configuration = device
			.cast::<ID3D12DeviceConfiguration>()
			.map_err(|_| Self::DEVICE_CONFIGURATION_UNAVAILABLE)?;
		Self::require_modern_dx12_capabilities(&device)?;
		let info_queue = settings.validation.then(|| device.cast::<ID3D12InfoQueue>().ok()).flatten();
		let debug_log_function = settings.debug_log_function.unwrap_or(|message| log::error!("{message}"));
		let dxc_compiler = DxcCompiler::load().map_err(|reason| {
			debug_log_function(&reason);
			Self::DXC_UNAVAILABLE
		})?;

		let mut queue_storage = Vec::with_capacity(queues.len());
		for (selection, handle) in queues.iter_mut() {
			validate_d3d12_workloads(selection.r#type)?;
			let desc = D3D12_COMMAND_QUEUE_DESC {
				Type: D3D12_COMMAND_LIST_TYPE_DIRECT,
				..Default::default()
			};
			let queue: ID3D12CommandQueue = unsafe { device.CreateCommandQueue(&desc) }
				.map_err(|_| "Failed to create a D3D12 command queue. The most likely cause is that the device does not support the requested queue type.")?;
			let index = queue_storage.len() as u64;
			// A queue that reports no frequency cannot time counters; its counters always read `None`.
			let timestamp_frequency = unsafe { queue.GetTimestampFrequency() }.unwrap_or(0);
			queue_storage.push(StoredQueue {
				queue,
				workloads: selection.r#type,
				timestamp_frequency,
			});
			**handle = Some(QueueHandle::from_index(index));
		}

		let descriptor_handle_increment_sizes = [
			D3D12_DESCRIPTOR_HEAP_TYPE_CBV_SRV_UAV,
			D3D12_DESCRIPTOR_HEAP_TYPE_SAMPLER,
			D3D12_DESCRIPTOR_HEAP_TYPE_RTV,
			D3D12_DESCRIPTOR_HEAP_TYPE_DSV,
		]
		.map(|heap_type| unsafe { device.GetDescriptorHandleIncrementSize(heap_type) });
		let format_support = super::Context::query_format_supports(&device);
		let resource_heap_tier = Self::query_resource_heap_tier(&device);
		let ray_tracing_supported = Self::device_supports_ray_tracing(&device, settings);
		let shading_rate = Self::device_shading_rate_support(&device, settings);
		let factory = Factory::new(
			device,
			device_configuration,
			dxc_compiler,
			settings,
			info_queue,
			debug_log_function,
			ray_tracing_supported,
		);

		Ok(Self {
			factory,
			format_support,
			resource_heap_tier,
			descriptor_handle_increment_sizes,
			shading_rate,
			queues: queue_storage,
			#[cfg(feature = "xr")]
			xr_connection,
		})
	}

	/// Creates an independent device factory backed by the retail Agility SDK shipped with the application.
	fn create_agility_device_factory(settings: Features) -> Result<ID3D12DeviceFactory, &'static str> {
		let sdk_path_override = match std::env::var(Self::AGILITY_SDK_PATH_ENVIRONMENT_VARIABLE) {
			Ok(path) => Some(path),
			Err(std::env::VarError::NotPresent) => None,
			Err(std::env::VarError::NotUnicode(_)) => return Err(Self::AGILITY_SDK_PATH_INVALID),
		};
		let sdk_path = Self::agility_sdk_path(sdk_path_override.as_deref())?;

		let mut sdk_configuration: Option<ID3D12SDKConfiguration1> = None;
		unsafe { D3D12GetInterface(&CLSID_D3D12SDKConfiguration, &mut sdk_configuration) }
			.map_err(|_| Self::AGILITY_SDK_UNAVAILABLE)?;
		let sdk_configuration = sdk_configuration.ok_or(Self::AGILITY_SDK_UNAVAILABLE)?;
		// sdk_path owns the bytes passed to D3D12 until this synchronous factory creation call returns.
		let factory: ID3D12DeviceFactory =
			unsafe { sdk_configuration.CreateDeviceFactory(Self::AGILITY_SDK_VERSION, PCSTR(sdk_path.as_ptr().cast())) }
				.map_err(|_| Self::AGILITY_SDK_UNAVAILABLE)?;
		Self::configure_agility_debug_layer(&factory, settings)?;
		// Breadcrumbs cost a little GPU time per command, so release builds without validation skip them.
		if settings.validation || cfg!(debug_assertions) {
			super::dred::enable(&factory);
		}
		Ok(factory)
	}

	/// Returns a NUL-terminated Agility SDK directory and adds the trailing separator required by D3D12.
	pub(crate) fn agility_sdk_path(path_override: Option<&str>) -> Result<std::ffi::CString, &'static str> {
		let path = path_override.unwrap_or(Self::DEFAULT_AGILITY_SDK_PATH);
		if path.is_empty() {
			return Err(Self::AGILITY_SDK_PATH_INVALID);
		}
		let mut path = path.to_owned();
		if !path.ends_with('\\') && !path.ends_with('/') {
			path.push('\\');
		}
		std::ffi::CString::new(path).map_err(|_| Self::AGILITY_SDK_PATH_INVALID)
	}

	/// Applies validation settings to the independent factory before it creates the device.
	fn configure_agility_debug_layer(factory: &ID3D12DeviceFactory, settings: Features) -> Result<(), &'static str> {
		if !settings.validation {
			return Ok(());
		}
		let debug = unsafe { factory.GetConfigurationInterface::<ID3D12Debug>(&CLSID_D3D12Debug) }
			.map_err(|_| Self::AGILITY_DEBUG_LAYER_UNAVAILABLE)?;
		unsafe {
			debug.EnableDebugLayer();
			if settings.gpu_validation {
				let debug3 = debug
					.cast::<ID3D12Debug3>()
					.map_err(|_| Self::AGILITY_DEBUG_LAYER_UNAVAILABLE)?;
				debug3.SetEnableGPUBasedValidation(true);
				debug3.SetEnableSynchronizedCommandQueueValidation(true);
				debug3.SetGPUBasedValidationFlags(D3D12_GPU_BASED_VALIDATION_FLAGS_NONE);
			}
		}
		Ok(())
	}

	/// Returns the adapter named `gpu`, or the highest-performance adapter when `gpu` is `None`.
	fn select_adapter(gpu: Option<&str>) -> Result<Option<IUnknown>, &'static str> {
		use windows::Win32::Graphics::Dxgi::{DXGI_GPU_PREFERENCE_HIGH_PERFORMANCE, IDXGIAdapter1, IDXGIFactory6};

		// SAFETY: Creating a factory has no preconditions.
		let Ok(factory) = (unsafe { CreateDXGIFactory2::<IDXGIFactory6>(DXGI_CREATE_FACTORY_FLAGS(0)) }) else {
			return match gpu {
				Some(_) => Err(Self::NAMED_GPU_UNAVAILABLE),
				None => Ok(None),
			};
		};
		let Some(gpu) = gpu else {
			// SAFETY: The factory is live; index 0 is the first adapter in the preferred order.
			let adapter =
				unsafe { factory.EnumAdapterByGpuPreference::<IDXGIAdapter1>(0, DXGI_GPU_PREFERENCE_HIGH_PERFORMANCE) };
			return Ok(adapter.ok().and_then(|adapter| adapter.cast().ok()));
		};
		// DXGI reports the end of the list as an error.
		// SAFETY: The factory is live, and each index either names an adapter or ends the list.
		for adapter in (0..).map_while(|index| unsafe { factory.EnumAdapters1(index) }.ok()) {
			// SAFETY: The adapter is live.
			let Ok(desc) = (unsafe { adapter.GetDesc1() }) else {
				continue;
			};
			let length = desc
				.Description
				.iter()
				.position(|&unit| unit == 0)
				.unwrap_or(desc.Description.len());
			if String::from_utf16_lossy(&desc.Description[..length]) == gpu {
				return Ok(adapter.cast().ok());
			}
		}
		Err(Self::NAMED_GPU_UNAVAILABLE)
	}

	/// Fills one D3D12 feature-support structure, or returns `None` when the runtime rejects the query.
	pub(crate) fn feature_support<T>(device: &ID3D12Device10, feature: d3d12::D3D12_FEATURE, mut data: T) -> Option<T> {
		// SAFETY: `data` is a live structure of the size that this feature query writes.
		unsafe { device.CheckFeatureSupport(feature, (&mut data as *mut T).cast(), std::mem::size_of::<T>() as u32) }.ok()?;
		Some(data)
	}

	/// Reports whether the device was created with the ray tracing feature and its GPU supports DXR tier 1.1.
	fn device_supports_ray_tracing(device: &ID3D12Device10, settings: Features) -> bool {
		settings.ray_tracing
			&& Self::feature_support(
				device,
				d3d12::D3D12_FEATURE_D3D12_OPTIONS5,
				d3d12::D3D12_FEATURE_DATA_D3D12_OPTIONS5::default(),
			)
			.is_some_and(|data| data.RaytracingTier.0 >= d3d12::D3D12_RAYTRACING_TIER_1_1.0)
	}

	/// Reports how render passes read a shading-rate attachment when variable rate shading tier 2 is enabled.
	fn device_shading_rate_support(device: &ID3D12Device10, settings: Features) -> Option<crate::ShadingRateSupport> {
		if !settings.variable_rate_shading {
			return None;
		}
		let options = Self::feature_support(
			device,
			d3d12::D3D12_FEATURE_D3D12_OPTIONS6,
			d3d12::D3D12_FEATURE_DATA_D3D12_OPTIONS6::default(),
		)?;
		let tile_size = options.ShadingRateImageTileSize;
		if options.VariableShadingRateTier.0 < d3d12::D3D12_VARIABLE_SHADING_RATE_TIER_2.0 || !matches!(tile_size, 8 | 16) {
			return None;
		}
		let coarsest_rate = if options.AdditionalShadingRatesSupported.as_bool() {
			d3d12::D3D12_SHADING_RATE_4X4.0 as u8
		} else {
			d3d12::D3D12_SHADING_RATE_2X2.0 as u8
		};
		Some(crate::ShadingRateSupport {
			tile_size,
			coarsest_rate,
		})
	}

	/// Queries the immutable resource heap tier once per device.
	fn query_resource_heap_tier(device: &ID3D12Device10) -> D3D12_RESOURCE_HEAP_TIER {
		Self::feature_support(
			device,
			D3D12_FEATURE_D3D12_OPTIONS,
			D3D12_FEATURE_DATA_D3D12_OPTIONS::default(),
		)
		.map_or(D3D12_RESOURCE_HEAP_TIER_1, |options| options.ResourceHeapTier)
	}

	/// Checks the shader, synchronization, root-signature, and atomic capabilities required by the DX12 backend.
	fn require_modern_dx12_capabilities(device: &ID3D12Device10) -> Result<(), &'static str> {
		let shader_model = D3D12_FEATURE_DATA_SHADER_MODEL {
			HighestShaderModel: d3d12::D3D_SHADER_MODEL_6_9,
		};
		if !Self::feature_support(device, D3D12_FEATURE_SHADER_MODEL, shader_model)
			.is_some_and(|data| data.HighestShaderModel.0 >= d3d12::D3D_SHADER_MODEL_6_9.0)
		{
			return Err(Self::SHADER_MODEL_6_9_UNAVAILABLE);
		}
		if !Self::feature_support(
			device,
			D3D12_FEATURE_D3D12_OPTIONS12,
			D3D12_FEATURE_DATA_D3D12_OPTIONS12::default(),
		)
		.is_some_and(|data| data.EnhancedBarriersSupported.as_bool())
		{
			return Err(Self::ENHANCED_BARRIERS_UNAVAILABLE);
		}
		let root_signature = d3d12::D3D12_FEATURE_DATA_ROOT_SIGNATURE {
			HighestVersion: d3d12::D3D_ROOT_SIGNATURE_VERSION_1_2,
		};
		if !Self::feature_support(device, d3d12::D3D12_FEATURE_ROOT_SIGNATURE, root_signature)
			.is_some_and(|data| data.HighestVersion.0 >= d3d12::D3D_ROOT_SIGNATURE_VERSION_1_2.0)
		{
			return Err(Self::ROOT_SIGNATURE_1_2_UNAVAILABLE);
		}
		if !Self::feature_support(
			device,
			D3D12_FEATURE_D3D12_OPTIONS4,
			D3D12_FEATURE_DATA_D3D12_OPTIONS4::default(),
		)
		.is_some_and(|data| data.Native16BitShaderOpsSupported.as_bool())
		{
			return Err(Self::NATIVE_16_BIT_SHADER_OPS_UNAVAILABLE);
		}
		if !Self::feature_support(
			device,
			d3d12::D3D12_FEATURE_D3D12_OPTIONS9,
			d3d12::D3D12_FEATURE_DATA_D3D12_OPTIONS9::default(),
		)
		.is_some_and(|data| {
			data.AtomicInt64OnTypedResourceSupported.as_bool() && data.AtomicInt64OnGroupSharedSupported.as_bool()
		}) {
			return Err(Self::TYPED_AND_GROUP_SHARED_INT64_ATOMICS_UNAVAILABLE);
		}
		if !Self::feature_support(
			device,
			d3d12::D3D12_FEATURE_D3D12_OPTIONS11,
			d3d12::D3D12_FEATURE_DATA_D3D12_OPTIONS11::default(),
		)
		.is_some_and(|data| data.AtomicInt64OnDescriptorHeapResourceSupported.as_bool())
		{
			return Err(Self::DESCRIPTOR_HEAP_INT64_ATOMICS_UNAVAILABLE);
		}
		if !Self::feature_support(
			device,
			d3d12::D3D12_FEATURE_D3D12_OPTIONS13,
			d3d12::D3D12_FEATURE_DATA_D3D12_OPTIONS13::default(),
		)
		.is_some_and(|data| data.UnrestrictedBufferTextureCopyPitchSupported.as_bool())
		{
			return Err(Self::UNRESTRICTED_COPY_PITCH_UNAVAILABLE);
		}
		Ok(())
	}
}

impl crate::device::Device for Device {
	type Context = super::Context;
	type Allocator = std::alloc::Global;
	type RasterPipeline = RasterPipeline;
	type ComputePipeline = ComputePipeline;
	type RayTracingPipeline = RayTracingPipeline;

	fn allocator(&self) -> &Self::Allocator {
		&std::alloc::Global
	}

	fn has_errors(&self) -> bool {
		self.factory.has_errors()
	}

	fn create_context(&self) -> Result<Self::Context, &'static str> {
		Ok(super::Context::from_device(self))
	}

	fn create_shader(
		&mut self,
		name: Option<&str>,
		shader_source_type: Sources,
		stage: ShaderTypes,
		descriptor_sets: impl IntoIterator<Item = crate::resources::shader::ShaderDescriptorSet>,
	) -> Result<ShaderHandle, ()> {
		self.factory.create_shader(name, shader_source_type, stage, descriptor_sets)
	}

	fn create_raster_pipeline(&mut self, builder: pipelines::raster::Builder) -> Self::RasterPipeline {
		RasterPipeline(self.factory.compile_raster_pipeline(builder))
	}

	fn create_screen_pipeline(&mut self, builder: pipelines::screen::Builder) -> Self::RasterPipeline {
		RasterPipeline(self.factory.compile_screen_pipeline(builder))
	}

	fn create_compute_pipeline(&mut self, builder: pipelines::compute::Builder) -> Self::ComputePipeline {
		ComputePipeline(self.factory.compile_compute_pipeline(builder))
	}

	fn create_ray_tracing_pipeline(&mut self, builder: pipelines::ray_tracing::Builder) -> Self::RayTracingPipeline {
		RayTracingPipeline(self.factory.compile_ray_tracing_pipeline(builder))
	}
}
