//! The GHI device that the rendering and loading timelines both come from.

use ghi::Device as _;
use resource_management::parameters::Parameters;

/// The `GraphicsDevice` struct is the shared root of the rendering and loading timelines.
///
/// Rendering and loading each own a context of this device and submit on a queue of their own: the renderer on
/// the graphics queue and the `Loader` on the copy queue. Neither timeline
/// waits on the other. Loaded resources reach the renderer only through the loader's notifications. Keep this
/// value alive until both contexts have been dropped. The [loading timeline design](/docs/develop/rendering/loading)
/// explains why the timelines stay independent.
///
/// Next, create the renderer with `Renderer::new` and the loader with
/// `Loader::new`.
pub struct GraphicsDevice {
	/// Declared before the instance so the device drops first.
	device: ghi::implementation::Device,
	_instance: ghi::implementation::Instance,
	graphics_queue: ghi::QueueHandle,
	compute_queue: ghi::QueueHandle,
	copy_queue: ghi::QueueHandle,
}

impl GraphicsDevice {
	/// Creates the device, its graphics queue, and its copy queue from application parameters.
	///
	/// # Parameters
	/// Read from `parameters`, the `render` subtree of the application's:
	/// - `debug`: Enables validation layers for debugging. Defaults to true on debug builds.
	/// - `debug.dump`: Enables API dump for debugging. Defaults to false.
	/// - `debug.extended`: Enables extended validation for debugging. Defaults to false.
	/// - `debug.labels`: Enables graphics API object labels and command debug groups. Defaults to `debug`.
	/// - `ghi.features.counters`: Makes GPU timing counters write timestamps, which the renderer's frame and pass
	///   metrics read. Defaults to true on debug builds and false on release builds.
	/// - `ghi.features.mesh-shading`: Enables mesh shading features on the device. Defaults to true.
	/// - `ghi.features.ray-tracing`: Requests ray tracing from the device, which surfel GI and probe GI need. Defaults
	///   to `traces_rays`, whether the project builds in a technique that traces rays, as
	///   `VisibilityFeatures::traces_rays` reports.
	/// - `pipeline-cache.path`: When set, the application owns the compiled pipeline cache instead of the GPU
	///   driver. The `Renderer` reads and writes the file. Defaults to none.
	/// - `display-link`: Makes each tick learn when its frame will be shown on Vulkan, through presentation timings.
	///   Metal ignores it, since it paces every window by a display link and always reports that time. Defaults to
	///   false.
	/// - `ghi.features.xr`: Creates the device through the XR runtime, so an
	///   [`XrDisplay`](crate::rendering::XrDisplay) can open. Defaults to false. See [XR](/docs/reference/xr).
	pub fn new(parameters: impl Parameters, traces_rays: bool) -> Self {
		Self::try_new(parameters, traces_rays).unwrap_or_else(|error| panic!("{error}"))
	}

	/// Creates the device like [`Self::new`], or returns why the system's GPU can't provide it.
	///
	/// Tools that create a device of their own, such as the lightmap bake, report the error instead of stopping.
	pub fn try_new(parameters: impl Parameters, traces_rays: bool) -> Result<Self, String> {
		let flag = |name: &str, default: bool| {
			parameters
				.get_parameter(name)
				.map_or(default, |parameter| parameter.as_bool_simple())
		};
		let mut validation = flag("debug", cfg!(debug_assertions));

		let ray_tracing = flag("ghi.features.ray-tracing", traces_rays);
		let mut features = ghi::device::Features::new()
			.validation(validation)
			.api_dump(flag("debug.dump", false))
			.gpu_validation(flag("debug.extended", false))
			.debug_labels(flag("debug.labels", validation))
			.debug_log_function(log_graphics_error)
			.geometry_shader(false)
			.counters(flag("ghi.features.counters", cfg!(debug_assertions)))
			.mesh_shading(flag("ghi.features.mesh-shading", true))
			// A project that builds in no ray-traced technique doesn't ask the device for ray tracing.
			.ray_tracing(ray_tracing)
			.pipeline_cache(parameters.get_parameter("pipeline-cache.path").is_some())
			.display_link(flag("display-link", false))
			.xr(flag("ghi.features.xr", false));

		let mut instance = match ghi::implementation::Instance::new(features) {
			Ok(instance) => instance,
			Err(error) if validation => {
				log::warn!(
					"Renderer validation was requested but could not be enabled: {error} Falling back to renderer validation disabled. The most likely cause is missing or unsupported platform graphics tooling. See {}.",
					crate::online_docs_url("use/setup/environment")
				);
				validation = false;
				features = features
					.validation(false)
					.gpu_validation(false)
					.api_dump(false)
					.debug_labels(false);
				ghi::implementation::Instance::new(features).map_err(|error| instance_error(&error))?
			}
			Err(error) => return Err(instance_error(&error)),
		};

		let mut graphics_queue = None;
		let mut compute_queue = None;
		let mut copy_queue = None;
		let compute_workloads = if ray_tracing {
			ghi::types::WorkloadTypes::COMPUTE | ghi::types::WorkloadTypes::RAY_TRACING
		} else {
			ghi::types::WorkloadTypes::COMPUTE
		};
		let mut create_queues = |features| {
			graphics_queue = None;
			compute_queue = None;
			copy_queue = None;
			instance.create_device(
				features,
				&mut [
					(
						ghi::QueueSelection::new(ghi::types::WorkloadTypes::RASTER),
						&mut graphics_queue,
					),
					(ghi::QueueSelection::new(compute_workloads), &mut compute_queue),
					(ghi::QueueSelection::new(ghi::types::WorkloadTypes::TRANSFER), &mut copy_queue),
				],
			)
		};
		let device = match create_queues(features) {
			Ok(device) => device,
			Err(error) if validation => {
				log::warn!(
					"Renderer validation was requested but could not be enabled: {error} Falling back to renderer validation disabled. The most likely cause is missing or unsupported platform graphics tooling. See {}.",
					crate::online_docs_url("use/setup/environment")
				);
				features = features
					.validation(false)
					.gpu_validation(false)
					.api_dump(false)
					.debug_labels(false);
				create_queues(features).map_err(|error| {
					format!(
						"The GPU device could not be created: {error}. The most likely cause is a GPU or driver without a feature the configuration asks for, such as ray tracing. Turn the feature off, or run on a GPU that has it."
					)
				})?
			}
			Err(error) => {
				return Err(format!(
					"The GPU device could not be created: {error}. The most likely cause is a GPU or driver without a feature the configuration asks for, such as ray tracing. Turn the feature off, or run on a GPU that has it."
				));
			}
		};

		Ok(Self {
			device,
			_instance: instance,
			graphics_queue: graphics_queue.expect("Device creation fills every requested queue."),
			compute_queue: compute_queue.expect("Device creation fills every requested queue."),
			copy_queue: copy_queue.expect("Device creation fills every requested queue."),
		})
	}

	/// Creates a context on this device for a timeline of its own.
	///
	/// Each timeline owns one context and submits only on its own queue. Resources move between the contexts of one
	/// device with [`export_image`](ghi::implementation::Context::export_image) and
	/// [`share_buffer`](ghi::implementation::Context::share_buffer).
	pub fn create_context(&self) -> ghi::implementation::Context {
		self.device.create_context().expect(
			"Failed to create a GHI context. The most likely cause is that the graphics device was lost or ran out of memory.",
		)
	}

	/// Creates a queue that reads GPU-encoded files straight into this device's resources, for
	/// [`Loader::new`](crate::rendering::resources::loading::Loader::new).
	///
	/// Returns `None` where the platform has no native I/O, so textures load through staging there. A process can
	/// hold few of these: on Metal each one starts I/O threads that the process never gets back, so create one for the
	/// life of whatever owns the device, and lend it to each loader in turn.
	pub fn create_io_queue(&self, queue_type: ghi::io::ResourceIoQueueType) -> Option<ghi::implementation::ResourceIoQueue> {
		use ghi::io::ResourceIoContext as _;
		// The queue loads into any context of the device, so the context that creates it needn't outlive it.
		let mut context = self.create_context();
		context
			.create_resource_io_queue(ghi::io::ResourceIoQueueDescriptor::new().name("Loader I/O").queue_type(queue_type))
			.inspect_err(|error| {
				log::warn!(
					"Native texture I/O is unavailable, so GPU-encoded textures won't load. The most likely cause is that this platform's storage runtime is missing. {error}"
				);
			})
			.ok()
	}

	/// Returns the queue the renderer records and presents frames on.
	#[must_use]
	pub fn graphics_queue(&self) -> ghi::QueueHandle {
		self.graphics_queue
	}

	/// Returns the asynchronous compute queue the renderer overlaps compute and ray-tracing work on.
	#[must_use]
	pub fn compute_queue(&self) -> ghi::QueueHandle {
		self.compute_queue
	}

	/// Returns the queue the loader submits its upload batches on.
	#[must_use]
	pub fn copy_queue(&self) -> ghi::QueueHandle {
		self.copy_queue
	}
}

/// Logs a graphics API error with the backtrace frames that belong to this workspace.
fn log_graphics_error(message: &str) {
	let backtrace = std::backtrace::Backtrace::force_capture().to_string();
	let manifest_dir = env!("CARGO_MANIFEST_DIR");
	let workspace_root = manifest_dir
		.rsplit_once("/crates/")
		.map(|(root, _)| root)
		.unwrap_or(manifest_dir);

	let mut filtered = String::new();
	for line in backtrace.lines() {
		if line.contains(workspace_root) {
			filtered.push_str(line);
			filtered.push('\n');
		}
	}

	if filtered.trim().is_empty() {
		log::error!("{}\n{}", message, backtrace);
	} else {
		log::error!("{}\n{}", message, filtered.trim_end());
	}
}

/// Describes a failure to create the GHI instance.
fn instance_error(error: &impl std::fmt::Display) -> String {
	format!(
		"The graphics instance could not be created: {error}. The most likely cause is a system without a supported GPU driver. Install the GPU's driver, then try again."
	)
}
