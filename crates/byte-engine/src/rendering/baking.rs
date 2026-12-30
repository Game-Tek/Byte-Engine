//! The GPU the process's bakes share.
//!
//! The lightmap, impostor, and proxy surface bakes each draw or trace on a GPU while the application's renderer keeps
//! its own. They share one device and one native I/O queue, owned by one worker thread for as long as anything can
//! ask for a bake, because a process can't afford a queue per bake: on Metal each queue starts I/O threads that the
//! process never gets back, and once they run out no read completes.
//!
//! Start the worker with [`spawn_bake_worker`], give its sender to each baker, run a bake on it with [`bake_on`], and
//! load what the bake draws inside [`BakeGpu::session`].

use ghi::context::Context as _;
use resource_management::parameters::Parameter;
use resource_management::resource::resource_manager::ResourceManager;

use crate::core::EntityHandle;
use crate::rendering::device::GraphicsDevice;
use crate::rendering::lighting::lightmaps::gpu::{
	BACKGROUND_LANE_COUNT, BakeLoad, LANE_COUNT, RESULT_CAPACITY, mesh_capacity,
};
use crate::rendering::pipelines::pipeline_compilation::PipelineManager;
use crate::rendering::pipelines::visibility::geometry::{GeometryBuffers, GeometryHandles};
use crate::rendering::resources::loading::{Loader, LoaderClient};
use crate::rendering::scene::renderable::mesh::MeshSource;
use crate::rendering::PipelineManagerClient;

/// The `BakeGpu` struct holds what every bake borrows from the worker in turn: the device it creates its contexts
/// on, the I/O queue it lends to its [`Loader`], and the persistent GPU state reused across sequential impostor bakes.
pub(crate) struct BakeGpu {
	pub(crate) device: GraphicsDevice,
	/// Taken for [`Loader::new`] and put back with what the thread [`Loader::run`] returns ends with. `None` where
	/// the platform has no native I/O.
	pub(crate) io_queue: Option<ghi::implementation::ResourceIoQueue>,
	/// Persistent context, loader, targets, and static pipelines reused across impostor bakes; released before any
	/// non-impostor [`Self::session`] borrows `io_queue`.
	pub(crate) impostor_cache: Option<crate::rendering::impostors::bake::ImpostorBakeCache>,
}

/// The `BakeSession` struct is what one bake draws with, set up by [`BakeGpu::session`]: a context of its own on the
/// shared device, geometry buffers sized to its meshes, and the loader and pipeline compiler that fill them.
pub(crate) struct BakeSession<'a> {
	pub(crate) device: &'a GraphicsDevice,
	pub(crate) render: ghi::implementation::Context,
	pub(crate) handles: GeometryHandles,
	/// Loads the bake's meshes, materials, and textures; pass it to
	/// [`load_scene`](crate::rendering::lighting::lightmaps::gpu::load_scene).
	pub(crate) client: LoaderClient<BakeLoad>,
	pub(crate) pipelines: PipelineManagerClient,
	pub(crate) pipeline_manager: PipelineManager,
	pub(crate) resources: EntityHandle<ResourceManager>,
}

impl BakeGpu {
	/// Runs `body` with a [`BakeSession`] whose geometry buffers hold every mesh of `meshes` at full detail at once,
	/// and blocks until it finishes. With `traces_rays`, the buffers serve acceleration structures and a GPU that
	/// can't trace fails the bake.
	///
	/// The session's loader borrows the I/O queue and this puts it back, whatever `body` returns, so every bake
	/// loads through here. Returns the most likely cause of what stopped the bake.
	pub(crate) fn session<'m, T>(
		&mut self,
		resources: ResourceManager,
		meshes: impl IntoIterator<Item = &'m MeshSource>,
		traces_rays: bool,
		body: impl AsyncFnOnce(BakeSession<'_>) -> Result<T, String>,
	) -> Result<T, String> {
		let device = &self.device;
		if let Some(cache) = self.impostor_cache.take() {
			self.io_queue = cache.shutdown();
		}
		let mut render = device.create_context();
		if traces_rays && !render.supports_ray_tracing() {
			return Err("that the GPU can't trace rays".to_string());
		}
		let runtime = compio::runtime::Runtime::new()
			.map_err(|error| format!("that the bake's task runtime couldn't start: {error}"))?;
		let resources = EntityHandle::from(resources);
		let capacity = runtime.block_on(mesh_capacity(&resources, meshes))?;
		let handles = GeometryHandles::new(&mut render, capacity, traces_rays);
		let mut loader = Loader::new(device, [].as_slice(), self.io_queue.take());
		let geometry = GeometryBuffers::import(&handles, &mut render, &mut loader);
		let (client, lanes) = loader.spawn(
			BakeLoad::new(resources.clone(), geometry),
			LANE_COUNT,
			BACKGROUND_LANE_COUNT,
			RESULT_CAPACITY,
		);
		// Two compilation servers let the visibility and surface-capture pipelines compile concurrently.
		let (pipelines, pipeline_manager, servers) = PipelineManager::new(&mut render, 2);
		let batcher = loader.run(&runtime);
		for lane in lanes {
			runtime.spawn(lane.run()).detach();
		}
		for server in servers {
			// Nothing recompiles a bake's pipelines, so each compilation waits for current shaders.
			runtime.spawn(server.run(resources.clone(), None)).detach();
		}

		let result = runtime.block_on(body(BakeSession {
			device,
			render,
			handles,
			client,
			pipelines,
			pipeline_manager,
			resources,
		}));
		// Dropping the runtime drops the lanes, which stops the batcher, which ends with the queue.
		drop(runtime);
		self.io_queue = batcher.join().ok().flatten();
		result
	}
}

/// One bake for the worker to run, given the GPU or the reason the worker has none.
pub(crate) type BakeJob = Box<dyn FnOnce(Result<&mut BakeGpu, &str>) + Send>;

/// Starts the thread that owns the bakes' GPU and returns the sender bakes arrive through. The thread creates the
/// device with the first bake, runs bakes one at a time, and stops once every sender is gone.
///
/// Next, run a bake on it with [`bake_on`].
pub(crate) fn spawn_bake_worker() -> flume::Sender<BakeJob> {
	let (sender, jobs) = flume::unbounded::<BakeJob>();
	std::thread::Builder::new()
		.name("GPU Bake Worker".to_string())
		.spawn(move || {
			// An application that never bakes never creates the device.
			let mut gpu = None;
			for job in jobs.iter() {
				let gpu = gpu.get_or_insert_with(create_gpu);
				job(gpu.as_mut().map_err(|error| error.as_str()));
			}
		})
		.expect("Failed to start the GPU bake worker thread. The most likely cause is that the process ran out of threads. Free some threads, or raise the process's thread limit.");
	sender
}

/// Creates the device with every feature a bake uses, or without ray tracing where the GPU can't provide it, so the
/// bakes that only draw still run there.
fn create_gpu() -> Result<BakeGpu, String> {
	let create = |ray_tracing: &'static str| {
		GraphicsDevice::try_new(
			[
				Parameter::new("debug", "false"),
				Parameter::new("ghi.features.ray-tracing", ray_tracing),
				Parameter::new("ghi.features.mesh-shading", "true"),
				// Nothing reads a bake's GPU timings, and each context that counts holds timestamp heaps.
				Parameter::new("ghi.features.counters", "false"),
			]
			.as_slice(),
			true,
		)
	};
	let device = create("true").or_else(|_| create("false"))?;
	// One native queue is enough for a bake's reads, and leaves the process's I/O threads to the renderer's loader.
	// DirectStorage only offers concurrent queues on Windows, so request concurrent directly there to avoid a spurious warning.
	let io_queue = if cfg!(target_os = "windows") {
		device.create_io_queue(ghi::io::ResourceIoQueueType::Concurrent)
	} else {
		device
			.create_io_queue(ghi::io::ResourceIoQueueType::Serial)
			.or_else(|| device.create_io_queue(ghi::io::ResourceIoQueueType::Concurrent))
	};
	Ok(BakeGpu {
		device,
		io_queue,
		impostor_cache: None,
	})
}

/// Runs `bake` on the worker's thread with its GPU and blocks until it answers, so call it from a thread that may
/// wait. Returns the most likely cause of what stopped the bake, worded to follow "The most likely cause is".
pub(crate) fn bake_on<T: Send + 'static>(
	worker: &flume::Sender<BakeJob>,
	bake: impl FnOnce(&mut BakeGpu) -> Result<T, String> + Send + 'static,
) -> Result<T, String> {
	const STOPPED: &str = "that the GPU bake worker stopped, which an earlier bake's panic does";
	let (answer, answered) = flume::bounded(1);
	worker
		.send(Box::new(move |gpu| {
			// The asker may have given up; then nobody reads the answer.
			let _ = answer.send(gpu.map_err(str::to_string).and_then(bake));
		}))
		.map_err(|_| STOPPED.to_string())?;
	answered.recv().map_err(|_| STOPPED.to_string())?
}
