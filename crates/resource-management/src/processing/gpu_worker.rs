//! Run thread-confined GHI compute processors for offline asset processing.
//!
//! The environment-map generator ([`crate::processing::ibl::IBLGenerator`]) uses [`GpuWorker`] directly, and the
//! material mip generator ([`crate::resources::image::mips::gpu::MaterialMipGenerator`]) shares the compute context
//! and kernel setup helpers below.

use std::{
	any::Any,
	fmt,
	sync::mpsc,
	thread::JoinHandle,
};

use ghi::{context::ContextCreate, device::Device as _};
use utils::r#async::oneshot;

/// The slot every offline kernel samples its source image from.
pub(crate) const SOURCE_SLOT: ghi::ResourceSlot = ghi::ResourceSlot::new(0);

/// The slot every offline kernel writes its output image or buffer to.
pub(crate) const OUTPUT_SLOT: ghi::ResourceSlot = ghi::ResourceSlot::new(1);

/// The `GpuProcessor` trait lets a thread-confined GHI processor serve requests on one [`GpuWorker`].
///
/// Implement it on the type that owns a compute context. The worker calls [`Self::process`] from the thread the
/// processor was created on, so the context never crosses threads. Create the worker with [`GpuWorker::spawn`].
pub(crate) trait GpuProcessor {
	/// The parameters of one request, next to its input bytes.
	type Request: Send + 'static;
	/// The value a request resolves to, including any bytes it produced.
	type Result: Send + 'static;

	/// Processes one request and returns its result once the GPU finished it.
	fn process(&mut self, request: Self::Request, input: Vec<u8>) -> Self::Result;
}

/// The `WorkerThread` struct owns a worker thread and its request sender, joining the thread cleanly when dropped.
pub(crate) struct WorkerThread<S> {
	/// `None` once the worker was asked to shut down.
	sender: Option<S>,
	worker: Option<JoinHandle<()>>,
}

impl<S> WorkerThread<S> {
	/// Spawns a thread named `name`, runs `initialize` on it, waits for the startup handshake, and then runs `serve`.
	pub(crate) fn spawn<P, E: From<GpuWorkerError> + Send + 'static>(
		name: &str,
		sender: S,
		initialize: impl FnOnce() -> Result<P, E> + Send + 'static,
		serve: impl FnOnce(P) + Send + 'static,
	) -> Result<Self, E> {
		let (startup, startup_receiver) = mpsc::sync_channel(1);
		let worker = std::thread::Builder::new()
			.name(name.to_string())
			.spawn(move || match initialize() {
				Ok(processor) => {
					let _ = startup.send(Ok(()));
					serve(processor);
				}
				Err(error) => {
					let _ = startup.send(Err(error));
				}
			})
			.map_err(|error| GpuWorkerError::ThreadCreation(error.to_string()))?;

		// A worker that stops before it reports is as unavailable as one whose factory failed.
		match startup_receiver
			.recv()
			.unwrap_or_else(|_| Err(GpuWorkerError::Unavailable.into()))
		{
			Ok(()) => Ok(Self {
				sender: Some(sender),
				worker: Some(worker),
			}),
			Err(error) => {
				let _ = worker.join();
				Err(error)
			}
		}
	}

	/// Returns the sender handle for submitting work to this thread.
	pub(crate) fn sender(&self) -> &S {
		self.sender
			.as_ref()
			.expect("WorkerThread::sender is only called before Drop")
	}

	/// Creates a handle with no running thread, for tests simulating an unavailable worker.
	#[cfg(test)]
	pub(crate) fn unavailable(sender: S) -> Self {
		Self {
			sender: Some(sender),
			worker: None,
		}
	}
}

impl<S> Drop for WorkerThread<S> {
	fn drop(&mut self) {
		// Closing the channel asks the worker to finish the requests already queued and stop.
		drop(self.sender.take());
		if let Some(worker) = self.worker.take() {
			let _ = worker.join();
		}
	}
}

/// The `LazyWorker` struct manages a thread-confined GPU worker that may be initialized eagerly, lazily on first use,
/// or permanently marked unavailable.
pub(crate) struct LazyWorker<T, U = ()> {
	state: utils::sync::Mutex<LazyWorkerState<T, U>>,
}

enum LazyWorkerState<T, U> {
	Uninitialized,
	Ready(T),
	Unavailable(U),
}

impl<T, U> LazyWorker<T, U> {
	/// Creates a worker that defers initialization until the first call to [`Self::with_or_init`].
	pub(crate) fn lazy() -> Self {
		Self {
			state: utils::sync::Mutex::new(LazyWorkerState::Uninitialized),
		}
	}

	/// Creates a worker that is already initialized.
	pub(crate) fn ready(worker: T) -> Self {
		Self {
			state: utils::sync::Mutex::new(LazyWorkerState::Ready(worker)),
		}
	}

	/// Creates a worker that is permanently unavailable.
	pub(crate) fn unavailable(reason: U) -> Self {
		Self {
			state: utils::sync::Mutex::new(LazyWorkerState::Unavailable(reason)),
		}
	}

	/// Returns a value derived from the active worker, initializing it on first call if needed.
	///
	/// If `initialize` fails, `on_unavailable` converts the error into the stored unavailable state and returns it.
	/// Subsequent calls while unavailable invoke `when_unavailable` with the stored state.
	pub(crate) fn with_or_init<R, E>(
		&self,
		initialize: impl FnOnce() -> Result<T, E>,
		on_unavailable: impl FnOnce(E) -> (U, E),
		when_unavailable: impl FnOnce(&U) -> E,
		project: impl FnOnce(&T) -> R,
	) -> Result<R, E> {
		let mut state = self.state.lock();
		if matches!(*state, LazyWorkerState::Uninitialized) {
			match initialize() {
				Ok(worker) => *state = LazyWorkerState::Ready(worker),
				Err(error) => {
					let (reason, error) = on_unavailable(error);
					*state = LazyWorkerState::Unavailable(reason);
					return Err(error);
				}
			}
		}
		match &*state {
			LazyWorkerState::Ready(worker) => Ok(project(worker)),
			LazyWorkerState::Unavailable(reason) => Err(when_unavailable(reason)),
			LazyWorkerState::Uninitialized => unreachable!("The state was initialized above."),
		}
	}
}

/// The `GpuWorker` struct lets asset handlers on the shared worker pool use a GHI processor that must stay on one thread.
///
/// Spawn it with the processor factory, clone a [`GpuWorkerSender`] with [`Self::sender`], and await
/// [`GpuWorkerSender::submit`]. A bounded channel applies backpressure without holding a mutex across awaits.
pub(crate) struct GpuWorker<P: GpuProcessor> {
	thread: WorkerThread<flume::Sender<Request<P>>>,
}

/// The `GpuWorkerSender` struct submits requests to a [`GpuWorker`] without borrowing the worker across awaits.
pub(crate) struct GpuWorkerSender<P: GpuProcessor> {
	sender: flume::Sender<Request<P>>,
}

impl<P: GpuProcessor> Clone for GpuWorkerSender<P> {
	fn clone(&self) -> Self {
		Self {
			sender: self.sender.clone(),
		}
	}
}

impl<P: GpuProcessor> GpuWorkerSender<P> {
	/// Queues one request and awaits its result from the worker.
	///
	/// Reports cancellation when the worker stopped before serving the request.
	pub(crate) async fn submit(&self, parameters: P::Request, input: Vec<u8>) -> Result<P::Result, oneshot::Canceled> {
		let (reply, receiver) = oneshot::channel();
		self.sender
			.send_async((parameters, input, reply))
			.await
			.map_err(|_| oneshot::Canceled)?;
		receiver.await
	}
}

/// The `GpuWorkerError` enum reports why the shared GPU worker could not set up a processor or serve a request.
///
/// GPU processor errors, such as the environment-map and mip errors, wrap it. Return it from a processor factory to
/// report your own instance, device, or context failure.
#[derive(Debug)]
pub enum GpuWorkerError {
	Instance(&'static str),
	Device(&'static str),
	Context(&'static str),
	ShaderCompilation(String),
	ShaderCreation,
	ThreadCreation(String),
	/// The worker stopped before it started or answered a request.
	Unavailable,
}

impl GpuWorkerError {
	/// Writes the error for the GPU `subsystem`, such as "mip" or "environment-map".
	pub(crate) fn describe(&self, subsystem: &str, formatter: &mut fmt::Formatter<'_>) -> fmt::Result {
		match self {
			Self::Instance(error) => write!(
				formatter,
				"GPU {subsystem} instance creation failed. The most likely cause is that no supported graphics backend is available. Error: {error}"
			),
			Self::Device(error) => write!(
				formatter,
				"GPU {subsystem} device creation failed. The most likely cause is that no device supports compute and transfer work. Error: {error}"
			),
			Self::Context(error) => write!(
				formatter,
				"GPU {subsystem} context creation failed. The most likely cause is that the selected device could not create an auxiliary context. Error: {error}"
			),
			Self::ShaderCompilation(error) => write!(
				formatter,
				"GPU {subsystem} shader compilation failed. The most likely cause is unsupported native shader syntax. Error: {error}"
			),
			Self::ShaderCreation => write!(
				formatter,
				"GPU {subsystem} shader creation failed. The most likely cause is the selected backend rejected the compute shader."
			),
			Self::ThreadCreation(error) => write!(
				formatter,
				"GPU {subsystem} worker creation failed. The most likely cause is that the process cannot create another thread. Error: {error}"
			),
			Self::Unavailable => write!(
				formatter,
				"GPU {subsystem} worker is unavailable. The most likely cause is that GPU initialization or command execution terminated the worker."
			),
		}
	}
}

impl<P: GpuProcessor + 'static> GpuWorker<P> {
	/// Runs `initialize` on a new thread named `name` and returns once the processor it creates is ready.
	///
	/// Create every thread-affine GHI device and context inside `initialize`. The processor stays on the worker for its
	/// whole lifetime and serves every request through [`GpuProcessor`].
	pub(crate) fn spawn<E: From<GpuWorkerError> + Send + 'static>(
		name: &str,
		initialize: impl FnOnce() -> Result<P, E> + Send + 'static,
	) -> Result<Self, E> {
		// One request running on the GPU plus one queued so the next input is ready without unbounded buffering.
		let (sender, receiver) = flume::bounded(2);
		let thread = WorkerThread::spawn(name, sender, initialize, move |processor| serve(processor, receiver))?;
		Ok(Self { thread })
	}

	/// Returns a cloneable sender handle for submitting requests to this worker.
	pub(crate) fn sender(&self) -> GpuWorkerSender<P> {
		GpuWorkerSender {
			sender: self.thread.sender().clone(),
		}
	}

	/// Creates a worker whose thread already stopped, so every request reports it as unavailable.
	#[cfg(test)]
	pub(crate) fn unavailable() -> Self {
		let (sender, _) = flume::bounded(1);
		Self {
			thread: WorkerThread::unavailable(sender),
		}
	}
}

/// Carries one request's parameters, input bytes, and reply channel to the worker.
type Request<P> = (
	<P as GpuProcessor>::Request,
	Vec<u8>,
	oneshot::Sender<<P as GpuProcessor>::Result>,
);

/// Serves requests on the worker thread in arrival order until the channel closes.
fn serve<P: GpuProcessor>(mut processor: P, receiver: flume::Receiver<Request<P>>) {
	while let Ok((parameters, input, reply)) = receiver.recv() {
		let result = processor.process(parameters, input);
		let _ = reply.send(result);
	}
}

/// The `OwnedContext` struct keeps a GHI context and the native state it depends on together for a processor's lifetime.
///
/// Processors store it whole. Its field order drops the context before its owner on every path, and `dyn Any` keeps
/// the thread-confined processor that holds it non-`Send`.
pub(crate) struct OwnedContext {
	pub(crate) context: ghi::implementation::Context,
	pub(crate) owner: Box<dyn Any>,
}

/// Creates a self-contained device and context for offline asset processing, whose one queue runs `workloads`.
///
/// Compute processors, such as the mip and environment-map generators, ask for compute and transfer work. A processor
/// that also draws, such as the thumbnail renderer, adds raster work. Returns the context, with the device and
/// instance that keep it alive, and its queue.
pub(crate) fn create_context(workloads: ghi::WorkloadTypes) -> Result<(OwnedContext, ghi::QueueHandle), GpuWorkerError> {
	let features = ghi::device::Features::new().mesh_shading(false);
	let mut instance = ghi::implementation::Instance::new(features).map_err(GpuWorkerError::Instance)?;
	let mut queue = None;
	let device = instance
		.create_device(features, &mut [(ghi::QueueSelection::new(workloads), &mut queue)])
		.map_err(GpuWorkerError::Device)?;
	let context = device.create_context().map_err(GpuWorkerError::Context)?;
	let queue = queue.expect("GHI device creation must populate the requested queue handle.");

	let owner = Box::new((device, instance));
	Ok((OwnedContext { context, owner }, queue))
}

/// The `ComputeKernel` struct holds a bake kernel's pipeline with the layout of the one descriptor set it reads, so
/// a processor can create that set for each texture it processes.
///
/// Next, create a set with `create_descriptor_set(.., &kernel.layout)` and bind it after `kernel.pipeline`.
#[derive(Clone)]
pub(crate) struct ComputeKernel {
	pub(crate) pipeline: ghi::PipelineHandle,
	pub(crate) layout: ghi::DescriptorSetLayout,
}

/// Compiles one native compute kernel that samples [`SOURCE_SLOT`] and writes the storage image at [`OUTPUT_SLOT`], and
/// builds its pipeline.
///
/// `label` names the shader and pipeline in tools, and `push_constant_size` is the size of the kernel's push constants.
pub(crate) fn create_compute_kernel(
	context: &mut ghi::implementation::Context,
	label: &'static str,
	source: ghi::resources::shader::ShaderSource<'_>,
	push_constant_size: usize,
) -> Result<ComputeKernel, GpuWorkerError> {
	let compiled = ghi::resources::shader::compile(label, source).map_err(GpuWorkerError::ShaderCompilation)?;
	let resources = [
		ghi::ShaderResourceDescriptor::single(
			SOURCE_SLOT,
			ghi::ResourceKind::CombinedImageSampler,
			ghi::AccessPolicies::READ,
		),
		ghi::ShaderResourceDescriptor::single(OUTPUT_SLOT, ghi::ResourceKind::StorageImage, ghi::AccessPolicies::WRITE),
	];
	build_compute_pipeline(context, label, &compiled, resources, push_constant_size)
}

/// Compiles a BESL compute kernel for the active graphics backend and builds its pipeline.
///
/// `resources` must describe every binding the kernel declares, and `workgroup` is the local size the kernel is
/// compiled with, which dispatches must use too.
pub(crate) fn create_besl_compute_kernel(
	context: &mut ghi::implementation::Context,
	label: &'static str,
	source: &str,
	workgroup: utils::Extent,
	resources: impl IntoIterator<Item = ghi::ShaderResourceDescriptor>,
	push_constant_size: usize,
) -> Result<ComputeKernel, GpuWorkerError> {
	// The kernel is compiled once, so this compile owns the built-ins it links against.
	let builtins = besl::Builtins::new();
	let mut program = besl::compile_to_besl(source, besl::Program::new(&builtins)).map_err(|error| {
		GpuWorkerError::ShaderCompilation(format!(
			"BESL kernel '{label}' failed to parse or link. The most likely cause is invalid kernel source. Error: {error:?}"
		))
	})?;
	let settings = crate::shader::ShaderGenerationSettings::compute(workgroup).name(label.to_string());
	let compiled = native_kernel_source(label, &settings, &mut program).map_err(GpuWorkerError::ShaderCompilation)?;
	build_compute_pipeline(context, label, &compiled, resources, push_constant_size)
}

/// Lowers a linked BESL kernel with the platform shader generator into the source the active GHI backend takes.
///
/// Linux compiles the GLSL to SPIR-V here, with a shaderc compiler of its own, since a kernel is compiled once per
/// processor. The Metal and DX12 backends compile their source text when the shader is created.
fn native_kernel_source(
	label: &str,
	settings: &crate::shader::ShaderGenerationSettings,
	program: &mut besl::Program,
) -> Result<ghi::resources::shader::CompiledShaderSource, String> {
	use crate::shader::besl::backends::platform::{PlatformShaderCompiler, PlatformShaderLanguage};

	let mut compiler = PlatformShaderCompiler::new();
	let language = PlatformShaderLanguage::current_platform();
	// SPIR-V kernels have always reflected their bindings, which rejects overlapping slots. Metal and DX12 kernels
	// never did, so they take their source text alone.
	let source = if language.is_glsl() {
		compiler.lower(settings, program).map(|lowered| lowered.source)
	} else {
		compiler.lower_source(settings, program)
	}
	.map_err(|error| format!("BESL kernel '{label}' could not be lowered for this platform. {error}"))?;
	let entry_point = language.entry_point().to_string();
	Ok(match language {
		#[cfg(target_os = "linux")]
		PlatformShaderLanguage::Glsl => ghi::resources::shader::CompiledShaderSource::SPIRV(
			crate::shader::besl::backends::spirv::SpirvCompiler::new()
				.compile(&source, &settings.name)?
				.into_vec(),
		),
		// Lowering already reported platforms without a GLSL compiler.
		#[cfg(not(target_os = "linux"))]
		PlatformShaderLanguage::Glsl => unreachable!("GLSL kernels are only lowered on Linux"),
		PlatformShaderLanguage::Hlsl => ghi::resources::shader::CompiledShaderSource::HLSL { source, entry_point },
		PlatformShaderLanguage::Msl => ghi::resources::shader::CompiledShaderSource::MTL { source, entry_point },
	})
}

/// Creates the shader and compute pipeline for compiled kernel source, whose `resources` form the one descriptor set
/// the kernel reads.
fn build_compute_pipeline(
	context: &mut ghi::implementation::Context,
	label: &'static str,
	compiled: &ghi::resources::shader::CompiledShaderSource,
	resources: impl IntoIterator<Item = ghi::ShaderResourceDescriptor>,
	push_constant_size: usize,
) -> Result<ComputeKernel, GpuWorkerError> {
	let layout = ghi::DescriptorSetLayout::new(label, resources);
	let shader = context
		.create_shader(
			Some(label),
			compiled.as_source(),
			ghi::ShaderTypes::Compute,
			[ghi::ShaderDescriptorSet::new(layout.clone())],
		)
		.map_err(|_| GpuWorkerError::ShaderCreation)?;
	let push_constant_ranges = [ghi::resources::pipelines::PushConstantRange::new(0, push_constant_size as u32)];

	// Named through `ContextCreate`: on DX12 the context also implements `Device`, which has a method of the same name.
	let pipeline = ContextCreate::create_compute_pipeline(
		context,
		ghi::resources::pipelines::compute::Builder::new(
			&push_constant_ranges,
			ghi::ShaderParameter::new(&shader, ghi::ShaderTypes::Compute),
		)
		.name(label),
	);
	Ok(ComputeKernel { pipeline, layout })
}

#[cfg(test)]
mod tests {
	use super::*;

	struct FakeProcessor;

	impl GpuProcessor for FakeProcessor {
		type Request = u8;
		type Result = (u8, usize);

		fn process(&mut self, request: u8, input: Vec<u8>) -> (u8, usize) {
			(request, input.len())
		}
	}

	#[crate::r#async::test]
	async fn serves_concurrent_requests_and_reports_unavailable_worker() {
		let worker = GpuWorker::spawn("Fake GPU Worker", || Ok::<_, GpuWorkerError>(FakeProcessor))
			.expect("the fake worker should start");
		let sender = worker.sender();

		let results = utils::r#async::join_all((0..6_u8).map(|request| sender.submit(request, vec![0; request as usize])))
			.await
			.into_iter()
			.map(|reply| reply.expect("the worker should serve every request"))
			.collect::<Vec<_>>();
		assert_eq!(results, [(0, 0), (1, 1), (2, 2), (3, 3), (4, 4), (5, 5)]);

		let stopped = GpuWorker::<FakeProcessor>::unavailable();
		assert!(stopped.sender().submit(1, vec![0]).await.is_err());
	}
}
