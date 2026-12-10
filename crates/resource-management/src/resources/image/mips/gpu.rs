use std::{
	collections::VecDeque,
	error::Error,
	fmt,
	ptr::NonNull,
	sync::mpsc::{self, Receiver, RecvTimeoutError, Sender},
	thread::JoinHandle,
	time::Duration,
};

use smallvec::SmallVec;

use ghi::{
	context::{Context as _, ContextCreate as _},
	device::Device as _,
	submission::{
		command_buffer::{
			BoundComputePipelineMode as _, BoundPipelineLayoutMode as _, CommandBufferRecording as _, CommonCommandBufferMode as _,
		},
		queue::{FrameRequest, Queue as _, QueueExecution as _},
	},
};
use utils::{Extent, r#async::oneshot, sync::Mutex};

use super::{
	Coverage,
	bc5::BC5_ENCODER,
	bc7::BC7_ENCODER,
	coverage::{
		COVERAGE_HISTOGRAM_KERNEL, COVERAGE_SCALE_KERNEL, COVERAGE_WORKGROUP_SIZE, HISTOGRAM_BINS, MAX_COVERAGE_LEVELS,
	},
	encode_levels, encoded_mip_chain_size, filtering_format, mip_extents, packed_lower_levels_size, stores_filtering_texels,
};
use crate::{
	processing::gpu_worker::{
		ComputeKernel, GpuWorkerError, OUTPUT_SLOT, OwnedContext, SOURCE_SLOT, create_besl_compute_kernel,
		create_context, create_compute_kernel,
	},
	types::{Formats, Gamma},
};

/// Number of GPU pyramids in the async ring, matching GHI's maximum frames in flight.
const GPU_SLOTS: usize = ghi::MAX_FRAMES_IN_FLIGHT;

/// Bytes in one BC5 or BC7 block.
const BLOCK_BYTES: usize = 16;

/// The workgroup size every block encoder is compiled and dispatched with, in blocks.
const BLOCK_WORKGROUP_SIZE: u32 = 8;

/// The `GPUMipError` enum identifies why offline material mip generation could not use the GPU path.
#[derive(Debug)]
pub enum GPUMipError {
	/// The GPU worker could not set up the mip processor or serve the request.
	Worker(GpuWorkerError),
	/// The request is outside what the GPU path serves, such as a 16-bit format or a block format without its kernel; the
	/// CPU path serves it.
	UnsupportedRequest,
	UploadSizeMismatch {
		expected: usize,
		got: usize,
	},
	ReadbackSizeMismatch {
		expected: usize,
		got: usize,
	},
	GPUExecution,
}

impl fmt::Display for GPUMipError {
	fn fmt(&self, formatter: &mut fmt::Formatter<'_>) -> fmt::Result {
		match self {
			Self::Worker(error) => error.describe("mip", formatter),
			Self::UnsupportedRequest => formatter.write_str("GPU mip request is unsupported. The most likely cause is a 16-bit filtering format, buffers that don't match the request's extent, or a BC5 or BC7 request after its encoder kernel failed to compile."),
			Self::UploadSizeMismatch { expected, got } => write!(formatter, "GPU mip base level has the wrong size: expected {expected}, got {got}. The most likely cause is base level bytes that don't match the request's extent. Pass width × height × 4 bytes of RGBA8 texels."),
			Self::ReadbackSizeMismatch { expected, got } => write!(formatter, "GPU mip readback has the wrong size: expected {expected}, got {got}. The most likely cause is incomplete texture readback."),
			Self::GPUExecution => formatter.write_str("GPU mip generation failed. The most likely cause is a graphics backend validation or command-execution error."),
		}
	}
}

impl Error for GPUMipError {}

impl From<GpuWorkerError> for GPUMipError {
	fn from(error: GpuWorkerError) -> Self {
		Self::Worker(error)
	}
}

/// The `MaterialMipGenerator` struct moves texture mip filtering, alpha coverage preservation, and BC5/BC7 compression
/// onto an asynchronous ring-buffered GPU worker.
///
/// Install it on the image processor as [`crate::resources::image::mips::MipGenerator::Gpu`]. Callers acquire an
/// [`UploadLease`] via [`Self::acquire_upload`] to decode or write RGBA8 base-level pixels directly into mapped GPU
/// upload memory, then submit the lease without extra copies. GPU slots are released as soon as readback completes,
/// never held across disk I/O or LZ4 compression.
pub struct MaterialMipGenerator {
	state: Mutex<WorkerState>,
}

/// The `WorkerState` enum lets [`MaterialMipGenerator`] initialize its GPU device lazily on first request or eagerly.
enum WorkerState {
	Uninitialized,
	Ready(ActiveWorker),
	Unavailable,
}

/// The `ActiveWorker` struct holds the running GPU worker thread, its command channel, and its lock-free upload pool.
struct ActiveWorker {
	sender: Option<Sender<Command>>,
	worker: Option<JoinHandle<()>>,
	upload_take: flume::Receiver<UploadSlotMeta>,
	upload_return: flume::Sender<UploadSlotMeta>,
}

impl Drop for ActiveWorker {
	fn drop(&mut self) {
		drop(self.sender.take());
		if let Some(worker) = self.worker.take() {
			let _ = worker.join();
		}
	}
}

/// The `UploadSlotMeta` struct tracks one reusable host-writable upload buffer in the staging pool.
struct UploadSlotMeta {
	id: usize,
	ptr: Option<NonNull<u8>>,
	capacity: usize,
}

// SAFETY: Each `UploadSlotMeta` is exclusively owned by either the upload channel, one `UploadLease` (CPU writing),
// or one in-flight GPU submission (GPU reading). Its mapped pointer stays valid until the GPU thread resizes that slot
// while no lease or submission holds it.
#[allow(unsafe_code)]
unsafe impl Send for UploadSlotMeta {}

/// The `UploadLease` struct grants exclusive CPU write access to one mapped GPU upload staging buffer.
///
/// Acquire one with [`MaterialMipGenerator::acquire_upload`], decode or copy the RGBA8 base level into
/// [`Self::bytes_mut`], and hand the lease to [`MaterialMipGenerator::submit_upload`]. Dropping it without submitting
/// returns the buffer to the lock-free pool immediately.
pub(crate) struct UploadLease {
	upload_return: flume::Sender<UploadSlotMeta>,
	slot: Option<UploadSlotMeta>,
	width: u32,
	height: u32,
	layout: ghi::ImageCopyLayout,
}

impl UploadLease {
	/// Returns whether rows are tightly packed with no trailing pitch padding.
	pub(crate) fn is_compact(&self) -> bool {
		self.layout.padded_bytes_per_row == self.layout.compact_bytes_per_row
	}

	/// Returns the writable slice of `layout.padded_size` bytes backing this upload buffer.
	pub(crate) fn bytes_mut(&mut self) -> &mut [u8] {
		let slot = self.slot.as_ref().expect("An active UploadLease always holds its slot");
		let ptr = slot
			.ptr
			.expect("An UploadLease's staging buffer is allocated before it is returned");
		debug_assert!(slot.capacity >= self.layout.padded_size);
		// SAFETY: This lease has exclusive access to `slot`'s mapped upload buffer until submitted or dropped, and
		// `slot.capacity >= self.layout.padded_size`.
		#[allow(unsafe_code)]
		unsafe {
			std::slice::from_raw_parts_mut(ptr.as_ptr(), self.layout.padded_size)
		}
	}

	/// Copies tightly packed RGBA8 `base_level` rows into the staging buffer, applying any required row padding.
	pub(crate) fn write_compact(&mut self, base_level: &[u8]) {
		let layout = self.layout;
		layout.write_rows(self.bytes_mut(), base_level, layout.compact_bytes_per_row);
	}

	/// Moves the underlying slot and return channel out of this lease so the GPU worker owns them until execution finishes.
	fn into_parts(mut self) -> (UploadSlotMeta, flume::Sender<UploadSlotMeta>) {
		let slot = self.slot.take().expect("An active UploadLease always holds its slot");
		(slot, self.upload_return.clone())
	}
}

impl Drop for UploadLease {
	fn drop(&mut self) {
		if let Some(slot) = self.slot.take() {
			let _ = self.upload_return.send(slot);
		}
	}
}

/// Commands sent from asset worker threads to the GPU mip worker thread.
enum Command {
	EnsureUpload {
		slot_id: usize,
		size: usize,
		reply: oneshot::Sender<Result<(NonNull<u8>, usize), GPUMipError>>,
	},
	Process(ProcessRequest),
}

// SAFETY: `NonNull<u8>` inside `EnsureUpload`'s reply transfers exclusive ownership of a mapped buffer pointer from
// the GPU thread to the lease holder.
#[allow(unsafe_code)]
unsafe impl Send for Command {}

/// One texture mip/compression job submitted to the GPU worker thread.
struct ProcessRequest {
	upload: UploadSlotMeta,
	upload_return: flume::Sender<UploadSlotMeta>,
	width: u32,
	height: u32,
	gamma: Gamma,
	output_format: Formats,
	coverage: Option<Coverage>,
	reply: oneshot::Sender<Result<Vec<u8>, GPUMipError>>,
}

/// Returns how many upload staging slots to maintain so CPU decoders can keep the GPU continuously fed.
fn upload_slot_count() -> usize {
	std::thread::available_parallelism()
		.map_or(4, |parallelism| parallelism.get())
		.clamp(4, 8)
}

impl MaterialMipGenerator {
	/// Creates a GPU mip generator that initializes its offline GPU device and worker thread eagerly.
	pub fn try_with_default_gpu() -> Result<Self, GPUMipError> {
		let worker = spawn_worker()?;
		Ok(Self {
			state: Mutex::new(WorkerState::Ready(worker)),
		})
	}

	/// Creates a GPU mip generator that defers creating its GPU device and worker thread until the first mip request.
	pub fn lazy_default_gpu() -> Self {
		Self {
			state: Mutex::new(WorkerState::Uninitialized),
		}
	}

	/// Returns the active command sender and lock-free upload channels, lazily starting the worker when needed.
	fn active(&self) -> Result<(Sender<Command>, flume::Receiver<UploadSlotMeta>, flume::Sender<UploadSlotMeta>), GPUMipError> {
		let mut state = self.state.lock();
		if matches!(*state, WorkerState::Uninitialized) {
			match spawn_worker() {
				Ok(worker) => *state = WorkerState::Ready(worker),
				Err(error) => {
					log::warn!(
						"GPU texture mip setup failed; using CPU generation. The most likely cause is that no compatible compute device is available. Error: {error}"
					);
					*state = WorkerState::Unavailable;
					return Err(error);
				}
			}
		}
		match &*state {
			WorkerState::Ready(worker) => {
				let sender = worker.sender.clone().ok_or(GpuWorkerError::Unavailable)?;
				Ok((sender, worker.upload_take.clone(), worker.upload_return.clone()))
			}
			WorkerState::Unavailable | WorkerState::Uninitialized => Err(GpuWorkerError::Unavailable.into()),
		}
	}

	/// Returns whether `output_format` is block-compressed directly on the GPU (BC5 or BC7).
	pub(crate) fn supports_direct_block_encode(output_format: Formats) -> bool {
		BlockEncoding::of(output_format).is_some()
	}

	/// Acquires an exclusive upload staging buffer sized for an RGBA8 image of `width` by `height`.
	pub(crate) async fn acquire_upload(&self, width: u32, height: u32) -> Result<UploadLease, GPUMipError> {
		let (sender, upload_take, upload_return) = self.active()?;
		let layout = upload_layout(width, height);
		let mut slot = upload_take.recv_async().await.map_err(|_| GpuWorkerError::Unavailable)?;

		if slot.capacity < layout.padded_size {
			let (reply, receiver) = oneshot::channel();
			if sender
				.send(Command::EnsureUpload {
					slot_id: slot.id,
					size: layout.padded_size,
					reply,
				})
				.is_err()
			{
				let _ = upload_return.send(slot);
				return Err(GpuWorkerError::Unavailable.into());
			}
			match receiver.await {
				Ok(Ok((ptr, capacity))) => {
					slot.ptr = Some(ptr);
					slot.capacity = capacity;
				}
				Ok(Err(error)) => {
					let _ = upload_return.send(slot);
					return Err(error);
				}
				Err(_) => {
					let _ = upload_return.send(slot);
					return Err(GpuWorkerError::Unavailable.into());
				}
			}
		}

		Ok(UploadLease {
			upload_return,
			slot: Some(slot),
			width,
			height,
			layout,
		})
	}

	/// Submits a filled [`UploadLease`] to the GPU worker and resolves to the encoded chain (for BC5/BC7) or filtered
	/// lower levels (for uncompressed formats).
	pub(crate) async fn submit_upload(
		&self,
		lease: UploadLease,
		output_format: Formats,
		gamma: Gamma,
		coverage: Option<Coverage>,
	) -> Result<Vec<u8>, GPUMipError> {
		let (sender, _, _) = self.active()?;
		let (width, height) = (lease.width, lease.height);
		let (upload, upload_return) = lease.into_parts();
		let (reply, receiver) = oneshot::channel();
		if sender
			.send(Command::Process(ProcessRequest {
				upload,
				upload_return,
				width,
				height,
				gamma,
				output_format,
				coverage,
				reply,
			}))
			.is_err()
		{
			return Err(GpuWorkerError::Unavailable.into());
		}
		receiver.await.map_err(|_| GpuWorkerError::Unavailable)?
	}

	/// Filters `base_level` on the GPU (including optional alpha coverage preservation) and writes the chain, encoded
	/// as `output_format`, into `output`.
	pub(super) async fn encode_mip_chain(
		&self,
		output_format: Formats,
		gamma: Gamma,
		width: u32,
		height: u32,
		base_level: &[u8],
		output: &mut [u8],
		coverage: Option<Coverage>,
	) -> Result<(), GPUMipError> {
		let extent = Extent::rectangle(width, height);
		let sizes_match = base_level.len() == width as usize * height as usize * 4
			&& Some(output.len()) == encoded_mip_chain_size(output_format, extent);
		if filtering_format(output_format) != Formats::RGBA8 || !sizes_match {
			return Err(GPUMipError::UnsupportedRequest);
		}
		let gpu_encodes = BlockEncoding::of(output_format).is_some();
		if !gpu_encodes && width <= 1 && height <= 1 {
			encode_levels(output_format, width, height, 4, base_level, &[], output);
			return Ok(());
		}

		let mut lease = self.acquire_upload(width, height).await?;
		lease.write_compact(base_level);
		let bytes = self.submit_upload(lease, output_format, gamma, coverage).await?;
		if gpu_encodes {
			output.copy_from_slice(&bytes);
		} else {
			encode_levels(output_format, width, height, 4, base_level, &bytes, output);
		}
		Ok(())
	}

	/// Filters the base level at the start of `chain` on the GPU (including optional alpha coverage preservation) and
	/// writes the lower levels into the rest of `chain`.
	pub(super) async fn filter_mip_chain_in_place(
		&self,
		format: Formats,
		gamma: Gamma,
		width: u32,
		height: u32,
		chain: &mut [u8],
		coverage: Option<Coverage>,
	) -> Result<(), GPUMipError> {
		let base_size = width as usize * height as usize * 4;
		let sizes_match = Some(chain.len()) == encoded_mip_chain_size(format, Extent::rectangle(width, height));
		if filtering_format(format) != Formats::RGBA8 || !stores_filtering_texels(format) || !sizes_match {
			return Err(GPUMipError::UnsupportedRequest);
		}
		if width <= 1 && height <= 1 {
			return Ok(());
		}

		let (base_level, lower_levels) = chain.split_at_mut(base_size);
		let mut lease = self.acquire_upload(width, height).await?;
		lease.write_compact(base_level);
		let bytes = self.submit_upload(lease, format, gamma, coverage).await?;
		if bytes.len() != lower_levels.len() {
			return Err(GPUMipError::UnsupportedRequest);
		}
		lower_levels.copy_from_slice(&bytes);
		Ok(())
	}
}

/// Spawns the dedicated GPU mip worker thread and waits for its device and mip kernel to finish initializing.
fn spawn_worker() -> Result<ActiveWorker, GPUMipError> {
	let slot_count = upload_slot_count();
	let (upload_return, upload_take) = flume::bounded(slot_count);
	for id in 0..slot_count {
		let _ = upload_return.send(UploadSlotMeta {
			id,
			ptr: None,
			capacity: 0,
		});
	}
	let (sender, receiver) = mpsc::channel();
	let (startup, startup_receiver) = mpsc::sync_channel(1);
	let worker = std::thread::Builder::new()
		.name("GPU Material Mip Worker".to_string())
		.spawn(move || match GPUMipProcessor::try_new(slot_count) {
			Ok(processor) => {
				let _ = startup.send(Ok(()));
				serve_mips(processor, receiver);
			}
			Err(error) => {
				let _ = startup.send(Err(error));
			}
		})
		.map_err(|error| GpuWorkerError::ThreadCreation(error.to_string()))?;

	match startup_receiver
		.recv()
		.unwrap_or_else(|_| Err(GpuWorkerError::Unavailable.into()))
	{
		Ok(()) => Ok(ActiveWorker {
			sender: Some(sender),
			worker: Some(worker),
			upload_take,
			upload_return,
		}),
		Err(error) => {
			let _ = worker.join();
			Err(error)
		}
	}
}

/// How long the GPU thread waits for another request to arrive before draining partially-filled in-flight slots,
/// avoiding premature synchronous stalls when CPU JPEG decoders finish slightly staggered.
const RING_COALESCE_TIMEOUT: Duration = Duration::from_millis(2);

/// Serves upload allocations and mip/compression requests on the GPU thread, keeping up to [`GPU_SLOTS`] submissions
/// in flight simultaneously.
fn serve_mips(mut processor: GPUMipProcessor, receiver: Receiver<Command>) {
	loop {
		let command = if processor.in_flight.is_empty() {
			match receiver.recv() {
				Ok(command) => command,
				Err(_) => break,
			}
		} else {
			match receiver.recv_timeout(RING_COALESCE_TIMEOUT) {
				Ok(command) => command,
				Err(RecvTimeoutError::Timeout) => {
					processor.drain_in_flight();
					continue;
				}
				Err(RecvTimeoutError::Disconnected) => {
					processor.drain_in_flight();
					break;
				}
			}
		};

		match command {
			Command::EnsureUpload { slot_id, size, reply } => {
				let result = processor.ensure_upload(slot_id, size);
				let _ = reply.send(result);
			}
			Command::Process(request) => {
				processor.process_request(request);
			}
		}
	}
	processor.drain_in_flight();
}

/// The `BlockEncoding` enum names the block formats the GPU encodes itself.
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
enum BlockEncoding {
	BC7,
	BC5,
}

impl BlockEncoding {
	const COUNT: usize = 2;

	fn of(format: Formats) -> Option<Self> {
		match format {
			Formats::BC7 | Formats::BC7SRGB => Some(Self::BC7),
			Formats::BC5 | Formats::BC5SNORM => Some(Self::BC5),
			_ => None,
		}
	}

	fn kernel(self) -> (&'static str, &'static str) {
		match self {
			Self::BC7 => ("GPU material BC7 encoding", BC7_ENCODER),
			Self::BC5 => ("GPU material BC5 encoding", BC5_ENCODER),
		}
	}
}

/// One BC5/BC7 submission currently executing on the GPU in a ring slot.
struct InFlightMip {
	upload: UploadSlotMeta,
	upload_return: flume::Sender<UploadSlotMeta>,
	blocks_ptr: NonNull<u8>,
	output_bytes: usize,
	reply: oneshot::Sender<Result<Vec<u8>, GPUMipError>>,
}

impl InFlightMip {
	/// Copies the completed block output from the slot's mapped readback buffer, replies to the caller, and returns
	/// the upload staging slot to the lock-free pool.
	fn finish(self, failed: bool) {
		let result = if failed {
			Err(GPUMipError::GPUExecution)
		} else {
			// SAFETY: The GPU submission that wrote this slot's `blocks` buffer has completed, and the next submission
			// using this slot has not been recorded yet.
			#[allow(unsafe_code)]
			let slice = unsafe { std::slice::from_raw_parts(self.blocks_ptr.as_ptr(), self.output_bytes) };
			Ok(slice.to_vec())
		};
		let _ = self.reply.send(result);
		let _ = self.upload_return.send(self.upload);
	}
}

/// The `GPUMipProcessor` struct owns the thread-confined compute context and ring-buffered GPU pyramids.
struct GPUMipProcessor {
	gpu: OwnedContext,
	mip_kernel: ComputeKernel,
	block_kernels: [Option<Option<ComputeKernel>>; BlockEncoding::COUNT],
	coverage_kernels: Option<Option<(ComputeKernel, ComputeKernel)>>,
	queue: ghi::QueueHandle,
	command_buffer: ghi::CommandBufferHandle,
	synchronizer: ghi::SynchronizerHandle,
	sampler: ghi::SamplerHandle,
	frame_index: u64,
	upload_buffers: Vec<Option<ghi::BufferHandle<[u8]>>>,
	pyramids: [Option<GPUMipScratch>; GPU_SLOTS],
	in_flight: VecDeque<InFlightMip>,
}

impl GPUMipProcessor {
	fn try_new(upload_slots: usize) -> Result<Self, GPUMipError> {
		let (mut gpu, queue) = create_context(ghi::WorkloadTypes::COMPUTE | ghi::WorkloadTypes::TRANSFER)?;
		gpu.context.set_frames_in_flight(GPU_SLOTS as u8);
		let mip_kernel = create_compute_kernel(
			&mut gpu.context,
			"GPU material mip generation",
			ghi::resources::shader::ShaderSource::PlatformNative {
				glsl: GPU_MIP_GLSL,
				msl: GPU_MIP_MSL,
				msl_entry_point: "generate_mip",
				hlsl: GPU_MIP_HLSL,
				hlsl_entry_point: "generate_mip",
			},
			std::mem::size_of::<PushConstants>(),
		)?;
		let sampler = gpu.context.build_sampler(
			ghi::resources::sampler::Builder::new()
				.filtering_mode(ghi::FilteringModes::Linear)
				.reduction_mode(ghi::SamplingReductionModes::WeightedAverage)
				.max_lod(0.0),
		);
		let command_buffer = gpu.context.queue(queue).create_command_buffer(Some("GPU Material Mips"));
		let synchronizer = gpu.context.create_synchronizer(Some("GPU Material Mips"), true);
		Ok(Self {
			gpu,
			mip_kernel,
			block_kernels: [None, None],
			coverage_kernels: None,
			queue,
			command_buffer,
			synchronizer,
			sampler,
			frame_index: 0,
			upload_buffers: vec![None; upload_slots],
			pyramids: [const { None }; GPU_SLOTS],
			in_flight: VecDeque::with_capacity(GPU_SLOTS),
		})
	}

	/// Creates or grows upload staging buffer `slot_id` to hold at least `size` bytes and returns its mapped pointer.
	fn ensure_upload(&mut self, slot_id: usize, size: usize) -> Result<(NonNull<u8>, usize), GPUMipError> {
		let buffer = match self.upload_buffers[slot_id] {
			Some(handle) => {
				self.gpu.context.resize_buffer(handle, size);
				handle
			}
			None => {
				let handle = self.gpu.context.build_buffer::<[u8]>(
					ghi::resources::buffer::Builder::new(ghi::Uses::TransferSource)
						.name("Material mip upload staging")
						.host_access(ghi::HostAccess::Write)
						.length(size),
				);
				self.upload_buffers[slot_id] = Some(handle);
				handle
			}
		};
		// SAFETY: `slot_id` is exclusively owned by the caller requesting the resize, so no in-flight GPU work reads it.
		#[allow(unsafe_code)]
		let mapping = unsafe { self.gpu.context.map_unsynchronized(buffer) };
		let bytes = mapping.into_bytes();
		let capacity = bytes.len();
		let ptr = NonNull::new(bytes.as_mut_ptr()).ok_or(GPUMipError::GPUExecution)?;
		Ok((ptr, capacity))
	}

	/// Compiles and caches the block encoder kernel for `encoding` on first use.
	fn block_kernel(&mut self, encoding: BlockEncoding) -> Option<ComputeKernel> {
		let context = &mut self.gpu.context;
		self.block_kernels[encoding as usize]
			.get_or_insert_with(|| {
				let resources = [
					ghi::ShaderResourceDescriptor::single(
						SOURCE_SLOT,
						ghi::ResourceKind::CombinedImageSampler,
						ghi::AccessPolicies::READ,
					),
					ghi::ShaderResourceDescriptor::single(
						OUTPUT_SLOT,
						ghi::ResourceKind::StorageBuffer,
						ghi::AccessPolicies::WRITE,
					)
					.buffer_stride(BLOCK_BYTES as u32),
				];
				let (label, source) = encoding.kernel();
				create_besl_compute_kernel(
					context,
					label,
					source,
					Extent::square(BLOCK_WORKGROUP_SIZE),
					resources,
					std::mem::size_of::<BlockPushConstants>(),
				)
				.map_err(GPUMipError::from)
				.inspect_err(|error| {
					log::warn!(
						"GPU {encoding:?} encoder is unavailable; {encoding:?} textures filter on the GPU and compress on the CPU. {error}"
					)
				})
				.ok()
			})
			.clone()
	}

	/// Compiles and caches the alpha coverage histogram and scale kernels on first use.
	fn coverage_kernels(&mut self) -> Option<(ComputeKernel, ComputeKernel)> {
		let context = &mut self.gpu.context;
		self.coverage_kernels
			.get_or_insert_with(|| {
				let histogram_resources = [
					ghi::ShaderResourceDescriptor::single(
						SOURCE_SLOT,
						ghi::ResourceKind::CombinedImageSampler,
						ghi::AccessPolicies::READ,
					),
					ghi::ShaderResourceDescriptor::single(
						OUTPUT_SLOT,
						ghi::ResourceKind::StorageBuffer,
						ghi::AccessPolicies::READ | ghi::AccessPolicies::WRITE,
					)
					.buffer_stride(std::mem::size_of::<u32>() as u32),
				];
				let scale_resources = [
					ghi::ShaderResourceDescriptor::single(
						SOURCE_SLOT,
						ghi::ResourceKind::StorageImage,
						ghi::AccessPolicies::READ | ghi::AccessPolicies::WRITE,
					),
					ghi::ShaderResourceDescriptor::single(
						OUTPUT_SLOT,
						ghi::ResourceKind::StorageBuffer,
						ghi::AccessPolicies::READ,
					)
					.buffer_stride(std::mem::size_of::<u32>() as u32),
				];
				let histogram = create_besl_compute_kernel(
					context,
					"GPU material coverage histogram",
					COVERAGE_HISTOGRAM_KERNEL,
					Extent::square(COVERAGE_WORKGROUP_SIZE),
					histogram_resources,
					std::mem::size_of::<CoverageHistogramPushConstants>(),
				)
				.map_err(GPUMipError::from)
				.inspect_err(|error| {
					log::warn!("GPU coverage histogram kernel failed to compile; falling back to CPU. {error}");
				})
				.ok()?;
				let scale = create_besl_compute_kernel(
					context,
					"GPU material coverage scale",
					COVERAGE_SCALE_KERNEL,
					Extent::square(COVERAGE_WORKGROUP_SIZE),
					scale_resources,
					std::mem::size_of::<CoverageScalePushConstants>(),
				)
				.map_err(GPUMipError::from)
				.inspect_err(|error| {
					log::warn!("GPU coverage scale kernel failed to compile; falling back to CPU. {error}");
				})
				.ok()?;
				Some((histogram, scale))
			})
			.clone()
	}

	/// Waits for all in-flight GPU submissions to complete and delivers their results.
	fn drain_in_flight(&mut self) {
		if self.in_flight.is_empty() {
			return;
		}
		self.gpu.context.wait_for_synchronizer(self.synchronizer);
		let failed = cfg!(debug_assertions) && self.gpu.context.has_errors();
		while let Some(item) = self.in_flight.pop_front() {
			item.finish(failed);
		}
	}

	/// Ensures pyramid `slot_index` exists, fits at least `(width, height)`, and has bindings for any requested block
	/// encoding or alpha coverage pass.
	fn prepare_pyramid(
		&mut self,
		slot_index: usize,
		width: u32,
		height: u32,
		block_kernel: Option<&(BlockEncoding, ComputeKernel)>,
		coverage_kernels: Option<&(ComputeKernel, ComputeKernel)>,
	) {
		let needs_new = self.pyramids[slot_index]
			.as_ref()
			.is_none_or(|pyramid| pyramid.width < width || pyramid.height < height);
		if needs_new {
			// Ensure no in-flight work references old allocations before growing.
			self.drain_in_flight();
			let (new_w, new_h) = match &self.pyramids[slot_index] {
				Some(old) => (old.width.max(width), old.height.max(height)),
				None => (width, height),
			};
			self.pyramids[slot_index] = Some(create_scratch(
				&mut self.gpu.context,
				&self.mip_kernel.layout,
				self.sampler,
				new_w,
				new_h,
			));
		}

		let context = &mut self.gpu.context;
		let pyramid = self.pyramids[slot_index]
			.as_mut()
			.expect("Pyramid was just created or verified");
		if let Some((encoding, kernel)) = block_kernel {
			let (pw, ph) = (pyramid.width, pyramid.height);
			let blocks = pyramid.blocks.get_or_insert_with(|| create_block_scratch(context, pw, ph));
			if blocks.levels[*encoding as usize].is_none() {
				let buffer = blocks.buffer;
				let sets = bind_block_levels(context, &kernel.layout, self.sampler, pyramid, buffer);
				if let Some(blocks) = &mut pyramid.blocks {
					blocks.levels[*encoding as usize] = Some(sets);
				}
			}
		}
		if let Some((histogram_kernel, scale_kernel)) = coverage_kernels
			&& pyramid.coverage.is_none()
		{
			pyramid.coverage = Some(create_coverage_scratch(
				context,
				&histogram_kernel.layout,
				&scale_kernel.layout,
				self.sampler,
				pyramid,
			));
		}
	}

	/// Routes a submitted texture request through either the async BC5/BC7 ring or the synchronous level-readback path.
	fn process_request(&mut self, request: ProcessRequest) {
		let block_kernel = match BlockEncoding::of(request.output_format) {
			Some(encoding) => match self.block_kernel(encoding) {
				Some(kernel) => Some((encoding, kernel)),
				None => {
					let _ = request.reply.send(Err(GPUMipError::UnsupportedRequest));
					let _ = request.upload_return.send(request.upload);
					return;
				}
			},
			None => None,
		};

		let active_coverage = request.coverage.and_then(|coverage| {
			let cutoff = ((coverage.cutoff * 255.0).ceil() as u32).min(255);
			(cutoff > 0 && (request.width > 1 || request.height > 1)).then_some((coverage.channel as u32, cutoff))
		});
		let coverage_kernels = match active_coverage {
			Some(_) => match self.coverage_kernels() {
				Some(kernels) => Some(kernels),
				None => {
					let _ = request.reply.send(Err(GPUMipError::UnsupportedRequest));
					let _ = request.upload_return.send(request.upload);
					return;
				}
			},
			None => None,
		};

		if let Some((encoding, kernel)) = block_kernel {
			self.submit_block_async(request, encoding, kernel, active_coverage, coverage_kernels);
		} else {
			self.submit_levels_sync(request, active_coverage, coverage_kernels);
		}
	}

	/// Submits a BC5/BC7 mip + optional coverage + encode request asynchronously on the 3-slot GPU ring.
	fn submit_block_async(
		&mut self,
		request: ProcessRequest,
		encoding: BlockEncoding,
		block_kernel: ComputeKernel,
		coverage: Option<(u32, u32)>,
		coverage_kernels: Option<(ComputeKernel, ComputeKernel)>,
	) {
		let slot_index = (self.frame_index % GPU_SLOTS as u64) as usize;
		let block_pair = (encoding, block_kernel);
		self.prepare_pyramid(
			slot_index,
			request.width,
			request.height,
			Some(&block_pair),
			coverage_kernels.as_ref(),
		);

		let upload_buffer = self.upload_buffers[request.upload.id]
			.expect("Upload buffer must exist for a leased slot");
		let output_bytes = encoded_mip_chain_size(request.output_format, Extent::rectangle(request.width, request.height))
			.expect("A validated BC extent has an encoded chain size");

		// If the ring is full, `start_frame` inside `queue.execute` waits ONLY for `frame_index - GPU_SLOTS`
		// (the oldest in-flight entry), while the other 2 slots keep executing on the GPU.
		let mut retired = if self.in_flight.len() == GPU_SLOTS {
			self.in_flight.pop_front()
		} else {
			None
		};

		let frame_index = self.frame_index;
		self.frame_index += 1;
		let failed_before = cfg!(debug_assertions) && self.gpu.context.has_errors();

		let Self {
			gpu,
			mip_kernel,
			queue,
			command_buffer,
			synchronizer,
			pyramids,
			..
		} = self;
		let pyramid = pyramids[slot_index]
			.as_ref()
			.expect("Prepared pyramid must exist");
		let blocks_ptr = pyramid
			.blocks
			.as_ref()
			.expect("Block scratch must exist for BC request")
			.ptr;

		gpu.context.queue(*queue).execute(
			Some(FrameRequest::new(frame_index, *synchronizer)),
			&[],
			*synchronizer,
			|execution| {
				// `start_frame` has now waited for `frame_index - GPU_SLOTS`, so `retired` is complete on the GPU
				// and we can read its `blocks` buffer before recording new work into `slot_index`.
				if let Some(completed) = retired.take() {
					completed.finish(failed_before);
				}
				execution.record(*command_buffer, |recording| {
					record_mip_pipeline(
						recording,
						mip_kernel,
						Some(&block_pair),
						coverage_kernels.as_ref(),
						pyramid,
						upload_buffer,
						request.width,
						request.height,
						request.gamma,
						coverage,
					);
				});
				[]
			},
		);

		self.in_flight.push_back(InFlightMip {
			upload: request.upload,
			upload_return: request.upload_return,
			blocks_ptr,
			output_bytes,
			reply: request.reply,
		});
	}

	/// Runs an uncompressed mip-chain request (readback via `transfer_texture`) synchronously after draining the ring.
	fn submit_levels_sync(
		&mut self,
		request: ProcessRequest,
		coverage: Option<(u32, u32)>,
		coverage_kernels: Option<(ComputeKernel, ComputeKernel)>,
	) {
		self.drain_in_flight();
		self.prepare_pyramid(0, request.width, request.height, None, coverage_kernels.as_ref());
		let upload_buffer = self.upload_buffers[request.upload.id]
			.expect("Upload buffer must exist for a leased slot");
		let Self {
			gpu,
			mip_kernel,
			queue,
			pyramids,
			..
		} = self;
		let pyramid = pyramids[0].as_ref().expect("Prepared pyramid must exist");
		let level_count = mip_extents(request.width, request.height).count().saturating_sub(1);
		let readbacks = gpu.context.record(*queue, Some("Generate material mips"), |recording| {
			record_mip_pipeline(
				recording,
				mip_kernel,
				None,
				coverage_kernels.as_ref(),
				pyramid,
				upload_buffer,
				request.width,
				request.height,
				request.gamma,
				coverage,
			);
			pyramid.levels[..level_count]
				.iter()
				.map(|level| recording.transfer_texture(level.image.into()))
				.collect::<Result<Vec<_>, _>>()
				.map_err(|_| GPUMipError::GPUExecution)
		});
		let failed = cfg!(debug_assertions) && gpu.context.has_errors();
		let result = if failed {
			Err(GPUMipError::GPUExecution)
		} else {
			readbacks.and_then(|handles| collect_levels(&mut gpu.context, pyramid, request.width, request.height, handles))
		};
		let _ = request.reply.send(result);
		let _ = request.upload_return.send(request.upload);
	}
}

/// Records upload, mip downsampling, optional alpha coverage preservation, and optional BC5/BC7 encoding into one
/// command buffer for the sub-rect `(width, height)` of `pyramid`.
#[allow(clippy::too_many_arguments)]
fn record_mip_pipeline(
	recording: &mut ghi::implementation::CommandBufferRecording<'_>,
	mip_kernel: &ComputeKernel,
	block_kernel: Option<&(BlockEncoding, ComputeKernel)>,
	coverage_kernels: Option<&(ComputeKernel, ComputeKernel)>,
	pyramid: &GPUMipScratch,
	upload_buffer: ghi::BufferHandle<[u8]>,
	width: u32,
	height: u32,
	gamma: Gamma,
	coverage: Option<(u32, u32)>,
) {
	let layout = upload_layout(width, height);
	let mut copy = layout.copy(upload_buffer.into(), 0, pyramid.base_image.into(), 0);
	if width != pyramid.width || height != pyramid.height {
		copy = copy.region(ghi::resources::image::Region {
			offset: [0, 0],
			size: [width, height],
		});
	}
	recording.copy_buffer_to_images(&[copy]);

	let srgb = u32::from(gamma == Gamma::SRGB);
	let extents: SmallVec<[(u32, u32); 16]> = mip_extents(width, height).collect();
	if extents.len() > 1 {
		let command = recording.bind_compute_pipeline(mip_kernel.pipeline);
		for (level_index, (&(source_width, source_height), &(dest_width, dest_height))) in
			extents.iter().zip(extents.iter().skip(1)).enumerate()
		{
			let level = &pyramid.levels[level_index];
			command.bind_descriptor_sets(&[level.descriptor_set]);
			command.write_push_constant(
				0,
				PushConstants {
					source_width,
					source_height,
					destination_width: dest_width,
					destination_height: dest_height,
					srgb,
				},
			);
			command.dispatch(ghi::DispatchExtent::new(
				Extent::rectangle(dest_width, dest_height),
				Extent::rectangle(8, 8),
			));
		}
	}

	if let (Some((channel, cutoff)), Some((histogram_kernel, scale_kernel)), Some(cov_scratch)) =
		(coverage, coverage_kernels, pyramid.coverage.as_ref())
	{
		let clear_count = (extents.len() as u32) * HISTOGRAM_BINS;
		{
			// Clear all active level histograms and populate each level's histogram under one pipeline bind.
			let command = recording.bind_compute_pipeline(histogram_kernel.pipeline);
			command.bind_descriptor_sets(&[cov_scratch.histogram_sets[0]]);
			command.write_push_constant(
				0,
				CoverageHistogramPushConstants {
					width: 0,
					height: 0,
					channel,
					level_offset: 0,
					clear_count,
				},
			);
			command.dispatch(ghi::DispatchExtent::new(
				Extent::line(clear_count),
				Extent::square(COVERAGE_WORKGROUP_SIZE),
			));

			for (level_index, &(lw, lh)) in extents.iter().enumerate() {
				command.bind_descriptor_sets(&[cov_scratch.histogram_sets[level_index]]);
				command.write_push_constant(
					0,
					CoverageHistogramPushConstants {
						width: lw,
						height: lh,
						channel,
						level_offset: level_index as u32 * HISTOGRAM_BINS,
						clear_count: 0,
					},
				);
				command.dispatch(ghi::DispatchExtent::new(
					Extent::rectangle(lw, lh),
					Extent::square(COVERAGE_WORKGROUP_SIZE),
				));
			}
		}

		// Scale each lower mip level in place to match base level coverage.
		let base_texels = width * height;
		let command = recording.bind_compute_pipeline(scale_kernel.pipeline);
		for (level_index, &(lw, lh)) in extents.iter().enumerate().skip(1) {
			command.bind_descriptor_sets(&[cov_scratch.scale_sets[level_index - 1]]);
			command.write_push_constant(
				0,
				CoverageScalePushConstants {
					width: lw,
					height: lh,
					channel,
					level_offset: level_index as u32 * HISTOGRAM_BINS,
					cutoff,
					base_texels,
				},
			);
			command.dispatch(ghi::DispatchExtent::new(
				Extent::rectangle(lw, lh),
				Extent::square(COVERAGE_WORKGROUP_SIZE),
			));
		}
	}

	if let Some(((encoding, kernel), blocks)) = block_kernel.zip(pyramid.blocks.as_ref()) {
		let sets = blocks.levels[*encoding as usize].as_deref().expect(
			"A GPU pyramid's levels are unbound for the request's block encoding. The most likely cause is a request recorded without being prepared.",
		);
		let command = recording.bind_compute_pipeline(kernel.pipeline);
		let mut first_block = 0;
		for (level_index, &(lw, lh)) in extents.iter().enumerate() {
			let (blocks_x, blocks_y) = (lw.div_ceil(4), lh.div_ceil(4));
			command.bind_descriptor_sets(&[sets[level_index]]);
			command.write_push_constant(
				0,
				BlockPushConstants {
					width: lw,
					height: lh,
					blocks_x,
					blocks_y,
					first_block,
				},
			);
			command.dispatch(ghi::DispatchExtent::new(
				Extent::rectangle(blocks_x, blocks_y),
				Extent::square(BLOCK_WORKGROUP_SIZE),
			));
			first_block += blocks_x * blocks_y;
		}
	}
}

/// Copies filtered lower levels out of texture readbacks, extracting the active `(width, height)` sub-rect per level.
fn collect_levels(
	context: &mut ghi::implementation::Context,
	pyramid: &GPUMipScratch,
	width: u32,
	height: u32,
	readbacks: Vec<ghi::TextureCopyHandle>,
) -> Result<Vec<u8>, GPUMipError> {
	let mut levels = Vec::with_capacity(packed_lower_levels_size(width, height, 4));
	for ((level, (req_w, req_h)), handle) in pyramid
		.levels
		.iter()
		.zip(mip_extents(width, height).skip(1))
		.zip(readbacks)
	{
		let readback = context.get_image_data(handle).map_err(|_| GPUMipError::GPUExecution)?;
		let req_row_bytes = req_w as usize * 4;
		let slot_row_bytes = level.width as usize * 4;
		let needed = (req_h as usize - 1) * slot_row_bytes + req_row_bytes;
		if readback.bytes.len() < needed {
			return Err(GPUMipError::ReadbackSizeMismatch {
				expected: needed,
				got: readback.bytes.len(),
			});
		}
		if req_row_bytes == slot_row_bytes {
			levels.extend_from_slice(&readback.bytes[..req_h as usize * req_row_bytes]);
		} else {
			for row in 0..req_h as usize {
				let start = row * slot_row_bytes;
				levels.extend_from_slice(&readback.bytes[start..start + req_row_bytes]);
			}
		}
	}
	Ok(levels)
}

/// The `GPUMipScratch` struct retains one reusable GPU pyramid in a ring slot, sized to the largest extent seen.
struct GPUMipScratch {
	width: u32,
	height: u32,
	base_image: ghi::ImageHandle,
	levels: Vec<GPUMipScratchLevel>,
	blocks: Option<BlockScratch>,
	coverage: Option<CoverageScratch>,
}

#[derive(Clone, Copy)]
struct GPUMipScratchLevel {
	image: ghi::ImageHandle,
	descriptor_set: ghi::DescriptorSetHandle,
	width: u32,
}

/// The `BlockScratch` struct holds a pyramid's shared block output buffer and per-encoding descriptor sets.
struct BlockScratch {
	buffer: ghi::BufferHandle<[[u32; 4]]>,
	ptr: NonNull<u8>,
	levels: [Option<Vec<ghi::DescriptorSetHandle>>; BlockEncoding::COUNT],
}

/// The `CoverageScratch` struct holds a pyramid's histogram buffer and descriptor sets for coverage preservation.
struct CoverageScratch {
	histogram_sets: Vec<ghi::DescriptorSetHandle>,
	scale_sets: Vec<ghi::DescriptorSetHandle>,
}

/// Returns how an RGBA8 base level of `width` by `height` sits in an upload buffer.
fn upload_layout(width: u32, height: u32) -> ghi::ImageCopyLayout {
	ghi::ImageCopyLayout::new(ghi::Formats::RGBA8UNORM, Extent::rectangle(width, height), 1).expect(
		"A GPU pyramid's base level does not fit in memory. The most likely cause is an invalid texture extent. Pass a smaller texture.",
	)
}

/// Allocates and binds one reusable GPU pyramid for extents up to `width` by `height`.
fn create_scratch(
	context: &mut ghi::implementation::Context,
	layout: &ghi::DescriptorSetLayout,
	sampler: ghi::SamplerHandle,
	width: u32,
	height: u32,
) -> GPUMipScratch {
	let base_image = context.build_image(
		ghi::resources::image::Builder::new(ghi::Formats::RGBA8UNORM, ghi::Uses::Image | ghi::Uses::TransferDestination)
			.name("Material mip base")
			.extent(Extent::rectangle(width, height)),
	);
	let mut source = base_image;
	let levels = mip_extents(width, height)
		.skip(1)
		.map(|(lw, lh)| {
			let image = context.build_image(
				ghi::resources::image::Builder::new(
					ghi::Formats::RGBA8UNORM,
					ghi::Uses::Image | ghi::Uses::Storage | ghi::Uses::TransferSource,
				)
				.name("Material mip level")
				.extent(Extent::rectangle(lw, lh)),
			);
			let descriptor_set = context.create_descriptor_set(Some("Material mip level"), layout);
			context.write(&[
				ghi::DescriptorWrite::combined_image_sampler(descriptor_set, SOURCE_SLOT, source, sampler, ghi::Layouts::Read),
				ghi::DescriptorWrite::image(descriptor_set, OUTPUT_SLOT, image, ghi::Layouts::General),
			]);
			source = image;
			GPUMipScratchLevel {
				image,
				descriptor_set,
				width: lw,
			}
		})
		.collect();
	GPUMipScratch {
		width,
		height,
		base_image,
		levels,
		blocks: None,
		coverage: None,
	}
}

/// Allocates the readback buffer that a pyramid's BC5 and BC7 encoders write into.
fn create_block_scratch(context: &mut ghi::implementation::Context, width: u32, height: u32) -> BlockScratch {
	let chain_size = encoded_mip_chain_size(Formats::BC7, Extent::rectangle(width, height))
		.expect("A GPU pyramid's extent should fit a block-compressed chain");
	let buffer = context.build_buffer::<[[u32; 4]]>(
		ghi::resources::buffer::Builder::new(ghi::Uses::Storage)
			.name("Material blocks")
			.host_access(ghi::HostAccess::Read)
			.length(chain_size / BLOCK_BYTES),
	);
	// SAFETY: The buffer was just created and is not in flight; we keep its mapped pointer for readback after GPU
	// synchronization completes.
	#[allow(unsafe_code)]
	let ptr = NonNull::new(unsafe { context.map_unsynchronized(buffer) }.into_bytes().as_mut_ptr())
		.expect("Mapped block readback buffer must be non-null");
	BlockScratch {
		buffer,
		ptr,
		levels: [None, None],
	}
}

/// Binds every level of `pyramid`, base level first, as the source of a block encoder writing into `buffer`.
fn bind_block_levels(
	context: &mut ghi::implementation::Context,
	layout: &ghi::DescriptorSetLayout,
	sampler: ghi::SamplerHandle,
	pyramid: &GPUMipScratch,
	buffer: ghi::BufferHandle<[[u32; 4]]>,
) -> Vec<ghi::DescriptorSetHandle> {
	let images = std::iter::once(pyramid.base_image).chain(pyramid.levels.iter().map(|level| level.image));
	images
		.map(|image| {
			let descriptor_set = context.create_descriptor_set(Some("Material block level"), layout);
			context.write(&[
				ghi::DescriptorWrite::combined_image_sampler(descriptor_set, SOURCE_SLOT, image, sampler, ghi::Layouts::Read),
				ghi::DescriptorWrite::buffer(descriptor_set, OUTPUT_SLOT, buffer.into()),
			]);
			descriptor_set
		})
		.collect()
}

/// Allocates the per-pyramid histogram buffer and binds every mip level for coverage histogram and scaling passes.
fn create_coverage_scratch(
	context: &mut ghi::implementation::Context,
	histogram_layout: &ghi::DescriptorSetLayout,
	scale_layout: &ghi::DescriptorSetLayout,
	sampler: ghi::SamplerHandle,
	pyramid: &GPUMipScratch,
) -> CoverageScratch {
	let histogram = context.build_buffer::<[u32]>(
		ghi::resources::buffer::Builder::new(ghi::Uses::Storage)
			.name("Material coverage histogram")
			.length((MAX_COVERAGE_LEVELS * HISTOGRAM_BINS) as usize),
	);
	let images = std::iter::once(pyramid.base_image).chain(pyramid.levels.iter().map(|level| level.image));
	let histogram_sets = images
		.map(|image| {
			let set = context.create_descriptor_set(Some("Material coverage histogram"), histogram_layout);
			context.write(&[
				ghi::DescriptorWrite::combined_image_sampler(set, SOURCE_SLOT, image, sampler, ghi::Layouts::Read),
				ghi::DescriptorWrite::buffer(set, OUTPUT_SLOT, histogram.into()),
			]);
			set
		})
		.collect();
	let scale_sets = pyramid
		.levels
		.iter()
		.map(|level| {
			let set = context.create_descriptor_set(Some("Material coverage scale"), scale_layout);
			context.write(&[
				ghi::DescriptorWrite::image(set, SOURCE_SLOT, level.image, ghi::Layouts::General),
				ghi::DescriptorWrite::buffer(set, OUTPUT_SLOT, histogram.into()),
			]);
			set
		})
		.collect();
	CoverageScratch {
		histogram_sets,
		scale_sets,
	}
}

#[repr(C)]
#[derive(Clone, Copy, bytemuck::Pod, bytemuck::Zeroable)]
struct PushConstants {
	source_width: u32,
	source_height: u32,
	destination_width: u32,
	destination_height: u32,
	srgb: u32,
}

#[repr(C)]
#[derive(Clone, Copy, bytemuck::Pod, bytemuck::Zeroable)]
struct BlockPushConstants {
	width: u32,
	height: u32,
	blocks_x: u32,
	blocks_y: u32,
	first_block: u32,
}

#[repr(C)]
#[derive(Clone, Copy, bytemuck::Pod, bytemuck::Zeroable)]
struct CoverageHistogramPushConstants {
	width: u32,
	height: u32,
	channel: u32,
	level_offset: u32,
	clear_count: u32,
}

#[repr(C)]
#[derive(Clone, Copy, bytemuck::Pod, bytemuck::Zeroable)]
struct CoverageScalePushConstants {
	width: u32,
	height: u32,
	channel: u32,
	level_offset: u32,
	cutoff: u32,
	base_texels: u32,
}

const GPU_MIP_GLSL: &str = r#"#version 460
#pragma shader_stage(compute)
#extension GL_EXT_descriptor_heap : require
#extension GL_EXT_nonuniform_qualifier : require
#extension GL_EXT_samplerless_texture_functions : require
layout(local_size_x=8, local_size_y=8, local_size_z=1) in;
layout(constant_id = 1984) const uint SET0 = 0u;
layout(descriptor_heap, descriptor_stride = 64) uniform texture2D source_images[];
layout(descriptor_heap, descriptor_stride = 64, rgba8) uniform writeonly image2D destination_images[];
layout(push_constant) uniform PushConstants { uvec2 sets[15]; layout(offset = 128) uint source_width; uint source_height; uint destination_width; uint destination_height; uint srgb; } pc;
vec3 srgb_to_linear(vec3 color) {
	vec3 low = color / 12.92;
	vec3 high = pow((color + 0.055) / 1.055, vec3(2.4));
	return mix(high, low, lessThanEqual(color, vec3(0.04045)));
}
vec3 linear_to_srgb(vec3 color) {
	vec3 low = color * 12.92;
	vec3 high = 1.055 * pow(color, vec3(1.0 / 2.4)) - 0.055;
	return mix(high, low, lessThanEqual(color, vec3(0.0031308)));
}
void generate_mip() {
	uvec2 p=gl_GlobalInvocationID.xy; if(any(greaterThanEqual(p,uvec2(pc.destination_width,pc.destination_height)))) return;
	uvec2 maximum=uvec2(pc.source_width-1u,pc.source_height-1u); uvec2 origin=p*2u; uint base=pc.sets[SET0].x;
	vec4 a=texelFetch(source_images[base],ivec2(min(origin,maximum)),0); vec4 b=texelFetch(source_images[base],ivec2(min(origin+uvec2(1u,0u),maximum)),0);
	vec4 c=texelFetch(source_images[base],ivec2(min(origin+uvec2(0u,1u),maximum)),0); vec4 d=texelFetch(source_images[base],ivec2(min(origin+uvec2(1u,1u),maximum)),0);
	vec4 result=(a+b+c+d)*0.25;
	if(pc.srgb!=0u) result.rgb=linear_to_srgb((srgb_to_linear(a.rgb)+srgb_to_linear(b.rgb)+srgb_to_linear(c.rgb)+srgb_to_linear(d.rgb))*0.25);
	imageStore(destination_images[base+1u],ivec2(p),result);
}
void main() { generate_mip(); }"#;

const GPU_MIP_MSL: &str = r#"#include <metal_stdlib>
using namespace metal;
// #pragma shader_stage(compute)
// besl-threadgroup-size:8,8,1
struct Resources { texture2d<float,access::sample> source_image [[id(0)]]; sampler source_sampler [[id(1)]]; texture2d<float,access::write> destination_image [[id(2)]]; };
struct PushConstants { uint source_width; uint source_height; uint destination_width; uint destination_height; uint srgb; };
float3 srgb_to_linear(float3 color) { return select(pow((color+0.055f)/1.055f,float3(2.4f)),color/12.92f,color<=0.04045f); }
float3 linear_to_srgb(float3 color) { return select(1.055f*pow(color,float3(1.0f/2.4f))-0.055f,color*12.92f,color<=0.0031308f); }
kernel void generate_mip(uint3 invocation_id [[thread_position_in_grid]], constant PushConstants& pc [[buffer(15)]], constant Resources& resources [[buffer(16)]]) {
	uint2 p=invocation_id.xy; if(p.x>=pc.destination_width||p.y>=pc.destination_height) return;
	uint2 maximum=uint2(pc.source_width-1u,pc.source_height-1u); uint2 origin=p*2u;
	float4 a=resources.source_image.read(min(origin,maximum)); float4 b=resources.source_image.read(min(origin+uint2(1u,0u),maximum));
	float4 c=resources.source_image.read(min(origin+uint2(0u,1u),maximum)); float4 d=resources.source_image.read(min(origin+uint2(1u,1u),maximum));
	float4 result=(a+b+c+d)*0.25f;
	if(pc.srgb!=0u) result.rgb=linear_to_srgb((srgb_to_linear(a.rgb)+srgb_to_linear(b.rgb)+srgb_to_linear(c.rgb)+srgb_to_linear(d.rgb))*0.25f);
	resources.destination_image.write(result,p);
}"#;

const GPU_MIP_HLSL: &str = r#"cbuffer _BeslSets : register(b1,space0) { uint4 _besl_sets[1]; };
static Texture2D<float4> source_image = ResourceDescriptorHeap[_besl_sets[0].x];
static RWTexture2D<float4> destination_image = ResourceDescriptorHeap[_besl_sets[0].x+1u];
struct PushConstants { uint source_width; uint source_height; uint destination_width; uint destination_height; uint srgb; };
ConstantBuffer<PushConstants> pc : register(b0,space0);
float3 srgb_to_linear(float3 color) { float3 low=color/12.92; float3 high=pow((color+0.055)/1.055,2.4); return lerp(high,low,step(color,0.04045)); }
float3 linear_to_srgb(float3 color) { float3 low=color*12.92; float3 high=1.055*pow(color,1.0/2.4)-0.055; return lerp(high,low,step(color,0.0031308)); }
[numthreads(8,8,1)] void generate_mip(uint3 invocation_id : SV_DispatchThreadID) {
	uint2 p=invocation_id.xy; if(p.x>=pc.destination_width||p.y>=pc.destination_height) return;
	uint2 maximum=uint2(pc.source_width-1u,pc.source_height-1u); uint2 origin=p*2u;
	float4 a=source_image.Load(int3(min(origin,maximum),0)); float4 b=source_image.Load(int3(min(origin+uint2(1u,0u),maximum),0));
	float4 c=source_image.Load(int3(min(origin+uint2(0u,1u),maximum),0)); float4 d=source_image.Load(int3(min(origin+uint2(1u,1u),maximum),0));
	float4 result=(a+b+c+d)*0.25;
	if(pc.srgb!=0u) result.rgb=linear_to_srgb((srgb_to_linear(a.rgb)+srgb_to_linear(b.rgb)+srgb_to_linear(c.rgb)+srgb_to_linear(d.rgb))*0.25);
	destination_image[p]=result;
}"#;

#[cfg(test)]
mod tests {
	use utils::Extent;

	use super::MaterialMipGenerator;
	use crate::{
		resources::image::mips::{
			Coverage,
			bc7::tests::{decode_image, psnr, test_image},
			encode_levels, encoded_mip_chain_size, generate_lower_levels, keep_coverage,
		},
		types::{Formats, Gamma},
	};

	async fn encode_on_gpu(
		generator: &MaterialMipGenerator,
		format: Formats,
		width: u32,
		height: u32,
		base: &[u8],
		coverage: Option<Coverage>,
	) -> Vec<u8> {
		let mut chain =
			vec![0; encoded_mip_chain_size(format, Extent::rectangle(width, height)).expect("BC chains have a size")];
		generator
			.encode_mip_chain(format, Gamma::Linear, width, height, base, &mut chain, coverage)
			.await
			.expect("the GPU should encode the chain");
		chain
	}

	#[crate::r#async::test]
	async fn bc5_chains_encode_as_the_cpu_encodes_the_gpu_filtered_levels() {
		let Ok(generator) = MaterialMipGenerator::try_with_default_gpu() else {
			eprintln!("No GPU for offline mip generation; the GPU BC5 encoder is covered by its BESL VM tests only.");
			return;
		};
		let (width, height) = (37, 21);
		let base = test_image(width, height, true);
		let extent = Extent::rectangle(width, height);

		let mut filtered = vec![0; encoded_mip_chain_size(Formats::RGBA8, extent).expect("RGBA8 chains have a size")];
		filtered[..base.len()].copy_from_slice(&base);
		generator
			.filter_mip_chain_in_place(Formats::RGBA8, Gamma::Linear, width, height, &mut filtered, None)
			.await
			.expect("the GPU should filter the chain");
		let mut cpu = vec![0; encoded_mip_chain_size(Formats::BC5, extent).expect("BC5 chains have a size")];
		encode_levels(Formats::BC5, width, height, 4, &base, &filtered[base.len()..], &mut cpu);

		assert_eq!(encode_on_gpu(&generator, Formats::BC5, width, height, &base, None).await, cpu);

		// Sub-rect reuse: encode a smaller texture after a larger one on the same ring.
		let small = test_image(16, 16, false);
		let small_bc7 = encode_on_gpu(&generator, Formats::BC7, 16, 16, &small, None).await;
		let decoded_small = decode_image(16, 16, &small_bc7.as_chunks::<16>().0[..16]);
		let (_, small_lower) = generate_lower_levels(Formats::RGBA8, Gamma::Linear, 16, 16, &small).unwrap();
		let mut cpu_small_bc7 = vec![0; small_bc7.len()];
		encode_levels(Formats::BC7, 16, 16, 4, &small, &small_lower, &mut cpu_small_bc7);
		let cpu_small_decoded = decode_image(16, 16, &cpu_small_bc7.as_chunks::<16>().0[..16]);
		assert!(psnr(&small, &decoded_small, 4) > psnr(&small, &cpu_small_decoded, 4) - 0.25);

		let bc7 = encode_on_gpu(&generator, Formats::BC7, width, height, &base, None).await;
		let base_blocks = (width.div_ceil(4) * height.div_ceil(4)) as usize;
		let decoded = decode_image(width, height, &bc7.as_chunks::<16>().0[..base_blocks]);
		let mut cpu_bc7 = vec![0; bc7.len()];
		encode_levels(Formats::BC7, width, height, 4, &base, &filtered[base.len()..], &mut cpu_bc7);
		let cpu_decoded = decode_image(width, height, &cpu_bc7.as_chunks::<16>().0[..base_blocks]);
		let (gpu_psnr, cpu_psnr) = (psnr(&base, &decoded, 4), psnr(&base, &cpu_decoded, 4));
		assert!(
			gpu_psnr > cpu_psnr - 0.25,
			"the BC7 chain should encode its own base level: {gpu_psnr:.2} dB on the GPU, {cpu_psnr:.2} dB on the CPU"
		);
		assert_eq!(encode_on_gpu(&generator, Formats::BC5, width, height, &base, None).await, cpu);
	}

	#[crate::r#async::test]
	async fn gpu_coverage_preservation_matches_cpu_reference() {
		let Ok(generator) = MaterialMipGenerator::try_with_default_gpu() else {
			return;
		};
		let (width, height) = (64, 64);
		let base = test_image(width, height, true);
		let extent = Extent::rectangle(width, height);
		let coverage = Coverage {
			channel: 0,
			cutoff: 0.5,
		};

		let mut gpu_chain = vec![0; encoded_mip_chain_size(Formats::RGBA8, extent).unwrap()];
		gpu_chain[..base.len()].copy_from_slice(&base);
		generator
			.filter_mip_chain_in_place(Formats::RGBA8, Gamma::Linear, width, height, &mut gpu_chain, Some(coverage))
			.await
			.expect("GPU coverage filtering should succeed");

		let (_, mut cpu_lower) = generate_lower_levels(Formats::RGBA8, Gamma::Linear, width, height, &base).unwrap();
		keep_coverage(Formats::RGBA8, width, height, &base, &mut cpu_lower, coverage).unwrap();

		let gpu_lower = &gpu_chain[base.len()..];
		assert_eq!(gpu_lower.len(), cpu_lower.len());
		let max_diff = gpu_lower
			.iter()
			.zip(&cpu_lower)
			.map(|(&a, &b)| a.abs_diff(b))
			.max()
			.unwrap_or(0);
		assert!(
			max_diff <= 2,
			"GPU coverage-preserved mips should match CPU reference closely (max channel diff: {max_diff})"
		);
	}
}
