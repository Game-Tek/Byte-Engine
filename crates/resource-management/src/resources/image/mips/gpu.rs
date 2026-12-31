use std::{
	collections::VecDeque,
	error::Error,
	fmt,
	ptr::NonNull,
	sync::mpsc::{self, Receiver, RecvTimeoutError, Sender},
	time::Duration,
};

use ghi::{
	context::{Context as _, ContextCreate as _},
	device::Device as _,
	submission::{
		command_buffer::{
			BoundComputePipelineMode as _, BoundPipelineLayoutMode as _, CommandBufferRecording as _,
			CommonCommandBufferMode as _, ComputeRecording as _, TransferRecording as _,
		},
		queue::{FrameRequest, Queue as _, QueueExecution as _},
	},
};
use smallvec::SmallVec;
use utils::{Extent, r#async::oneshot};

use super::{
	Coverage,
	bc5::BC5_ENCODER,
	bc7::BC7_ENCODER,
	coverage::{
		COVERAGE_HISTOGRAM_KERNEL, COVERAGE_SCALE_KERNEL, COVERAGE_WORKGROUP_SIZE, HISTOGRAM_BINS, MAX_COVERAGE_LEVELS,
	},
	encode_levels, encoded_mip_chain_size, filtering_format, mip_extents, packed_lower_levels_size,
	prepare::{
		PREPARE_FLAG_FORCE_OPAQUE, PREPARE_FLAG_SWIZZLE_BGRA, PREPARE_PREMULTIPLY_KERNEL, PREPARE_RESIZE_H_KERNEL,
		PREPARE_RESIZE_V_KERNEL, PREPARE_WORKGROUP_SIZE,
	},
	stores_filtering_texels,
};
use crate::{
	processing::gpu_worker::{
		ComputeKernel, GpuWorkerError, LazyWorker, OUTPUT_SLOT, OwnedContext, SOURCE_SLOT, WorkerThread,
		build_compute_pipeline, compile_besl_compute_source, create_besl_compute_kernel, create_context,
	},
	types::{Formats, Gamma},
};

/// Number of GPU pyramids in the async ring, matching GHI's maximum frames in flight.
const GPU_SLOTS: usize = ghi::MAX_FRAMES_IN_FLIGHT;

/// Bytes in one BC5 or BC7 block.
const BLOCK_BYTES: usize = 16;

/// Workgroup edge length for the 2D box-filter mip downsampling kernel.
const MIP_WORKGROUP_SIZE: u32 = 8;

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
/// `UploadLease` via `Self::acquire_upload` to decode or write RGBA8 base-level pixels directly into mapped GPU
/// upload memory, then submit the lease without extra copies. GPU slots are released as soon as readback completes,
/// never held across disk I/O or LZ4 compression.
pub struct MaterialMipGenerator {
	worker: LazyWorker<ActiveWorker>,
}

/// The `ActiveWorker` struct holds the running GPU worker thread, its command channel, and its lock-free upload pool.
struct ActiveWorker {
	thread: WorkerThread<Sender<Command>>,
	upload_take: flume::Receiver<UploadSlotMeta>,
	upload_return: flume::Sender<UploadSlotMeta>,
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

	/// Returns the row stride in bytes of the mapped staging buffer.
	pub(crate) fn row_pitch(&self) -> usize {
		self.layout.padded_bytes_per_row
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

/// Optional straight-alpha premultiplication, channel swizzle, and triangle resizing run on the GPU before mip
/// generation and block compression.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) struct FramePrepare {
	pub(crate) src_width: u32,
	pub(crate) src_height: u32,
	pub(crate) swizzle_bgra: bool,
	pub(crate) force_opaque: bool,
}

impl FramePrepare {
	fn flags(self) -> u32 {
		(u32::from(self.swizzle_bgra) * PREPARE_FLAG_SWIZZLE_BGRA) | (u32::from(self.force_opaque) * PREPARE_FLAG_FORCE_OPAQUE)
	}

	fn resizes(self, dst_width: u32, dst_height: u32) -> bool {
		self.src_width != dst_width || self.src_height != dst_height
	}
}

/// Commands sent from asset worker threads to the GPU mip worker thread.
enum Command {
	EnsureUpload {
		slot_id: usize,
		size: usize,
		reply: flume::Sender<Result<(NonNull<u8>, usize), GPUMipError>>,
	},
	Process(ProcessRequest),
	/// Drains any partially filled in-flight slots immediately instead of waiting for [`RING_COALESCE_TIMEOUT`].
	Flush,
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
	prepare: Option<FramePrepare>,
	reply: oneshot::Sender<Result<Vec<u8>, GPUMipError>>,
}

/// Returns how many upload staging slots to maintain so CPU decoders can keep the GPU continuously fed.
fn upload_slot_count() -> usize {
	std::thread::available_parallelism()
		.map_or(4, |parallelism| parallelism.get())
		.clamp(4, 12)
}

impl MaterialMipGenerator {
	/// Creates a GPU mip generator that initializes its offline GPU device and worker thread eagerly.
	pub fn try_with_default_gpu() -> Result<Self, GPUMipError> {
		Ok(Self {
			worker: LazyWorker::ready(spawn_worker()?),
		})
	}

	/// Creates a GPU mip generator that defers creating its GPU device and worker thread until the first mip request.
	pub fn lazy_default_gpu() -> Self {
		Self {
			worker: LazyWorker::lazy(),
		}
	}

	/// Eagerly starts the GPU mip worker and compiles its compute kernels so the first texture does not stall waiting
	/// for device setup and shader compilation.
	#[cfg(feature = "beld")]
	pub(crate) fn prewarm(&self) {
		let _ = self.active();
	}

	/// Returns the active command sender and lock-free upload channels, lazily starting the worker when needed.
	fn active(
		&self,
	) -> Result<
		(
			Sender<Command>,
			flume::Receiver<UploadSlotMeta>,
			flume::Sender<UploadSlotMeta>,
		),
		GPUMipError,
	> {
		self.worker.with_or_init(
			spawn_worker,
			|error| {
				log::warn!(
					"GPU texture mip setup failed; using CPU generation. The most likely cause is that no compatible compute device is available. Error: {error}"
				);
				((), error)
			},
			|()| GpuWorkerError::Unavailable.into(),
			|worker| {
				(
					worker.thread.sender().clone(),
					worker.upload_take.clone(),
					worker.upload_return.clone(),
				)
			},
		)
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
			let (returned_slot, receiver) = send_ensure_upload(&sender, &upload_return, slot, layout.padded_size)?;
			slot = finish_ensure_upload(&upload_return, returned_slot, receiver.recv_async().await)?;
		}
		Ok(UploadLease {
			upload_return,
			slot: Some(slot),
			width,
			height,
			layout,
		})
	}

	/// Blocking variant of [`Self::acquire_upload`] for parallel worker threads inside `std::thread::scope`.
	pub(crate) fn acquire_upload_blocking(&self, width: u32, height: u32) -> Result<UploadLease, GPUMipError> {
		let (sender, upload_take, upload_return) = self.active()?;
		let layout = upload_layout(width, height);
		let mut slot = upload_take.recv().map_err(|_| GpuWorkerError::Unavailable)?;
		if slot.capacity < layout.padded_size {
			let (returned_slot, receiver) = send_ensure_upload(&sender, &upload_return, slot, layout.padded_size)?;
			slot = finish_ensure_upload(&upload_return, returned_slot, receiver.recv())?;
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
		let (width, height) = (lease.width, lease.height);
		let receiver = self.submit_prepared_nonblocking(lease, None, width, height, output_format, gamma, coverage)?;
		receiver.await.map_err(|_| GpuWorkerError::Unavailable)?
	}

	/// Enqueues a filled [`UploadLease`] with optional GPU frame preparation (premultiply + resize) and returns the
	/// completion receiver immediately so callers can pipeline multiple frames across the GPU ring.
	#[allow(clippy::too_many_arguments)]
	pub(crate) fn submit_prepared_nonblocking(
		&self,
		lease: UploadLease,
		prepare: Option<FramePrepare>,
		dst_width: u32,
		dst_height: u32,
		output_format: Formats,
		gamma: Gamma,
		coverage: Option<Coverage>,
	) -> Result<oneshot::Receiver<Result<Vec<u8>, GPUMipError>>, GPUMipError> {
		let (sender, ..) = self.active()?;
		let (upload, upload_return) = lease.into_parts();
		let (reply, receiver) = oneshot::channel();
		if sender
			.send(Command::Process(ProcessRequest {
				upload,
				upload_return,
				width: dst_width,
				height: dst_height,
				gamma,
				output_format,
				coverage,
				prepare,
				reply,
			}))
			.is_err()
		{
			return Err(GpuWorkerError::Unavailable.into());
		}
		Ok(receiver)
	}

	/// Asks the GPU worker to drain any pending in-flight slots immediately after a batch finishes submitting.
	pub(crate) fn flush(&self) {
		if let Ok((sender, ..)) = self.active() {
			let _ = sender.send(Command::Flush);
		}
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

/// Sends a resize request for `slot` to the GPU worker, returning `slot` to the pool if the worker stopped.
fn send_ensure_upload(
	sender: &Sender<Command>,
	upload_return: &flume::Sender<UploadSlotMeta>,
	slot: UploadSlotMeta,
	size: usize,
) -> Result<(UploadSlotMeta, flume::Receiver<Result<(NonNull<u8>, usize), GPUMipError>>), GPUMipError> {
	let (reply, receiver) = flume::bounded(1);
	if sender
		.send(Command::EnsureUpload {
			slot_id: slot.id,
			size,
			reply,
		})
		.is_err()
	{
		let _ = upload_return.send(slot);
		return Err(GpuWorkerError::Unavailable.into());
	}
	Ok((slot, receiver))
}

/// Applies the GPU worker's upload-buffer allocation reply to `slot`, returning `slot` to the pool on error.
fn finish_ensure_upload(
	upload_return: &flume::Sender<UploadSlotMeta>,
	mut slot: UploadSlotMeta,
	reply: Result<Result<(NonNull<u8>, usize), GPUMipError>, flume::RecvError>,
) -> Result<UploadSlotMeta, GPUMipError> {
	match reply {
		Ok(Ok((ptr, capacity))) => {
			slot.ptr = Some(ptr);
			slot.capacity = capacity;
			Ok(slot)
		}
		Ok(Err(error)) => {
			let _ = upload_return.send(slot);
			Err(error)
		}
		Err(_) => {
			let _ = upload_return.send(slot);
			Err(GpuWorkerError::Unavailable.into())
		}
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
	let thread = WorkerThread::spawn(
		"GPU Material Mip Worker",
		sender,
		move || GPUMipProcessor::try_new(slot_count),
		move |processor| serve_mips(processor, receiver),
	)?;
	Ok(ActiveWorker {
		thread,
		upload_take,
		upload_return,
	})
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
			Command::Flush => {
				processor.drain_in_flight();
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

/// Lazily-compiled compute kernel cache; records compilation failure so it is logged once instead of retried.
enum CachedKernel<T> {
	Uninitialized,
	Ready(T),
	Failed,
}

impl<T: Clone> CachedKernel<T> {
	fn get_or_init(&mut self, compile: impl FnOnce() -> Option<T>) -> Option<T> {
		if matches!(self, Self::Uninitialized) {
			*self = match compile() {
				Some(kernel) => Self::Ready(kernel),
				None => Self::Failed,
			};
		}
		match self {
			Self::Ready(kernel) => Some(kernel.clone()),
			Self::Failed => None,
			Self::Uninitialized => unreachable!("Kernel cache was initialized above"),
		}
	}
}

/// The `GPUMipProcessor` struct owns the thread-confined compute context and ring-buffered GPU pyramids.
struct GPUMipProcessor {
	gpu: OwnedContext,
	mip_kernel: ComputeKernel,
	block_kernels: [Option<ComputeKernel>; BlockEncoding::COUNT],
	coverage_kernels: Option<(ComputeKernel, ComputeKernel)>,
	premultiply_kernel: CachedKernel<ComputeKernel>,
	resize_kernels: CachedKernel<(ComputeKernel, ComputeKernel)>,
	queue: ghi::QueueHandle,
	command_buffer: ghi::CommandBufferHandle,
	synchronizer: ghi::SynchronizerHandle,
	sampler: ghi::SamplerHandle,
	frame_index: u64,
	upload_buffers: Vec<Option<ghi::BufferHandle<[u8]>>>,
	pyramids: [Option<GPUMipScratch>; GPU_SLOTS],
	in_flight: VecDeque<InFlightMip>,
}

/// Which compiled frame-preparation kernel(s) a request runs before mip generation.
enum PreparePass {
	Premultiply(ComputeKernel),
	Resize { horiz: ComputeKernel, vert: ComputeKernel },
}

impl GPUMipProcessor {
	fn try_new(upload_slots: usize) -> Result<Self, GPUMipError> {
		// Compile the five standard texture compute kernels in parallel (sharing one `besl::Builtins`) while the GPU
		// context initializes on this thread, eliminating the multi-second serial shader-compile stall on first texture.
		let builtins = besl::Builtins::new();
		let (gpu_result, mip_src, bc7_src, bc5_src, cov_hist_src, cov_scale_src) = std::thread::scope(|scope| {
			let mip = scope.spawn(|| {
				compile_besl_compute_source(
					&builtins,
					"GPU material mip generation",
					GPU_MIP_KERNEL,
					Extent::square(MIP_WORKGROUP_SIZE),
				)
			});
			let bc7 = scope.spawn(|| {
				let (label, source) = BlockEncoding::BC7.kernel();
				compile_besl_compute_source(&builtins, label, source, Extent::square(BLOCK_WORKGROUP_SIZE))
			});
			let bc5 = scope.spawn(|| {
				let (label, source) = BlockEncoding::BC5.kernel();
				compile_besl_compute_source(&builtins, label, source, Extent::square(BLOCK_WORKGROUP_SIZE))
			});
			let cov_hist = scope.spawn(|| {
				compile_besl_compute_source(
					&builtins,
					"GPU material coverage histogram",
					COVERAGE_HISTOGRAM_KERNEL,
					Extent::square(COVERAGE_WORKGROUP_SIZE),
				)
			});
			let cov_scale = scope.spawn(|| {
				compile_besl_compute_source(
					&builtins,
					"GPU material coverage scale",
					COVERAGE_SCALE_KERNEL,
					Extent::square(COVERAGE_WORKGROUP_SIZE),
				)
			});
			let gpu_result = create_context(ghi::WorkloadTypes::COMPUTE | ghi::WorkloadTypes::TRANSFER);
			(
				gpu_result,
				mip.join().unwrap_or(Err(GpuWorkerError::Unavailable)),
				bc7.join().unwrap_or(Err(GpuWorkerError::Unavailable)),
				bc5.join().unwrap_or(Err(GpuWorkerError::Unavailable)),
				cov_hist.join().unwrap_or(Err(GpuWorkerError::Unavailable)),
				cov_scale.join().unwrap_or(Err(GpuWorkerError::Unavailable)),
			)
		});

		let (mut gpu, queue) = gpu_result?;
		gpu.context.set_frames_in_flight(GPU_SLOTS as u8);
		let mip_resources = [
			ghi::ShaderResourceDescriptor::single(
				SOURCE_SLOT,
				ghi::ResourceKind::CombinedImageSampler,
				ghi::AccessPolicies::READ,
			),
			ghi::ShaderResourceDescriptor::single(OUTPUT_SLOT, ghi::ResourceKind::StorageImage, ghi::AccessPolicies::WRITE),
		];
		let mip_kernel = build_compute_pipeline(
			&mut gpu.context,
			"GPU material mip generation",
			&mip_src?,
			mip_resources,
			std::mem::size_of::<PushConstants>(),
		)?;

		let build_block =
			|context: &mut ghi::implementation::Context,
			 encoding: BlockEncoding,
			 compiled: Result<ghi::resources::shader::CompiledShaderSource, GpuWorkerError>| {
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
				let (label, _) = encoding.kernel();
				match compiled.and_then(|src| {
					build_compute_pipeline(context, label, &src, resources, std::mem::size_of::<BlockPushConstants>())
				}) {
					Ok(kernel) => Some(kernel),
					Err(error) => {
						let error = GPUMipError::from(error);
						log::warn!(
							"GPU {encoding:?} encoder is unavailable; {encoding:?} textures filter on the GPU and compress on the CPU. {error}"
						);
						None
					}
				}
			};
		let block_kernels = [
			build_block(&mut gpu.context, BlockEncoding::BC7, bc7_src),
			build_block(&mut gpu.context, BlockEncoding::BC5, bc5_src),
		];

		let coverage_kernels = {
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
				ghi::ShaderResourceDescriptor::single(OUTPUT_SLOT, ghi::ResourceKind::StorageBuffer, ghi::AccessPolicies::READ)
					.buffer_stride(std::mem::size_of::<u32>() as u32),
			];
			let histogram = cov_hist_src
				.and_then(|src| {
					build_compute_pipeline(
						&mut gpu.context,
						"GPU material coverage histogram",
						&src,
						histogram_resources,
						std::mem::size_of::<CoverageHistogramPushConstants>(),
					)
				})
				.map_err(GPUMipError::from)
				.inspect_err(|error| {
					log::warn!("GPU coverage histogram kernel failed to compile; falling back to CPU. {error}");
				})
				.ok();
			let scale = cov_scale_src
				.and_then(|src| {
					build_compute_pipeline(
						&mut gpu.context,
						"GPU material coverage scale",
						&src,
						scale_resources,
						std::mem::size_of::<CoverageScalePushConstants>(),
					)
				})
				.map_err(GPUMipError::from)
				.inspect_err(|error| {
					log::warn!("GPU coverage scale kernel failed to compile; falling back to CPU. {error}");
				})
				.ok();
			histogram.zip(scale)
		};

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
			block_kernels,
			coverage_kernels,
			premultiply_kernel: CachedKernel::Uninitialized,
			resize_kernels: CachedKernel::Uninitialized,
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
		// SAFETY: The buffer remains mapped and unaliased while we extract its pointer and capacity.
		#[allow(unsafe_code)]
		let bytes = unsafe { mapping.into_bytes() };
		let capacity = bytes.len();
		let ptr = NonNull::new(bytes.as_mut_ptr()).ok_or(GPUMipError::GPUExecution)?;
		Ok((ptr, capacity))
	}

	/// Returns the precompiled block encoder kernel for `encoding`, if available.
	fn block_kernel(&self, encoding: BlockEncoding) -> Option<ComputeKernel> {
		self.block_kernels[encoding as usize].clone()
	}

	/// Returns the precompiled alpha coverage histogram and scale kernels, if available.
	fn coverage_kernels(&self) -> Option<(ComputeKernel, ComputeKernel)> {
		self.coverage_kernels.clone()
	}

	/// Compiles and caches the same-size straight-alpha premultiplication kernel on first use.
	fn premultiply_kernel(&mut self) -> Option<ComputeKernel> {
		let context = &mut self.gpu.context;
		self.premultiply_kernel.get_or_init(|| {
			compile_image_kernel(
				context,
				"GPU flipbook premultiply",
				PREPARE_PREMULTIPLY_KERNEL,
				PREPARE_WORKGROUP_SIZE,
				std::mem::size_of::<PremultiplyPushConstants>(),
			)
			.inspect_err(|error| {
				log::warn!("GPU flipbook premultiply kernel failed to compile; falling back to CPU. {error}");
			})
			.ok()
		})
	}

	/// Compiles and caches the separable horizontal and vertical triangle-resize kernels on first use.
	fn resize_kernels(&mut self) -> Option<(ComputeKernel, ComputeKernel)> {
		let context = &mut self.gpu.context;
		self.resize_kernels.get_or_init(|| {
			let horiz = compile_image_kernel(
				context,
				"GPU flipbook resize horizontal",
				PREPARE_RESIZE_H_KERNEL,
				PREPARE_WORKGROUP_SIZE,
				std::mem::size_of::<ResizeHPushConstants>(),
			)
			.inspect_err(|error| {
				log::warn!("GPU flipbook horizontal resize kernel failed to compile; falling back to CPU. {error}");
			})
			.ok()?;
			let vert = compile_image_kernel(
				context,
				"GPU flipbook resize vertical",
				PREPARE_RESIZE_V_KERNEL,
				PREPARE_WORKGROUP_SIZE,
				std::mem::size_of::<ResizeVPushConstants>(),
			)
			.inspect_err(|error| {
				log::warn!("GPU flipbook vertical resize kernel failed to compile; falling back to CPU. {error}");
			})
			.ok()?;
			Some((horiz, vert))
		})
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

	/// Ensures pyramid `slot_index` exists, fits at least `(width, height)`, and has bindings for any requested
	/// frame-preparation, block-encoding, or alpha-coverage pass.
	#[allow(clippy::too_many_arguments)]
	fn prepare_pyramid(
		&mut self,
		slot_index: usize,
		width: u32,
		height: u32,
		prepare: Option<(FramePrepare, &PreparePass)>,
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

		if let Some((prep, pass)) = prepare {
			self.ensure_prepare_scratch(slot_index, width, prep, pass);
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

	/// Ensures pyramid `slot_index` holds reusable source and intermediate images plus descriptor sets for `prepare`.
	fn ensure_prepare_scratch(&mut self, slot_index: usize, dst_width: u32, prep: FramePrepare, pass: &PreparePass) {
		let needs_new_src = self.pyramids[slot_index]
			.as_ref()
			.and_then(|pyramid| pyramid.prepare.as_ref())
			.is_none_or(|scratch| scratch.src_width < prep.src_width || scratch.src_height < prep.src_height);
		if needs_new_src {
			self.drain_in_flight();
			let (new_sw, new_sh) = self.pyramids[slot_index]
				.as_ref()
				.and_then(|pyramid| pyramid.prepare.as_ref())
				.map_or((prep.src_width, prep.src_height), |old| {
					(old.src_width.max(prep.src_width), old.src_height.max(prep.src_height))
				});
			let src_image = self.gpu.context.build_image(
				ghi::resources::image::Builder::new(
					ghi::Formats::RGBA8UNORM,
					ghi::Uses::Image | ghi::Uses::TransferDestination,
				)
				.name("Flipbook prepare source")
				.extent(Extent::rectangle(new_sw, new_sh)),
			);
			if let Some(pyramid) = self.pyramids[slot_index].as_mut() {
				pyramid.prepare = Some(PrepareScratch {
					src_width: new_sw,
					src_height: new_sh,
					src_image,
					premultiply_set: None,
					resize: None,
				});
			}
		}

		match pass {
			PreparePass::Premultiply(kernel) => {
				let pyramid = self.pyramids[slot_index].as_mut().expect("Pyramid exists");
				let base_image = pyramid.base_image;
				let scratch = pyramid.prepare.as_mut().expect("PrepareScratch was created above");
				if scratch.premultiply_set.is_none() {
					scratch.premultiply_set = Some(bind_image_pair(
						&mut self.gpu.context,
						"Flipbook premultiply",
						&kernel.layout,
						self.sampler,
						scratch.src_image,
						base_image,
					));
				}
			}
			PreparePass::Resize { horiz, vert } => {
				let needs_new_horiz = self.pyramids[slot_index]
					.as_ref()
					.and_then(|pyramid| pyramid.prepare.as_ref())
					.and_then(|scratch| scratch.resize.as_ref())
					.is_none_or(|resize| resize.horiz_width < dst_width || resize.horiz_height < prep.src_height);
				if needs_new_horiz {
					self.drain_in_flight();
					let (new_hw, new_hh) = self.pyramids[slot_index]
						.as_ref()
						.and_then(|pyramid| pyramid.prepare.as_ref())
						.and_then(|scratch| scratch.resize.as_ref())
						.map_or((dst_width, prep.src_height), |old| {
							(old.horiz_width.max(dst_width), old.horiz_height.max(prep.src_height))
						});
					let horiz_image = self.gpu.context.build_image(
						ghi::resources::image::Builder::new(ghi::Formats::RGBA16F, ghi::Uses::Image | ghi::Uses::Storage)
							.name("Flipbook resize horizontal")
							.extent(Extent::rectangle(new_hw, new_hh)),
					);
					let pyramid = self.pyramids[slot_index].as_mut().expect("Pyramid exists");
					let base_image = pyramid.base_image;
					let scratch = pyramid.prepare.as_mut().expect("PrepareScratch exists");
					let horiz_set = bind_image_pair(
						&mut self.gpu.context,
						"Flipbook resize horizontal",
						&horiz.layout,
						self.sampler,
						scratch.src_image,
						horiz_image,
					);
					let vert_set = bind_image_pair(
						&mut self.gpu.context,
						"Flipbook resize vertical",
						&vert.layout,
						self.sampler,
						horiz_image,
						base_image,
					);
					scratch.resize = Some(ResizeScratch {
						horiz_width: new_hw,
						horiz_height: new_hh,
						horiz_set,
						vert_set,
					});
				}
			}
		}
	}

	/// Resolves the optional prepare, block-encoder, and alpha-coverage kernels required by `request`.
	#[allow(clippy::type_complexity)]
	fn resolve_request_kernels(
		&mut self,
		request: &ProcessRequest,
	) -> Result<
		(
			Option<(FramePrepare, PreparePass)>,
			Option<(BlockEncoding, ComputeKernel)>,
			Option<(u32, u32)>,
			Option<(ComputeKernel, ComputeKernel)>,
		),
		GPUMipError,
	> {
		let prepare_pass = match request.prepare {
			Some(prep) if prep.resizes(request.width, request.height) => {
				let (horiz, vert) = self.resize_kernels().ok_or(GPUMipError::UnsupportedRequest)?;
				Some((prep, PreparePass::Resize { horiz, vert }))
			}
			Some(prep) => {
				let kernel = self.premultiply_kernel().ok_or(GPUMipError::UnsupportedRequest)?;
				Some((prep, PreparePass::Premultiply(kernel)))
			}
			None => None,
		};
		let block_kernel = match BlockEncoding::of(request.output_format) {
			Some(encoding) => Some((encoding, self.block_kernel(encoding).ok_or(GPUMipError::UnsupportedRequest)?)),
			None => None,
		};
		let active_coverage = request.coverage.and_then(|coverage| {
			let cutoff = ((coverage.cutoff * 255.0).ceil() as u32).min(255);
			(cutoff > 0 && (request.width > 1 || request.height > 1)).then_some((coverage.channel as u32, cutoff))
		});
		let coverage_kernels = match active_coverage {
			Some(_) => Some(self.coverage_kernels().ok_or(GPUMipError::UnsupportedRequest)?),
			None => None,
		};
		Ok((prepare_pass, block_kernel, active_coverage, coverage_kernels))
	}

	/// Routes a submitted texture request through either the async BC5/BC7 ring or the synchronous level-readback path.
	fn process_request(&mut self, request: ProcessRequest) {
		let (prepare_pass, block_kernel, active_coverage, coverage_kernels) = match self.resolve_request_kernels(&request) {
			Ok(resolved) => resolved,
			Err(error) => {
				let _ = request.reply.send(Err(error));
				let _ = request.upload_return.send(request.upload);
				return;
			}
		};

		if let Some((encoding, kernel)) = block_kernel {
			self.submit_block_async(request, prepare_pass, encoding, kernel, active_coverage, coverage_kernels);
		} else {
			self.submit_levels_sync(request, prepare_pass, active_coverage, coverage_kernels);
		}
	}

	/// Submits a BC5/BC7 mip + optional prepare/coverage + encode request asynchronously on the 3-slot GPU ring.
	#[allow(clippy::too_many_arguments)]
	fn submit_block_async(
		&mut self,
		request: ProcessRequest,
		prepare_pass: Option<(FramePrepare, PreparePass)>,
		encoding: BlockEncoding,
		block_kernel: ComputeKernel,
		coverage: Option<(u32, u32)>,
		coverage_kernels: Option<(ComputeKernel, ComputeKernel)>,
	) {
		let slot_index = (self.frame_index % GPU_SLOTS as u64) as usize;
		let block_pair = (encoding, block_kernel);
		let prepare_ref = prepare_pass.as_ref().map(|(prep, pass)| (*prep, pass));
		self.prepare_pyramid(
			slot_index,
			request.width,
			request.height,
			prepare_ref,
			Some(&block_pair),
			coverage_kernels.as_ref(),
		);

		let upload_buffer = self.upload_buffers[request.upload.id].expect("Upload buffer must exist for a leased slot");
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
		let pyramid = pyramids[slot_index].as_ref().expect("Prepared pyramid must exist");
		let blocks_ptr = pyramid.blocks.as_ref().expect("Block scratch must exist for BC request").ptr;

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
						prepare_ref,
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
		prepare_pass: Option<(FramePrepare, PreparePass)>,
		coverage: Option<(u32, u32)>,
		coverage_kernels: Option<(ComputeKernel, ComputeKernel)>,
	) {
		self.drain_in_flight();
		let prepare_ref = prepare_pass.as_ref().map(|(prep, pass)| (*prep, pass));
		self.prepare_pyramid(0, request.width, request.height, prepare_ref, None, coverage_kernels.as_ref());
		let upload_buffer = self.upload_buffers[request.upload.id].expect("Upload buffer must exist for a leased slot");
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
				prepare_ref,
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

/// Uploads `upload_buffer` into the `(copy_width, copy_height)` top-left region of `target`.
fn copy_buffer_to_image(
	recording: &mut ghi::implementation::CommandBufferRecording<'_>,
	upload_buffer: ghi::BufferHandle<[u8]>,
	target: ghi::ImageHandle,
	target_width: u32,
	target_height: u32,
	copy_width: u32,
	copy_height: u32,
) {
	let layout = upload_layout(copy_width, copy_height);
	let mut copy = layout.copy(upload_buffer.into(), 0, target.into(), 0);
	if copy_width != target_width || copy_height != target_height {
		copy = copy.region(ghi::resources::image::Region {
			offset: [0, 0],
			size: [copy_width, copy_height],
		});
	}
	recording.copy_buffer_to_images(&[copy]);
}

/// Records the straight-alpha premultiply or two-pass separable triangle resize into `pyramid.base_image`.
fn record_prepare_pass(
	recording: &mut ghi::implementation::CommandBufferRecording<'_>,
	upload_buffer: ghi::BufferHandle<[u8]>,
	scratch: &PrepareScratch,
	prep: FramePrepare,
	pass: &PreparePass,
	dst_width: u32,
	dst_height: u32,
) {
	copy_buffer_to_image(
		recording,
		upload_buffer,
		scratch.src_image,
		scratch.src_width,
		scratch.src_height,
		prep.src_width,
		prep.src_height,
	);
	match pass {
		PreparePass::Premultiply(kernel) => {
			let set = scratch.premultiply_set.expect("Premultiply descriptor set must exist");
			let command = recording.bind_compute_pipeline(kernel.pipeline);
			command.bind_descriptor_sets(&[set]);
			command.write_push_constant(
				0,
				PremultiplyPushConstants {
					width: dst_width,
					height: dst_height,
					flags: prep.flags(),
				},
			);
			command.dispatch(ghi::DispatchExtent::new(
				Extent::rectangle(dst_width, dst_height),
				Extent::square(PREPARE_WORKGROUP_SIZE),
			));
		}
		PreparePass::Resize { horiz, vert } => {
			let resize = scratch
				.resize
				.as_ref()
				.expect("Resize scratch must exist for a resized request");
			{
				let command = recording.bind_compute_pipeline(horiz.pipeline);
				command.bind_descriptor_sets(&[resize.horiz_set]);
				command.write_push_constant(
					0,
					ResizeHPushConstants {
						src_width: prep.src_width,
						src_height: prep.src_height,
						dst_width,
						flags: prep.flags(),
					},
				);
				command.dispatch(ghi::DispatchExtent::new(
					Extent::rectangle(dst_width, prep.src_height),
					Extent::square(PREPARE_WORKGROUP_SIZE),
				));
			}
			{
				let command = recording.bind_compute_pipeline(vert.pipeline);
				command.bind_descriptor_sets(&[resize.vert_set]);
				command.write_push_constant(
					0,
					ResizeVPushConstants {
						dst_width,
						src_height: prep.src_height,
						dst_height,
						_pad: 0,
					},
				);
				command.dispatch(ghi::DispatchExtent::new(
					Extent::rectangle(dst_width, dst_height),
					Extent::square(PREPARE_WORKGROUP_SIZE),
				));
			}
		}
	}
}

/// Records upload, optional frame preparation (premultiply + resize), mip downsampling, optional alpha coverage
/// preservation, and optional BC5/BC7 encoding into one command buffer for the sub-rect `(width, height)` of `pyramid`.
#[allow(clippy::too_many_arguments)]
fn record_mip_pipeline(
	recording: &mut ghi::implementation::CommandBufferRecording<'_>,
	mip_kernel: &ComputeKernel,
	prepare: Option<(FramePrepare, &PreparePass)>,
	block_kernel: Option<&(BlockEncoding, ComputeKernel)>,
	coverage_kernels: Option<&(ComputeKernel, ComputeKernel)>,
	pyramid: &GPUMipScratch,
	upload_buffer: ghi::BufferHandle<[u8]>,
	width: u32,
	height: u32,
	gamma: Gamma,
	coverage: Option<(u32, u32)>,
) {
	if let Some((prep, pass)) = prepare {
		let scratch = pyramid
			.prepare
			.as_ref()
			.expect("Prepare scratch must exist for a prepared request");
		record_prepare_pass(recording, upload_buffer, scratch, prep, pass, width, height);
	} else {
		copy_buffer_to_image(
			recording,
			upload_buffer,
			pyramid.base_image,
			pyramid.width,
			pyramid.height,
			width,
			height,
		);
	}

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
				Extent::square(MIP_WORKGROUP_SIZE),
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
	for ((level, (req_w, req_h)), handle) in pyramid.levels.iter().zip(mip_extents(width, height).skip(1)).zip(readbacks) {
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
	prepare: Option<PrepareScratch>,
}

/// The `PrepareScratch` struct holds the reusable source image and descriptor sets for GPU frame premultiplication and
/// triangle resizing.
struct PrepareScratch {
	src_width: u32,
	src_height: u32,
	src_image: ghi::ImageHandle,
	premultiply_set: Option<ghi::DescriptorSetHandle>,
	resize: Option<ResizeScratch>,
}

/// The `ResizeScratch` struct holds the linear `RGBA16F` intermediate image bindings for separable triangle resizing.
struct ResizeScratch {
	horiz_width: u32,
	horiz_height: u32,
	horiz_set: ghi::DescriptorSetHandle,
	vert_set: ghi::DescriptorSetHandle,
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

/// Compiles a 2D image-to-image BESL compute kernel reading `SOURCE_SLOT` and writing `OUTPUT_SLOT`.
fn compile_image_kernel(
	context: &mut ghi::implementation::Context,
	label: &'static str,
	source: &str,
	workgroup_size: u32,
	push_constant_size: usize,
) -> Result<ComputeKernel, GPUMipError> {
	let resources = [
		ghi::ShaderResourceDescriptor::single(
			SOURCE_SLOT,
			ghi::ResourceKind::CombinedImageSampler,
			ghi::AccessPolicies::READ,
		),
		ghi::ShaderResourceDescriptor::single(OUTPUT_SLOT, ghi::ResourceKind::StorageImage, ghi::AccessPolicies::WRITE),
	];
	create_besl_compute_kernel(
		context,
		label,
		source,
		Extent::square(workgroup_size),
		resources,
		push_constant_size,
	)
	.map_err(GPUMipError::from)
}

/// Allocates and writes a descriptor set binding `source` as a sampled image and `destination` as a storage image.
fn bind_image_pair(
	context: &mut ghi::implementation::Context,
	label: &'static str,
	layout: &ghi::DescriptorSetLayout,
	sampler: ghi::SamplerHandle,
	source: ghi::ImageHandle,
	destination: ghi::ImageHandle,
) -> ghi::DescriptorSetHandle {
	let descriptor_set = context.create_descriptor_set(Some(label), layout);
	context.write(&[
		ghi::DescriptorWrite::combined_image_sampler(descriptor_set, SOURCE_SLOT, source, sampler, ghi::Layouts::Read),
		ghi::DescriptorWrite::image(descriptor_set, OUTPUT_SLOT, destination, ghi::Layouts::General),
	]);
	descriptor_set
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
		ghi::resources::image::Builder::new(
			ghi::Formats::RGBA8UNORM,
			ghi::Uses::Image | ghi::Uses::Storage | ghi::Uses::TransferDestination,
		)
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
			let descriptor_set = bind_image_pair(context, "Material mip level", layout, sampler, source, image);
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
		prepare: None,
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
	// SAFETY: The buffer was just created and is not in flight.
	#[allow(unsafe_code)]
	let mapping = unsafe { context.map_unsynchronized(buffer) };
	// SAFETY: The buffer remains mapped and unaliased while we extract its base pointer for readback after GPU
	// synchronization completes.
	#[allow(unsafe_code)]
	let ptr =
		NonNull::new(unsafe { mapping.into_bytes() }.as_mut_ptr()).expect("Mapped block readback buffer must be non-null");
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

#[repr(C)]
#[derive(Clone, Copy, bytemuck::Pod, bytemuck::Zeroable)]
struct PremultiplyPushConstants {
	width: u32,
	height: u32,
	flags: u32,
}

#[repr(C)]
#[derive(Clone, Copy, bytemuck::Pod, bytemuck::Zeroable)]
struct ResizeHPushConstants {
	src_width: u32,
	src_height: u32,
	dst_width: u32,
	flags: u32,
}

#[repr(C)]
#[derive(Clone, Copy, bytemuck::Pod, bytemuck::Zeroable)]
struct ResizeVPushConstants {
	dst_width: u32,
	src_height: u32,
	dst_height: u32,
	_pad: u32,
}

const GPU_MIP_KERNEL: &str = r#"
source: descriptor<{ type: Texture2D, binding: 0, access: read }>;
destination: descriptor<{ type: StorageImage<rgba8>, binding: 1, access: write }>;

push_constant: push_constant {
	source_width: u32,
	source_height: u32,
	destination_width: u32,
	destination_height: u32,
	srgb: u32,
}

srgb_to_linear_channel: fn (value: f32) -> f32 {
	return when value <= 0.04045 {
		true => { value / 12.92 }
		false => { pow((value + 0.055) / 1.055, 2.4) }
	};
}

linear_to_srgb_channel: fn (value: f32) -> f32 {
	return when value <= 0.0031308 {
		true => { value * 12.92 }
		false => { 1.055 * pow(value, 1.0 / 2.4) - 0.055 }
	};
}

srgb_to_linear: fn (color: vec4f) -> vec3f {
	return vec3f(
		srgb_to_linear_channel(color.x),
		srgb_to_linear_channel(color.y),
		srgb_to_linear_channel(color.z)
	);
}

linear_to_srgb: fn (color: vec3f) -> vec3f {
	return vec3f(
		linear_to_srgb_channel(color.x),
		linear_to_srgb_channel(color.y),
		linear_to_srgb_channel(color.z)
	);
}

main: fn (input: StageInput) -> void {
	let p: vec2u = input.thread_id;
	when p.x >= push_constant.destination_width || p.y >= push_constant.destination_height {
		true => {
			return;
		}
		false => {}
	}

	let max_x: u32 = push_constant.source_width - 1;
	let max_y: u32 = push_constant.source_height - 1;
	let x0: u32 = min(p.x * 2, max_x);
	let x1: u32 = min(p.x * 2 + 1, max_x);
	let y0: u32 = min(p.y * 2, max_y);
	let y1: u32 = min(p.y * 2 + 1, max_y);

	let a: vec4f = fetch(source, vec2u(x0, y0));
	let b: vec4f = fetch(source, vec2u(x1, y0));
	let c: vec4f = fetch(source, vec2u(x0, y1));
	let d: vec4f = fetch(source, vec2u(x1, y1));

	let result: vec4f = (a + b + c + d) * 0.25;
	when push_constant.srgb != 0 {
		true => {
			let rgb: vec3f = linear_to_srgb((srgb_to_linear(a) + srgb_to_linear(b) + srgb_to_linear(c) + srgb_to_linear(d)) * 0.25);
			result = vec4f(rgb.x, rgb.y, rgb.z, result.w);
		}
		false => {}
	}
	write(destination, p, result);
}
"#;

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
		let coverage = Coverage { channel: 0, cutoff: 0.5 };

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
			max_diff <= 4,
			"GPU coverage-preserved mips should match CPU reference closely (max channel diff: {max_diff})"
		);
	}

	#[crate::r#async::test]
	async fn gpu_frame_prepare_premultiply_and_resize_match_cpu_reference() {
		let Ok(generator) = MaterialMipGenerator::try_with_default_gpu() else {
			return;
		};
		let src_extent = Extent::rectangle(64, 48);
		let dst_extent = Extent::rectangle(16, 12);
		let straight_rgba = test_image(src_extent.width(), src_extent.height(), true);

		// 1. Same-size premultiply + BC7SRGB on GPU vs CPU `prepare_frame`.
		let mut lease = generator
			.acquire_upload(src_extent.width(), src_extent.height())
			.await
			.expect("upload lease should be acquired");
		lease.write_compact(&straight_rgba);
		let gpu_same = generator
			.submit_prepared_nonblocking(
				lease,
				Some(super::FramePrepare {
					src_width: src_extent.width(),
					src_height: src_extent.height(),
					swizzle_bgra: false,
					force_opaque: false,
				}),
				src_extent.width(),
				src_extent.height(),
				Formats::BC7SRGB,
				Gamma::SRGB,
				None,
			)
			.expect("GPU same-size prepare should submit");
		generator.flush();
		let gpu_same = gpu_same.await.unwrap().expect("GPU same-size prepare should finish");
		let cpu_same =
			crate::processing::processors::flipbook::prepare_frame(&straight_rgba, src_extent, src_extent, std::alloc::Global);
		let base_blocks = (src_extent.width().div_ceil(4) * src_extent.height().div_ceil(4)) as usize;
		let decoded_same = decode_image(
			src_extent.width(),
			src_extent.height(),
			&gpu_same.as_chunks::<16>().0[..base_blocks],
		);
		let mut cpu_same_bc7 = vec![0u8; gpu_same.len()];
		crate::resources::image::mips::encode_mip_chain_cpu(
			Formats::BC7SRGB,
			Gamma::SRGB,
			src_extent.width(),
			src_extent.height(),
			&cpu_same.data,
			&mut cpu_same_bc7,
			None,
		)
		.expect("CPU BC7 chain should encode");
		let cpu_decoded_same = decode_image(
			src_extent.width(),
			src_extent.height(),
			&cpu_same_bc7.as_chunks::<16>().0[..base_blocks],
		);
		let (gpu_same_psnr, cpu_same_psnr) = (
			psnr(&cpu_same.data, &decoded_same, 4),
			psnr(&cpu_same.data, &cpu_decoded_same, 4),
		);
		assert!(
			gpu_same_psnr > cpu_same_psnr - 0.5,
			"GPU premultiplied BC7 base level should match CPU prepare_frame ({gpu_same_psnr:.2} dB vs CPU {cpu_same_psnr:.2} dB)"
		);

		// 2. Downscale + BGRA swizzle + premultiply + BC7SRGB on GPU vs CPU `prepare_frame`.
		let mut straight_bgra = straight_rgba.clone();
		for texel in straight_bgra.as_chunks_mut::<4>().0 {
			texel.swap(0, 2);
		}
		let mut lease = generator
			.acquire_upload(src_extent.width(), src_extent.height())
			.await
			.expect("upload lease should be acquired");
		lease.write_compact(&straight_bgra);
		let gpu_resized = generator
			.submit_prepared_nonblocking(
				lease,
				Some(super::FramePrepare {
					src_width: src_extent.width(),
					src_height: src_extent.height(),
					swizzle_bgra: true,
					force_opaque: false,
				}),
				dst_extent.width(),
				dst_extent.height(),
				Formats::BC7SRGB,
				Gamma::SRGB,
				None,
			)
			.expect("GPU resized prepare should submit");
		generator.flush();
		let gpu_resized = gpu_resized.await.unwrap().expect("GPU resized prepare should finish");
		let cpu_resized =
			crate::processing::processors::flipbook::prepare_frame(&straight_rgba, src_extent, dst_extent, std::alloc::Global);
		let dst_blocks = (dst_extent.width().div_ceil(4) * dst_extent.height().div_ceil(4)) as usize;
		let decoded_resized = decode_image(
			dst_extent.width(),
			dst_extent.height(),
			&gpu_resized.as_chunks::<16>().0[..dst_blocks],
		);
		let mut cpu_resized_bc7 = vec![0u8; gpu_resized.len()];
		crate::resources::image::mips::encode_mip_chain_cpu(
			Formats::BC7SRGB,
			Gamma::SRGB,
			dst_extent.width(),
			dst_extent.height(),
			&cpu_resized.data,
			&mut cpu_resized_bc7,
			None,
		)
		.expect("CPU resized BC7 chain should encode");
		let cpu_decoded_resized = decode_image(
			dst_extent.width(),
			dst_extent.height(),
			&cpu_resized_bc7.as_chunks::<16>().0[..dst_blocks],
		);
		let (gpu_resized_psnr, cpu_resized_psnr) = (
			psnr(&cpu_resized.data, &decoded_resized, 4),
			psnr(&cpu_resized.data, &cpu_decoded_resized, 4),
		);
		assert!(
			gpu_resized_psnr > cpu_resized_psnr - 0.5,
			"GPU BGRA-swizzled resized BC7 base level should match CPU prepare_frame ({gpu_resized_psnr:.2} dB vs CPU {cpu_resized_psnr:.2} dB)"
		);

		// 3. Exact linear-light premultiply check on a uniform half-transparent red patch (lossless in BC7).
		let uniform_bgra = [0u8, 0, 255, 128].repeat(16 * 16);
		let mut lease = generator
			.acquire_upload(16, 16)
			.await
			.expect("upload lease should be acquired");
		lease.write_compact(&uniform_bgra);
		let gpu_uniform = generator
			.submit_prepared_nonblocking(
				lease,
				Some(super::FramePrepare {
					src_width: 16,
					src_height: 16,
					swizzle_bgra: true,
					force_opaque: false,
				}),
				8,
				8,
				Formats::BC7SRGB,
				Gamma::SRGB,
				None,
			)
			.expect("GPU uniform prepare should submit");
		generator.flush();
		let gpu_uniform = gpu_uniform.await.unwrap().expect("GPU uniform prepare should finish");
		let decoded_uniform = decode_image(8, 8, &gpu_uniform.as_chunks::<16>().0[..4]);
		let expected_red = (utils::color::linear_to_srgb(128.0 / 255.0) * 255.0).round() as u8;
		assert!(
			decoded_uniform[0].abs_diff(expected_red) <= 2
				&& decoded_uniform[1] <= 1
				&& decoded_uniform[2] <= 1
				&& decoded_uniform[3].abs_diff(128) <= 2,
			"GPU linear premultiply mismatch: got {:?}, expected [{expected_red}, 0, 0, 128]",
			&decoded_uniform[..4]
		);
	}
}
