//! The loading timeline: one context and one copy queue that batch every lane's uploads.

#![expect(
	clippy::disallowed_types,
	reason = "Not given one owner yet; see \"Give the remaining shared state one owner\" in todo.md"
)]

use std::{
	collections::VecDeque,
	path::PathBuf,
	sync::{
		Arc,
		atomic::{AtomicUsize, Ordering},
	},
	time::{Duration, Instant},
};

use ghi::{
	context::{Context as _, ContextCreate as _},
	io::{ResourceIoContext as _, ResourceIoQueue as _, ResourceIoTicket as _},
	submission::{
		command_buffer::TransferRecording as _,
		queue::{FrameRequest, Queue as _, QueueExecution as _},
	},
};
use resource_management::parameters::Parameters;
use smallvec::SmallVec;
use utils::{Extent, r#async::oneshot};

use crate::rendering::{
	GraphicsDevice,
	resources::loading::{StagingLease, UploadStagingArena, UploadStagingWorker},
};

/// How long a batch collects uploads before the loader submits it, unless staging runs out first.
const DEFAULT_BATCH_WINDOW: Duration = Duration::from_millis(4);
/// How often the loader checks native reads while they run.
const POLL_INTERVAL: Duration = Duration::from_millis(1);
/// How long idle native I/O file handles stay cached for back-to-back mip refinements before being closed.
const IO_FILE_CACHE_IDLE_TIMEOUT: Duration = Duration::from_millis(100);
/// Maximum number of idle native I/O file handles retained between progressive mip loads.
const MAX_CACHED_IO_FILES: usize = 160;
/// The staging capacity that every lane of every pipeline shares.
///
/// It bounds one upload: a mesh loads the streams of every level it needs in one lease, so this must hold the largest
/// mesh an application draws, such as the ground of a large terrain.
const STAGING_BYTE_COUNT: usize = 256 * 1024 * 1024;

/// The `Loader` struct owns the loading timeline: its context, its copy queue, and the staging memory lanes share.
///
/// Lanes hand it uploads as plain data and wait for its answer without blocking their thread. On a thread of its
/// own, it collects uploads into one batch until the batch window elapses, staging runs out, or every busy lane is
/// waiting on it, and submits the batch as one workload on the copy queue, which returns once the copies landed.
/// Then it answers each lane. Finished images leave the loader context as [`ghi::implementation::DetachedImage`]
/// values. Lanes report them to the render thread, which interns them when it adopts the notification. The render
/// thread never waits on the loader.
///
/// Create it with [`Self::new`], import every render buffer that lanes append to with [`Self::import_buffer`], and
/// create lanes with [`Self::spawn`]. Next, start it with [`Self::run`] on the thread that runs the lanes.
/// See the [loading timeline design](/docs/develop/rendering/loading) for the batching and staging rules.
pub struct Loader {
	pub(super) batcher: Batcher,
	staging_worker: UploadStagingWorker,
	/// Cloned into every lane, and dropped when the loader starts so the channel closes once the last lane is gone.
	pub(super) uploads: flume::Sender<UploadRequest>,
}

impl Loader {
	/// Creates the loader context on `device`'s copy queue and the staging memory lanes share. Native reads go through
	/// `io_queue`, from [`GraphicsDevice::create_io_queue`], which [`Self::run`] hands back once the loader stops.
	///
	/// # Parameters
	/// Read from `parameters`, the `render.loading` subtree of the application's:
	/// - `batch-window`: Milliseconds a batch collects uploads before the loader submits it. Defaults to 4.
	pub fn new(
		device: &GraphicsDevice,
		parameters: impl Parameters,
		io_queue: Option<ghi::implementation::ResourceIoQueue>,
	) -> Self {
		Self::with_staging_bytes(device, parameters, io_queue, STAGING_BYTE_COUNT)
	}

	/// Creates a loader like [`Self::new`] with a custom upload staging buffer size in bytes.
	pub(crate) fn with_staging_bytes(
		device: &GraphicsDevice,
		parameters: impl Parameters,
		io_queue: Option<ghi::implementation::ResourceIoQueue>,
		staging_bytes: usize,
	) -> Self {
		let mut context = device.create_context();
		let queue = device.copy_queue();
		context.set_frames_in_flight(ghi::MAX_FRAMES_IN_FLIGHT as u8);
		let copy_slots = std::array::from_fn(|_| {
			(
				context.queue(queue).create_command_buffer(Some("Loader Batch")),
				context.create_synchronizer(Some("Loader Batch"), false),
			)
		});
		let (staging_buffer, staging, staging_worker) =
			UploadStagingArena::create(&mut context, staging_bytes, "Loader Staging Buffer");
		let batch_window = parameters
			.get_parameter("batch-window")
			.and_then(|parameter| parameter.parse::<f64>().ok())
			.filter(|milliseconds| milliseconds.is_finite() && *milliseconds >= 0.0)
			.map_or(DEFAULT_BATCH_WINDOW, |milliseconds| {
				Duration::from_secs_f64(milliseconds / 1000.0)
			});
		let (uploads, requests) = flume::unbounded();

		Self {
			batcher: Batcher {
				context,
				queue,
				copy_slots,
				next_copy_slot: 0,
				copy_frame_index: 0,
				in_flight: VecDeque::with_capacity(ghi::MAX_FRAMES_IN_FLIGHT),
				staging_buffer,
				staging,
				io_queue,
				requests,
				busy_lanes: Arc::new(AtomicUsize::new(0)),
				batch_window,
				pending: Vec::new(),
				reads: Vec::new(),
				cached_files: VecDeque::new(),
				image_copies: Vec::new(),
				buffer_copies: Vec::new(),
			},
			staging_worker,
			uploads,
		}
	}

	/// Imports a buffer the render context shared, so lanes can append to it with [`BufferRegion`] copies.
	///
	/// Next, pass the returned handle to the lanes that write the buffer.
	pub fn import_buffer<T: ?Sized>(&mut self, buffer: ghi::implementation::SharedBuffer<T>) -> ghi::BufferHandle<T> {
		self.batcher.context.import_buffer(buffer)
	}

	/// Starts the staging worker on `runtime` and the batcher on a thread of its own.
	///
	/// Run it on the thread that runs the lanes. The batcher waits for the GPU at every batch, so it never shares that
	/// thread. The loader stops once every lane is gone and its last batch is finished.
	///
	/// Returns the batcher's thread, which ends with the I/O queue [`Self::new`] was given. An owner that lends its
	/// queue to one loader after another joins it once the lanes are gone; one that lives as long as its loader drops
	/// it.
	pub fn run(self, runtime: &compio::runtime::Runtime) -> std::thread::JoinHandle<Option<ghi::implementation::ResourceIoQueue>> {
		let Self {
			batcher,
			staging_worker,
			uploads,
		} = self;
		drop(uploads);
		runtime.spawn(staging_worker.run()).detach();
		std::thread::Builder::new()
			.name("Loader Batcher".to_string())
			.spawn(move || batcher.run())
			.expect("Failed to start the loader batcher thread. The most likely cause is that the process ran out of threads. Free some threads, or raise the process's thread limit.")
	}

	/// Starts the staging worker on `runtime` and the batcher on its own thread, returning a [`RunningLoader`] that
	/// keeps the batcher alive so subsequent bakes can spawn new lane pools on the same copy context and staging arena.
	pub(crate) fn start(self, runtime: &compio::runtime::Runtime) -> RunningLoader {
		let Self {
			batcher,
			staging_worker,
			uploads,
		} = self;
		let staging = batcher.staging.clone();
		let busy_lanes = batcher.busy_lanes.clone();
		runtime.spawn(staging_worker.run()).detach();
		let batcher = std::thread::Builder::new()
			.name("Loader Batcher".to_string())
			.spawn(move || batcher.run())
			.expect("Failed to start the loader batcher thread. The most likely cause is that the process ran out of threads. Free some threads, or raise the process's thread limit.");
		RunningLoader {
			staging,
			busy_lanes,
			uploads: Some(uploads),
			batcher: Some(batcher),
		}
	}
}

/// The `RunningLoader` struct keeps a started [`Loader`] alive across multiple short-lived lane pools, so sequential
/// bakes reuse its copy context, staging arena, batcher thread, and native I/O queue.
///
/// Spawn per-bake lanes with [`Self::spawn`] and reclaim the I/O queue with [`Self::shutdown`].
pub(crate) struct RunningLoader {
	pub(super) staging: Arc<UploadStagingArena>,
	pub(super) busy_lanes: Arc<AtomicUsize>,
	pub(super) uploads: Option<flume::Sender<UploadRequest>>,
	batcher: Option<std::thread::JoinHandle<Option<ghi::implementation::ResourceIoQueue>>>,
}

impl RunningLoader {
	/// Stops the batcher thread once all active lanes have dropped and returns the native I/O queue it held.
	pub(crate) fn shutdown(mut self) -> Option<ghi::implementation::ResourceIoQueue> {
		self.uploads.take();
		self.batcher.take().and_then(|thread| thread.join().ok().flatten())
	}
}

impl Drop for RunningLoader {
	fn drop(&mut self) {
		self.uploads.take();
		if let Some(thread) = self.batcher.take() {
			let _ = thread.join();
		}
	}
}

/// The `ImageDescription` struct names and shapes one image the loader creates for an upload.
///
/// Loader images live in device memory, never change size, and are sampled once their upload completes.
pub struct ImageDescription {
	pub name: String,
	pub format: ghi::Formats,
	pub extent: Extent,
	pub mip_levels: u32,
	/// How many same-sized layers the image holds, such as a flipbook's frames. Ignored when [`Self::cube`] is set.
	pub array_layers: u32,
	/// Whether the image has six layers that shaders sample as a cube.
	pub cube: bool,
}

impl ImageDescription {
	/// Returns the GHI builder for this image. The builder's defaults already make it static and device-only.
	///
	/// Loaded images are transfer sources too, so tests and debugging tools can read back what a load uploaded.
	fn builder(&self) -> ghi::resources::image::Builder<'_> {
		let builder = ghi::resources::image::Builder::new(
			self.format,
			ghi::Uses::Image | ghi::Uses::TransferDestination | ghi::Uses::TransferSource,
		)
		.name(&self.name)
		.extent(self.extent)
		.mip_levels(self.mip_levels);
		if self.cube {
			builder.cube_compatible()
		} else if self.array_layers > 1 {
			builder.array_layers(std::num::NonZeroU32::new(self.array_layers))
		} else {
			builder
		}
	}
}

/// The `ImageRegion` struct places one mip of an image upload inside its staging lease.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct ImageRegion {
	/// The byte offset from the start of the staging lease.
	pub offset: usize,
	pub bytes_per_row: usize,
	pub bytes_per_image: usize,
	pub mip_level: u32,
}

/// The `ImageUpload` struct pairs one image with the staged mips that fill it.
pub struct ImageUpload {
	pub description: ImageDescription,
	pub regions: SmallVec<[ImageRegion; 16]>,
}

/// The `BufferRegion` struct copies one staged byte range into a render buffer the loader imported.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct BufferRegion {
	/// The byte offset from the start of the staging lease.
	pub offset: usize,
	/// A handle returned by [`Loader::import_buffer`].
	pub destination: ghi::BaseBufferHandle,
	pub destination_offset: usize,
	pub size: usize,
}

/// The `NativeImageUpload` struct fills one image straight from a file through the device's native I/O queue.
pub struct NativeImageUpload {
	pub description: ImageDescription,
	pub path: PathBuf,
	pub compression: ghi::io::ResourceIoCompression,
	pub regions: SmallVec<[NativeImageRegion; 16]>,
}

/// The `NativeImageRegion` struct locates one band of rows of a mip inside a native file.
///
/// Texture loading creates one per mip for a container the GPU API addresses by decoded offset, or one per stored
/// block for a block-addressed payload. The loader asks the device for the source pitches, so the region carries only
/// where the bytes are and which texels they fill.
#[derive(Clone, Copy, Debug)]
pub struct NativeImageRegion {
	/// The byte offset of the region in the file's decoded stream.
	pub file_offset: usize,
	/// The physical offset and size of the region's independent block, for APIs that load blocks.
	pub stored: Option<(u64, usize)>,
	pub mip_level: u32,
	/// The layer the region fills.
	pub array_layer: u32,
	/// The first texel row of the mip the region fills.
	pub first_row: u32,
	/// The texels the region fills, starting at `first_row`.
	pub extent: Extent,
}

/// The `UploadRequest` enum carries one lane's upload and the channel its result goes back through.
pub(super) enum UploadRequest {
	/// Creates images and fills them, and any imported buffers, from one staging lease.
	Staged(StagedUpload),
	NativeImage {
		upload: NativeImageUpload,
		reply: oneshot::Sender<Result<ghi::implementation::DetachedImage, String>>,
	},
}

/// The `StagedUpload` struct is one lane's upload from a staging lease, which waits in a batch until its copies land.
pub(super) struct StagedUpload {
	pub(super) staging: StagingLease,
	pub(super) images: SmallVec<[ImageUpload; 2]>,
	pub(super) buffers: SmallVec<[BufferRegion; 16]>,
	pub(super) reply: oneshot::Sender<SmallVec<[ghi::implementation::DetachedImage; 2]>>,
}

/// The `NativeRead` struct keeps what one submitted native image upload owns until its ticket is terminal.
struct NativeRead {
	image: ghi::ImageHandle,
	/// The file the reads come from, returned to [`Batcher::cached_files`] or closed once they finish.
	path: PathBuf,
	compression: ghi::io::ResourceIoCompression,
	file: ghi::io::ResourceIoFileHandle,
	ticket: ghi::implementation::ResourceIoTicket,
	/// The image's name, which reports name the texture by.
	name: String,
	reply: oneshot::Sender<Result<ghi::implementation::DetachedImage, String>>,
}

/// One staged upload's images, staging lease, and reply channel held while its GPU copy batch is in flight.
type StagedAnswer = (
	SmallVec<[ghi::ImageHandle; 2]>,
	StagingLease,
	oneshot::Sender<SmallVec<[ghi::implementation::DetachedImage; 2]>>,
);

/// The `Batcher` struct is the running half of a [`Loader`]: it collects uploads, submits them in batches, and
/// answers the lanes once they landed.
pub(super) struct Batcher {
	context: ghi::implementation::Context,
	/// The copy queue every batch runs on.
	queue: ghi::QueueHandle,
	/// Pre-allocated command buffer and synchronizer per ring slot for non-blocking staged copy batches.
	copy_slots: [(ghi::CommandBufferHandle, ghi::SynchronizerHandle); ghi::MAX_FRAMES_IN_FLIGHT],
	next_copy_slot: usize,
	copy_frame_index: u64,
	/// Submitted staged copy batches awaiting GPU completion, oldest first.
	in_flight: VecDeque<(usize, SmallVec<[StagedAnswer; 16]>)>,
	staging_buffer: ghi::BaseBufferHandle,
	pub(super) staging: Arc<UploadStagingArena>,
	io_queue: Option<ghi::implementation::ResourceIoQueue>,
	requests: flume::Receiver<UploadRequest>,
	/// How many lanes are loading a resource right now, across every pipeline.
	pub(super) busy_lanes: Arc<AtomicUsize>,
	batch_window: Duration,
	/// Staged uploads collected for the next batch.
	pending: Vec<StagedUpload>,
	/// Native image reads that haven't finished.
	reads: Vec<NativeRead>,
	/// Idle native I/O file handles cached briefly so coarse→full mip loads reuse the opened decompression context.
	cached_files: VecDeque<(PathBuf, ghi::io::ResourceIoCompression, ghi::io::ResourceIoFileHandle)>,
	/// Copy lists rebuilt for every batch. They keep their storage so collecting a batch allocates nothing.
	image_copies: Vec<ghi::BufferImageCopyDescriptor>,
	buffer_copies: Vec<ghi::BufferCopyDescriptor>,
}

impl Batcher {
	/// Collects uploads into batches and submits them on the copy queue until every lane is gone.
	///
	/// A batch is due once its window elapsed, staging ran out, or every busy lane already waits on an upload, since
	/// waiting then would only delay the lanes. Once every lane is gone none is busy, so the last batch is due at
	/// once. Submitting a batch returns once its copies landed, so the next batch collects while lanes wait on this
	/// thread's answer, not while the GPU copies.
	///
	/// Returns the I/O queue with none of this loader's files left open on it, for its owner to lend again.
	fn run(mut self) -> Option<ghi::implementation::ResourceIoQueue> {
		self.collect();
		self.close_cached_files();
		self.io_queue.take()
	}

	/// Runs the loop of [`Self::run`], and returns once every lane is gone and nothing is in flight.
	fn collect(&mut self) {
		let requests = self.requests.clone();
		let mut opened = Instant::now();
		let mut open = true;
		loop {
			// Sleep until a lane uploads while nothing waits; otherwise check again by the next deadline.
			let mut timed_out = false;
			let request = if self.pending.is_empty() && self.reads.is_empty() && self.in_flight.is_empty() {
				if !self.cached_files.is_empty() {
					match requests.recv_timeout(IO_FILE_CACHE_IDLE_TIMEOUT) {
						Ok(request) => Some(request),
						Err(flume::RecvTimeoutError::Timeout) => {
							self.close_cached_files();
							continue;
						}
						Err(flume::RecvTimeoutError::Disconnected) => {
							self.close_cached_files();
							return;
						}
					}
				} else {
					// Once every lane is gone the channel is closed, so this returns at once.
					let Ok(request) = requests.recv() else {
						return;
					};
					Some(request)
				}
			} else {
				// Native reads and in-flight staged copies finish on their own, so check again by the next deadline.
				let window_left = self.batch_window.saturating_sub(opened.elapsed());
				let timeout = match (self.pending.is_empty(), self.reads.is_empty() && self.in_flight.is_empty()) {
					(true, _) => POLL_INTERVAL,
					(false, true) => window_left,
					(false, false) => window_left.min(POLL_INTERVAL),
				};
				if !open {
					// No lane is left to send anything; drain in-flight copies and sleep briefly while native reads run.
					self.drain_in_flight();
					if !self.reads.is_empty() {
						std::thread::sleep(timeout);
					}
					None
				} else {
					match requests.recv_timeout(timeout) {
						Ok(request) => Some(request),
						Err(flume::RecvTimeoutError::Timeout) => {
							timed_out = true;
							None
						}
						Err(flume::RecvTimeoutError::Disconnected) => {
							open = false;
							None
						}
					}
				}
			};
			for request in request.into_iter().chain(requests.try_iter()) {
				if self.pending.is_empty() {
					opened = Instant::now();
				}
				self.accept(request);
			}

			self.finish_reads();
			let in_flight_uploads: usize = self.in_flight.iter().map(|(_, answers)| answers.len()).sum();
			// Each busy lane waits on at most one upload of its own, so this many uploads means none can join.
			let every_lane_waits =
				self.pending.len() + self.reads.len() + in_flight_uploads >= self.busy_lanes.load(Ordering::Acquire);
			let due = opened.elapsed() >= self.batch_window || self.staging.is_exhausted() || every_lane_waits || !open;
			if !self.pending.is_empty() && due {
				self.dispatch();
			}
			// Retire the oldest in-flight staged copy when staging is exhausted, lanes are waiting on it, no new
			// requests arrived during the coalesce timeout, or shutdown began.
			if !self.in_flight.is_empty()
				&& (self.staging.is_exhausted() || (self.pending.is_empty() && every_lane_waits) || timed_out || !open)
			{
				self.retire_oldest();
			}
		}
	}

	/// Queues a staged upload for the next batch, or starts a native read.
	fn accept(&mut self, request: UploadRequest) {
		match request {
			UploadRequest::Staged(upload) => self.pending.push(upload),
			UploadRequest::NativeImage { upload, reply } => {
				if let Err((reply, error)) = self.submit_native(upload, reply) {
					let _ = reply.send(Err(error));
				}
			}
		}
	}

	/// Creates every image of the pending batch, records all of its copies in one workload, and answers every lane
	/// once it landed.
	///
	/// A lane that stopped waiting drops its images when its reply fails to send.
	fn dispatch(&mut self) {
		let mut pending = std::mem::take(&mut self.pending);
		let mut answers = SmallVec::<[_; 16]>::new();
		for StagedUpload {
			staging,
			images,
			buffers,
			reply,
		} in pending.drain(..)
		{
			let base = staging.offset();
			let mut handles = SmallVec::<[ghi::ImageHandle; 2]>::new();
			for upload in &images {
				let image = self.context.build_image(upload.description.builder());
				self.image_copies.extend(upload.regions.iter().map(|region| {
					ghi::BufferImageCopyDescriptor::new(
						self.staging_buffer,
						base + region.offset,
						region.bytes_per_row,
						region.bytes_per_image,
						image.into(),
						region.mip_level,
					)
				}));
				handles.push(image);
			}
			self.buffer_copies.extend(buffers.iter().map(|region| {
				ghi::BufferCopyDescriptor::new(
					self.staging_buffer,
					base + region.offset,
					region.destination,
					region.destination_offset,
					region.size,
				)
			}));
			answers.push((handles, staging, reply));
		}
		self.pending = pending;

		if self.in_flight.len() == ghi::MAX_FRAMES_IN_FLIGHT {
			self.retire_oldest();
		}
		let slot = self.next_copy_slot;
		self.next_copy_slot = (slot + 1) % ghi::MAX_FRAMES_IN_FLIGHT;
		let frame_index = self.copy_frame_index;
		self.copy_frame_index += 1;
		let (command_buffer, synchronizer) = self.copy_slots[slot];

		let (buffer_copies, image_copies) = (&self.buffer_copies, &self.image_copies);
		self.context.queue(self.queue).execute(
			Some(FrameRequest::new(frame_index, synchronizer)),
			&[],
			synchronizer,
			|execution| {
				execution.record(command_buffer, |recording| {
					recording.copy_buffers(buffer_copies);
					recording.copy_buffer_to_images(image_copies);
				});
				[]
			},
		);
		self.image_copies.clear();
		self.buffer_copies.clear();
		self.in_flight.push_back((slot, answers));
	}

	/// Waits for the oldest in-flight staged copy batch, releases its staging leases, and answers its lanes.
	fn retire_oldest(&mut self) {
		let Some((slot, answers)) = self.in_flight.pop_front() else {
			return;
		};
		let (_, synchronizer) = self.copy_slots[slot];
		self.context.wait_for_synchronizer(synchronizer);
		for (images, staging, reply) in answers {
			drop(staging);
			let images = images.into_iter().map(|image| self.context.export_image(image)).collect();
			let _ = reply.send(images);
		}
	}

	/// Retires every in-flight staged copy batch in submission order.
	fn drain_in_flight(&mut self) {
		while !self.in_flight.is_empty() {
			self.retire_oldest();
		}
	}

	/// Answers the lanes whose native reads finished, with their images or with why a read failed.
	fn finish_reads(&mut self) {
		let mut index = 0;
		while index < self.reads.len() {
			let status = self.reads[index].ticket.status();
			if status == ghi::io::ResourceIoStatus::Pending {
				index += 1;
				continue;
			}
			let NativeRead {
				image,
				path,
				compression,
				file,
				ticket,
				name,
				reply,
			} = self.reads.swap_remove(index);
			let image = self.context.export_image(image);
			// Skip blocking `ticket.wait()` when the command buffer already reported completion; only call `wait()` on
			// error/cancellation to retrieve the backend error detail.
			let result = if status == ghi::io::ResourceIoStatus::Complete {
				Ok(())
			} else {
				ticket.wait()
			};
			if result.is_ok() && self.io_queue.is_some() {
				self.return_cached_file(path, compression, file);
			} else if let Some(queue) = &mut self.io_queue {
				queue.close_file(file);
			}
			let result = match result {
				Ok(()) => {
					log::debug!("Streamed texture '{name}' through native I/O.");
					Ok(image)
				}
				Err(error) => Err(format!(
					"Texture I/O failed for {name}. The most likely cause is unreadable or incompatible compressed texture data. {error}"
				)),
			};
			let _ = reply.send(result);
		}
	}

	/// Checks out a cached native file handle for `(path, compression)` if one is idle.
	fn take_cached_file(
		&mut self,
		path: &std::path::Path,
		compression: ghi::io::ResourceIoCompression,
	) -> Option<ghi::io::ResourceIoFileHandle> {
		let index = self
			.cached_files
			.iter()
			.position(|(cached_path, cached_compression, _)| cached_path == path && *cached_compression == compression)?;
		self.cached_files.remove(index).map(|(_, _, handle)| handle)
	}

	/// Keeps a finished native file handle briefly for a follow-up mip refinement, evicting the oldest if at capacity.
	fn return_cached_file(
		&mut self,
		path: PathBuf,
		compression: ghi::io::ResourceIoCompression,
		file: ghi::io::ResourceIoFileHandle,
	) {
		if self.cached_files.len() >= MAX_CACHED_IO_FILES
			&& let Some((_, _, oldest)) = self.cached_files.pop_front()
			&& let Some(queue) = &mut self.io_queue
		{
			queue.close_file(oldest);
		}
		self.cached_files.push_back((path, compression, file));
	}

	/// Closes every cached idle native file handle so steady-state execution holds no extra file descriptors.
	fn close_cached_files(&mut self) {
		if let Some(queue) = &mut self.io_queue {
			for (_, _, file) in self.cached_files.drain(..) {
				queue.close_file(file);
			}
		} else {
			self.cached_files.clear();
		}
	}

	/// Creates the image for a native upload, opens its file (or reuses a cached handle), and submits one read per mip
	/// on the native I/O queue, which [`Self::finish_reads`] answers on `reply` once they finish.
	fn submit_native(
		&mut self,
		upload: NativeImageUpload,
		reply: oneshot::Sender<Result<ghi::implementation::DetachedImage, String>>,
	) -> Result<(), (oneshot::Sender<Result<ghi::implementation::DetachedImage, String>>, String)> {
		let name = upload.description.name.as_str();
		let cached = self.take_cached_file(&upload.path, upload.compression);
		let Some(queue) = self.io_queue.as_mut() else {
			return Err((
				reply,
				format!(
					"Texture native I/O is unavailable for {name}. The most likely cause is that the device has no native storage queue."
				),
			));
		};
		let file = match cached {
			Some(file) => file,
			None => match queue.open_file(
				ghi::io::ResourceIoFileDescriptor::new(&upload.path)
					.compression(upload.compression)
					.name(name),
			) {
				Ok(file) => file,
				Err(error) => {
					return Err((
						reply,
						format!(
							"Texture I/O file could not be opened for {name}. The most likely cause is missing or unreadable native backing storage. {error}"
						),
					));
				}
			},
		};
		let image = self.context.build_image(upload.description.builder());
		let format = upload.description.format;
		let requests = upload
			.regions
			.iter()
			.map(|region| {
				// Each backend reads its own source layout: compact rows on Metal, the D3D12 copy footprint on DX12.
				let layout = self.context.resource_io_image_source_layout(format, region.extent)?;
				let mut source = ghi::io::ResourceIoFileRegion::new(file, region.file_offset);
				if let Some((offset, size)) = region.stored {
					source = source.stored_range(offset, size);
				}
				Ok(ghi::io::ResourceIoImageLoad::new(
					source,
					image,
					region.array_layer,
					region.mip_level,
					region.extent,
					layout.bytes_per_row,
					layout.bytes_per_image,
				)
				.origin(Extent::new(0, region.first_row, 0))
				.into())
			})
			.collect::<Result<SmallVec<[ghi::io::ResourceIoRequest; 16]>, ghi::io::ResourceIoError>>();
		let submission = requests.and_then(|requests| queue.submit(&self.context, Some(name), &requests));
		match submission {
			Ok(ticket) => {
				self.reads.push(NativeRead {
					image,
					path: upload.path,
					compression: upload.compression,
					file,
					ticket,
					name: upload.description.name,
					reply,
				});
				Ok(())
			}
			Err(error) => {
				// Nothing will fill the image or read the file, so free both.
				queue.close_file(file);
				drop(self.context.export_image(image));
				Err((
					reply,
					format!(
						"Texture I/O submission failed for {name}. The most likely cause is an unsupported request or unavailable native queue. {error}"
					),
				))
			}
		}
	}
}
