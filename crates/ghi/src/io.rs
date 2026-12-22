//! Load file regions into GPU resources through dedicated storage queues.
//!
//! Resource I/O is separate from graphics command queues and uses its own queue
//! and file-handle types. Create a queue through [`ResourceIoContext`], open
//! source files on that queue, then submit batches of [`ResourceIoRequest`]
//! values.

use std::path::Path;

use utils::Extent;

use crate::{BaseBufferHandle, BaseImageHandle};

bitflags::bitflags! {
	/// Identifies the compression containers a resource-I/O backend can decode.
	#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
	pub struct ResourceIoCompressionMethods: u16 {
		const GDEFLATE_1 = 1 << 0;
		const ZLIB = 1 << 1;
		const LZFSE = 1 << 2;
		const LZ4 = 1 << 3;
		const LZMA = 1 << 4;
		const LZ_BITMAP = 1 << 5;
	}
}

bitflags::bitflags! {
	/// Identifies the source locations a resource-I/O backend can read.
	#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
	pub struct ResourceIoSourceKinds: u8 {
		const FILE = 1 << 0;
		const MEMORY = 1 << 1;
	}
}

bitflags::bitflags! {
	/// Identifies the destination locations a resource-I/O backend can populate.
	#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
	pub struct ResourceIoDestinationKinds: u8 {
		const BUFFER = 1 << 0;
		const IMAGE_REGION = 1 << 1;
		const IMAGE_SUBRESOURCE_RANGE = 1 << 2;
		const IMAGE_TILES = 1 << 3;
		const HOST_MEMORY = 1 << 4;
	}
}

bitflags::bitflags! {
	/// Identifies optional scheduling behavior a resource-I/O backend provides.
	#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
	pub struct ResourceIoFeatures: u8 {
		const CANCELLATION = 1 << 0;
	}
}

/// Selects how a resource-I/O source file is encoded.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Hash)]
pub enum ResourceIoCompression {
	#[default]
	None,
	GDeflate1,
	Zlib,
	Lzfse,
	Lz4,
	Lzma,
	LzBitmap,
}

impl ResourceIoCompression {
	/// Returns the capability bit for a compressed format, or `None` for raw data.
	pub fn method(self) -> Option<ResourceIoCompressionMethods> {
		match self {
			Self::None => None,
			Self::GDeflate1 => Some(ResourceIoCompressionMethods::GDEFLATE_1),
			Self::Zlib => Some(ResourceIoCompressionMethods::ZLIB),
			Self::Lzfse => Some(ResourceIoCompressionMethods::LZFSE),
			Self::Lz4 => Some(ResourceIoCompressionMethods::LZ4),
			Self::Lzma => Some(ResourceIoCompressionMethods::LZMA),
			Self::LzBitmap => Some(ResourceIoCompressionMethods::LZ_BITMAP),
		}
	}
}

/// Writes one backend-native compressed container file from decoded bytes.
///
/// Offline resource tools use this function to create Metal I/O containers accepted by
/// [`ResourceIoQueue::open_file`], which address the decoded bytes by offset. DirectStorage reads independent blocks
/// instead, so Windows tools encode each block with `GDeflateEncoder` and record its stored range.
pub fn write_compressed_file(path: &Path, compression: ResourceIoCompression, decoded: &[u8]) -> Result<(), ResourceIoError> {
	#[cfg(target_os = "macos")]
	{
		crate::backends::metal::write_compressed_file(path, compression, decoded)
	}

	#[cfg(not(target_os = "macos"))]
	{
		let _ = (path, decoded);
		Err(ResourceIoError::UnsupportedCompression(compression))
	}
}

#[cfg(target_os = "windows")]
pub use crate::backends::dx12::GDeflateEncoder;

/// Selects the relative scheduling priority for a resource-I/O queue.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Hash)]
pub enum ResourceIoPriority {
	High,
	#[default]
	Normal,
	Low,
}

/// Selects whether independent resource-I/O commands may execute concurrently.
///
/// Implementations return [`ResourceIoError::QueueCreation`] when they cannot
/// provide the selected scheduling mode.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Hash)]
pub enum ResourceIoQueueType {
	#[default]
	Concurrent,
	Serial,
}

/// The `ResourceIoCapabilities` struct describes the native loading paths available on one device.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct ResourceIoCapabilities {
	/// Source locations the backend can read without a portable fallback.
	pub sources: ResourceIoSourceKinds,
	/// Destination locations the backend can populate without a portable fallback.
	pub destinations: ResourceIoDestinationKinds,
	/// Compressed container formats the backend can decode.
	pub compression: ResourceIoCompressionMethods,
	/// Optional queue behavior exposed by the backend.
	pub features: ResourceIoFeatures,
}

impl ResourceIoCapabilities {
	/// Returns whether the device can open a file using `compression`.
	pub fn supports_compression(&self, compression: ResourceIoCompression) -> bool {
		compression.method().is_none_or(|method| self.compression.contains(method))
	}
}

/// The `ResourceIoQueueDescriptor` struct configures a persistent native storage queue.
#[derive(Clone, Copy, Debug)]
pub struct ResourceIoQueueDescriptor<'a> {
	pub(crate) name: Option<&'a str>,
	pub(crate) priority: ResourceIoPriority,
	pub(crate) queue_type: ResourceIoQueueType,
	pub(crate) max_commands_in_flight: usize,
	pub(crate) max_batches_in_flight: usize,
}

impl<'a> ResourceIoQueueDescriptor<'a> {
	/// Creates a concurrent, normal-priority queue with backend-selected limits.
	pub fn new() -> Self {
		Self {
			name: None,
			priority: ResourceIoPriority::Normal,
			queue_type: ResourceIoQueueType::Concurrent,
			max_commands_in_flight: 0,
			max_batches_in_flight: 0,
		}
	}

	pub fn name(mut self, name: &'a str) -> Self {
		self.name = Some(name);
		self
	}

	pub fn priority(mut self, priority: ResourceIoPriority) -> Self {
		self.priority = priority;
		self
	}

	/// Selects whether the backend may execute independent requests concurrently.
	pub fn queue_type(mut self, queue_type: ResourceIoQueueType) -> Self {
		self.queue_type = queue_type;
		self
	}

	/// Limits simultaneous native I/O commands, or selects the backend default with `0`.
	pub fn max_commands_in_flight(mut self, count: usize) -> Self {
		self.max_commands_in_flight = count;
		self
	}

	/// Limits queued batches, or selects the backend default with `0`.
	pub fn max_batches_in_flight(mut self, count: usize) -> Self {
		self.max_batches_in_flight = count;
		self
	}
}

impl Default for ResourceIoQueueDescriptor<'_> {
	fn default() -> Self {
		Self::new()
	}
}

/// The `ResourceIoFileDescriptor` struct identifies a raw or compressed file opened by a native storage API.
#[derive(Clone, Copy, Debug)]
pub struct ResourceIoFileDescriptor<'a> {
	#[cfg_attr(target_os = "linux", allow(dead_code, reason = "Only the Metal and DX12 backends use it."))]
	pub(crate) path: &'a Path,
	pub(crate) compression: ResourceIoCompression,
	pub(crate) name: Option<&'a str>,
}

impl<'a> ResourceIoFileDescriptor<'a> {
	/// Creates a descriptor for one raw file.
	pub fn new(path: &'a Path) -> Self {
		Self {
			path,
			compression: ResourceIoCompression::None,
			name: None,
		}
	}

	pub fn compression(mut self, compression: ResourceIoCompression) -> Self {
		self.compression = compression;
		self
	}

	pub fn name(mut self, name: &'a str) -> Self {
		self.name = Some(name);
		self
	}
}

crate::graphics_hardware_interface::handle::index_handle! {
	/// The `ResourceIoFileHandle` struct identifies a file opened on one resource-I/O queue.
	#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
	pub struct ResourceIoFileHandle;
}

/// The `ResourceIoFileRegion` struct selects bytes from an opened source file.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct ResourceIoFileRegion {
	pub(crate) file: ResourceIoFileHandle,
	pub(crate) decoded_offset: usize,
	pub(crate) stored_range: Option<ResourceIoStoredRange>,
}

impl ResourceIoFileRegion {
	/// Selects bytes starting at `offset` in the file's logical decoded address space.
	pub fn new(file: ResourceIoFileHandle, offset: usize) -> Self {
		Self {
			file,
			decoded_offset: offset,
			stored_range: None,
		}
	}

	/// Supplies the physical compressed range for APIs that load independent blocks.
	pub fn stored_range(mut self, offset: u64, size: usize) -> Self {
		self.stored_range = Some(ResourceIoStoredRange { offset, size });
		self
	}
}

/// The `ResourceIoStoredRange` struct selects one physical compressed block in a source file.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct ResourceIoStoredRange {
	/// Byte offset in the physical compressed file.
	pub offset: u64,
	/// Compressed byte count available to the request.
	pub size: usize,
}

/// The `ResourceIoBufferLoad` struct describes one file-to-buffer request.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct ResourceIoBufferLoad {
	pub(crate) source: ResourceIoFileRegion,
	pub(crate) destination: BaseBufferHandle,
	pub(crate) destination_offset: usize,
	pub(crate) size: usize,
}

impl ResourceIoBufferLoad {
	/// Creates a request that writes decoded bytes into one buffer region.
	pub fn new(
		source: ResourceIoFileRegion,
		destination: impl Into<BaseBufferHandle>,
		destination_offset: usize,
		size: usize,
	) -> Self {
		Self {
			source,
			destination: destination.into(),
			destination_offset,
			size,
		}
	}
}

/// The `ResourceIoImageLoad` struct describes one file-to-image-subresource request.
///
/// Set the source pitches to the layout returned by
/// [`ResourceIoContext::resource_io_image_source_layout`].
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct ResourceIoImageLoad {
	pub(crate) source: ResourceIoFileRegion,
	pub(crate) destination: BaseImageHandle,
	pub(crate) array_layer: u32,
	pub(crate) mip_level: u32,
	pub(crate) origin: Extent,
	pub(crate) extent: Extent,
	pub(crate) source_bytes_per_row: usize,
	pub(crate) source_bytes_per_image: usize,
}

impl ResourceIoImageLoad {
	/// Creates a request that writes decoded texels into one image subresource region.
	pub fn new(
		source: ResourceIoFileRegion,
		destination: impl Into<BaseImageHandle>,
		array_layer: u32,
		mip_level: u32,
		extent: Extent,
		source_bytes_per_row: usize,
		source_bytes_per_image: usize,
	) -> Self {
		Self {
			source,
			destination: destination.into(),
			array_layer,
			mip_level,
			origin: Extent::new(0, 0, 0),
			extent,
			source_bytes_per_row,
			source_bytes_per_image,
		}
	}

	pub fn origin(mut self, origin: Extent) -> Self {
		self.origin = origin;
		self
	}
}

/// The `ResourceIoImageSourceLayout` struct describes a backend-ready file layout for one image region.
///
/// Use these values to bake the source block and to create the next
/// [`ResourceIoImageLoad`].
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct ResourceIoImageSourceLayout {
	/// Number of bytes from the start of one source row to the next.
	pub bytes_per_row: usize,
	/// Number of bytes from the start of one source depth slice to the next.
	pub bytes_per_image: usize,
	/// Total decoded bytes represented by this source region.
	///
	/// An implementation can omit padding after the final row, so this value can
	/// be smaller than `bytes_per_image` for a two-dimensional region.
	pub total_bytes: usize,
}

impl ResourceIoImageSourceLayout {
	/// Computes the tightly packed layout of `extent` texels of `format`, which backends that stage or copy image
	/// sources row by row accept.
	///
	/// Returns [`ResourceIoError::InvalidImageLayout`] when the format has no copy layout or the region is empty.
	#[cfg_attr(
		target_os = "windows",
		allow(dead_code, reason = "DX12 reads its copy footprint from the device.")
	)]
	pub(crate) fn compact(format: crate::Formats, extent: Extent) -> Result<Self, ResourceIoError> {
		if extent.width() == 0 {
			return Err(ResourceIoError::InvalidImageLayout);
		}
		let (bytes_per_row, _, bytes_per_image) = format.copy_layout(extent).ok_or(ResourceIoError::InvalidImageLayout)?;
		let total_bytes = bytes_per_image
			.checked_mul(extent.depth().max(1) as usize)
			.ok_or(ResourceIoError::InvalidImageLayout)?;
		if bytes_per_row == 0 || total_bytes == 0 {
			return Err(ResourceIoError::InvalidImageLayout);
		}
		Ok(Self {
			bytes_per_row,
			bytes_per_image,
			total_bytes,
		})
	}

	/// Computes the D3D12 copy footprint of one 2D region of `extent` texels of `format` without a device.
	///
	/// DirectStorage texture requests read their source in this layout, so offline tools bake DirectStorage payloads
	/// with it. Each row, a block row for a compressed format, is padded to [`crate::TEXTURE_COPY_PITCH_ALIGNMENT`]
	/// bytes, and the final row is not padded. It matches `ID3D12Device::GetCopyableFootprints` for one subresource.
	///
	/// Returns [`ResourceIoError::InvalidImageLayout`] for an empty or volumetric region, or one whose size overflows.
	pub fn d3d12_copy_footprint(format: crate::Formats, extent: Extent) -> Result<Self, ResourceIoError> {
		if extent.width() == 0 || extent.depth() > 1 {
			return Err(ResourceIoError::InvalidImageLayout);
		}
		let (compact_bytes_per_row, row_count, _) = format
			.copy_layout(extent)
			.filter(|(bytes_per_row, ..)| *bytes_per_row != 0)
			.ok_or(ResourceIoError::InvalidImageLayout)?;
		let (bytes_per_row, bytes_per_image) =
			crate::resources::image::aligned_copy_pitches(compact_bytes_per_row, row_count).ok_or(ResourceIoError::InvalidImageLayout)?;
		// The last row ends at its compact size, which is the byte count D3D12 reports for a single-subresource copy.
		let total_bytes = bytes_per_row
			.checked_mul(row_count - 1)
			.and_then(|bytes| bytes.checked_add(compact_bytes_per_row))
			.ok_or(ResourceIoError::InvalidImageLayout)?;
		Ok(Self {
			bytes_per_row,
			bytes_per_image,
			total_bytes,
		})
	}
}

/// Describes one independently schedulable file-to-resource operation.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum ResourceIoRequest {
	Buffer(ResourceIoBufferLoad),
	Image(ResourceIoImageLoad),
}

impl From<ResourceIoBufferLoad> for ResourceIoRequest {
	fn from(value: ResourceIoBufferLoad) -> Self {
		Self::Buffer(value)
	}
}

impl From<ResourceIoImageLoad> for ResourceIoRequest {
	fn from(value: ResourceIoImageLoad) -> Self {
		Self::Image(value)
	}
}

/// Describes the observable state of one submitted resource-I/O batch.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum ResourceIoStatus {
	Pending,
	Complete,
	/// The caller requested cancellation before the batch became terminal.
	///
	/// Native writes might still have completed because cancellation is best effort.
	Cancelled,
	Failed,
}

/// Identifies a resource-I/O setup, validation, or execution failure.
#[derive(Clone, Debug, PartialEq, Eq)]
pub enum ResourceIoError {
	EmptyBatch,
	UnsupportedCompression(ResourceIoCompression),
	InvalidPath,
	InvalidFileHandle,
	InvalidBufferHandle,
	InvalidImageHandle,
	InvalidSourceRange { request: usize },
	InvalidDestinationRange { request: usize },
	InvalidDestinationState { request: usize },
	InvalidImageLayout,
	QueueCreation(String),
	FileOpen(String),
	Execution(String),
	Cancelled,
}

impl std::fmt::Display for ResourceIoError {
	fn fmt(&self, formatter: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
		match self {
			Self::EmptyBatch => formatter.write_str(
				"Resource I/O batch is empty. The most likely cause is that submission occurred before any requests were collected.",
			),
			Self::UnsupportedCompression(compression) => write!(
				formatter,
				"Resource I/O compression is unsupported: {compression:?}. The most likely cause is that the payload was baked for another backend."
			),
			Self::InvalidPath => formatter.write_str(
				"Resource I/O path is invalid. The most likely cause is that the file path cannot be represented by the native storage API.",
			),
			Self::InvalidFileHandle => formatter.write_str(
				"Resource I/O file handle is invalid. The most likely cause is that the handle belongs to another queue or has not been opened.",
			),
			Self::InvalidBufferHandle => formatter.write_str(
				"Resource I/O buffer handle is invalid. The most likely cause is that the buffer belongs to another graphics context.",
			),
			Self::InvalidImageHandle => formatter.write_str(
				"Resource I/O image handle is invalid. The most likely cause is that the image belongs to another graphics context.",
			),
			Self::InvalidSourceRange { request } => write!(
				formatter,
				"Resource I/O request {request} has an invalid source range. The most likely cause is overflowing or inconsistent payload metadata."
			),
			Self::InvalidDestinationRange { request } => write!(
				formatter,
				"Resource I/O request {request} has an invalid destination range. The most likely cause is that the destination resource is smaller than the requested write."
			),
			Self::InvalidDestinationState { request } => write!(
				formatter,
				"Resource I/O request {request} has an invalid destination state. The most likely cause is that the destination is not static device memory in the state required by the native storage API."
			),
			Self::InvalidImageLayout => formatter.write_str(
				"Resource I/O image layout is invalid. The most likely cause is a zero-sized region, an unsupported format, or a region too large for the native storage API.",
			),
			Self::QueueCreation(message) => write!(
				formatter,
				"Resource I/O queue creation failed: {message}. The most likely cause is unavailable native storage support or exhausted device resources."
			),
			Self::FileOpen(message) => write!(
				formatter,
				"Resource I/O file open failed: {message}. The most likely cause is a missing file or a compression format that does not match its contents."
			),
			Self::Execution(message) => write!(
				formatter,
				"Resource I/O execution failed: {message}. The most likely cause is unreadable source data or an invalid native destination layout."
			),
			Self::Cancelled => formatter.write_str(
				"Resource I/O batch was cancelled. The most likely cause is that the caller abandoned an in-flight resource request.",
			),
		}
	}
}

impl std::error::Error for ResourceIoError {}

/// The `ResourceIoTicket` trait provides completion and cancellation access to one submitted batch.
///
/// Keep a ticket until it reaches a terminal state. Dropping a pending ticket
/// may wait for the batch to finish.
pub trait ResourceIoTicket {
	/// Returns the latest nonblocking portable state for this batch.
	fn status(&self) -> ResourceIoStatus;

	/// Waits for all requests in this batch and returns its execution result.
	fn wait(&self) -> Result<(), ResourceIoError>;

	/// Marks this batch abandoned and requests best-effort cancellation without waiting.
	///
	/// Operations that already started can finish writing their destinations.
	fn cancel(&self) -> Result<(), ResourceIoError>;
}

/// The `ResourceIoQueue` trait provides file registration and batched resource loading.
pub trait ResourceIoQueue {
	type Ticket: ResourceIoTicket;
	type Context: ?Sized;

	fn capabilities(&self) -> ResourceIoCapabilities;

	/// Opens a file for requests submitted through this queue. Close it with [`Self::close_file`] once no batch reads
	/// it, since every open file holds one of the process's file descriptors.
	fn open_file(&mut self, descriptor: ResourceIoFileDescriptor<'_>) -> Result<ResourceIoFileHandle, ResourceIoError>;

	/// Closes a file opened with [`Self::open_file`], after every batch that reads it is terminal. A later
	/// [`Self::open_file`] may return the same handle for another file. Closing a handle that isn't open does nothing.
	fn close_file(&mut self, file: ResourceIoFileHandle);

	/// Encodes and commits one independently completing request batch against resources borrowed from `context`.
	///
	/// Synchronize earlier GPU work before submission and keep each destination
	/// unused until the returned ticket becomes terminal.
	fn submit(
		&mut self,
		context: &Self::Context,
		name: Option<&str>,
		requests: &[ResourceIoRequest],
	) -> Result<Self::Ticket, ResourceIoError>;
}

/// The `ResourceIoContext` trait creates dedicated storage queues for context-owned GPU resources.
pub trait ResourceIoContext {
	type ResourceIoQueue: ResourceIoQueue<Context = Self>;

	/// Returns the source pitches and byte count required for one image region.
	///
	/// Bake the source bytes using this layout, then pass its pitches to
	/// [`ResourceIoImageLoad::new`].
	fn resource_io_image_source_layout(
		&self,
		format: crate::Formats,
		extent: Extent,
	) -> Result<ResourceIoImageSourceLayout, ResourceIoError>;

	/// Creates a persistent queue that can populate resources of any context of this context's device: each
	/// submission names the context that owns its destinations. The queue may outlive this context.
	///
	/// Create few and keep them: on Metal each queue starts I/O threads that the process never gets back.
	fn create_resource_io_queue(
		&mut self,
		descriptor: ResourceIoQueueDescriptor<'_>,
	) -> Result<Self::ResourceIoQueue, ResourceIoError>;
}

/// The `FileSlots` struct keeps the files a [`ResourceIoQueue`] opened, so a backend hands out
/// [`ResourceIoFileHandle`]s that stay valid until [`ResourceIoQueue::close_file`] and are reused after it.
#[cfg_attr(target_os = "linux", allow(dead_code, reason = "Only the Metal and DX12 backends use it."))]
pub(crate) struct FileSlots<T> {
	/// Each handle's file, or `None` once it's closed.
	files: Vec<Option<T>>,
	/// The closed slots, which the next opened files take before the list grows.
	free: Vec<usize>,
}

#[cfg_attr(target_os = "linux", allow(dead_code, reason = "Only the Metal and DX12 backends use it."))]
impl<T> FileSlots<T> {
	pub(crate) const fn new() -> Self {
		Self {
			files: Vec::new(),
			free: Vec::new(),
		}
	}

	/// Keeps `file` and returns its handle.
	pub(crate) fn open(&mut self, file: T) -> ResourceIoFileHandle {
		let index = match self.free.pop() {
			Some(index) => {
				self.files[index] = Some(file);
				index
			}
			None => {
				self.files.push(Some(file));
				self.files.len() - 1
			}
		};
		ResourceIoFileHandle::from_index(index as u64)
	}

	/// Returns the open file `handle` names.
	pub(crate) fn get(&self, handle: ResourceIoFileHandle) -> Result<&T, ResourceIoError> {
		usize::try_from(handle.index())
			.ok()
			.and_then(|index| self.files.get(index)?.as_ref())
			.ok_or(ResourceIoError::InvalidFileHandle)
	}

	/// Drops the file `handle` names, if it's open, and frees its slot.
	pub(crate) fn close(&mut self, handle: ResourceIoFileHandle) {
		let Ok(index) = usize::try_from(handle.index()) else {
			return;
		};
		if self.files.get_mut(index).and_then(Option::take).is_some() {
			self.free.push(index);
		}
	}
}

/// Rejects physical range metadata that cannot describe a nonempty stored block.
#[cfg_attr(target_os = "linux", allow(dead_code, reason = "Only the Metal and DX12 backends use it."))]
pub(crate) fn validate_source_range(request: usize, source: ResourceIoFileRegion) -> Result<(), ResourceIoError> {
	if source.stored_range.is_some_and(|range| {
		range.size == 0
			|| u64::try_from(range.size)
				.ok()
				.and_then(|size| range.offset.checked_add(size))
				.is_none()
	}) {
		return Err(ResourceIoError::InvalidSourceRange { request });
	}
	Ok(())
}
