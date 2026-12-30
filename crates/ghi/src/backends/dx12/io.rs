//! DirectStorage implementation for file-to-resource loading on DX12.

use std::ffi::{CString, c_void};
use std::mem::ManuallyDrop;
use std::os::windows::ffi::OsStrExt as _;
use std::sync::atomic::{AtomicBool, Ordering};

use direct_storage::{
	DSTORAGE_COMPRESSION_FASTEST, DSTORAGE_COMPRESSION_FORMAT_GDEFLATE, DSTORAGE_COMPRESSION_FORMAT_NONE,
	DSTORAGE_DESTINATION,
	DSTORAGE_DESTINATION_BUFFER, DSTORAGE_DESTINATION_TEXTURE_REGION, DSTORAGE_MAX_QUEUE_CAPACITY, DSTORAGE_MIN_QUEUE_CAPACITY,
	DSTORAGE_PRIORITY_HIGH, DSTORAGE_PRIORITY_LOW, DSTORAGE_PRIORITY_NORMAL, DSTORAGE_QUEUE_DESC, DSTORAGE_REQUEST,
	DSTORAGE_REQUEST_DESTINATION_BUFFER, DSTORAGE_REQUEST_DESTINATION_TEXTURE_REGION, DSTORAGE_REQUEST_OPTIONS,
	DSTORAGE_REQUEST_SOURCE_FILE, DSTORAGE_SOURCE, DSTORAGE_SOURCE_FILE, IDStorageCompressionCodec, IDStorageFactory,
	IDStorageFile, IDStorageQueue, IDStorageStatusArray, readonly_copy,
};
use libloading::Library;
use windows::Win32::Foundation::HANDLE;
use windows::Win32::Graphics::Direct3D12::{
	D3D12_BOX, D3D12_FENCE_FLAG_NONE, D3D12_PLACED_SUBRESOURCE_FOOTPRINT, D3D12_RESOURCE_DESC,
	D3D12_RESOURCE_DIMENSION_TEXTURE2D, D3D12_RESOURCE_FLAG_NONE, D3D12_TEXTURE_LAYOUT_UNKNOWN, ID3D12Fence,
};
use windows::Win32::Graphics::Dxgi::Common::DXGI_SAMPLE_DESC;
use windows::core::{GUID, HRESULT, Interface as _, PCSTR, PCWSTR};

use super::context;
use crate::io::{
	FileSlots, ResourceIoBufferLoad, ResourceIoCapabilities, ResourceIoCompression, ResourceIoCompressionMethods,
	ResourceIoContext, ResourceIoDestinationKinds, ResourceIoError, ResourceIoFeatures, ResourceIoFileDescriptor,
	ResourceIoFileHandle, ResourceIoFileRegion, ResourceIoImageLoad, ResourceIoImageSourceLayout, ResourceIoPriority,
	ResourceIoQueueDescriptor, ResourceIoQueueType, ResourceIoRequest, ResourceIoSourceKinds, ResourceIoStatus,
	validate_source_range,
};

const DIRECT_STORAGE_RUNTIME_GUIDANCE: &str = "Install the Microsoft.Direct3D.DirectStorage 1.3 runtime DLLs beside the executable, or set BYTE_ENGINE_DIRECTSTORAGE_PATH to their directory; see https://www.nuget.org/packages/Microsoft.Direct3D.DirectStorage/1.3.0";
/// Names a directory that holds the DirectStorage runtime DLLs, for development and CI runs whose executables have no
/// app-local copy. Shipped applications place the DLLs beside the executable instead.
const DIRECT_STORAGE_PATH_ENVIRONMENT_VARIABLE: &str = "BYTE_ENGINE_DIRECTSTORAGE_PATH";
const COMPLETION_INDEX: u32 = 0;

type DStorageGetFactory = unsafe extern "system" fn(*const GUID, *mut *mut c_void) -> HRESULT;
type DStorageCreateCompressionCodec =
	unsafe extern "system" fn(direct_storage::DSTORAGE_COMPRESSION_FORMAT, u32, *const GUID, *mut *mut c_void) -> HRESULT;

/// The `DirectStorageRuntime` struct keeps the app-local DirectStorage modules loaded while their COM objects are alive.
///
/// The DX12 [`context::Context`] loads one lazily when the first resource-I/O queue is created. Every [`ResourceIoQueue`]
/// and [`ResourceIoTicket`] keeps its own [`retain`](Self::retain)ed copy as its last field, so the modules stay loaded
/// until their COM objects drop, even when a queue outlives the device that created it.
pub(crate) struct DirectStorageRuntime {
	storage: Library,
	_core: Library,
}

impl DirectStorageRuntime {
	/// Loads both redistributable modules so missing runtime files become recoverable GHI errors.
	///
	/// The modules come from `BYTE_ENGINE_DIRECTSTORAGE_PATH` when it is set, and from the executable's directory and
	/// the standard DLL search otherwise. The core module loads first, so `dstorage.dll` resolves it from memory.
	pub(crate) fn load() -> Result<Self, String> {
		let directory = std::env::var_os(DIRECT_STORAGE_PATH_ENVIRONMENT_VARIABLE);
		let module = |name: &str| match &directory {
			Some(directory) => std::path::Path::new(directory).join(name).into_os_string(),
			None => name.into(),
		};
		let core = unsafe { Library::new(module("dstoragecore.dll")) }.map_err(runtime_load_message)?;
		let storage = unsafe { Library::new(module("dstorage.dll")) }.map_err(runtime_load_message)?;
		Ok(Self { storage, _core: core })
	}

	/// Takes another reference to the already loaded modules for an object whose COM interfaces must keep them loaded.
	/// The OS loader counts module references, so this does not load a second copy.
	fn retain(&self) -> Result<Self, String> {
		Self::load()
	}

	/// Creates a DirectStorage factory through the dynamically loaded ABI.
	fn create_factory(&self) -> Result<IDStorageFactory, ResourceIoError> {
		let function = unsafe { self.storage.get::<DStorageGetFactory>(b"DStorageGetFactory\0") }
			.map_err(runtime_load_message)
			.map_err(ResourceIoError::QueueCreation)?;
		let mut raw = std::ptr::null_mut();
		let result = unsafe { function(&IDStorageFactory::IID, &mut raw) };
		result
			.ok()
			.map_err(|error| ResourceIoError::QueueCreation(native_error_message(&error)))?;
		if raw.is_null() {
			return Err(ResourceIoError::QueueCreation(
				"DStorageGetFactory succeeded without returning a factory".to_string(),
			));
		}
		Ok(unsafe { IDStorageFactory::from_raw(raw) })
	}

	/// Creates the offline GDeflate codec through the same runtime used by resource queues.
	///
	/// Passing `num_threads == 0` lets DirectStorage choose its default internal thread count; callers that already
	/// compress many textures concurrently across worker threads pass `1` to avoid thread oversubscription.
	fn create_compression_codec(&self, num_threads: u32) -> Result<IDStorageCompressionCodec, ResourceIoError> {
		let function = unsafe {
			self.storage
				.get::<DStorageCreateCompressionCodec>(b"DStorageCreateCompressionCodec\0")
		}
		.map_err(runtime_load_message)
		.map_err(ResourceIoError::Execution)?;
		let mut raw = std::ptr::null_mut();
		let result = unsafe {
			function(
				DSTORAGE_COMPRESSION_FORMAT_GDEFLATE,
				num_threads,
				&IDStorageCompressionCodec::IID,
				&mut raw,
			)
		};
		result
			.ok()
			.map_err(|error| ResourceIoError::Execution(native_error_message(&error)))?;
		if raw.is_null() {
			return Err(ResourceIoError::Execution(
				"DStorageCreateCompressionCodec succeeded without returning a codec".to_string(),
			));
		}
		Ok(unsafe { IDStorageCompressionCodec::from_raw(raw) })
	}
}

/// The `OpenFile` struct retains one source and the decoding contract selected when it was opened.
struct OpenFile {
	handle: IDStorageFile,
	compression: ResourceIoCompression,
}

/// The `ValidatedSource` struct retains the native file range used by one enqueued request.
///
/// Its compression is chosen per request, because a GDeflate file may store a block raw when it would not shrink.
struct ValidatedSource {
	file: IDStorageFile,
	compression: ResourceIoCompression,
	offset: u64,
	size: u32,
}

/// The `ValidatedRequest` struct retains every native object and value used by one enqueued request.
struct ValidatedRequest {
	source: ValidatedSource,
	resource: windows::Win32::Graphics::Direct3D12::ID3D12Resource,
	uncompressed_size: u32,
	destination: ValidatedDestination,
}

/// The `ValidatedDestination` enum carries the destination-specific ABI fields after portable validation succeeds.
enum ValidatedDestination {
	Buffer { offset: u64, size: u32 },
	Image { subresource: u32, region: D3D12_BOX },
}

/// The `ImageFootprint` struct records the exact DirectStorage source layout for one texture region.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
struct ImageFootprint {
	row_pitch: usize,
	image_pitch: usize,
	total_bytes: u32,
}

/// The `ResourceIoQueue` struct owns a DirectStorage file queue and every file registered with it.
pub struct ResourceIoQueue {
	factory: IDStorageFactory,
	queue: IDStorageQueue,
	/// Files registered with this queue.
	files: FileSlots<OpenFile>,
	next_cancellation_tag: u64,
	// Declared last so every DirectStorage interface above is released before the modules can unload.
	runtime: DirectStorageRuntime,
}

/// The `ResourceIoTicket` struct retains one DirectStorage batch until callers finish observing it.
pub struct ResourceIoTicket {
	queue: IDStorageQueue,
	status: IDStorageStatusArray,
	fence: ID3D12Fence,
	cancellation_tag: u64,
	cancellation_requested: AtomicBool,
	_name: ManuallyDrop<Option<CString>>,
	_requests: ManuallyDrop<Vec<ValidatedRequest>>,
	// Declared last so the native queue and status array are released before the modules can unload.
	_runtime: DirectStorageRuntime,
}

// SAFETY: The queue and ticket hold DirectStorage and D3D12 interfaces, which DirectStorage documents as free-threaded,
// plus owned files, requests and runtime modules no other value refers to. The engine's resource loaders create and
// submit batches away from the render thread.
//
// Ownership may move between threads; concurrent use may not. `Sync` is deliberately not claimed, so sharing either
// value requires a lock that hands out one borrow at a time.
unsafe impl Send for ResourceIoQueue {}
unsafe impl Send for ResourceIoTicket {}

impl ResourceIoQueue {
	/// Creates a persistent DirectStorage file queue for one DX12 context.
	fn new(context: &mut context::Context, descriptor: ResourceIoQueueDescriptor<'_>) -> Result<Self, ResourceIoError> {
		if descriptor.queue_type == ResourceIoQueueType::Serial {
			return Err(ResourceIoError::QueueCreation(
				"DirectStorage file queues do not provide serial request execution".to_string(),
			));
		}
		if descriptor.max_batches_in_flight != 0 {
			return Err(ResourceIoError::QueueCreation(
				"DirectStorage does not expose an independent in-flight batch limit".to_string(),
			));
		}

		let capacity = direct_storage_queue_capacity(descriptor.max_commands_in_flight)?;
		let runtime = context
			.direct_storage_runtime()
			.and_then(DirectStorageRuntime::retain)
			.map_err(ResourceIoError::QueueCreation)?;
		let factory = runtime.create_factory()?;
		let name = native_name(descriptor.name);
		let native_device = context.resource_io_native_device();
		let native_descriptor = DSTORAGE_QUEUE_DESC {
			SourceType: DSTORAGE_REQUEST_SOURCE_FILE,
			Capacity: capacity,
			Priority: match descriptor.priority {
				ResourceIoPriority::High => DSTORAGE_PRIORITY_HIGH,
				ResourceIoPriority::Normal => DSTORAGE_PRIORITY_NORMAL,
				ResourceIoPriority::Low => DSTORAGE_PRIORITY_LOW,
			},
			Name: native_name_pointer(name.as_ref()),
			Device: unsafe { readonly_copy(native_device) },
		};
		let queue = unsafe { factory.CreateQueue::<IDStorageQueue>(&native_descriptor) }
			.map_err(|error| ResourceIoError::QueueCreation(native_error_message(&error)))?;

		Ok(Self {
			factory,
			queue,
			files: FileSlots::new(),
			next_cancellation_tag: 1,
			runtime,
		})
	}

	/// Resolves a file index against this queue before any native request is enqueued.
	fn file(&self, region: ResourceIoFileRegion) -> Result<&OpenFile, ResourceIoError> {
		self.files.get(region.file)
	}

	/// Validates and retains the native file range used by one request.
	fn validate_source(
		&self,
		request_index: usize,
		region: ResourceIoFileRegion,
		uncompressed_size: u32,
	) -> Result<ValidatedSource, ResourceIoError> {
		validate_source_range(request_index, region)?;
		let file = self.file(region)?;
		let (offset, size, compression) = native_source_range(request_index, region, file.compression, uncompressed_size)?;
		Ok(ValidatedSource {
			file: file.handle.clone(),
			compression,
			offset,
			size,
		})
	}

	/// Validates one file-to-buffer request and retains its native inputs without enqueuing work.
	fn validate_buffer_load(
		&self,
		context: &context::Context,
		request_index: usize,
		load: ResourceIoBufferLoad,
	) -> Result<ValidatedRequest, ResourceIoError> {
		let destination = context
			.resource_io_buffer_destination(load.destination)
			.ok_or(ResourceIoError::InvalidBufferHandle)?;
		let destination_end = load
			.destination_offset
			.checked_add(load.size)
			.ok_or(ResourceIoError::InvalidDestinationRange { request: request_index })?;
		if load.size == 0 || destination_end > destination.size {
			return Err(ResourceIoError::InvalidDestinationRange { request: request_index });
		}
		if !destination.common_state || !destination.direct_storage_compatible {
			return Err(ResourceIoError::InvalidDestinationState { request: request_index });
		}

		let uncompressed_size =
			u32::try_from(load.size).map_err(|_| ResourceIoError::InvalidDestinationRange { request: request_index })?;
		let source = self.validate_source(request_index, load.source, uncompressed_size)?;
		Ok(ValidatedRequest {
			source,
			resource: destination.resource,
			uncompressed_size,
			destination: ValidatedDestination::Buffer {
				offset: u64::try_from(load.destination_offset)
					.map_err(|_| ResourceIoError::InvalidDestinationRange { request: request_index })?,
				size: uncompressed_size,
			},
		})
	}

	/// Validates one file-to-image request and retains its native inputs without enqueuing work.
	fn validate_image_load(
		&self,
		context: &context::Context,
		request_index: usize,
		load: ResourceIoImageLoad,
	) -> Result<ValidatedRequest, ResourceIoError> {
		let destination = context
			.resource_io_image_destination(load.destination)
			.ok_or(ResourceIoError::InvalidImageHandle)?;
		if !destination.common_state {
			return Err(ResourceIoError::InvalidDestinationState { request: request_index });
		}

		let (subresource, region, footprint) = validate_image_destination(context, request_index, load, &destination)?;
		let source = self.validate_source(request_index, load.source, footprint.total_bytes)?;
		Ok(ValidatedRequest {
			source,
			resource: destination.resource,
			uncompressed_size: footprint.total_bytes,
			destination: ValidatedDestination::Image { subresource, region },
		})
	}

	/// Converts one fully validated request into the borrowed DirectStorage ABI and enqueues it.
	fn enqueue_request(&self, request: &ValidatedRequest, name: PCSTR, cancellation_tag: u64) {
		let mut options = DSTORAGE_REQUEST_OPTIONS::default();
		options.set_SourceType(DSTORAGE_REQUEST_SOURCE_FILE);
		options.set_CompressionFormat(match request.source.compression {
			ResourceIoCompression::None => DSTORAGE_COMPRESSION_FORMAT_NONE,
			ResourceIoCompression::GDeflate1 => DSTORAGE_COMPRESSION_FORMAT_GDEFLATE,
			_ => unreachable!("Unsupported compression formats are rejected while opening files."),
		});
		let source = DSTORAGE_SOURCE {
			File: ManuallyDrop::new(DSTORAGE_SOURCE_FILE {
				Source: unsafe { readonly_copy(&request.source.file) },
				Offset: request.source.offset,
				Size: request.source.size,
			}),
		};
		let (destination, destination_type) = match request.destination {
			ValidatedDestination::Buffer { offset, size } => (
				DSTORAGE_DESTINATION {
					Buffer: ManuallyDrop::new(DSTORAGE_DESTINATION_BUFFER {
						Resource: unsafe { readonly_copy(&request.resource) },
						Offset: offset,
						Size: size,
					}),
				},
				DSTORAGE_REQUEST_DESTINATION_BUFFER,
			),
			ValidatedDestination::Image { subresource, region } => (
				DSTORAGE_DESTINATION {
					Texture: ManuallyDrop::new(DSTORAGE_DESTINATION_TEXTURE_REGION {
						Resource: unsafe { readonly_copy(&request.resource) },
						SubresourceIndex: subresource,
						Region: region,
					}),
				},
				DSTORAGE_REQUEST_DESTINATION_TEXTURE_REGION,
			),
		};
		options.set_DestinationType(destination_type);
		let native_request = DSTORAGE_REQUEST {
			Options: options,
			Source: source,
			Destination: destination,
			UncompressedSize: request.uncompressed_size,
			CancellationTag: cancellation_tag,
			Name: name,
		};
		unsafe {
			self.queue.EnqueueRequest(&native_request);
		}
	}

	/// Allocates a queue-local cancellation tag without permitting wraparound reuse.
	fn allocate_cancellation_tag(&mut self) -> Result<u64, ResourceIoError> {
		let tag = self.next_cancellation_tag;
		self.next_cancellation_tag = tag
			.checked_add(1)
			.ok_or_else(|| ResourceIoError::Execution("DirectStorage batch cancellation-tag space is exhausted".to_string()))?;
		Ok(tag)
	}
}

impl crate::io::ResourceIoQueue for ResourceIoQueue {
	type Ticket = ResourceIoTicket;
	type Context = context::Context;

	fn capabilities(&self) -> ResourceIoCapabilities {
		direct_storage_resource_io_capabilities()
	}

	fn open_file(&mut self, descriptor: ResourceIoFileDescriptor<'_>) -> Result<ResourceIoFileHandle, ResourceIoError> {
		if !self.capabilities().supports_compression(descriptor.compression) {
			return Err(ResourceIoError::UnsupportedCompression(descriptor.compression));
		}
		let mut path: Vec<u16> = descriptor.path.as_os_str().encode_wide().collect();
		if path.contains(&0) {
			return Err(ResourceIoError::InvalidPath);
		}
		path.push(0);
		let handle = unsafe { self.factory.OpenFile::<_, IDStorageFile>(PCWSTR(path.as_ptr())) }
			.map_err(|error| ResourceIoError::FileOpen(native_error_message(&error)))?;
		// DirectStorage files have no independent debug-name API, so the descriptor name is intentionally queue-only metadata.
		let _ = descriptor.name;
		Ok(self.files.open(OpenFile {
			handle,
			compression: descriptor.compression,
		}))
	}

	/// Releases the queue's reference to the DirectStorage file. The operating system handle closes once no request
	/// still holds the file.
	fn close_file(&mut self, file: ResourceIoFileHandle) {
		self.files.close(file);
	}

	/// Submits requests whose destinations are static default-heap resources tracked in the common state.
	fn submit(
		&mut self,
		context: &Self::Context,
		name: Option<&str>,
		requests: &[ResourceIoRequest],
	) -> Result<Self::Ticket, ResourceIoError> {
		if requests.is_empty() {
			return Err(ResourceIoError::EmptyBatch);
		}

		let mut validated = Vec::with_capacity(requests.len());
		for (request_index, request) in requests.iter().copied().enumerate() {
			validated.push(match request {
				ResourceIoRequest::Buffer(load) => self.validate_buffer_load(context, request_index, load)?,
				ResourceIoRequest::Image(load) => self.validate_image_load(context, request_index, load)?,
			});
		}

		let name = native_name(name);
		let status = unsafe {
			self.factory
				.CreateStatusArray::<_, IDStorageStatusArray>(1, native_name_pointer(name.as_ref()))
		}
		.map_err(|error| ResourceIoError::Execution(native_error_message(&error)))?;
		let fence = unsafe {
			context
				.resource_io_native_device()
				.CreateFence::<ID3D12Fence>(0, D3D12_FENCE_FLAG_NONE)
		}
		.map_err(|error| ResourceIoError::Execution(native_error_message(&error)))?;
		let cancellation_tag = self.allocate_cancellation_tag()?;
		let runtime = self.runtime.retain().map_err(ResourceIoError::Execution)?;
		let request_name = native_name_pointer(name.as_ref());
		for request in &validated {
			self.enqueue_request(request, request_name, cancellation_tag);
		}
		unsafe {
			self.queue.EnqueueStatus(&status, COMPLETION_INDEX);
			self.queue.EnqueueSignal(&fence, 1);
			self.queue.Submit();
		}

		Ok(ResourceIoTicket {
			queue: self.queue.clone(),
			status,
			fence,
			cancellation_tag,
			cancellation_requested: AtomicBool::new(false),
			_name: ManuallyDrop::new(name),
			_requests: ManuallyDrop::new(validated),
			_runtime: runtime,
		})
	}
}

impl ResourceIoTicket {
	/// Blocks until the native queue has passed this batch's final lifetime marker.
	fn wait_for_completion_marker(&self) -> Result<(), ResourceIoError> {
		let completed = unsafe { self.fence.GetCompletedValue() };
		if completed == u64::MAX {
			return Err(ResourceIoError::Execution(
				"DirectStorage completion became unavailable. The most likely cause is that the DX12 device was removed."
					.to_string(),
			));
		}
		if completed < 1 {
			// A null event asks D3D12 to block in this call, so the ticket owns no native handle that can outlive it.
			unsafe { self.fence.SetEventOnCompletion(1, HANDLE::default()) }
				.map_err(|error| ResourceIoError::Execution(native_error_message(&error)))?;
		}
		// GetCompletedValue returns UINT64_MAX after device removal. That sentinel does not prove request completion.
		if unsafe { self.fence.GetCompletedValue() } == u64::MAX {
			return Err(ResourceIoError::Execution(
				"DirectStorage completion became unavailable. The most likely cause is that the DX12 device was removed."
					.to_string(),
			));
		}
		Ok(())
	}

	/// Maps the completed status slot and the conservative cancellation marker into the portable state.
	fn completed_status(&self) -> ResourceIoStatus {
		match unsafe { self.status.GetHResult(COMPLETION_INDEX) } {
			Ok(()) if self.cancellation_requested.load(Ordering::Acquire) => ResourceIoStatus::Cancelled,
			Ok(()) => ResourceIoStatus::Complete,
			Err(_) => ResourceIoStatus::Failed,
		}
	}

	/// Converts the completed native status into the portable synchronous result.
	fn completed_result(&self) -> Result<(), ResourceIoError> {
		match unsafe { self.status.GetHResult(COMPLETION_INDEX) } {
			Ok(()) if self.cancellation_requested.load(Ordering::Acquire) => Err(ResourceIoError::Cancelled),
			Ok(()) => Ok(()),
			Err(error) => Err(ResourceIoError::Execution(native_error_message(&error))),
		}
	}
}

impl crate::io::ResourceIoTicket for ResourceIoTicket {
	fn status(&self) -> ResourceIoStatus {
		if unsafe { self.status.IsComplete(COMPLETION_INDEX) } {
			self.completed_status()
		} else {
			ResourceIoStatus::Pending
		}
	}

	fn wait(&self) -> Result<(), ResourceIoError> {
		self.wait_for_completion_marker()?;
		if !unsafe { self.status.IsComplete(COMPLETION_INDEX) } {
			return Err(ResourceIoError::Execution(
				"DirectStorage remained pending after its completion fence was signalled".to_string(),
			));
		}
		self.completed_result()
	}

	fn cancel(&self) -> Result<(), ResourceIoError> {
		if unsafe { self.status.IsComplete(COMPLETION_INDEX) } {
			return Ok(());
		}
		self.cancellation_requested.store(true, Ordering::Release);
		unsafe {
			self.queue.CancelRequestsWithTag(u64::MAX, self.cancellation_tag);
		}
		Ok(())
	}
}

impl Drop for ResourceIoTicket {
	fn drop(&mut self) {
		// DirectStorage borrows the request's native objects and debug name until the completion marker runs.
		if self.wait_for_completion_marker().is_ok() {
			// The completion marker proves that DirectStorage no longer borrows either payload.
			unsafe {
				ManuallyDrop::drop(&mut self._requests);
				ManuallyDrop::drop(&mut self._name);
			}
			return;
		}
		// If the native wait fails, intentionally retain every object referenced by queued status/signal work.
		// DirectStorage does not promise that queue entries retain caller COM objects or the debug-name pointer.
		std::mem::forget(self.queue.clone());
		std::mem::forget(self.status.clone());
		std::mem::forget(self.fence.clone());
	}
}

impl ResourceIoContext for context::Context {
	type ResourceIoQueue = ResourceIoQueue;

	/// Computes the exact copy footprint accepted by a DirectStorage texture request.
	fn resource_io_image_source_layout(
		&self,
		format: crate::Formats,
		extent: utils::Extent,
	) -> Result<ResourceIoImageSourceLayout, ResourceIoError> {
		if extent.depth() > 1 {
			return Err(ResourceIoError::InvalidImageLayout);
		}
		let footprint = image_footprint(self, format, extent.width(), extent.height().max(1))?;
		Ok(ResourceIoImageSourceLayout {
			bytes_per_row: footprint.row_pitch,
			bytes_per_image: footprint.image_pitch,
			total_bytes: footprint.total_bytes as usize,
		})
	}

	fn create_resource_io_queue(
		&mut self,
		descriptor: ResourceIoQueueDescriptor<'_>,
	) -> Result<Self::ResourceIoQueue, ResourceIoError> {
		ResourceIoQueue::new(self, descriptor)
	}
}

/// Maps the portable command limit to DirectStorage's fixed queue-capacity range.
fn direct_storage_queue_capacity(max_commands_in_flight: usize) -> Result<u16, ResourceIoError> {
	let capacity = if max_commands_in_flight == 0 {
		DSTORAGE_MAX_QUEUE_CAPACITY
	} else {
		u32::try_from(max_commands_in_flight).map_err(|_| {
			ResourceIoError::QueueCreation(
				"The DirectStorage command limit is larger than a native queue can represent".to_string(),
			)
		})?
	};
	if !(DSTORAGE_MIN_QUEUE_CAPACITY..=DSTORAGE_MAX_QUEUE_CAPACITY).contains(&capacity) {
		return Err(ResourceIoError::QueueCreation(format!(
			"DirectStorage queue capacity must be between {DSTORAGE_MIN_QUEUE_CAPACITY} and {DSTORAGE_MAX_QUEUE_CAPACITY} commands"
		)));
	}
	u16::try_from(capacity).map_err(|_| {
		ResourceIoError::QueueCreation("The DirectStorage queue capacity does not fit its native field".to_string())
	})
}

/// Selects the physical file range, stored size, and request compression used by one DirectStorage request.
///
/// A GDeflate file may hold blocks that did not shrink. Such a block stores exactly its decoded bytes, so a stored
/// range as large as the decoded size is read without decompression. This is the same convention CPU-compressed payloads use.
fn native_source_range(
	request: usize,
	source: ResourceIoFileRegion,
	compression: ResourceIoCompression,
	uncompressed_size: u32,
) -> Result<(u64, u32, ResourceIoCompression), ResourceIoError> {
	match compression {
		ResourceIoCompression::None => Ok((
			u64::try_from(source.decoded_offset).map_err(|_| ResourceIoError::InvalidSourceRange { request })?,
			uncompressed_size,
			ResourceIoCompression::None,
		)),
		ResourceIoCompression::GDeflate1 => {
			let stored = source.stored_range.ok_or(ResourceIoError::InvalidSourceRange { request })?;
			let size = u32::try_from(stored.size).map_err(|_| ResourceIoError::InvalidSourceRange { request })?;
			match size.cmp(&uncompressed_size) {
				std::cmp::Ordering::Less => Ok((stored.offset, size, ResourceIoCompression::GDeflate1)),
				std::cmp::Ordering::Equal => Ok((stored.offset, size, ResourceIoCompression::None)),
				std::cmp::Ordering::Greater => Err(ResourceIoError::InvalidSourceRange { request }),
			}
		}
		_ => Err(ResourceIoError::UnsupportedCompression(compression)),
	}
}

/// Validates an image region and computes the native subresource, box, and file layout.
fn validate_image_destination(
	context: &context::Context,
	request: usize,
	load: ResourceIoImageLoad,
	destination: &context::ResourceIoImageDestination,
) -> Result<(u32, D3D12_BOX, ImageFootprint), ResourceIoError> {
	if load.mip_level >= destination.mip_levels || load.array_layer >= destination.array_layers {
		return Err(ResourceIoError::InvalidDestinationRange { request });
	}
	let mip_extent = crate::resources::image::mip_extent(destination.extent, load.mip_level);
	let width = load.extent.width();
	let height = load.extent.height().max(1);
	let depth = load.extent.depth().max(1);
	let origin = [load.origin.width(), load.origin.height(), load.origin.depth()];
	let destination_extent = [mip_extent.width(), mip_extent.height().max(1), 1];
	let requested_extent = [width, height, depth];
	let [right, bottom, back] = checked_region_end(origin, requested_extent, destination_extent)
		.ok_or(ResourceIoError::InvalidDestinationRange { request })?;
	if width == 0 || depth != 1 || load.origin.depth() != 0 {
		return Err(ResourceIoError::InvalidDestinationRange { request });
	}
	if destination.format.is_depth()
		&& (load.origin != utils::Extent::new(0, 0, 0) || requested_extent != [destination_extent[0], destination_extent[1], 1])
	{
		return Err(ResourceIoError::InvalidDestinationRange { request });
	}
	if destination.format.bc_bytes_per_block().is_some()
		&& !block_compressed_region_is_aligned(origin, [right, bottom, back], destination_extent)
	{
		return Err(ResourceIoError::InvalidDestinationRange { request });
	}

	if unsafe { destination.resource.GetDesc() }.Dimension != D3D12_RESOURCE_DIMENSION_TEXTURE2D {
		return Err(ResourceIoError::InvalidDestinationRange { request });
	}
	let footprint = image_footprint(context, destination.format, width, height)
		.map_err(|_| ResourceIoError::InvalidDestinationRange { request })?;
	if load.source_bytes_per_row != footprint.row_pitch || load.source_bytes_per_image != footprint.image_pitch {
		return Err(ResourceIoError::InvalidDestinationRange { request });
	}
	let subresource = load
		.array_layer
		.checked_mul(destination.mip_levels)
		.and_then(|layer| layer.checked_add(load.mip_level))
		.ok_or(ResourceIoError::InvalidDestinationRange { request })?;
	let [right, bottom] = if destination.format.bc_bytes_per_block().is_some() {
		block_compressed_physical_end([right, bottom])
	} else {
		[right, bottom]
	};
	Ok((
		subresource,
		D3D12_BOX {
			left: load.origin.width(),
			top: load.origin.height(),
			front: 0,
			right,
			bottom,
			back: 1,
		},
		footprint,
	))
}

/// Extends a block-compressed region end that stops at a mip edge to the next whole block.
///
/// D3D12 addresses block-compressed mips by their physical size, which is rounded up to whole 4x4 blocks, and
/// DirectStorage rejects a box that ends inside a block. The rounded box covers the same blocks, so it reads the same
/// copy footprint. Callers still describe the region in texels and stop it at the mip edge.
fn block_compressed_physical_end(end: [u32; 2]) -> [u32; 2] {
	end.map(|axis| axis.next_multiple_of(4))
}

/// Computes a region end only when every axis fits within the destination.
fn checked_region_end(origin: [u32; 3], extent: [u32; 3], destination_extent: [u32; 3]) -> Option<[u32; 3]> {
	let end = [
		origin[0].checked_add(extent[0])?,
		origin[1].checked_add(extent[1])?,
		origin[2].checked_add(extent[2])?,
	];
	(end[0] <= destination_extent[0] && end[1] <= destination_extent[1] && end[2] <= destination_extent[2]).then_some(end)
}

/// Computes the exact D3D12 copy footprint DirectStorage expects for one 2D region.
fn image_footprint(
	context: &context::Context,
	format: crate::Formats,
	width: u32,
	height: u32,
) -> Result<ImageFootprint, ResourceIoError> {
	if width == 0 || height == 0 {
		return Err(ResourceIoError::InvalidImageLayout);
	}
	let descriptor = D3D12_RESOURCE_DESC {
		Dimension: D3D12_RESOURCE_DIMENSION_TEXTURE2D,
		Alignment: 0,
		Width: u64::from(width),
		Height: height,
		DepthOrArraySize: 1,
		MipLevels: 1,
		Format: context::Context::dxgi_format(format).ok_or(ResourceIoError::InvalidImageLayout)?,
		SampleDesc: DXGI_SAMPLE_DESC { Count: 1, Quality: 0 },
		Layout: D3D12_TEXTURE_LAYOUT_UNKNOWN,
		Flags: D3D12_RESOURCE_FLAG_NONE,
	};
	let mut layout = D3D12_PLACED_SUBRESOURCE_FOOTPRINT::default();
	let mut row_count = 0;
	let mut row_size = 0;
	let mut total_bytes = 0;
	unsafe {
		context.resource_io_native_device().GetCopyableFootprints(
			&descriptor,
			0,
			1,
			0,
			Some(&mut layout),
			Some(&mut row_count),
			Some(&mut row_size),
			Some(&mut total_bytes),
		);
	}
	let row_pitch = usize::try_from(layout.Footprint.RowPitch).map_err(|_| ResourceIoError::InvalidImageLayout)?;
	let image_pitch = row_pitch
		.checked_mul(usize::try_from(row_count).map_err(|_| ResourceIoError::InvalidImageLayout)?)
		.ok_or(ResourceIoError::InvalidImageLayout)?;
	let total_bytes = u32::try_from(total_bytes).map_err(|_| ResourceIoError::InvalidImageLayout)?;
	if row_pitch == 0 || row_size == 0 || image_pitch == 0 || total_bytes == 0 {
		return Err(ResourceIoError::InvalidImageLayout);
	}
	Ok(ImageFootprint {
		row_pitch,
		image_pitch,
		total_bytes,
	})
}

/// Checks the copy-region restrictions imposed by block-compressed DX12 formats.
fn block_compressed_region_is_aligned(origin: [u32; 3], end: [u32; 3], destination_extent: [u32; 3]) -> bool {
	origin[0].is_multiple_of(4)
		&& origin[1].is_multiple_of(4)
		&& (end[0].is_multiple_of(4) || end[0] == destination_extent[0])
		&& (end[1].is_multiple_of(4) || end[1] == destination_extent[1])
}

/// Reports the file, destination, compression, and scheduling paths exposed by DirectStorage.
fn direct_storage_resource_io_capabilities() -> ResourceIoCapabilities {
	ResourceIoCapabilities {
		sources: ResourceIoSourceKinds::FILE,
		destinations: ResourceIoDestinationKinds::BUFFER | ResourceIoDestinationKinds::IMAGE_REGION,
		compression: ResourceIoCompressionMethods::GDEFLATE_1,
		features: ResourceIoFeatures::CANCELLATION,
	}
}

/// Converts optional UTF-8 diagnostic metadata into a stable native C string.
fn native_name(name: Option<&str>) -> Option<CString> {
	name.and_then(|name| CString::new(name).ok())
}

/// Returns a null pointer when optional diagnostic metadata is unavailable.
fn native_name_pointer(name: Option<&CString>) -> PCSTR {
	name.map_or_else(PCSTR::null, |name| PCSTR(name.as_ptr().cast()))
}

/// Converts a runtime-loader failure into an actionable diagnostic for the calling operation.
fn runtime_load_message(error: libloading::Error) -> String {
	format!("{error}. {DIRECT_STORAGE_RUNTIME_GUIDANCE}")
}

/// Converts a native error into the diagnostic retained by the GHI error.
fn native_error_message(error: &windows::core::Error) -> String {
	format!("{} (HRESULT {:#010X})", error.message(), error.code().0 as u32)
}

/// The `GDeflateEncoder` struct lets offline resource tools compress many DirectStorage blocks with one codec.
///
/// BELD creates one encoder per GPU-backed texture and compresses every block of that texture through it, so the
/// runtime modules are loaded once instead of once per block. Each block it produces is independent, so record its
/// physical range with [`ResourceIoFileRegion::stored_range`] when loading it.
pub struct GDeflateEncoder {
	codec: IDStorageCompressionCodec,
	// Declared last so the codec is released before the modules can unload.
	_runtime: DirectStorageRuntime,
}

// SAFETY: DirectStorage documents its COM interfaces as free-threaded, and each `GDeflateEncoder` owns its codec and
// loaded runtime modules exclusively. Ownership may move between threads (such as into a worker pool); `Sync` is
// deliberately not claimed so only one thread uses a given encoder at a time.
unsafe impl Send for GDeflateEncoder {}

impl GDeflateEncoder {
	/// Loads the DirectStorage runtime and creates a GDeflate codec using DirectStorage's default thread count.
	///
	/// Returns [`ResourceIoError::Execution`] when the runtime modules are missing.
	pub fn new() -> Result<Self, ResourceIoError> {
		Self::with_threads(0)
	}

	/// Loads the DirectStorage runtime and creates a GDeflate codec configured with `num_threads` internal worker
	/// threads (`0` uses DirectStorage's default; `1` avoids thread oversubscription when callers already parallelize
	/// across textures).
	///
	/// Returns [`ResourceIoError::Execution`] when the runtime modules are missing.
	pub fn with_threads(num_threads: u32) -> Result<Self, ResourceIoError> {
		let runtime = DirectStorageRuntime::load().map_err(ResourceIoError::Execution)?;
		let codec = runtime.create_compression_codec(num_threads)?;
		Ok(Self {
			codec,
			_runtime: runtime,
		})
	}

	/// Compresses `decoded` into `output` as one independent GDeflate block.
	///
	/// `output` is cleared and reused, so callers keep one buffer for every block. Returns `Ok(None)` when the block
	/// would not shrink, because DirectStorage rejects a decompression request whose stored size is not smaller than
	/// its decoded size; store such a block raw instead.
	pub fn compress(&self, decoded: &[u8], output: &mut Vec<u8>) -> Result<Option<usize>, ResourceIoError> {
		output.clear();
		if decoded.is_empty() {
			return Ok(None);
		}
		let bound = unsafe { self.codec.CompressBufferBound(decoded.len()) };
		if bound == 0 {
			return Err(ResourceIoError::Execution(
				"DirectStorage returned an empty compression bound for a nonempty payload".to_string(),
			));
		}
		output.reserve(bound);
		let spare = output.spare_capacity_mut();
		let mut compressed_size = 0;
		// `DSTORAGE_COMPRESSION_FASTEST` produces standard GDeflate 1.0 streams at ~10x the encode throughput of
		// `DSTORAGE_COMPRESSION_DEFAULT` with ~3% larger output on BC5/BC7 textures, keeping offline Windows texture
		// bakes comparable to macOS Metal I/O LZ4.
		unsafe {
			self.codec
				.CompressBuffer(
					decoded.as_ptr().cast(),
					decoded.len(),
					DSTORAGE_COMPRESSION_FASTEST,
					spare.as_mut_ptr().cast(),
					spare.len(),
					&mut compressed_size,
				)
				.map_err(|error| ResourceIoError::Execution(native_error_message(&error)))?;
		}
		if compressed_size > spare.len() {
			return Err(ResourceIoError::Execution(
				"DirectStorage reported compressed output larger than the allocated codec bound".to_string(),
			));
		}
		// SAFETY: `CompressBuffer` initialized `compressed_size` bytes in `spare` and returned `Ok`.
		unsafe { output.set_len(compressed_size) };
		Ok((compressed_size < decoded.len()).then_some(compressed_size))
	}
}

#[cfg(test)]
mod tests {

	use super::*;

	#[test]
	fn compressed_sources_require_a_nonempty_stored_block() {
		let file = ResourceIoFileHandle::from_index(0);
		let missing = ResourceIoFileRegion::new(file, 0);
		let empty = ResourceIoFileRegion::new(file, 0).stored_range(20, 0);
		let valid = ResourceIoFileRegion::new(file, 64).stored_range(20, 12);

		assert_eq!(
			native_source_range(3, missing, ResourceIoCompression::GDeflate1, 64),
			Err(ResourceIoError::InvalidSourceRange { request: 3 })
		);
		assert_eq!(
			validate_source_range(4, empty),
			Err(ResourceIoError::InvalidSourceRange { request: 4 })
		);
		assert_eq!(
			native_source_range(5, valid, ResourceIoCompression::GDeflate1, 64),
			Ok((20, 12, ResourceIoCompression::GDeflate1))
		);
		// A block that did not shrink is stored raw and read without decompression.
		assert_eq!(
			native_source_range(6, valid, ResourceIoCompression::GDeflate1, 12),
			Ok((20, 12, ResourceIoCompression::None))
		);
		assert_eq!(
			native_source_range(7, valid, ResourceIoCompression::GDeflate1, 11),
			Err(ResourceIoError::InvalidSourceRange { request: 7 })
		);
	}

	#[test]
	fn block_compressed_edges_round_up_to_whole_blocks() {
		assert_eq!(block_compressed_physical_end([16, 10]), [16, 12]);
		assert_eq!(block_compressed_physical_end([1, 1]), [4, 4]);
		assert_eq!(block_compressed_physical_end([8, 8]), [8, 8]);
	}

	#[test]
	fn block_compressed_regions_allow_aligned_blocks_and_short_edges() {
		assert!(block_compressed_region_is_aligned([4, 4, 0], [8, 8, 1], [10, 10, 1]));
		assert!(block_compressed_region_is_aligned([8, 8, 0], [10, 10, 1], [10, 10, 1]));
		assert!(!block_compressed_region_is_aligned([2, 4, 0], [8, 8, 1], [10, 10, 1]));
		assert!(!block_compressed_region_is_aligned([4, 4, 0], [9, 8, 1], [10, 10, 1]));
	}
}
