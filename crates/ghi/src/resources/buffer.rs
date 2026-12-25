use std::alloc::Layout;

use crate::{BaseBufferHandle, Copies, DataTypes, HostAccess, PrivateHandle, Uses};

/// The `BufferContents` trait lets one typed buffer API cover both fixed-size values and runtime-length arrays.
///
/// A [`crate::BufferHandle<T>`] with a [`crate::Pod`] `T` holds exactly one `T`. A `BufferHandle<[T]>` holds as many
/// `T` elements as [`Builder::length`] requested when [`crate::context::ContextCreate::build_buffer`] created it.
/// CPU views of an array buffer are ordinary slices, so indexing past the allocated length panics instead of
/// reading unrelated memory.
///
/// The trait is sealed. Only `T` and `[T]` for a [`crate::Pod`] `T` implement it.
pub trait BufferContents: sealed::Sealed {
	/// Returns the allocation layout for these contents and the builder's optional element count.
	///
	/// # Panics
	///
	/// Panics when a single value receives a length, when an array receives none, or when the array size overflows.
	fn layout(length: Option<usize>) -> Layout;

	/// Returns a typed pointer over `byte_count` mapped bytes, or `None` when the range cannot hold these contents.
	///
	/// An array view covers every whole element that fits in `byte_count`.
	fn from_raw_parts(pointer: *mut u8, byte_count: usize) -> Option<*mut Self>;

	/// Returns the number of bytes a pointer from [`Self::from_raw_parts`] covers.
	fn byte_count(pointer: *const Self) -> usize;
}

mod sealed {
	pub trait Sealed {}
	impl<T: crate::Pod> Sealed for T {}
	impl<T: crate::Pod> Sealed for [T] {}
}

impl<T: crate::Pod> BufferContents for T {
	fn layout(length: Option<usize>) -> Layout {
		assert!(
			length.is_none(),
			"Invalid buffer length. The most likely cause is that buffer::Builder::length was set for a single-value buffer type; use a slice type such as `[T]` for runtime-length buffers."
		);
		Layout::new::<T>()
	}

	fn from_raw_parts(pointer: *mut u8, byte_count: usize) -> Option<*mut T> {
		if std::mem::size_of::<T>() == 0 {
			return Some(std::ptr::NonNull::<T>::dangling().as_ptr());
		}

		(byte_count >= std::mem::size_of::<T>()
			&& !pointer.is_null()
			&& (pointer as usize).is_multiple_of(std::mem::align_of::<T>()))
		.then_some(pointer.cast::<T>())
	}

	fn byte_count(_: *const T) -> usize {
		std::mem::size_of::<T>()
	}
}

impl<T: crate::Pod> BufferContents for [T] {
	fn layout(length: Option<usize>) -> Layout {
		let length = length.expect(
			"Missing buffer length. The most likely cause is that an array buffer was built without calling buffer::Builder::length.",
		);
		assert!(
			std::mem::size_of::<T>() != 0,
			"Invalid array buffer element. The most likely cause is that the element type is zero-sized and cannot give the array a byte size."
		);
		Layout::array::<T>(length).expect(
			"Invalid buffer length. The most likely cause is that the element count times the element size overflows addressable memory.",
		)
	}

	fn from_raw_parts(pointer: *mut u8, byte_count: usize) -> Option<*mut [T]> {
		let element_size = std::mem::size_of::<T>();
		if element_size == 0 {
			return None;
		}

		let length = byte_count / element_size;
		// An empty slice still needs a non-null, aligned pointer, but never reads through it.
		let elements = if length == 0 {
			std::ptr::NonNull::<T>::dangling().as_ptr()
		} else if !pointer.is_null() && (pointer as usize).is_multiple_of(std::mem::align_of::<T>()) {
			pointer.cast::<T>()
		} else {
			return None;
		};
		Some(std::ptr::slice_from_raw_parts_mut(elements, length))
	}

	fn byte_count(pointer: *const [T]) -> usize {
		pointer.len() * std::mem::size_of::<T>()
	}
}

/// The `Mapping` struct transfers exclusive CPU access to one persistently mapped buffer.
///
/// A mapping does not own the backend allocation. The context that created it must remain
/// alive until the mapping and every region derived from it are no longer used.
pub struct Mapping {
	address: usize,
	byte_count: usize,
}

impl Mapping {
	/// Creates an exclusive mapping capability for backend-owned memory.
	///
	/// # Safety
	///
	/// `pointer..pointer + byte_count` must remain allocated and mapped until this
	/// capability is discarded. No other CPU mapping may access that range while
	/// this capability or any region derived from it exists.
	pub(crate) unsafe fn from_raw_parts(pointer: *mut u8, byte_count: usize) -> Self {
		assert!(
			!pointer.is_null(),
			"Buffer mapping transfer failed. The most likely cause is that the buffer was not created with CPU-visible memory."
		);
		Self {
			address: pointer as usize,
			byte_count,
		}
	}

	/// Creates an exclusive mapping capability from a validated typed buffer pointer.
	///
	/// # Safety
	///
	/// `pointer` must remain allocated and mapped for [`BufferContents::byte_count`] bytes until this capability is
	/// discarded, with no concurrent CPU access.
	pub(crate) unsafe fn from_typed<T: ?Sized + BufferContents>(pointer: *mut T) -> Self {
		// SAFETY: Forwarded to `from_raw_parts` with the exact byte range `T` spans.
		unsafe { Self::from_raw_parts(pointer.cast::<u8>(), T::byte_count(pointer)) }
	}

	/// Returns the mapped byte count.
	pub fn byte_count(&self) -> usize {
		self.byte_count
	}

	/// Consumes the mapping and returns its address and byte count for an exclusive region owner.
	pub fn into_raw_parts(self) -> (usize, usize) {
		(self.address, self.byte_count)
	}

	/// Consumes the mapping and returns its bytes as a mutable slice.
	///
	/// # Safety
	///
	/// - The caller must ensure the backing buffer and its creating context remain alive and mapped for the entire
	///   chosen lifetime `'a`, with no concurrent GPU or CPU access to this byte range during `'a`.
	/// - The chosen lifetime `'a` must not outlive the mapping contract of the call that produced this [`Mapping`].
	pub unsafe fn into_bytes<'a>(self) -> &'a mut [u8] {
		// SAFETY: The mapping covers `byte_count` mapped bytes transferred exclusively to this owner, and the caller
		// guarantees that the backing allocation remains live, mapped, and unaliased for `'a`.
		unsafe { std::slice::from_raw_parts_mut(self.address as *mut u8, self.byte_count) }
	}
}

/// Checks that a buffer can be mapped in a frame: the CPU writes it and every frame in flight has its own copy.
pub(crate) fn assert_frame_mappable(host_access: HostAccess, copies: Copies) {
	assert!(
		host_access == HostAccess::Write && copies == Copies::PerFrame,
		"Buffer cannot be mapped in a frame. The most likely cause is that it was built without HostAccess::Write and Copies::PerFrame. Build it with both, or fill a one-copy buffer through Context::map_unsynchronized."
	);
}

/// Checks that a buffer can be read in a frame: the CPU reads it and every frame in flight has its own copy.
pub(crate) fn assert_frame_readable(host_access: HostAccess, copies: Copies) {
	assert!(
		host_access == HostAccess::Read && copies == Copies::PerFrame,
		"Buffer cannot be read in a frame. The most likely cause is that it was built without HostAccess::Read and Copies::PerFrame. Build it with both."
	);
}

/// Checks that a buffer can be mapped without synchronization: the CPU accesses it and it has one copy.
pub(crate) fn assert_unsynchronized_mappable(host_access: HostAccess, copies: Copies) {
	assert!(
		host_access != HostAccess::None && copies == Copies::One,
		"Buffer cannot be mapped without synchronization. The most likely cause is that it has no host access or has a copy per frame. Build it with host access and Copies::One, or map a per-frame buffer with Frame::map."
	);
}

/// Checks that a buffer takes initial contents from the CPU.
pub(crate) fn assert_initializable(host_access: HostAccess) {
	assert!(
		host_access == HostAccess::Write,
		"Buffer cannot be initialized from the CPU. The most likely cause is that it was built without HostAccess::Write. Build it with HostAccess::Write, or fill it with GPU commands."
	);
}

/// The `Builder` struct configures a buffer's uses, CPU access, and copies before
/// [`crate::context::ContextCreate::build_buffer`] creates it.
pub struct Builder<'a> {
	pub(crate) name: Option<&'a str>,
	pub(crate) resource_uses: Uses,
	pub(crate) host_access: HostAccess,
	pub(crate) copies: Copies,
	pub(crate) length: Option<usize>,
}

impl<'a> Builder<'a> {
	/// Creates a buffer builder for a buffer only GPU commands access, with one copy.
	///
	/// The default name is `None`. Next, declare CPU access with [`Self::host_access`] and frame copies with
	/// [`Self::copies`].
	pub fn new(resource_uses: Uses) -> Self {
		Self {
			name: None,
			resource_uses,
			host_access: HostAccess::None,
			copies: Copies::One,
			length: None,
		}
	}

	pub fn name(mut self, name: &'a str) -> Self {
		self.name = Some(name);
		self
	}

	/// Declares how the CPU accesses the buffer. See [`HostAccess`].
	pub fn host_access(mut self, host_access: HostAccess) -> Self {
		self.host_access = host_access;
		self
	}

	/// Declares how many copies the buffer has. See [`Copies`].
	pub fn copies(mut self, copies: Copies) -> Self {
		self.copies = copies;
		self
	}

	/// Sets the element count of an array buffer.
	///
	/// Set a length exactly when the buffer type is a slice, such as `BufferHandle<[u32]>`. Building a slice buffer
	/// without a length, or a single-value buffer with one, panics. See [`BufferContents`].
	pub fn length(mut self, length: usize) -> Self {
		self.length = Some(length);
		self
	}
}

crate::graphics_hardware_interface::handle::index_handle! {
	#[derive(Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Hash, Debug)]
	pub(crate) struct BufferHandle;
}

impl PrivateHandle for BufferHandle {
	fn new(i: u64) -> Self {
		BufferHandle::from_index(i)
	}

	fn index(&self) -> u64 {
		BufferHandle::index(*self)
	}
}

#[cfg(test)]
mod tests {
	use super::{BufferContents, Mapping};

	#[repr(C, align(64))]
	#[derive(Clone, Copy, bytemuck::Pod, bytemuck::Zeroable)]
	struct AlignedZeroSized;

	#[test]
	fn raw_parts_preserve_zst_alignment_and_reject_invalid_storage() {
		let zero_sized = <AlignedZeroSized as BufferContents>::from_raw_parts(std::ptr::null_mut(), 0)
			.expect("A zero-sized POD value should not require mapped storage");
		assert!(!zero_sized.is_null());
		assert!((zero_sized as usize).is_multiple_of(std::mem::align_of::<AlignedZeroSized>()));

		assert!(<u32 as BufferContents>::from_raw_parts(std::ptr::null_mut(), std::mem::size_of::<u32>()).is_none());
		let mut storage = [0u32; 2];
		assert!(<u32 as BufferContents>::from_raw_parts(storage.as_mut_ptr().cast(), std::mem::size_of::<u16>()).is_none());
		assert!(
			<u32 as BufferContents>::from_raw_parts(
				storage.as_mut_ptr().cast::<u8>().wrapping_add(1),
				std::mem::size_of::<u32>(),
			)
			.is_none()
		);
		assert_eq!(
			<u32 as BufferContents>::from_raw_parts(storage.as_mut_ptr().cast(), std::mem::size_of::<u32>()),
			Some(storage.as_mut_ptr())
		);
	}

	#[test]
	fn mapping_into_bytes_exposes_mapped_storage_within_bounded_lifetime() {
		let mut backing = [1u8, 2, 3, 4];
		// SAFETY: `backing` stays alive and unaliased for the duration of this test.
		let mapping = unsafe { Mapping::from_raw_parts(backing.as_mut_ptr(), backing.len()) };
		assert_eq!(mapping.byte_count(), 4);
		// SAFETY: The returned slice is dropped before `backing` is read again.
		let bytes = unsafe { mapping.into_bytes() };
		bytes.copy_from_slice(&[5, 6, 7, 8]);
		assert_eq!(backing, [5, 6, 7, 8]);
	}
}

/// The `BufferCopyDescriptor` struct configures one byte-range copy between buffers.
#[derive(Clone, Copy, Debug)]
pub struct BufferCopyDescriptor {
	pub source_buffer: BaseBufferHandle,
	pub source_offset: usize,
	pub destination_buffer: BaseBufferHandle,
	pub destination_offset: usize,
	pub size: usize,
}

impl BufferCopyDescriptor {
	/// Creates a buffer copy descriptor from source and destination byte ranges.
	pub fn new(
		source_buffer: BaseBufferHandle,
		source_offset: usize,
		destination_buffer: BaseBufferHandle,
		destination_offset: usize,
		size: usize,
	) -> Self {
		Self {
			source_buffer,
			source_offset,
			destination_buffer,
			destination_offset,
			size,
		}
	}
}

#[derive(Clone, Copy)]
pub struct BufferDescriptor {
	pub(in super::super) buffer: BaseBufferHandle,
	pub(in super::super) offset: usize,
	pub(in super::super) index_type: Option<DataTypes>,
}

impl BufferDescriptor {
	pub fn new<T: bytemuck::Pod, const N: usize>(buffer: crate::BufferHandle<[T; N]>) -> Self {
		Self {
			buffer: buffer.into(),
			offset: 0,
			index_type: None,
		}
	}

	pub fn offset(mut self, offset: usize) -> Self {
		self.offset = offset;
		self
	}

	pub fn index_type(mut self, index_type: DataTypes) -> Self {
		self.index_type = Some(index_type);
		self
	}
}

impl<T: ?Sized> From<crate::BufferHandle<T>> for BufferDescriptor {
	fn from(val: crate::BufferHandle<T>) -> Self {
		BufferDescriptor {
			buffer: val.into(),
			offset: 0,
			index_type: None,
		}
	}
}

impl From<BaseBufferHandle> for BufferDescriptor {
	/// Describes a whole buffer whose element type was erased, such as one chosen at runtime among differently typed buffers.
	fn from(buffer: BaseBufferHandle) -> Self {
		BufferDescriptor {
			buffer,
			offset: 0,
			index_type: None,
		}
	}
}

#[derive(Clone, Copy)]
pub struct BufferStridedRange {
	pub(in super::super) buffer_offset: BufferDescriptor,
	pub(in super::super) stride: usize,
	pub(in super::super) size: usize,
}

impl BufferStridedRange {
	pub fn new(buffer: BaseBufferHandle, offset: usize, stride: usize, size: usize) -> Self {
		Self {
			buffer_offset: BufferDescriptor {
				buffer,
				offset,
				index_type: None,
			},
			stride,
			size,
		}
	}
}
