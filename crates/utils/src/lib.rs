//! Shared allocation, callable, collection, and data-conversion utilities for Byte-Engine crates.


pub type BoxedFuture<'a, T> = std::pin::Pin<Box<dyn std::future::Future<Output = T> + 'a>>;

pub mod sync;

pub mod r#async;
pub mod availability_graph;
pub mod bit_array;
pub mod byte_size;
pub mod copy_fn;
pub mod file;
pub mod glob;
pub mod hex;
pub mod range_allocator;
pub mod smoothed_value;
pub mod stable_vec;

/// The base of every link to the online documentation. Set `BYTE_ENGINE_DOCS_BASE_URL` at build time to link elsewhere.
const ONLINE_DOCS_BASE_URL: &str = match option_env!("BYTE_ENGINE_DOCS_BASE_URL") {
	Some(url) => url,
	None => "https://byte-engine.0x44491229.dev/docs",
};

/// Builds a link to one online documentation page, such as the recovery guide an error message points to.
pub fn online_docs_url(path: &str) -> String {
	format!(
		"{}/{}",
		ONLINE_DOCS_BASE_URL.trim_end_matches('/'),
		path.trim_start_matches('/')
	)
}

pub type Box<T> = smallbox::SmallBox<T, [u8; 32]>;
pub use availability_graph::{AvailabilityGraph, AvailabilityGraphError, AvailabilityHandle};
pub use byte_size::ByteSize;
pub use copy_fn::{InlineCopyFn, InlineCopyFnError};
pub use glob::Glob;
/// Fast in-memory hashing for engine collections.
///
/// Use [`hash::HashMap`] or [`hash::HashSet`] for global allocations. For a custom
/// allocator, pass [`hash::FxBuildHasher`] to an allocator-aware collection.
pub mod hash {
	pub use rustc_hash::{FxBuildHasher, FxHashMap as HashMap, FxHashSet as HashSet, FxHasher};
}
pub use range_allocator::RangeAllocator;
pub use sonic_rs as json;
pub use stable_vec::{StableVec, StableVecHandle};
/// The `BufferAllocator` struct carves disjoint mutable byte slices from a backing buffer without reallocation.
pub struct BufferAllocator<'a> {
	buffer: &'a mut [u8],
	offset: usize,
}

impl<'a> BufferAllocator<'a> {
	/// Creates an allocator over `buffer`, starting at byte offset zero.
	pub fn new(buffer: &'a mut [u8]) -> Self {
		Self { buffer, offset: 0 }
	}

	/// Carves `size` bytes from the remaining buffer.
	///
	/// # Panics
	///
	/// Panics when fewer than `size` bytes remain in the backing buffer.
	pub fn take(&mut self, size: usize) -> &'a mut [u8] {
		self.take_with_offset(size).1
	}

	/// Carves `size` bytes from the remaining buffer and returns their byte offset from the start of the backing buffer.
	///
	/// # Panics
	///
	/// Panics when fewer than `size` bytes remain in the backing buffer.
	pub fn take_with_offset(&mut self, size: usize) -> (usize, &'a mut [u8]) {
		assert!(
			size <= self.buffer.len(),
			"Buffer allocator has only {} bytes remaining for a {size}-byte allocation. The most likely cause is a backing buffer sized too small for all uploads. Size the backing buffer to cover every allocation and its alignment padding.",
			self.buffer.len(),
		);
		let offset = self.offset;
		let (allocated, remaining) = std::mem::take(&mut self.buffer).split_at_mut(size);
		self.buffer = remaining;
		self.offset += size;
		(offset, allocated)
	}

	/// Advances to the next multiple of `alignment` (treating `0` as `1`), carves `size` bytes, and returns their byte
	/// offset from the start of the backing buffer.
	///
	/// # Panics
	///
	/// Panics when the aligned offset or allocation size overflows `usize`, or when the remaining buffer cannot hold
	/// both the alignment padding and `size` bytes.
	pub fn take_with_offset_aligned(&mut self, size: usize, alignment: usize) -> (usize, &'a mut [u8]) {
		let alignment = alignment.max(1);
		let aligned_offset = self.offset.checked_next_multiple_of(alignment).unwrap_or_else(|| {
			panic!(
				"Buffer allocator alignment {alignment} overflowed at offset {}. The most likely cause is an invalid or excessively large alignment value. Pass a smaller alignment that fits within addressable memory.",
				self.offset,
			)
		});
		let padding = aligned_offset - self.offset;
		let total = padding.checked_add(size).unwrap_or_else(|| {
			panic!(
				"Buffer allocator aligned allocation of {size} bytes with {padding} bytes of padding overflowed. The most likely cause is an invalid allocation size or alignment. Pass a smaller size or alignment."
			)
		});
		assert!(
			total <= self.buffer.len(),
			"Buffer allocator has only {} bytes remaining for a {size}-byte allocation with {padding} bytes of alignment padding. The most likely cause is a backing buffer sized too small for aligned uploads. Size the backing buffer to include alignment padding.",
			self.buffer.len(),
		);
		let (_, tail) = std::mem::take(&mut self.buffer).split_at_mut(padding);
		let (allocated, remaining) = tail.split_at_mut(size);
		self.buffer = remaining;
		self.offset = aligned_offset + size;
		(aligned_offset, allocated)
	}
}

/// The `Extent` struct represents the size and dimensionality of a region.
///
/// A zero marks an unused trailing dimension. Use [`Self::line`] for one-dimensional
/// regions, [`Self::rectangle`] or [`Self::square`] for two-dimensional regions,
/// and [`Self::cube`] when all three dimensions are used.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub struct Extent {
	width: u32,
	height: u32,
	depth: u32,
}

impl Extent {
	/// Creates an extent from explicit axis sizes.
	///
	/// Set each unused trailing dimension to zero. Prefer [`Self::line`],
	/// [`Self::rectangle`], or [`Self::cube`] when the dimensionality is known.
	pub fn new(width: u32, height: u32, depth: u32) -> Self {
		Self { width, height, depth }
	}

	/// Creates a one-dimensional extent.
	pub fn line(width: u32) -> Self {
		Self {
			width,
			height: 0,
			depth: 0,
		}
	}

	/// Creates a square two-dimensional extent.
	pub const fn square(size: u32) -> Self {
		Self {
			width: size,
			height: size,
			depth: 0,
		}
	}

	/// Creates a rectangular two-dimensional extent.
	pub const fn rectangle(width: u32, height: u32) -> Self {
		Self { width, height, depth: 0 }
	}

	/// Creates a three-dimensional extent.
	pub fn cube(width: u32, height: u32, depth: u32) -> Self {
		Self { width, height, depth }
	}

	pub fn as_tuple(&self) -> (u32, u32, u32) {
		(self.width, self.height, self.depth)
	}

	pub fn as_array(&self) -> [u32; 3] {
		[self.width, self.height, self.depth]
	}

	#[inline]
	pub fn width(&self) -> u32 {
		self.width
	}
	#[inline]
	pub fn height(&self) -> u32 {
		self.height
	}
	#[inline]
	pub fn depth(&self) -> u32 {
		self.depth
	}

	pub fn aspect_ratio(&self) -> f32 {
		(self.width as f32) / (self.height as f32)
	}

	/// Returns the dimensions of mip `level`, halving each axis per level and keeping it at least one.
	///
	/// An unused height or depth stays zero, so the mip keeps the image's dimensionality.
	pub fn mip(self, level: u32) -> Self {
		let shrink = |size: u32| size.checked_shr(level).unwrap_or(0).max(1);
		Self {
			width: shrink(self.width),
			height: if self.height == 0 { 0 } else { shrink(self.height) },
			depth: if self.depth == 0 { 0 } else { shrink(self.depth) },
		}
	}

	/// Divides a two-dimensional extent for a reduced-resolution image, keeping each side at least one.
	///
	/// A `divisor` of `2` gives a half-resolution image.
	pub fn scaled_down(self, divisor: u32) -> Self {
		Self::rectangle((self.width / divisor).max(1), (self.height / divisor).max(1))
	}

	/// Returns the number of active axes encoded by nonzero dimensions.
	pub fn dimensions(&self) -> u32 {
		if self.width == 0 {
			0
		} else if self.depth != 0 {
			3
		} else if self.height != 0 {
			2
		} else {
			1
		}
	}
}

impl From<[u32; 3]> for Extent {
	fn from(array: [u32; 3]) -> Self {
		Self {
			width: array[0],
			height: array[1],
			depth: array[2],
		}
	}
}

/// Color transfer and luminance functions shared by CPU image processing, lighting, and diagnostics.
///
/// Use these instead of restating the constants, so every CPU path encodes and weighs color the same way. GPU
/// shaders keep their own copies.
pub mod color {
	/// Removes the IEC 61966-2-1 sRGB transfer function from one normalized channel.
	pub fn srgb_to_linear(encoded: f32) -> f32 {
		if encoded <= 0.04045 {
			encoded / 12.92
		} else {
			((encoded + 0.055) / 1.055).powf(2.4)
		}
	}

	/// Applies the IEC 61966-2-1 sRGB transfer function to one linear channel.
	pub fn linear_to_srgb(value: f32) -> f32 {
		if value <= 0.0031308 {
			12.92 * value
		} else {
			1.055 * value.powf(1.0 / 2.4) - 0.055
		}
	}

	/// Returns the Rec. 709 relative luminance of linear RGB.
	pub fn rec709_luminance(red: f32, green: f32, blue: f32) -> f32 {
		0.2126 * red + 0.7152 * green + 0.0722 * blue
	}
}

#[derive(Debug, Clone, Copy, PartialEq)]
pub struct RGBA {
	pub r: f32,
	pub g: f32,
	pub b: f32,
	pub a: f32,
}

impl std::ops::Mul for RGBA {
	type Output = Self;

	fn mul(self, rhs: Self) -> Self::Output {
		Self {
			r: self.r * rhs.r,
			g: self.g * rhs.g,
			b: self.b * rhs.b,
			a: self.a * rhs.a,
		}
	}
}

impl std::ops::Mul<f32> for RGBA {
	type Output = Self;

	fn mul(self, rhs: f32) -> Self::Output {
		Self {
			r: self.r * rhs,
			g: self.g * rhs,
			b: self.b * rhs,
			a: self.a * rhs,
		}
	}
}

impl std::hash::Hash for RGBA {
	fn hash<H: std::hash::Hasher>(&self, state: &mut H) {
		self.r.to_bits().hash(state);
		self.g.to_bits().hash(state);
		self.b.to_bits().hash(state);
		self.a.to_bits().hash(state);
	}
}

impl RGBA {
	pub const fn new(r: f32, g: f32, b: f32, a: f32) -> Self {
		Self { r, g, b, a }
	}

	pub fn black() -> Self {
		Self {
			r: 0.0,
			g: 0.0,
			b: 0.0,
			a: 1.0,
		}
	}

	pub fn white() -> Self {
		Self {
			r: 1.0,
			g: 1.0,
			b: 1.0,
			a: 1.0,
		}
	}

	pub fn transparent() -> Self {
		Self {
			r: 0.0,
			g: 0.0,
			b: 0.0,
			a: 0.0,
		}
	}
}

impl Default for RGBA {
	fn default() -> Self {
		Self::black()
	}
}

impl From<RGBA> for [f32; 4] {
	fn from(val: RGBA) -> Self {
		[val.r, val.g, val.b, val.a]
	}
}

#[cfg(test)]
mod tests {
	use super::{BufferAllocator, Extent};

	#[test]
	fn buffer_allocator_returns_disjoint_ranges_and_tracks_padding() {
		let mut storage = [0u8; 16];
		{
			let mut allocator = BufferAllocator::new(&mut storage);

			let (first_offset, first) = allocator.take_with_offset(3);
			let (second_offset, second) = allocator.take_with_offset_aligned(4, 4);
			// Write to both slices while they are simultaneously live to verify non-aliasing disjointness.
			second.copy_from_slice(&[4, 5, 6, 7]);
			first.copy_from_slice(&[1, 2, 3]);

			assert_eq!(first_offset, 0);
			assert_eq!(second_offset, 4);
		}

		assert_eq!(&storage[..8], &[1, 2, 3, 0, 4, 5, 6, 7]);
	}

	#[test]
	fn buffer_allocator_handles_zero_size_and_zero_alignment_and_exact_capacity() {
		let mut storage = [0u8; 8];
		let mut allocator = BufferAllocator::new(&mut storage);

		let (zero_offset, zero_slice) = allocator.take_with_offset(0);
		assert_eq!(zero_offset, 0);
		assert!(zero_slice.is_empty());

		let (unaligned_offset, unaligned) = allocator.take_with_offset_aligned(3, 0);
		assert_eq!(unaligned_offset, 0);
		unaligned.copy_from_slice(&[10, 20, 30]);

		let (aligned_zero_offset, aligned_zero) = allocator.take_with_offset_aligned(0, 4);
		assert_eq!(aligned_zero_offset, 4);
		assert!(aligned_zero.is_empty());

		let (rest_offset, rest) = allocator.take_with_offset(4);
		assert_eq!(rest_offset, 4);
		rest.copy_from_slice(&[40, 50, 60, 70]);

		// Taking zero bytes at exact capacity still succeeds.
		let (end_offset, end_slice) = allocator.take_with_offset(0);
		assert_eq!(end_offset, 8);
		assert!(end_slice.is_empty());

		assert_eq!(storage, [10, 20, 30, 0, 40, 50, 60, 70]);
	}

	#[test]
	#[should_panic(expected = "Buffer allocator has only")]
	fn buffer_allocator_panics_cleanly_when_allocation_exceeds_remaining_capacity() {
		let mut storage = [0u8; 4];
		let mut allocator = BufferAllocator::new(&mut storage);
		let _ = allocator.take(3);
		let _ = allocator.take(2);
	}

	#[test]
	#[should_panic(expected = "Buffer allocator has only")]
	fn buffer_allocator_panics_cleanly_when_alignment_padding_exceeds_remaining_capacity() {
		let mut storage = [0u8; 4];
		let mut allocator = BufferAllocator::new(&mut storage);
		let _ = allocator.take(1);
		let _ = allocator.take_with_offset_aligned(1, 8);
	}

	#[test]
	#[should_panic(expected = "Buffer allocator")]
	fn buffer_allocator_panics_cleanly_on_alignment_overflow() {
		let mut storage = [0u8; 16];
		let mut allocator = BufferAllocator::new(&mut storage);
		let _ = allocator.take(1);
		let _ = allocator.take_with_offset_aligned(1, usize::MAX);
	}

	#[test]
	fn extent_dimensions_mips_and_reductions_preserve_active_axes() {
		assert_eq!(Extent::line(8).dimensions(), 1);
		assert_eq!(Extent::square(8).dimensions(), 2);
		assert_eq!(Extent::cube(8, 4, 2).dimensions(), 3);
		assert_eq!(Extent::new(8, 1, 1).dimensions(), 3);
		assert_eq!(Extent::rectangle(8, 1).dimensions(), 2);
		assert_eq!(Extent::new(0, 0, 0).dimensions(), 0);
		assert_eq!(Extent::rectangle(17, 9).mip(1), Extent::rectangle(8, 4));
		assert_eq!(Extent::rectangle(17, 9).mip(40), Extent::rectangle(1, 1));
		assert_eq!(Extent::cube(8, 4, 2).mip(2), Extent::cube(2, 1, 1));
		assert_eq!(Extent::rectangle(1919, 1079).scaled_down(2), Extent::rectangle(959, 539));
		assert_eq!(Extent::square(1).scaled_down(2), Extent::square(1));
		assert_eq!(Extent::rectangle(16, 9).aspect_ratio(), 16.0 / 9.0);
	}
}
