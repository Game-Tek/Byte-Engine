use std::num::NonZeroU32;

use utils::Extent;

use crate::{BaseBufferHandle, ClearValue, Copies, Formats, ImageGroupHandle, PrivateHandle, Uses};

/// Base-level 2D rectangle for partial updates via [`crate::BufferImageCopyDescriptor::region`].
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub struct Region {
	pub offset: [u32; 2],
	pub size: [u32; 2],
}

impl Region {
	/// Checks that a partial copy addresses a nonempty, uncompressed 2D color region.
	pub(crate) fn validate(self, extent: Extent, format: Formats, layers: u32) {
		assert!(
			extent.depth() <= 1 && layers == 1 && format.bc_bytes_per_block().is_none() && !format.is_depth(),
			"Image region copy is unsupported. The most likely cause is a compressed, depth, layered, or 3D image. Copy whole mips of such images instead."
		);
		assert!(
			self.size[0] > 0
				&& self.size[1] > 0
				&& self.offset[0]
					.checked_add(self.size[0])
					.is_some_and(|end| end <= extent.width())
				&& self.offset[1]
					.checked_add(self.size[1])
					.is_some_and(|end| end <= extent.height()),
			"Image copy region is out of bounds. The most likely cause is stale image dimensions or an empty rectangle. Keep the region inside the image's base level."
		);
	}
}

/// Checks that a layer count passed to [`crate::submission::frame::Frame::resize_image_layers`] fits the image it resizes.
pub(crate) fn assert_resizable_layers(cube_array_compatible: bool, array_layers: NonZeroU32) {
	assert!(
		!cube_array_compatible || array_layers.get().is_multiple_of(6),
		"Cube-array image cannot be resized to {array_layers} layers. The most likely cause is a layer count that is not six faces per cube."
	);
}

/// Returns the dimensions of one mip while preserving the image dimensionality; see [`Extent::mip`].
pub(crate) fn mip_extent(extent: Extent, level: u32) -> Extent {
	extent.mip(level)
}

/// Clamps `requested` mips to `floor(log2(max_side)) + 1` (at least 1) so the chain never passes 1 texel.
pub fn mip_count(extent: Extent, requested: u32) -> u32 {
	// A 2D image's depth is zero or one, so it never raises the largest side.
	let largest_side = extent.width().max(extent.height()).max(extent.depth()).max(1);
	requested.clamp(1, largest_side.ilog2() + 1)
}

/// The `Builder` struct defines the allocation and usage contract for an image.
pub struct Builder<'a> {
	pub(crate) name: Option<&'a str>,
	pub(crate) extent: Extent,
	pub(crate) format: Formats,
	pub(crate) resource_uses: Uses,
	pub(crate) copies: Copies,
	pub(crate) mip_levels: u32,
	pub(crate) array_layers: Option<NonZeroU32>,
	pub(crate) cube_compatible: bool,
	pub(crate) cube_array_compatible: bool,
	pub(crate) optimized_clear_value: Option<ClearValue>,
	pub(crate) group: Option<ImageGroupHandle>,
}

impl<'a> Builder<'a> {
	/// Creates an image builder (defaults: 1 copy, 1 mip, zero extent, no name or array layers).
	pub fn new(format: Formats, resource_uses: Uses) -> Self {
		Self {
			name: None,
			extent: Extent::cube(0, 0, 0),
			format,
			resource_uses,
			copies: Copies::One,
			mip_levels: 1,
			array_layers: None,
			cube_compatible: false,
			cube_array_compatible: false,
			optimized_clear_value: None,
			group: None,
		}
	}

	pub fn name(mut self, name: &'a str) -> Self {
		self.name = Some(name);
		self
	}

	/// Adds image uses while preserving every other builder option.
	pub fn additional_uses(mut self, uses: Uses) -> Self {
		self.resource_uses |= uses;
		self
	}

	pub fn extent(mut self, extent: Extent) -> Self {
		self.extent = extent;
		self
	}

	/// Sets copy count; use [`Copies::PerFrame`] for history images read via [`crate::DescriptorWrite::with_frame_offset`].
	pub fn copies(mut self, copies: Copies) -> Self {
		self.copies = copies;
		self
	}

	/// Requests up to `mip_levels` mips (clamped by [`mip_count`] on every resize; `u32::MAX` keeps a full chain).
	pub fn mip_levels(mut self, mip_levels: u32) -> Self {
		self.mip_levels = mip_levels;
		self
	}

	pub fn array_layers(mut self, array_layers: Option<NonZeroU32>) -> Self {
		self.array_layers = array_layers;
		self
	}

	/// Makes a six-layer 2D image usable through native cubemap views.
	pub fn cube_compatible(mut self) -> Self {
		self.array_layers = NonZeroU32::new(6);
		self.cube_compatible = true;
		self.cube_array_compatible = false;
		self
	}

	/// Makes a 2D image usable through native cubemap-array views.
	pub fn cube_array_compatible(mut self, cube_count: NonZeroU32) -> Self {
		let layers = cube_count.get().checked_mul(6).expect(
			"Cube-array image layer count is invalid. The most likely cause is that the requested cube count exceeds the supported image layer range.",
		);
		self.array_layers = NonZeroU32::new(layers);
		self.cube_compatible = false;
		self.cube_array_compatible = true;
		self
	}

	/// Declares the usual attachment clear value so DX12 can enable fast clears.
	pub fn optimized_clear_value(mut self, clear_value: ClearValue) -> Self {
		self.optimized_clear_value = Some(clear_value);
		self
	}

	/// Adds this single-copy image to `group` for aliased memory; unusable until [`crate::submission::frame::Frame::place_image_group`].
	pub fn group(mut self, group: ImageGroupHandle) -> Self {
		self.group = Some(group);
		self
	}

	pub fn get_name(&self) -> Option<&'a str> {
		self.name
	}

	pub fn get_format(&self) -> Formats {
		self.format
	}

	/// Returns every use the image is built for, including the ones [`Self::additional_uses`] added.
	pub fn get_uses(&self) -> Uses {
		self.resource_uses
	}

	pub fn get_extent(&self) -> Extent {
		self.extent
	}

	/// Returns the number of array layers, which is 1 when none were declared.
	pub fn get_array_layers(&self) -> u32 {
		self.array_layers.map_or(1, NonZeroU32::get)
	}
}

crate::graphics_hardware_interface::handle::index_handle! {
	#[derive(Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Hash, Debug)]
	pub(crate) struct ImageHandle;
}

impl PrivateHandle for ImageHandle {
	fn new(i: u64) -> Self {
		Self::from_index(i)
	}

	fn index(&self) -> u64 {
		ImageHandle::index(*self)
	}
}

#[cfg(test)]
mod tests {
	use utils::Extent;

	use super::{ImageCopyLayout, aligned_copy_pitches, mip_count, mip_extent};
	use crate::Formats;

	#[test]
	fn mip_count_stops_the_chain_at_one_texel_of_the_largest_side() {
		// Rectangles follow their largest side.
		assert_eq!(mip_count(Extent::rectangle(8, 4), 16), 4);
		assert_eq!(mip_count(Extent::rectangle(4, 8), 16), 4);
		assert_eq!(mip_count(Extent::rectangle(1920, 1080), 16), 11);
		// A single texel holds one mip, and so does an empty extent.
		assert_eq!(mip_count(Extent::square(1), 16), 1);
		assert_eq!(mip_count(Extent::rectangle(0, 0), 16), 1);
		// Non-powers of two round the chain down.
		assert_eq!(mip_count(Extent::rectangle(17, 9), 16), 5);
		assert_eq!(mip_count(Extent::square(31), 16), 5);
		// The depth of a 3D image counts as a side.
		assert_eq!(mip_count(Extent::cube(4, 4, 64), 16), 7);
		assert_eq!(mip_count(Extent::cube(4, 4, 1), 16), 3);
	}

	#[test]
	fn mip_count_keeps_shorter_requests() {
		assert_eq!(mip_count(Extent::rectangle(1920, 1080), 3), 3);
		assert_eq!(mip_count(Extent::rectangle(1920, 1080), 0), 1);
		assert_eq!(mip_count(Extent::rectangle(8, 4), u32::MAX), 4);
	}

	#[test]
	fn aligned_copy_pitches_pad_rows_to_the_copy_alignment() {
		assert_eq!(aligned_copy_pitches(20, 7), Some((256, 1792)));
		assert_eq!(aligned_copy_pitches(256, 2), Some((256, 512)));
		assert_eq!(aligned_copy_pitches(usize::MAX, 1), None);
	}

	#[test]
	fn mip_extent_halves_non_power_of_two_dimensions_without_changing_dimensionality() {
		assert_eq!(mip_extent(Extent::rectangle(17, 9), 0), Extent::rectangle(17, 9));
		assert_eq!(mip_extent(Extent::rectangle(17, 9), 1), Extent::rectangle(8, 4));
		assert_eq!(mip_extent(Extent::rectangle(17, 9), 4), Extent::rectangle(1, 1));
	}

	#[test]
	fn write_rows_ignores_empty_zero_stride_and_short_inputs_without_panicking() {
		// Zero-image layouts and zero-pitch layouts return early without dividing or chunking by zero.
		let zero_images = ImageCopyLayout::new(Formats::RGBA8UNORM, Extent::rectangle(2, 2), 0).unwrap();
		let zero_pitches = ImageCopyLayout {
			compact_bytes_per_row: 0,
			row_count: 0,
			compact_bytes_per_image: 0,
			compact_size: 0,
			padded_bytes_per_row: 0,
			padded_bytes_per_image: 0,
			padded_size: 0,
		};
		let mut destination = [0xAAu8; 16];
		zero_images.write_rows(&mut destination, &[1, 2, 3, 4], 0);
		zero_pitches.write_rows(&mut destination, &[1, 2, 3, 4], 0);
		assert_eq!(destination, [0xAAu8; 16]);
		zero_images.pack_rows(&mut []);
		zero_pitches.pack_rows(&mut []);

		// 0x0 extent clamps to 1x1 in copy_layout; zero stride still returns cleanly without panicking.
		let empty_extent = ImageCopyLayout::new(Formats::RGBA8UNORM, Extent::rectangle(0, 0), 1).unwrap();
		empty_extent.write_rows(&mut destination, &[1, 2, 3, 4], 0);
		assert_eq!(destination, [0xAAu8; 16]);

		// 2x2 RGBA8UNORM has 8 compact bytes per row and 256 padded bytes per row.
		let layout = ImageCopyLayout::new(Formats::RGBA8UNORM, Extent::rectangle(2, 2), 1).unwrap();
		let mut staging = vec![0xCCu8; layout.padded_size];

		// Zero stride and stride smaller than compact row width are no-ops.
		layout.write_rows(&mut staging, &[1u8; 16], 0);
		layout.write_rows(&mut staging, &[1u8; 16], layout.compact_bytes_per_row - 1);
		assert!(staging.iter().all(|&byte| byte == 0xCC));

		// A short trailing row copies complete preceding rows and stops cleanly before the truncated row.
		let short_source: Vec<u8> = (1u8..=12).collect();
		layout.write_rows(&mut staging, &short_source, layout.compact_bytes_per_row);
		assert_eq!(&staging[..8], &[1, 2, 3, 4, 5, 6, 7, 8]);
		assert_eq!(&staging[layout.padded_bytes_per_row..layout.padded_bytes_per_row + 8], &[0xCC; 8]);

		// Sub-rect uploads whose final row has exact compact bytes (< stride) still copy every row.
		let mut subrect_staging = vec![0u8; layout.padded_size];
		// Two rows strided by 12 bytes, ending right after the 8 compact bytes of row 1 (total 20 bytes).
		let mut subrect_source = vec![0u8; 20];
		subrect_source[..8].copy_from_slice(&[10, 11, 12, 13, 14, 15, 16, 17]);
		subrect_source[12..20].copy_from_slice(&[20, 21, 22, 23, 24, 25, 26, 27]);
		layout.write_rows(&mut subrect_staging, &subrect_source, 12);
		assert_eq!(&subrect_staging[..8], &[10, 11, 12, 13, 14, 15, 16, 17]);
		assert_eq!(
			&subrect_staging[layout.padded_bytes_per_row..layout.padded_bytes_per_row + 8],
			&[20, 21, 22, 23, 24, 25, 26, 27]
		);

		// Short destination buffer does not panic.
		let mut tiny_destination = [0xEEu8; 4];
		layout.write_rows(&mut tiny_destination, &[1u8; 16], layout.compact_bytes_per_row);
		assert_eq!(tiny_destination, [0xEEu8; 4]);
	}
}

/// Row-pitch alignment shared by staging uploaders and backend buffer-texture copies.
pub const TEXTURE_COPY_PITCH_ALIGNMENT: usize = 256;

/// Pads compact row/image pitches to [`TEXTURE_COPY_PITCH_ALIGNMENT`], returning `None` on overflow.
pub(crate) fn aligned_copy_pitches(bytes_per_row: usize, row_count: usize) -> Option<(usize, usize)> {
	let aligned_bytes_per_row = bytes_per_row.checked_next_multiple_of(TEXTURE_COPY_PITCH_ALIGNMENT)?;
	Some((aligned_bytes_per_row, aligned_bytes_per_row.checked_mul(row_count)?))
}

/// Keeps compact CPU rows and padded GPU staging pitches in agreement for [`crate::submission::command_buffer::CommandBufferRecording::copy_buffer_to_images`].
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct ImageCopyLayout {
	/// The bytes of one row without padding.
	pub compact_bytes_per_row: usize,
	/// The rows of one image, which are block rows for a compressed format.
	pub row_count: usize,
	/// The bytes of one image without padding.
	pub compact_bytes_per_image: usize,
	/// The bytes of every image without padding.
	pub compact_size: usize,
	/// The bytes from one staged row to the next, a multiple of [`TEXTURE_COPY_PITCH_ALIGNMENT`].
	pub padded_bytes_per_row: usize,
	/// The bytes from one staged image to the next.
	pub padded_bytes_per_image: usize,
	/// The staging bytes of every image.
	pub padded_size: usize,
}

impl ImageCopyLayout {
	/// Computes layout for `image_count` (layers × depth) 2D slices, or `None` on overflow.
	pub fn new(format: Formats, extent: utils::Extent, image_count: usize) -> Option<Self> {
		let (compact_bytes_per_row, row_count, compact_bytes_per_image) = format.copy_layout(extent)?;
		let (padded_bytes_per_row, padded_bytes_per_image) = aligned_copy_pitches(compact_bytes_per_row, row_count)?;
		Some(Self {
			compact_bytes_per_row,
			row_count,
			compact_bytes_per_image,
			compact_size: compact_bytes_per_image.checked_mul(image_count)?,
			padded_bytes_per_row,
			padded_bytes_per_image,
			padded_size: padded_bytes_per_image.checked_mul(image_count)?,
		})
	}

	/// Copies rows from `source` (strided by `source_bytes_per_row` for sub-rects) into `destination` (`>= padded_size`).
	///
	/// Returns without writing when the layout is empty or inconsistent, when `source_bytes_per_row` is smaller than
	/// one compact row, or once `source` has fewer than [`Self::compact_bytes_per_row`] bytes left for the next row.
	pub fn write_rows(&self, destination: &mut [u8], source: &[u8], source_bytes_per_row: usize) {
		if self.padded_size == 0
			|| self.compact_bytes_per_row == 0
			|| self.padded_bytes_per_row == 0
			|| self.padded_bytes_per_row < self.compact_bytes_per_row
			|| source_bytes_per_row < self.compact_bytes_per_row
		{
			return;
		}
		let copy_len = self.padded_size.min(destination.len());
		let rows = destination[..copy_len].chunks_exact_mut(self.padded_bytes_per_row);
		// Images follow each other without padding between them, so every staged row follows the previous one.
		for (destination, source) in rows.zip(source.chunks(source_bytes_per_row)) {
			let Some(source_row) = source.get(..self.compact_bytes_per_row) else {
				break;
			};
			destination[..self.compact_bytes_per_row].copy_from_slice(source_row);
		}
	}

	/// Expands compact rows in place into padded pitches when data was read straight into staging (`bytes.len() == padded_size`).
	pub fn pack_rows(&self, bytes: &mut [u8]) {
		assert_eq!(bytes.len(), self.padded_size);
		// Compact rows already on the copy pitch sit where the GPU reads them, so every move would be onto itself.
		if self.padded_bytes_per_row == self.compact_bytes_per_row
			|| self.compact_bytes_per_row == 0
			|| self.padded_size == 0
		{
			return;
		}
		// Rows move toward the end, so walking backward never overwrites a row before it moved.
		for row in (0..self.compact_size / self.compact_bytes_per_row).rev() {
			let source = row * self.compact_bytes_per_row;
			bytes.copy_within(source..source + self.compact_bytes_per_row, row * self.padded_bytes_per_row);
		}
	}

	/// Returns the copy of the staged images at `source_offset` of `source_buffer` into a mip of `destination_image`.
	pub fn copy(
		&self,
		source_buffer: BaseBufferHandle,
		source_offset: usize,
		destination_image: crate::BaseImageHandle,
		destination_mip_level: u32,
	) -> BufferImageCopyDescriptor {
		BufferImageCopyDescriptor::new(
			source_buffer,
			source_offset,
			self.padded_bytes_per_row,
			self.padded_bytes_per_image,
			destination_image,
			destination_mip_level,
		)
	}
}

/// Configures a buffer-to-image copy (whole mip or base-level region); prefer [`ImageCopyLayout::copy`] for aligned pitches.
#[derive(Clone, Copy, Debug)]
pub struct BufferImageCopyDescriptor {
	pub source_buffer: BaseBufferHandle,
	pub source_offset: usize,
	pub source_bytes_per_row: usize,
	pub source_bytes_per_image: usize,
	pub destination_image: crate::BaseImageHandle,
	pub destination_mip_level: u32,
	/// The rectangle of the base level the copy writes, or `None` for the whole mip.
	pub destination_region: Option<crate::resources::image::Region>,
}

impl BufferImageCopyDescriptor {
	/// Creates a buffer-to-image copy descriptor from a source byte layout and destination image.
	pub fn new(
		source_buffer: BaseBufferHandle,
		source_offset: usize,
		source_bytes_per_row: usize,
		source_bytes_per_image: usize,
		destination_image: crate::BaseImageHandle,
		destination_mip_level: u32,
	) -> Self {
		Self {
			source_buffer,
			source_offset,
			source_bytes_per_row,
			source_bytes_per_image,
			destination_image,
			destination_mip_level,
			destination_region: None,
		}
	}

	/// Restricts the copy to a base-level `region`, where source pitches match the region's dimensions.
	pub fn region(mut self, region: crate::resources::image::Region) -> Self {
		assert_eq!(
			self.destination_mip_level, 0,
			"Image region copy names mip {}. The most likely cause is a region copy into a mip other than the base level. Copy into mip 0, or copy the whole mip.",
			self.destination_mip_level
		);
		self.destination_region = Some(region);
		self
	}

	/// Validates `self` against destination dimensions and source buffer bounds, returning resolved pitches.
	pub(crate) fn resolve(
		&self,
		backend: &str,
		image_extent: Extent,
		format: Formats,
		mip_levels: u32,
		array_layers: u32,
		source_buffer_size: usize,
	) -> ResolvedImageCopy {
		let array_layers = array_layers.max(1);
		assert!(
			self.destination_mip_level < mip_levels,
			"{backend} image copy names mip {} of an image with {mip_levels} mips. The most likely cause is upload metadata that doesn't match the image. Copy into a mip the image has.",
			self.destination_mip_level,
		);
		let mip_extent = mip_extent(image_extent, self.destination_mip_level);
		if let Some(region) = self.destination_region {
			region.validate(mip_extent, format, array_layers);
		}
		let (extent, origin) = self.destination_region.map_or((mip_extent, [0, 0]), |region| {
			(Extent::rectangle(region.size[0], region.size[1]), region.offset)
		});
		let layout = ImageCopyLayout::new(format, extent, 1).unwrap_or_else(|| {
			panic!(
				"{backend} image copy has no copy layout for {format:?}. The most likely cause is a format without a buffer layout, such as a depth format, or an extent too large for the host address space."
			)
		});
		let row_pitch = if self.source_bytes_per_row == 0 {
			layout.compact_bytes_per_row
		} else {
			self.source_bytes_per_row
		};
		assert!(
			row_pitch >= layout.compact_bytes_per_row,
			"{backend} texture source row pitch is too small. The most likely cause is that upload metadata omits bytes required by one image row.",
		);
		let minimum_image_pitch = row_pitch
			.checked_mul(layout.row_count)
			.expect("Image copy layout overflowed. The most likely cause is an invalid source row pitch.");
		let image_pitch = if self.source_bytes_per_image == 0 {
			minimum_image_pitch
		} else {
			self.source_bytes_per_image
		};
		assert!(
			image_pitch >= minimum_image_pitch,
			"{backend} texture source image pitch is too small. The most likely cause is that upload metadata omits rows required by one image or array layer.",
		);
		let depth = extent.depth().max(1) as usize;
		let image_count = depth.checked_mul(array_layers as usize).expect(
			"Image copy tracked range overflowed. The most likely cause is an invalid depth or array layer count.",
		);
		let bytes_per_layer = image_pitch.checked_mul(depth).expect(
			"Image copy tracked range overflowed. The most likely cause is an invalid source pitch or image depth. Check the upload's bytes per image.",
		);
		let total_bytes = bytes_per_layer.checked_mul(array_layers as usize).expect(
			"Image copy tracked range overflowed. The most likely cause is an invalid source pitch or array layer count. Check the image's array layers.",
		);
		// Every image but the last spans its full pitch; the last ends after its rows.
		let required_bytes = image_count
			.checked_sub(1)
			.map_or(0, |last| last * image_pitch + minimum_image_pitch);
		let required_end = self.source_offset.checked_add(required_bytes).expect(
			"Image copy source bounds overflowed. The most likely cause is an out-of-range source offset. Pass an offset inside the staging buffer.",
		);
		assert!(
			required_end <= source_buffer_size,
			"{backend} image copy reads {required_bytes} bytes at offset {} of a {source_buffer_size}-byte buffer. The most likely cause is staging sized for another extent or layer count. Size the staging with ImageCopyLayout::padded_size.",
			self.source_offset,
		);
		ResolvedImageCopy {
			extent,
			origin,
			layout,
			row_pitch,
			image_pitch,
			bytes_per_layer,
			total_bytes,
		}
	}
}

/// Validated extent, origin, and byte pitches of a [`BufferImageCopyDescriptor`].
#[derive(Clone, Copy, Debug)]
pub(crate) struct ResolvedImageCopy {
	pub(crate) extent: Extent,
	pub(crate) origin: [u32; 2],
	#[cfg_attr(not(target_os = "macos"), allow(dead_code))]
	pub(crate) layout: ImageCopyLayout,
	#[cfg_attr(not(target_os = "windows"), allow(dead_code))]
	pub(crate) row_pitch: usize,
	#[cfg_attr(not(target_os = "windows"), allow(dead_code))]
	pub(crate) image_pitch: usize,
	#[cfg_attr(not(target_os = "macos"), allow(dead_code))]
	pub(crate) bytes_per_layer: usize,
	#[cfg_attr(not(target_os = "macos"), allow(dead_code))]
	pub(crate) total_bytes: usize,
}
