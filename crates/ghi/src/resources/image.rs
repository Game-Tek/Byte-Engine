use std::num::NonZeroU32;

use utils::Extent;

use crate::{BaseBufferHandle, ClearValue, Copies, Formats, ImageGroupHandle, PrivateHandle, Uses};

/// The `Region` struct selects a rectangle in the base level of a 2D image, so a copy can update part of an image
/// that GPU work already uses.
///
/// Pass it to [`crate::BufferImageCopyDescriptor::region`].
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

/// Returns how many mips an image of `extent` holds when its [`Builder::mip_levels`] asks for `requested`.
///
/// The image holds `min(requested, floor(log2(largest side)) + 1)` mips, so its chain never runs past one texel.
/// The largest side is the largest of the width, the height, and, for a 3D image, the depth; a zero side counts as
/// one. A request of zero counts as one mip. Use it to learn how many mips an image holds at an extent, such as the
/// length of a depth pyramid at a new window size, before calling
/// [`crate::submission::frame::Frame::resize_image`].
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
	/// Creates an image builder for the given format and resource uses.
	///
	/// The default image has one copy and one mip level. Its name and array-layer count are `None`, and its extent is
	/// zero.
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

	/// Declares how many copies of the image exist.
	///
	/// Use [`Copies::PerFrame`] for images that later frames read at a negative frame offset, such as history,
	/// through [`crate::DescriptorWrite::with_frame_offset`].
	pub fn copies(mut self, copies: Copies) -> Self {
		self.copies = copies;
		self
	}

	/// Asks for up to `mip_levels` mips.
	///
	/// The image holds as many of them as fit its extent, at most one mip per halving of its largest side down to one
	/// texel; see [`mip_count`]. The count is taken again whenever the image is resized, so a request longer than any
	/// extent, such as `u32::MAX`, always holds the full chain. A descriptor that views one mip past the last views the
	/// last mip; see [`crate::DescriptorWrite::image_mip`].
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

	/// Declares the clear value the renderer normally uses for this attachment.
	///
	/// DX12 uses this value when allocating render-target and depth-stencil resources.
	pub fn optimized_clear_value(mut self, clear_value: ClearValue) -> Self {
		self.optimized_clear_value = Some(clear_value);
		self
	}

	/// Makes the image a member of `group`, so it may share device memory with other members.
	///
	/// A member has no usable memory until [`crate::submission::frame::Frame::place_image_group`] places the group. Only images
	/// with one copy can join a group. Next, build the image with
	/// [`crate::context::ContextCreate::build_image`].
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

	use super::{aligned_copy_pitches, mip_count, mip_extent};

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
}

/// The row-pitch alignment of buffer-to-texture and texture-to-buffer copies.
///
/// Upload preparation pads each row of a staged texture to it, and backends read and write copy buffers with it.
pub const TEXTURE_COPY_PITCH_ALIGNMENT: usize = 256;

/// Returns the row and image pitches of a copy whose compact rows are padded to [`TEXTURE_COPY_PITCH_ALIGNMENT`].
///
/// Take `bytes_per_row` and `row_count` from [`Formats::copy_layout`]. Returns `None` when a pitch overflows.
pub(crate) fn aligned_copy_pitches(bytes_per_row: usize, row_count: usize) -> Option<(usize, usize)> {
	let aligned_bytes_per_row = bytes_per_row.checked_next_multiple_of(TEXTURE_COPY_PITCH_ALIGNMENT)?;
	Some((aligned_bytes_per_row, aligned_bytes_per_row.checked_mul(row_count)?))
}

/// The `ImageCopyLayout` struct keeps the compact CPU rows of an image level and the padded rows a copy from a buffer
/// reads in agreement, so every caller that stages pixels derives the same pitches.
///
/// Size a staging buffer with [`Self::padded_size`], fill it with [`Self::write_rows`], or expand rows already read
/// into it with [`Self::pack_rows`]. Next, record [`Self::copy`] with
/// [`crate::submission::command_buffer::CommandBufferRecording::copy_buffer_to_images`].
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
	/// Returns the layout of `image_count` images of `extent` in `format`, or `None` when a size overflows.
	///
	/// `image_count` counts every 2D image the copy writes: the array layers times the depth slices of a volume.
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

	/// Copies every row of every image from `source` into the padded rows of `destination`.
	///
	/// Source rows start `source_bytes_per_row` apart, so `source` can be a rectangle inside a larger CPU image; pass
	/// [`Self::compact_bytes_per_row`] for compact pixels. `destination` holds at least [`Self::padded_size`] bytes.
	pub fn write_rows(&self, destination: &mut [u8], source: &[u8], source_bytes_per_row: usize) {
		let rows = destination[..self.padded_size].chunks_exact_mut(self.padded_bytes_per_row);
		// Images follow each other without padding between them, so every staged row follows the previous one.
		for (destination, source) in rows.zip(source.chunks(source_bytes_per_row)) {
			destination[..self.compact_bytes_per_row].copy_from_slice(&source[..self.compact_bytes_per_row]);
		}
	}

	/// Expands compact rows at the start of `bytes` into their padded places in the same range.
	///
	/// Use it when pixels are read straight into staging. `bytes` holds exactly [`Self::padded_size`] bytes.
	pub fn pack_rows(&self, bytes: &mut [u8]) {
		assert_eq!(bytes.len(), self.padded_size);
		// Compact rows already on the copy pitch sit where the GPU reads them, so every move would be onto itself.
		if self.padded_bytes_per_row == self.compact_bytes_per_row {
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

/// The `BufferImageCopyDescriptor` struct configures one copy from a buffer into a mip of an image, or into a region
/// of its base level.
///
/// Pass it to [`crate::submission::command_buffer::CommandBufferRecording::copy_buffer_to_images`]. Build a whole-mip copy with
/// [`ImageCopyLayout::copy`], which also pads each source row to [`TEXTURE_COPY_PITCH_ALIGNMENT`].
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

	/// Restricts the copy to `region` of the base level, so it updates part of an image and keeps the rest.
	///
	/// The source then holds only the region's rows, and its pitches follow the region's width and height.
	pub fn region(mut self, region: crate::resources::image::Region) -> Self {
		assert_eq!(
			self.destination_mip_level, 0,
			"Image region copy names mip {}. The most likely cause is a region copy into a mip other than the base level. Copy into mip 0, or copy the whole mip.",
			self.destination_mip_level
		);
		self.destination_region = Some(region);
		self
	}

	/// Validates `self` against the destination image's dimensions and source buffer's size, and returns the resolved
	/// copy extent, origin, and byte pitches.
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

/// The `ResolvedImageCopy` struct holds the validated extent, origin, and byte pitches of a
/// [`BufferImageCopyDescriptor`].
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
