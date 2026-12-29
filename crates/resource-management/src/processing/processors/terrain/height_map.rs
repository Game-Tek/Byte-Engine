//! Decode height map images into one normalized value per sample, at the source's full precision.
//!
//! The image decoders the rest of the engine uses convert to color formats, such as RGBA16F, that keep fewer bits than
//! a 16-bit height map holds, so height maps get their own decoder.

use std::{
	alloc::{Allocator, Global},
	fmt,
	io::Cursor,
	sync::atomic::{AtomicBool, Ordering},
};

use exr::prelude::{ReadChannels as _, ReadImage as _, ReadLayers as _};

/// Maximum width or height accepted for a terrain height map.
pub(crate) const MAX_HEIGHT_MAP_DIMENSION: u32 = 16_384;
/// Maximum total samples accepted for a terrain height map (16,384 × 8,192 = 128M samples, 512 MiB as `f32`).
const MAX_HEIGHT_MAP_SAMPLES: usize = 128 * 1024 * 1024;
/// Maximum raw decoded pixel buffer accepted from PNG/EXR height-map decoders (512 MiB).
const MAX_HEIGHT_MAP_DECODE_BYTES: usize = 512 * 1024 * 1024;

/// The `HeightMap` struct holds a height map's samples while a terrain bake turns them into heights.
///
/// Decode one with [`decode_height_map_in`], then pass it to
/// [`HeightField::from_height_map`](super::HeightField::from_height_map).
pub struct HeightMap<A: Allocator = Global> {
	/// Samples along X, then along Z.
	pub(super) extent: [u32; 2],
	/// One value per sample, row by row from the image's top row, where 0 and 1 span the source's integer range.
	pub(super) values: Vec<f32, A>,
}

impl<A: Allocator> HeightMap<A> {
	/// Returns the samples along X, then along Z.
	pub fn extent(&self) -> [u32; 2] {
		self.extent
	}
}

/// The `HeightMapError` enum says why a height map can't become a terrain, so the bake can report the fix.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum HeightMapError {
	/// The bytes are neither PNG nor EXR.
	UnsupportedFormat,
	/// The PNG uses a palette or a bit depth other than 8 or 16.
	UnsupportedPng,
	/// The image has fewer than two samples on a side.
	TooSmall,
	/// The image exceeds the maximum supported dimensions or sample count.
	TooLarge,
	/// An EXR or raw sample is infinite or not a number.
	NonFiniteSample,
	/// A raw height map's byte count isn't four bytes for each of the samples `samples` declares.
	RawSizeMismatch,
	/// The file is malformed or its extension doesn't match its contents.
	InvalidData,
}

impl fmt::Display for HeightMapError {
	fn fmt(&self, formatter: &mut fmt::Formatter<'_>) -> fmt::Result {
		formatter.write_str(match self {
			Self::UnsupportedFormat => {
				"The height map is neither PNG nor EXR. The most likely cause is an image exported in another format. Export it as a 16-bit grayscale PNG or an EXR."
			}
			Self::UnsupportedPng => {
				"The height map PNG uses a palette or a bit depth other than 8 or 16. The most likely cause is an export with color reduction. Export it as a 16-bit grayscale PNG."
			}
			Self::TooSmall => {
				"The height map has fewer than two samples on a side. The most likely cause is a wrong or empty export. Export a height map of at least 2 by 2 samples."
			}
			Self::TooLarge => {
				"The height map dimensions exceed the supported limit. The most likely cause is an oversized or corrupt image header. Export a height map at most 16,384 samples per side and 128 million samples total."
			}
			Self::RawSizeMismatch => {
				"The raw height map's size isn't 4 bytes times the sample count `samples` declares. The most likely cause is a wrong `samples` width or height, or a file that isn't 32-bit floats. Set `samples` to the map's width and height in samples."
			}
			Self::NonFiniteSample => {
				"The height map holds a sample that isn't a finite number. The most likely cause is an unfilled region in the source. Fill every sample before exporting it."
			}
			Self::InvalidData => {
				"The height map couldn't be decoded. The most likely cause is a damaged file or an extension that doesn't match its contents. Export the height map again."
			}
		})
	}
}

impl std::error::Error for HeightMapError {}

/// Decodes a PNG or EXR height map into one value per sample, chosen by the file's contents.
pub fn decode_height_map_in<A: Allocator>(encoded: &[u8], allocator: A) -> Result<HeightMap<A>, HeightMapError> {
	let map = match image::guess_format(encoded) {
		Ok(image::ImageFormat::Png) => decode_png_in(encoded, allocator)?,
		Ok(image::ImageFormat::OpenExr) => decode_exr_in(encoded, allocator)?,
		_ => return Err(HeightMapError::UnsupportedFormat),
	};
	if map.extent.iter().any(|&side| side < 2) {
		return Err(HeightMapError::TooSmall);
	}
	Ok(map)
}

/// Reads a headerless height map of little-endian 32-bit floats, `extent[1]` rows of `extent[0]` samples from the top
/// row, such as a `.r32` export. Each float is the sample itself, as with EXR.
pub fn decode_raw_height_map_in<A: Allocator>(
	encoded: &[u8],
	extent: [u32; 2],
	allocator: A,
) -> Result<HeightMap<A>, HeightMapError> {
	decode_raw_height_map_scaled_in(encoded, extent, [0.0, 1.0], 1, allocator)
}

/// Reads a headerless little-endian `f32` height map and scales every sample into meters (`heights[0] + value *
/// (heights[1] - heights[0])`) in one pass across up to `threads` workers.
pub(crate) fn decode_raw_height_map_scaled_in<A: Allocator>(
	encoded: &[u8],
	extent: [u32; 2],
	heights: [f32; 2],
	threads: usize,
	allocator: A,
) -> Result<HeightMap<A>, HeightMapError> {
	if extent.iter().any(|&side| side < 2) {
		return Err(HeightMapError::TooSmall);
	}
	if extent.iter().any(|&side| side > MAX_HEIGHT_MAP_DIMENSION) {
		return Err(HeightMapError::TooLarge);
	}
	let sample_count = extent[0] as usize * extent[1] as usize;
	if sample_count > MAX_HEIGHT_MAP_SAMPLES {
		return Err(HeightMapError::TooLarge);
	}
	if encoded.len() != sample_count * 4 {
		return Err(HeightMapError::RawSizeMismatch);
	}
	let mut values = Vec::new_in(allocator);
	values
		.try_reserve_exact(sample_count)
		.map_err(|_| HeightMapError::TooLarge)?;
	values.resize(sample_count, 0.0);

	// Only fan out when the map is large enough to repay spawning scoped threads.
	const MIN_PARALLEL_SAMPLES: usize = 65_536;
	let workers = threads.max(1);
	if workers == 1 || sample_count < MIN_PARALLEL_SAMPLES {
		if !decode_raw_chunk(encoded, &mut values, heights) {
			return Err(HeightMapError::NonFiniteSample);
		}
		return Ok(HeightMap { extent, values });
	}

	let chunk_samples = sample_count.div_ceil(workers);
	let non_finite = AtomicBool::new(false);
	// TODO: upgrade to a shared compute worker pool instead of spawning per-call scoped threads; see todo.md.
	std::thread::scope(|scope| {
		for (out_chunk, in_chunk) in values.chunks_mut(chunk_samples).zip(encoded.chunks(chunk_samples * 4)) {
			let non_finite = &non_finite;
			scope.spawn(move || {
				if non_finite.load(Ordering::Relaxed) {
					return;
				}
				if !decode_raw_chunk(in_chunk, out_chunk, heights) {
					non_finite.store(true, Ordering::Relaxed);
				}
			});
		}
	});
	if non_finite.load(Ordering::Relaxed) {
		return Err(HeightMapError::NonFiniteSample);
	}
	Ok(HeightMap { extent, values })
}

/// Copies little-endian `f32` samples from `encoded` into `out`, checking finiteness and applying `heights` scaling in
/// one pass. Returns `false` if any sample is non-finite.
fn decode_raw_chunk(encoded: &[u8], out: &mut [f32], heights: [f32; 2]) -> bool {
	debug_assert_eq!(encoded.len(), out.len() * 4);
	#[cfg(target_endian = "little")]
	{
		let destination: &mut [u8] = bytemuck::cast_slice_mut(out);
		destination.copy_from_slice(encoded);
	}
	#[cfg(not(target_endian = "little"))]
	{
		for (slot, bytes) in out.iter_mut().zip(encoded.as_chunks::<4>().0) {
			*slot = f32::from_le_bytes(*bytes);
		}
	}
	let [low, high] = heights;
	if low == 0.0 && high == 1.0 {
		out.iter().all(|value| value.is_finite())
	} else {
		let range = high - low;
		for value in out {
			if !value.is_finite() {
				return false;
			}
			*value = low + *value * range;
		}
		true
	}
}

/// Reads the first channel of every PNG pixel as a fraction of the bit depth's largest integer.
fn decode_png_in<A: Allocator>(encoded: &[u8], allocator: A) -> Result<HeightMap<A>, HeightMapError> {
	// No transformations: a 16-bit map must keep all 16 bits, and the decoder would otherwise expand palettes.
	let limits = png::Limits {
		bytes: MAX_HEIGHT_MAP_DECODE_BYTES,
	};
	let mut reader = png::Decoder::new_with_limits(Cursor::new(encoded), limits)
		.read_info()
		.map_err(|_| HeightMapError::InvalidData)?;
	let info = reader.info();
	let channels = match info.color_type {
		png::ColorType::Grayscale => 1,
		png::ColorType::GrayscaleAlpha => 2,
		png::ColorType::Rgb => 3,
		png::ColorType::Rgba => 4,
		png::ColorType::Indexed => return Err(HeightMapError::UnsupportedPng),
	};
	let bytes_per_channel = match info.bit_depth {
		png::BitDepth::Eight => 1,
		png::BitDepth::Sixteen => 2,
		_ => return Err(HeightMapError::UnsupportedPng),
	};
	let extent = [info.width, info.height];
	if extent.iter().any(|&side| side < 2) {
		return Err(HeightMapError::TooSmall);
	}
	if extent.iter().any(|&side| side > MAX_HEIGHT_MAP_DIMENSION) {
		return Err(HeightMapError::TooLarge);
	}
	let sample_count = (extent[0] as usize)
		.checked_mul(extent[1] as usize)
		.filter(|&count| count <= MAX_HEIGHT_MAP_SAMPLES)
		.ok_or(HeightMapError::TooLarge)?;
	let output_size = reader
		.output_buffer_size()
		.ok_or(HeightMapError::InvalidData)?;
	if output_size > MAX_HEIGHT_MAP_DECODE_BYTES {
		return Err(HeightMapError::TooLarge);
	}
	let mut pixels = Vec::new();
	pixels
		.try_reserve_exact(output_size)
		.map_err(|_| HeightMapError::TooLarge)?;
	pixels.resize(output_size, 0);
	let frame = reader.next_frame(&mut pixels).map_err(|_| HeightMapError::InvalidData)?;
	let pixel_size = channels * bytes_per_channel;

	let mut values = Vec::new_in(allocator);
	values
		.try_reserve_exact(sample_count)
		.map_err(|_| HeightMapError::TooLarge)?;
	for row in pixels[..frame.buffer_size()].chunks_exact(frame.line_size) {
		// Rows can carry padding past their last pixel, so only whole pixels are read.
		let row = &row[..extent[0] as usize * pixel_size];
		values.extend(row.chunks_exact(pixel_size).map(|pixel| match bytes_per_channel {
			1 => f32::from(pixel[0]) / f32::from(u8::MAX),
			// PNG stores 16-bit samples big-endian.
			_ => f32::from(u16::from_be_bytes([pixel[0], pixel[1]])) / f32::from(u16::MAX),
		}));
	}
	Ok(HeightMap { extent, values })
}

/// Reads the height channel of an EXR's first layer: `Y`, else `R`, else the first channel in name order.
fn decode_exr_in<A: Allocator>(encoded: &[u8], allocator: A) -> Result<HeightMap<A>, HeightMapError> {
	// Inspect EXR header dimensions before allocating any channel buffers to block dimension bombs.
	let meta = exr::meta::MetaData::read_from_buffered(Cursor::new(encoded), false)
		.map_err(|_| HeightMapError::InvalidData)?;
	let header = meta
		.headers
		.iter()
		.find(|header| !header.deep)
		.ok_or(HeightMapError::InvalidData)?;
	let width = u32::try_from(header.layer_size.width()).map_err(|_| HeightMapError::TooLarge)?;
	let height = u32::try_from(header.layer_size.height()).map_err(|_| HeightMapError::TooLarge)?;
	if width < 2 || height < 2 {
		return Err(HeightMapError::TooSmall);
	}
	if width > MAX_HEIGHT_MAP_DIMENSION || height > MAX_HEIGHT_MAP_DIMENSION {
		return Err(HeightMapError::TooLarge);
	}
	let sample_count = header
		.layer_size
		.width()
		.checked_mul(header.layer_size.height())
		.filter(|&count| count <= MAX_HEIGHT_MAP_SAMPLES)
		.ok_or(HeightMapError::TooLarge)?;
	let estimated_bytes = sample_count
		.checked_mul(header.channels.list.len().max(1))
		.and_then(|samples| samples.checked_mul(4))
		.ok_or(HeightMapError::TooLarge)?;
	if estimated_bytes > MAX_HEIGHT_MAP_DECODE_BYTES {
		return Err(HeightMapError::TooLarge);
	}

	// Bakes already run across the asset workers, and exr's thread pool can't be joined, so decode on this thread.
	let image = exr::prelude::read()
		.no_deep_data()
		.largest_resolution_level()
		.all_channels()
		.first_valid_layer()
		.all_attributes()
		.non_parallel()
		.from_buffered(Cursor::new(encoded))
		.map_err(|_| HeightMapError::InvalidData)?;
	let layer = image.layer_data;
	// The format keeps channels sorted by name, so the first one is the first in name order.
	let channels = &layer.channel_data.list;
	let channel = ["Y", "R"]
		.into_iter()
		.find_map(|name| channels.iter().find(|channel| channel.name.eq(name)))
		.or_else(|| channels.first())
		.ok_or(HeightMapError::InvalidData)?;
	let extent = [
		u32::try_from(layer.size.width()).map_err(|_| HeightMapError::InvalidData)?,
		u32::try_from(layer.size.height()).map_err(|_| HeightMapError::InvalidData)?,
	];
	let area = layer
		.size
		.width()
		.checked_mul(layer.size.height())
		.filter(|&count| count <= MAX_HEIGHT_MAP_SAMPLES)
		.ok_or(HeightMapError::TooLarge)?;

	let mut values = Vec::new_in(allocator);
	values.try_reserve_exact(area).map_err(|_| HeightMapError::TooLarge)?;
	for value in channel.sample_data.values_as_f32() {
		if !value.is_finite() {
			return Err(HeightMapError::NonFiniteSample);
		}
		values.push(value);
	}
	if values.len() != area {
		return Err(HeightMapError::InvalidData);
	}
	Ok(HeightMap { extent, values })
}

#[cfg(test)]
pub(crate) mod tests {
	use std::{alloc::Global, io::Cursor};

	use exr::prelude::WritableImage as _;

	use super::{HeightMapError, decode_height_map_in};

	/// Encodes a grayscale PNG with one sample per value, row by row.
	pub(crate) fn grayscale_png(width: u32, height: u32, depth: png::BitDepth, samples: &[u16]) -> Vec<u8> {
		let mut bytes = Vec::new();
		{
			let mut encoder = png::Encoder::new(&mut bytes, width, height);
			encoder.set_color(png::ColorType::Grayscale);
			encoder.set_depth(depth);
			let mut writer = encoder.write_header().expect("the PNG header must encode");
			let data = match depth {
				png::BitDepth::Sixteen => samples.iter().flat_map(|sample| sample.to_be_bytes()).collect::<Vec<_>>(),
				_ => samples.iter().map(|&sample| sample as u8).collect(),
			};
			writer.write_image_data(&data).expect("the PNG data must encode");
		}
		bytes
	}

	#[test]
	fn sixteen_bit_png_samples_keep_every_bit() {
		let png = grayscale_png(2, 2, png::BitDepth::Sixteen, &[0, 1, 65_534, 65_535]);

		let map = decode_height_map_in(&png, &Global).unwrap();

		assert_eq!(map.extent(), [2, 2]);
		assert_eq!(*map.values, [0.0, 1.0 / 65_535.0, 65_534.0 / 65_535.0, 1.0]);
	}

	#[test]
	fn eight_bit_png_samples_span_zero_to_one() {
		let png = grayscale_png(2, 2, png::BitDepth::Eight, &[0, 51, 204, 255]);

		let map = decode_height_map_in(&png, &Global).unwrap();

		assert_eq!(*map.values, [0.0, 0.2, 0.8, 1.0]);
	}

	#[test]
	fn rgb_png_samples_read_the_first_channel() {
		let mut bytes = Vec::new();
		{
			let mut encoder = png::Encoder::new(&mut bytes, 2, 2);
			encoder.set_color(png::ColorType::Rgb);
			encoder.set_depth(png::BitDepth::Eight);
			let mut writer = encoder.write_header().unwrap();
			writer
				.write_image_data(&[255, 0, 0, 0, 255, 255, 0, 0, 0, 255, 255, 255])
				.unwrap();
		}

		let map = decode_height_map_in(&bytes, &Global).unwrap();

		assert_eq!(*map.values, [1.0, 0.0, 0.0, 1.0]);
	}

	#[test]
	fn raw_samples_read_little_endian_floats_as_is() {
		let bytes = [1.5f32, -2.0, 300.25, 0.0].iter().flat_map(|value| value.to_le_bytes()).collect::<Vec<_>>();
		let map = super::decode_raw_height_map_in(&bytes, [2, 2], &Global).unwrap();
		assert_eq!(map.extent(), [2, 2]);
		assert_eq!(map.values.as_slice(), &[1.5, -2.0, 300.25, 0.0]);
		assert_eq!(
			super::decode_raw_height_map_in(&bytes, [3, 2], &Global).err(),
			Some(HeightMapError::RawSizeMismatch)
		);
	}

	#[test]
	fn height_maps_need_two_samples_on_each_side() {
		let png = grayscale_png(4, 1, png::BitDepth::Sixteen, &[0; 4]);

		assert_eq!(decode_height_map_in(&png, &Global).err(), Some(HeightMapError::TooSmall));
	}

	#[test]
	fn exr_samples_read_the_luminance_channel_as_is() {
		let channel =
			|name: &str, values: Vec<f32>| exr::prelude::AnyChannel::new(name, exr::prelude::FlatSamples::F32(values));
		let channels = exr::prelude::AnyChannels::sort(exr::prelude::SmallVec::from_vec(vec![
			channel("A", vec![9.0; 4]),
			channel("Y", vec![-0.5, 0.25, 1.0, 2.0]),
		]));
		let image = exr::prelude::Image::from_channels((2, 2), channels);
		let mut bytes = Vec::new();
		image.write().non_parallel().to_buffered(Cursor::new(&mut bytes)).unwrap();

		let map = decode_height_map_in(&bytes, &Global).unwrap();

		assert_eq!(map.extent(), [2, 2]);
		assert_eq!(*map.values, [-0.5, 0.25, 1.0, 2.0]);
	}

	#[test]
	fn palette_pngs_and_other_formats_are_rejected() {
		let mut bytes = Vec::new();
		{
			let mut encoder = png::Encoder::new(&mut bytes, 2, 2);
			encoder.set_color(png::ColorType::Indexed);
			encoder.set_depth(png::BitDepth::Eight);
			encoder.set_palette(vec![0, 0, 0]);
			let mut writer = encoder.write_header().unwrap();
			writer.write_image_data(&[0; 4]).unwrap();
		}

		assert_eq!(
			decode_height_map_in(&bytes, &Global).err(),
			Some(HeightMapError::UnsupportedPng)
		);
		assert_eq!(
			decode_height_map_in(b"not an image", &Global).err(),
			Some(HeightMapError::UnsupportedFormat)
		);
	}

	/// Builds a PNG with a crafted IHDR claiming `width × height` pixels (valid CRC, no pixel data needed).
	fn forged_png_header(width: u32, height: u32) -> Vec<u8> {
		let mut png = grayscale_png(2, 2, png::BitDepth::Sixteen, &[0, 1, 2, 3]);
		// IHDR data starts at byte 16 (8-byte signature + 4-byte length + 4-byte "IHDR").
		png[16..20].copy_from_slice(&width.to_be_bytes());
		png[20..24].copy_from_slice(&height.to_be_bytes());
		// Recompute CRC32 over chunk type ("IHDR") + 13-byte IHDR data (bytes 12..29).
		let crc = crc32_ieee(&png[12..29]);
		png[29..33].copy_from_slice(&crc.to_be_bytes());
		png
	}

	fn crc32_ieee(data: &[u8]) -> u32 {
		let mut crc = 0xFFFF_FFFF_u32;
		for &byte in data {
			crc ^= u32::from(byte);
			for _ in 0..8 {
				crc = if crc & 1 != 0 {
					(crc >> 1) ^ 0xEDB8_8320
				} else {
					crc >> 1
				};
			}
		}
		!crc
	}

	#[test]
	fn oversized_png_dimension_bomb_is_rejected_before_allocating() {
		let bomb = forged_png_header(30_000, 30_000);
		assert_eq!(decode_height_map_in(&bomb, &Global).err(), Some(HeightMapError::TooLarge));
	}

	#[test]
	fn oversized_exr_dimension_bomb_is_rejected_before_allocating() {
		let mut bytes = Vec::new();
		let layer = exr::prelude::Layer::new(
			(2, 2),
			exr::prelude::LayerAttributes::named("height"),
			exr::prelude::Encoding::UNCOMPRESSED,
			exr::prelude::SpecificChannels::build()
				.with_channel("Y")
				.with_pixels(|_: exr::prelude::Vec2<usize>| (0.5f32,)),
		);
		exr::prelude::Image::from_layer(layer)
			.write()
			.to_buffered(Cursor::new(&mut bytes))
			.unwrap();
		// Patch `dataWindow` (box2i: x_min, y_min, x_max, y_max) from [0, 0, 1, 1] to [0, 0, 29999, 29999].
		let marker = b"dataWindow\0box2i\0";
		let pos = bytes
			.windows(marker.len())
			.position(|w| w == marker)
			.expect("EXR must contain dataWindow");
		let box_start = pos + marker.len() + 4; // skip 4-byte attribute size
		bytes[box_start + 8..box_start + 12].copy_from_slice(&29_999_i32.to_le_bytes());
		bytes[box_start + 12..box_start + 16].copy_from_slice(&29_999_i32.to_le_bytes());

		assert_eq!(decode_height_map_in(&bytes, &Global).err(), Some(HeightMapError::TooLarge));
	}
}
