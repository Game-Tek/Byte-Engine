//! Decode high-precision image files into linear RGBA16F pixels.

#![expect(
	clippy::disallowed_types,
	reason = "Not given one owner yet; see \"Give the remaining shared state one owner\" in todo.md"
)]

use std::{alloc::Allocator, error::Error, fmt, io::Cursor};

use exr::prelude::{ReadChannels as _, ReadImage as _, ReadLayers as _, f16};
use image::ImageDecoder as _;
use utils::Extent;

use super::{ImageSource, SourceChannels, SourceEncoding, canonicalize_rgba16f_in};
use crate::types::Gamma;

/// Maximum width or height accepted when decoding high-precision images.
pub(crate) const MAX_IMAGE_DIMENSION: u32 = 16_384;
/// Maximum total pixels accepted when decoding high-precision images (64M pixels = 512 MiB in RGBA16F).
const MAX_IMAGE_PIXELS: usize = 64 * 1024 * 1024;
/// Maximum raw decoded buffer size accepted from image decoders (1 GiB).
const MAX_IMAGE_DECODE_BYTES: usize = 1024 * 1024 * 1024;

/// The `DecodedImage` struct owns one decoded linear RGBA16F image.
pub(crate) struct DecodedImage<'a> {
	format: image::ImageFormat,
	extent: Extent,
	data: Vec<u8, &'a dyn Allocator>,
}

impl<'a> DecodedImage<'a> {
	/// Returns the encoded file format selected from the source content or extension hint.
	pub(crate) fn format(&self) -> image::ImageFormat {
		self.format
	}

	/// Returns the decoded two-dimensional extent.
	pub(crate) fn extent(&self) -> Extent {
		self.extent
	}

	/// Returns the tightly packed linear RGBA16F pixels.
	pub(crate) fn data(&self) -> &[u8] {
		&self.data
	}

	/// Returns the pixel buffer, with the capacity the decode reserved.
	pub(crate) fn into_data(self) -> Vec<u8, &'a dyn Allocator> {
		self.data
	}
}

/// The `ImageDecodeError` enum identifies failures before decoded pixels reach an image processor.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub(crate) enum ImageDecodeError {
	UnknownFormat,
	UnsupportedFormat(image::ImageFormat),
	UnsupportedColorType(image::ColorType),
	UnsupportedTransferFunction,
	InsufficientPrecision,
	ZeroDimensions,
	DimensionsTooLarge,
	AllocationFailed,
	InvalidData,
}

impl fmt::Display for ImageDecodeError {
	fn fmt(&self, formatter: &mut fmt::Formatter<'_>) -> fmt::Result {
		match self {
			Self::UnknownFormat => formatter.write_str(
				"Image format could not be identified. The most likely cause is missing or unrecognized format bytes.",
			),
			Self::UnsupportedFormat(format) => write!(
				formatter,
				"Image format {format:?} is unsupported. The most likely cause is that its decoder is not enabled."
			),
			Self::UnsupportedColorType(color_type) => write!(
				formatter,
				"Image color type {color_type:?} is unsupported. The most likely cause is a channel layout that the image processor cannot represent."
			),
			Self::UnsupportedTransferFunction => formatter.write_str(
				"Image transfer function is unsupported. The most likely cause is explicit color metadata that is neither linear nor sRGB.",
			),
			Self::InsufficientPrecision => formatter.write_str(
				"Image precision is insufficient. The most likely cause is an 8-bit integer source; use 16-bit integer or floating-point samples.",
			),
			Self::ZeroDimensions => formatter.write_str(
				"Image dimensions are invalid. The most likely cause is a source with zero width or height.",
			),
			Self::DimensionsTooLarge => formatter.write_str(
				"Image dimensions are too large. The most likely cause is decoded storage that exceeds this platform's address space.",
			),
			Self::AllocationFailed => formatter.write_str(
				"Image decode allocation failed. The most likely cause is insufficient asset-baking memory.",
			),
			Self::InvalidData => formatter.write_str(
				"Image data could not be decoded. The most likely cause is malformed data or a file extension that does not match its contents.",
			),
		}
	}
}

impl Error for ImageDecodeError {}

/// Decodes one high-precision image to linear RGBA16F after identifying its encoded contents.
///
/// `capacity` returns how many bytes to reserve for the decoded pixels of an image of the given extent, so a caller
/// that keeps processing in the same buffer, such as [`super::ImageProcessor::process_owned_in`], never reallocates
/// it. The decode always reserves at least the pixels' own size.
pub(crate) fn decode_rgba16f_in<'a>(
	encoded: &[u8],
	allocator: &'a dyn Allocator,
	capacity: impl FnOnce(Extent) -> usize,
) -> Result<DecodedImage<'a>, ImageDecodeError> {
	let format = image::guess_format(encoded).map_err(|_| ImageDecodeError::UnknownFormat)?;

	if format == image::ImageFormat::OpenExr {
		return decode_exr_in(encoded, allocator, capacity);
	}

	decode_image_rs_in(encoded, format, allocator, capacity)
}

/// Decodes formats provided by `image` directly into the bake allocator.
fn decode_image_rs_in<'a>(
	encoded: &[u8],
	format: image::ImageFormat,
	allocator: &'a dyn Allocator,
	capacity: impl FnOnce(Extent) -> usize,
) -> Result<DecodedImage<'a>, ImageDecodeError> {
	if !format.reading_enabled() {
		return Err(ImageDecodeError::UnsupportedFormat(format));
	}

	let gamma = source_gamma(encoded, format)?;
	let mut reader = image::ImageReader::with_format(Cursor::new(encoded), format);
	let mut limits = image::Limits::default();
	limits.max_image_width = Some(MAX_IMAGE_DIMENSION);
	limits.max_image_height = Some(MAX_IMAGE_DIMENSION);
	limits.max_alloc = Some(MAX_IMAGE_DECODE_BYTES as u64);
	reader.limits(limits);
	let decoder = reader.into_decoder().map_err(|_| ImageDecodeError::InvalidData)?;
	let (width, height) = decoder.dimensions();

	if width == 0 || height == 0 {
		return Err(ImageDecodeError::ZeroDimensions);
	}
	if width > MAX_IMAGE_DIMENSION || height > MAX_IMAGE_DIMENSION {
		return Err(ImageDecodeError::DimensionsTooLarge);
	}
	if (width as usize)
		.checked_mul(height as usize)
		.is_none_or(|pixels| pixels > MAX_IMAGE_PIXELS)
	{
		return Err(ImageDecodeError::DimensionsTooLarge);
	}

	let (channels, encoding) = source_layout(decoder.color_type())?;

	if encoding == SourceEncoding::U8 {
		return Err(ImageDecodeError::InsufficientPrecision);
	}

	let byte_len = usize::try_from(decoder.total_bytes())
		.ok()
		.filter(|&bytes| bytes <= MAX_IMAGE_DECODE_BYTES)
		.ok_or(ImageDecodeError::DimensionsTooLarge)?;
	let mut data = Vec::new_in(allocator);

	data.try_reserve_exact(byte_len)
		.map_err(|_| ImageDecodeError::AllocationFailed)?;
	data.resize(byte_len, 0);

	decoder.read_image(&mut data).map_err(|_| ImageDecodeError::InvalidData)?;
	let source = ImageSource::new(Extent::rectangle(width, height), channels, encoding, &data);
	let capacity = capacity(Extent::rectangle(width, height));
	let data = canonicalize_rgba16f_in(source, gamma, capacity, allocator).ok_or(ImageDecodeError::InvalidData)?;

	Ok(DecodedImage {
		format,
		extent: Extent::rectangle(width, height),
		data,
	})
}

/// Selects the transfer function that environment processing must remove from decoded RGB samples.
fn source_gamma(encoded: &[u8], format: image::ImageFormat) -> Result<Gamma, ImageDecodeError> {
	match format {
		image::ImageFormat::Hdr => Ok(Gamma::Linear),
		image::ImageFormat::Png => png_gamma(encoded),
		// Farbfeld stores 16-bit samples but specifies sRGB RGB values for interoperability.
		image::ImageFormat::Farbfeld => Ok(Gamma::SRGB),
		// The decoders do not expose a reliable transfer contract for TIFF or PNM. Environment sources use their
		// high-precision samples as linear radiance instead of guessing and irreversibly applying a display transfer.
		image::ImageFormat::Tiff | image::ImageFormat::Pnm => Ok(Gamma::Linear),
		_ => Err(ImageDecodeError::UnsupportedFormat(format)),
	}
}

/// Reads PNG transfer metadata before the image decoder consumes the pixel stream.
fn png_gamma(encoded: &[u8]) -> Result<Gamma, ImageDecodeError> {
	let limits = png::Limits {
		bytes: MAX_IMAGE_DECODE_BYTES,
	};
	let reader = png::Decoder::new_with_limits(Cursor::new(encoded), limits)
		.read_info()
		.map_err(|_| ImageDecodeError::InvalidData)?;
	let info = reader.info();

	// Precedence reads top to bottom: an sRGB chunk, then ICC and CICP metadata, then a gAMA chunk.
	if info.srgb.is_some() {
		return Ok(Gamma::SRGB);
	}

	// ICC profiles can carry arbitrary parametric or sampled transfer curves. Do not silently treat one as sRGB.
	if info.icc_profile.is_some() {
		return Err(ImageDecodeError::UnsupportedTransferFunction);
	}

	if let Some(cicp) = info.coding_independent_code_points {
		return match cicp.transfer_function {
			8 => Ok(Gamma::Linear),
			13 => Ok(Gamma::SRGB),
			_ => Err(ImageDecodeError::UnsupportedTransferFunction),
		};
	}

	match png_declared_gamma(info) {
		Some(gamma) => gamma.map_err(|()| ImageDecodeError::UnsupportedTransferFunction),
		// PNGs without color metadata conventionally contain display-referred color. This matches standalone PNG assets.
		None => Ok(Gamma::SRGB),
	}
}

/// Classifies the transfer function a PNG's sRGB or gAMA chunk declares.
///
/// Returns `None` when neither chunk is present and `Err` when gAMA names a transfer function the engine cannot
/// represent. Each caller picks its own fallback for those cases.
pub(crate) fn png_declared_gamma(info: &png::Info<'_>) -> Option<Result<Gamma, ()>> {
	if info.srgb.is_some() {
		return Some(Ok(Gamma::SRGB));
	}

	// PNG encoders use nearby rounded gAMA values for sRGB. Values outside these narrow neighborhoods describe a
	// transfer function the engine cannot represent and must not be mislabeled as linear.
	Some(match info.gama_chunk?.into_scaled() {
		40_000..=50_000 => Ok(Gamma::SRGB),
		95_000..=105_000 => Ok(Gamma::Linear),
		_ => Err(()),
	})
}

/// Maps decoder output into the byte layout consumed by the common image source.
fn source_layout(color_type: image::ColorType) -> Result<(SourceChannels, SourceEncoding), ImageDecodeError> {
	let layout = match color_type {
		image::ColorType::L8 => (SourceChannels::Luminance, SourceEncoding::U8),
		image::ColorType::La8 => (SourceChannels::LuminanceAlpha, SourceEncoding::U8),
		image::ColorType::Rgb8 => (SourceChannels::RGB, SourceEncoding::U8),
		image::ColorType::Rgba8 => (SourceChannels::RGBA, SourceEncoding::U8),
		image::ColorType::L16 => (SourceChannels::Luminance, SourceEncoding::U16NativeEndian),
		image::ColorType::La16 => (SourceChannels::LuminanceAlpha, SourceEncoding::U16NativeEndian),
		image::ColorType::Rgb16 => (SourceChannels::RGB, SourceEncoding::U16NativeEndian),
		image::ColorType::Rgba16 => (SourceChannels::RGBA, SourceEncoding::U16NativeEndian),
		image::ColorType::Rgb32F => (SourceChannels::RGB, SourceEncoding::F32NativeEndian),
		image::ColorType::Rgba32F => (SourceChannels::RGBA, SourceEncoding::F32NativeEndian),
		_ => return Err(ImageDecodeError::UnsupportedColorType(color_type)),
	};

	Ok(layout)
}

/// The `DecodedExr` struct accumulates allocator-backed RGBA16F pixels while EXR blocks are visited.
struct DecodedExr<'a> {
	data: Vec<u8, &'a dyn Allocator>,
	extent: Option<Extent>,
	width: usize,
	valid: bool,
}

impl<'a> DecodedExr<'a> {
	/// Returns the extent of the decoded layer, or `None` when a block was missing or malformed.
	fn valid_extent(&self) -> Option<Extent> {
		self.extent.filter(|_| self.valid)
	}

	/// Allocates the half-float RGBA surface required by the decoded EXR layer, reserving at least `capacity` bytes.
	fn new(
		resolution: exr::prelude::Vec2<usize>,
		allocator: &'a dyn Allocator,
		capacity: impl FnOnce(Extent) -> usize,
	) -> Self {
		let extent = u32::try_from(resolution.width())
			.ok()
			.zip(u32::try_from(resolution.height()).ok())
			.filter(|&(width, height)| {
				width > 0
					&& height > 0
					&& width <= MAX_IMAGE_DIMENSION
					&& height <= MAX_IMAGE_DIMENSION
			})
			.map(|(width, height)| Extent::rectangle(width, height));
		let byte_len = resolution
			.width()
			.checked_mul(resolution.height())
			.filter(|&pixel_count| pixel_count <= MAX_IMAGE_PIXELS)
			.and_then(|pixel_count| pixel_count.checked_mul(4 * std::mem::size_of::<f16>()))
			.filter(|&bytes| bytes <= MAX_IMAGE_DECODE_BYTES);
		let mut data = Vec::new_in(allocator);
		let valid = extent.is_some()
			&& byte_len
				.map(|byte_len| {
					let capacity = extent.map_or(byte_len, |extent| capacity(extent).max(byte_len));
					if data.try_reserve_exact(capacity).is_err() {
						return false;
					}

					data.resize(byte_len, 0);

					true
				})
				.unwrap_or(false);

		Self {
			data,
			extent,
			width: resolution.width(),
			valid,
		}
	}

	/// Writes one decoded pixel into its tightly packed little-endian RGBA16F location.
	fn set_pixel(&mut self, position: exr::prelude::Vec2<usize>, channels: (f16, f16, f16, f16)) {
		let Some(offset) = position
			.y()
			.checked_mul(self.width)
			.and_then(|row| row.checked_add(position.x()))
			.and_then(|pixel| pixel.checked_mul(4 * std::mem::size_of::<f16>()))
		else {
			self.valid = false;

			return;
		};
		let Some(end) = offset.checked_add(4 * std::mem::size_of::<f16>()) else {
			self.valid = false;

			return;
		};
		let Some(pixel) = self.data.get_mut(offset..end) else {
			self.valid = false;

			return;
		};

		for (destination, channel) in pixel
			.as_chunks_mut::<{ std::mem::size_of::<f16>() }>()
			.0
			.iter_mut()
			.zip([channels.0, channels.1, channels.2, channels.3])
		{
			destination.copy_from_slice(&channel.to_le_bytes());
		}
	}
}

/// Decodes EXR directly to half floats so highlights do not require an intermediate f32 surface.
fn decode_exr_in<'a>(
	encoded: &[u8],
	allocator: &'a dyn Allocator,
	capacity: impl FnOnce(Extent) -> usize,
) -> Result<DecodedImage<'a>, ImageDecodeError> {
	// Validate EXR header dimensions before decoding blocks so oversized headers fail immediately.
	let meta = exr::meta::MetaData::read_from_buffered(Cursor::new(encoded), false)
		.map_err(|_| ImageDecodeError::InvalidData)?;
	let header = meta
		.headers
		.iter()
		.find(|header| !header.deep)
		.ok_or(ImageDecodeError::InvalidData)?;
	let width = u32::try_from(header.layer_size.width()).map_err(|_| ImageDecodeError::DimensionsTooLarge)?;
	let height = u32::try_from(header.layer_size.height()).map_err(|_| ImageDecodeError::DimensionsTooLarge)?;
	if width == 0 || height == 0 {
		return Err(ImageDecodeError::ZeroDimensions);
	}
	if width > MAX_IMAGE_DIMENSION || height > MAX_IMAGE_DIMENSION {
		return Err(ImageDecodeError::DimensionsTooLarge);
	}
	if header
		.layer_size
		.width()
		.checked_mul(header.layer_size.height())
		.is_none_or(|pixels| pixels > MAX_IMAGE_PIXELS)
	{
		return Err(ImageDecodeError::DimensionsTooLarge);
	}

	// The reader calls the layer constructor through `Fn`, though only for the one layer it keeps, so the callback is
	// taken out of a cell.
	let capacity = std::cell::Cell::new(Some(capacity));
	// Bakes already run across the asset workers, and exr's rayon pool cannot be joined, so decode on the calling thread.
	let image = exr::prelude::read()
		.no_deep_data()
		.largest_resolution_level()
		.rgba_channels(
			|resolution, _| {
				let capacity = capacity.take();
				DecodedExr::new(resolution, allocator, |extent| {
					capacity.map_or(0, |capacity| capacity(extent))
				})
			},
			|pixels, position, channels: (f16, f16, f16, f16)| pixels.set_pixel(position, channels),
		)
		.first_valid_layer()
		.all_attributes()
		.non_parallel()
		.from_buffered(Cursor::new(encoded))
		.map_err(|_| ImageDecodeError::InvalidData)?;
	let decoded = image.layer_data.channel_data.pixels;
	let extent = decoded.valid_extent().ok_or(ImageDecodeError::InvalidData)?;

	if extent.width() == 0 || extent.height() == 0 {
		return Err(ImageDecodeError::ZeroDimensions);
	}

	Ok(DecodedImage {
		format: image::ImageFormat::OpenExr,
		extent,
		data: decoded.data,
	})
}

#[cfg(test)]
mod tests {
	use std::{alloc::Global, io::Cursor};

	use exr::prelude::{SpecificChannels, WritableImage as _};
	use image::{ExtendedColorType, ImageEncoder as _, codecs::hdr::HdrEncoder};

	use super::{ImageDecodeError, decode_rgba16f_in};

	#[derive(Clone, Copy)]
	enum PngTransfer {
		Unspecified,
		Srgb,
		Gamma(u32),
	}

	/// Encodes a tiny EXR with values outside normalized image range.
	fn exr_fixture() -> Vec<u8> {
		let channels = SpecificChannels::rgb(|position: exr::prelude::Vec2<usize>| match position.x() {
			0 => (4.0_f32, 0.5_f32, -0.25_f32),
			_ => (16.0_f32, 2.0_f32, 8.0_f32),
		});
		let image = exr::prelude::Image::from_channels((2, 1), channels);
		let mut bytes = Vec::new();

		image
			.write()
			.non_parallel()
			.to_buffered(Cursor::new(&mut bytes))
			.expect("the EXR fixture must encode");

		bytes
	}

	/// Encodes a tiny Radiance image that has no standalone engine asset handler.
	fn hdr_fixture() -> Vec<u8> {
		let mut bytes = Vec::new();
		let pixels = [image::Rgb([4.0, 0.5, 0.25]), image::Rgb([16.0, 2.0, 8.0])];

		HdrEncoder::new(&mut bytes)
			.encode(&pixels, 2, 1)
			.expect("the HDR fixture must encode");

		bytes
	}

	/// Encodes one RGBA PNG at the requested sample precision.
	fn png_fixture(bit_depth: png::BitDepth, transfer: PngTransfer) -> Vec<u8> {
		let mut bytes = Vec::new();

		{
			let mut encoder = png::Encoder::new(&mut bytes, 1, 1);
			encoder.set_color(png::ColorType::Rgba);
			encoder.set_depth(bit_depth);
			match transfer {
				PngTransfer::Unspecified => {}
				PngTransfer::Srgb => encoder.set_source_srgb(png::SrgbRenderingIntent::Perceptual),
				PngTransfer::Gamma(gamma) => encoder.set_source_gamma(png::ScaledFloat::from_scaled(gamma)),
			}
			let mut writer = encoder.write_header().expect("the PNG header must encode");
			let pixels: &[u8] = match bit_depth {
				png::BitDepth::Eight => &[0x20, 0x80, 0xe0, 0xff],
				png::BitDepth::Sixteen => &[0x20, 0x00, 0x80, 0x00, 0xe0, 0x00, 0x40, 0x00],
				_ => unreachable!("the fixture only uses 8-bit and 16-bit PNGs"),
			};

			writer.write_image_data(pixels).expect("the PNG pixels must encode");
		}

		bytes
	}

	fn farbfeld_fixture() -> Vec<u8> {
		let mut bytes = b"farbfeld".to_vec();
		bytes.extend_from_slice(&1_u32.to_be_bytes());
		bytes.extend_from_slice(&1_u32.to_be_bytes());
		for channel in [u16::MAX / 2, u16::MAX / 4, u16::MAX, u16::MAX / 8] {
			bytes.extend_from_slice(&channel.to_be_bytes());
		}
		bytes
	}

	fn tiff_fixture() -> Vec<u8> {
		let samples = [u16::MAX / 2, u16::MAX / 4, u16::MAX]
			.into_iter()
			.flat_map(u16::to_ne_bytes)
			.collect::<Vec<_>>();
		let mut cursor = Cursor::new(Vec::new());

		image::codecs::tiff::TiffEncoder::new(&mut cursor)
			.write_image(&samples, 1, 1, ExtendedColorType::Rgb16)
			.expect("the TIFF fixture must encode");

		cursor.into_inner()
	}

	fn pnm_fixture() -> Vec<u8> {
		let mut bytes = Vec::new();
		let samples = [u16::MAX / 2, u16::MAX / 4, u16::MAX];

		image::codecs::pnm::PnmEncoder::new(&mut bytes)
			.encode(&samples[..], 1, 1, ExtendedColorType::Rgb16)
			.expect("the PNM fixture must encode");

		bytes
	}

	fn rgba16f_values(data: &[u8]) -> Vec<f32> {
		data.as_chunks::<2>()
			.0
			.iter()
			.map(|bytes| exr::prelude::f16::from_le_bytes([bytes[0], bytes[1]]).to_f32())
			.collect()
	}

	#[test]
	fn content_sniffing_keeps_exr_hdr_values_and_layouts() {
		let exr = decode_rgba16f_in(&exr_fixture(), &Global, |_| 0).expect("EXR content must decode");

		assert_eq!(exr.format(), image::ImageFormat::OpenExr);
		assert_eq!(exr.extent().as_array(), [2, 1, 0]);
		assert_eq!(rgba16f_values(exr.data()), vec![4.0, 0.5, -0.25, 1.0, 16.0, 2.0, 8.0, 1.0]);

		let hdr = decode_rgba16f_in(&hdr_fixture(), &Global, |_| 0).expect("Radiance HDR content must decode");

		assert_eq!(hdr.format(), image::ImageFormat::Hdr);
		assert_eq!(hdr.extent().as_array(), [2, 1, 0]);
		assert_eq!(rgba16f_values(hdr.data()), vec![4.0, 0.5, 0.25, 1.0, 16.0, 2.0, 8.0, 1.0]);
	}

	#[test]
	fn environment_decode_rejects_8_bit_but_accepts_16_bit_pngs() {
		let eight_bit = decode_rgba16f_in(&png_fixture(png::BitDepth::Eight, PngTransfer::Unspecified), &Global, |_| 0);
		let sixteen_bit = decode_rgba16f_in(&png_fixture(png::BitDepth::Sixteen, PngTransfer::Unspecified), &Global, |_| 0);

		assert!(matches!(eight_bit, Err(ImageDecodeError::InsufficientPrecision)));
		assert!(sixteen_bit.is_ok());
	}

	#[test]
	fn supported_png_gamma_metadata_selects_the_linearization() {
		for (gamma, expected_red) in [(45_000, 0.01435), (100_000, 0.125)] {
			let decoded = decode_rgba16f_in(
				&png_fixture(png::BitDepth::Sixteen, PngTransfer::Gamma(gamma)),
				&Global,
				|_| 0,
			)
			.expect("supported PNG gamma must decode");
			let red = rgba16f_values(decoded.data())[0];

			assert!((red - expected_red).abs() < 0.001);
		}
	}

	#[test]
	fn high_precision_format_transfer_defaults_are_explicit() {
		for (encoded, expected_format, expected_red) in [
			(farbfeld_fixture(), image::ImageFormat::Farbfeld, 0.214),
			(tiff_fixture(), image::ImageFormat::Tiff, 0.5),
			(pnm_fixture(), image::ImageFormat::Pnm, 0.5),
		] {
			let decoded = decode_rgba16f_in(&encoded, &Global, |_| 0).expect("high-precision fixture must decode");
			let red = rgba16f_values(decoded.data())[0];

			assert_eq!(decoded.format(), expected_format);
			assert!((red - expected_red).abs() < 0.001);
		}
	}

	#[test]
	fn sixteen_bit_srgb_png_is_linearized_without_changing_alpha() {
		let decoded = decode_rgba16f_in(&png_fixture(png::BitDepth::Sixteen, PngTransfer::Srgb), &Global, |_| 0)
			.expect("16-bit sRGB PNG must decode");
		let values = rgba16f_values(decoded.data());

		assert!((values[0] - 0.01435).abs() < 0.001);
		assert!((values[1] - 0.214).abs() < 0.001);
		assert!((values[2] - 0.738).abs() < 0.002);
		assert!((values[3] - 0.25).abs() < 0.001);
	}

	#[test]
	fn unsupported_explicit_png_transfer_is_rejected() {
		let error = decode_rgba16f_in(
			&png_fixture(png::BitDepth::Sixteen, PngTransfer::Gamma(70_000)),
			&Global,
			|_| 0,
		)
		.err()
		.expect("unsupported explicit PNG gamma must fail");

		assert_eq!(error, ImageDecodeError::UnsupportedTransferFunction);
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
	fn oversized_png_and_exr_dimension_bombs_are_rejected_before_allocating() {
		let mut png_bomb = png_fixture(png::BitDepth::Sixteen, PngTransfer::Srgb);
		png_bomb[16..20].copy_from_slice(&30_000_u32.to_be_bytes());
		png_bomb[20..24].copy_from_slice(&30_000_u32.to_be_bytes());
		let crc = crc32_ieee(&png_bomb[12..29]);
		png_bomb[29..33].copy_from_slice(&crc.to_be_bytes());
		assert!(matches!(
			decode_rgba16f_in(&png_bomb, &Global, |_| 0).err(),
			Some(ImageDecodeError::DimensionsTooLarge | ImageDecodeError::InvalidData)
		));

		let mut exr_bomb = exr_fixture();
		let marker = b"dataWindow\0box2i\0";
		let pos = exr_bomb
			.windows(marker.len())
			.position(|w| w == marker)
			.expect("EXR fixture must contain dataWindow");
		let box_start = pos + marker.len() + 4;
		exr_bomb[box_start + 8..box_start + 12].copy_from_slice(&29_999_i32.to_le_bytes());
		exr_bomb[box_start + 12..box_start + 16].copy_from_slice(&29_999_i32.to_le_bytes());
		assert_eq!(
			decode_rgba16f_in(&exr_bomb, &Global, |_| 0).err(),
			Some(ImageDecodeError::DimensionsTooLarge)
		);
	}
}
