//! Decodes video files into frames, for baking flipbooks.
//!
//! A track whose frames are whole PNG images decodes on every platform: `quicktime` locates each frame in the file
//! and the `image` crate decodes it. Every other codec decodes with the platform's own media framework. macOS decodes
//! through AVFoundation, which uses VideoToolbox and the media engine where the codec allows. Windows decodes through
//! Media Foundation with hardware transforms enabled. Other platforms decode only PNG tracks. The supported codecs are
//! listed in the [asset formats reference](/docs/reference/assets#video-files).
//!
//! Open a source with [`VideoReader::open`], read [`VideoReader::info`], then call [`VideoReader::read_frame`] until it
//! returns `false`. Next, prepare each kept frame with [`super::flipbook::prepare_frame`].

#[cfg(target_os = "macos")]
mod avfoundation;
#[cfg(target_os = "windows")]
mod media_foundation;
mod quicktime;

#[cfg(target_os = "macos")]
use avfoundation as platform;
#[cfg(all(test, target_os = "macos"))]
pub(crate) use avfoundation::{TestCodec, write_test_video};
#[cfg(target_os = "windows")]
use media_foundation as platform;

use utils::Extent;

use crate::processing::processors::image::FramePixels;

/// The `VideoInfo` struct describes a video's first video track, so a flipbook handler can choose frames and their
/// stored size before decoding any.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct VideoInfo {
	/// The width and height of every decoded frame, in pixels.
	pub extent: Extent,
	/// The track's nominal frame rate.
	pub frames_per_second: f64,
}

/// The `VideoError` enum tells a flipbook handler why a video source can't be decoded, so it can report the fix.
#[derive(Debug, Clone, PartialEq)]
pub enum VideoError {
	/// This platform has no video decoder.
	UnsupportedPlatform,
	/// The platform can't decode the video's codec, named by its four-character code or platform name.
	UnsupportedCodec(String),
	/// The file has no video track.
	NoVideoTrack,
	/// The platform framework failed to read the file, for the reason it gave.
	Unreadable(String),
}

impl std::fmt::Display for VideoError {
	fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
		match self {
			Self::UnsupportedPlatform => write!(
				f,
				"This platform can't decode the video's codec. The most likely cause is a codec other than PNG, which only macOS and Windows decode. Re-export the video with the PNG codec, or bake the asset on macOS or Windows."
			),
			Self::UnsupportedCodec(codec) => write!(
				f,
				"The video's codec `{codec}` can't be decoded on this platform. The most likely cause is a codec the platform's media framework doesn't include, such as ProRes on Windows. Re-export the video with a codec this platform decodes."
			),
			Self::NoVideoTrack => write!(
				f,
				"The file has no video track. The most likely cause is an audio-only export. Re-export the video with its frames."
			),
			Self::Unreadable(reason) => write!(
				f,
				"The video couldn't be read: {reason}. The most likely cause is a damaged file or a container the platform doesn't read. Re-export the video as a `.mov` or `.mp4` file."
			),
		}
	}
}

/// Borrowed random-access view over a QuickTime/MP4 PNG video track so worker threads can decode frames in parallel.
#[derive(Clone, Copy)]
pub(crate) struct PngVideoTrack<'a> {
	source: &'a [u8],
	extent: Extent,
	samples: &'a [std::ops::Range<usize>],
}

impl<'a> PngVideoTrack<'a> {
	/// Returns the number of frames in the track.
	pub(crate) fn frame_count(self) -> usize {
		self.samples.len()
	}

	/// Decodes frame `index` directly into `dst` (row stride `dst_stride` bytes) as straight-alpha RGBA8.
	pub(crate) fn decode_frame_into(self, index: usize, dst: &mut [u8], dst_stride: usize) -> Result<(), VideoError> {
		let sample = self
			.samples
			.get(index)
			.ok_or_else(|| VideoError::Unreadable(format!("frame {index} is out of range")))?;
		decode_png_rgba8_into(&self.source[sample.clone()], Some(self.extent), dst, dst_stride)
			.map(|_| ())
			.map_err(|reason| VideoError::Unreadable(format!("frame {index} isn't a PNG image of the track's size: {reason}")))
	}
}

/// The `VideoReader` struct decodes one video source frame by frame, so a flipbook handler holds one frame at a time.
pub struct VideoReader<'a> {
	decoder: Decoder<'a>,
}

/// The `Decoder` enum holds what decodes a source's frames: the engine itself for PNG tracks, or the platform.
enum Decoder<'a> {
	/// A track of whole PNG images, decoded from the source's bytes in place.
	Png {
		source: &'a [u8],
		track: quicktime::Track,
		next: usize,
	},
	#[cfg(any(target_os = "macos", target_os = "windows"))]
	Platform {
		reader: platform::Reader,
		_file: TemporaryFile,
	},
}

impl<'a> VideoReader<'a> {
	/// Opens the video whose file bytes are `source`, with the file extension `extension`, such as `mov`.
	///
	/// A PNG track is read from `source` directly. Other codecs go to the platform framework, which reads from a file,
	/// so the bytes are written to a temporary file that lives as long as the reader.
	pub fn open(source: &'a [u8], extension: &str) -> Result<Self, VideoError> {
		// A file this parser can't read may still be one the platform reads, such as a fragmented MPEG-4 file, so
		// only a PNG track settles the decoder here.
		let track = match quicktime::video_track(source) {
			Ok(track) if &track.codec == b"png " => {
				return Ok(Self {
					decoder: Decoder::Png { source, track, next: 0 },
				});
			}
			track => track,
		};
		#[cfg(any(target_os = "macos", target_os = "windows"))]
		{
			let _ = track;
			let file = TemporaryFile::write(source, extension)?;
			let reader = platform::Reader::open(&file.path)?;
			Ok(Self {
				decoder: Decoder::Platform { reader, _file: file },
			})
		}
		#[cfg(not(any(target_os = "macos", target_os = "windows")))]
		{
			let _ = extension;
			// The parser's own error says more than "unsupported" when the file isn't a readable movie at all.
			track.and(Err(VideoError::UnsupportedPlatform))
		}
	}

	/// Returns the size and nominal rate of the video's frames.
	pub fn info(&self) -> VideoInfo {
		match &self.decoder {
			Decoder::Png { track, .. } => VideoInfo {
				extent: track.extent,
				frames_per_second: track.frames_per_second,
			},
			#[cfg(any(target_os = "macos", target_os = "windows"))]
			Decoder::Platform { reader, .. } => reader.info(),
		}
	}

	/// Returns a random-access view when this video is a PNG track, allowing frames to decode in parallel.
	pub(crate) fn png_track(&self) -> Option<PngVideoTrack<'_>> {
		match &self.decoder {
			Decoder::Png { source, track, .. } => Some(PngVideoTrack {
				source,
				extent: track.extent,
				samples: &track.samples,
			}),
			#[cfg(any(target_os = "macos", target_os = "windows"))]
			Decoder::Platform { .. } => None,
		}
	}

	/// Advances past the next frame without copying or converting its pixels. Returns `false` at end of track.
	pub(crate) fn skip_frame(&mut self) -> Result<bool, VideoError> {
		match &mut self.decoder {
			Decoder::Png { track, next, .. } => {
				if *next >= track.samples.len() {
					return Ok(false);
				}
				*next += 1;
				Ok(true)
			}
			#[cfg(any(target_os = "macos", target_os = "windows"))]
			Decoder::Platform { reader, .. } => reader.skip_frame(),
		}
	}

	/// Decodes the next frame directly into `dst` (with row stride `dst_stride` bytes) in the decoder's native 32-bit
	/// channel order, returning `None` at end of track.
	pub(crate) fn read_frame_into(&mut self, dst: &mut [u8], dst_stride: usize) -> Result<Option<FramePixels>, VideoError> {
		match &mut self.decoder {
			Decoder::Png { source, track, next } => {
				let Some(sample) = track.samples.get(*next) else {
					return Ok(None);
				};
				decode_png_rgba8_into(&source[sample.clone()], Some(track.extent), dst, dst_stride).map_err(|reason| {
					VideoError::Unreadable(format!("frame {next} isn't a PNG image of the track's size: {reason}"))
				})?;
				*next += 1;
				Ok(Some(FramePixels::Rgba8))
			}
			#[cfg(any(target_os = "macos", target_os = "windows"))]
			Decoder::Platform { reader, .. } => reader.read_frame_into(dst, dst_stride),
		}
	}

	/// Decodes the next frame into `rgba8` as straight-alpha sRGB RGBA8 texels, replacing its contents.
	///
	/// Returns `false`, leaving `rgba8` untouched, once every frame has been read. A codec without alpha decodes
	/// opaque frames.
	pub fn read_frame(&mut self, rgba8: &mut Vec<u8>) -> Result<bool, VideoError> {
		match &mut self.decoder {
			Decoder::Png { source, track, next } => {
				let Some(sample) = track.samples.get(*next) else {
					return Ok(false);
				};
				let row_bytes = (track.extent.width() as usize)
					.checked_mul(4)
					.ok_or_else(|| VideoError::Unreadable("frame dimensions overflow buffer size".into()))?;
				let byte_len = row_bytes
					.checked_mul(track.extent.height() as usize)
					.ok_or_else(|| VideoError::Unreadable("frame dimensions overflow buffer size".into()))?;
				if rgba8.len() < byte_len {
					rgba8
						.try_reserve(byte_len - rgba8.len())
						.map_err(|_| VideoError::Unreadable("not enough memory for decoded frame".into()))?;
				}
				rgba8.resize(byte_len, 0);
				decode_png_rgba8_into(
					&source[sample.clone()],
					Some(track.extent),
					rgba8,
					row_bytes,
				)
				.map_err(|reason| {
					VideoError::Unreadable(format!("frame {next} isn't a PNG image of the track's size: {reason}"))
				})?;
				*next += 1;
				Ok(true)
			}
			#[cfg(any(target_os = "macos", target_os = "windows"))]
			Decoder::Platform { reader, .. } => reader.read_frame(rgba8),
		}
	}
}

/// Copies `height` rows of `row_bytes` bytes from `src` (strided by `src_stride`) into `dst` (strided by `dst_stride`),
/// reversing row order when `reverse_rows` is true.
#[cfg(any(target_os = "macos", target_os = "windows"))]
pub(super) fn copy_strided_rows(
	src: &[u8],
	src_stride: usize,
	dst: &mut [u8],
	dst_stride: usize,
	row_bytes: usize,
	height: usize,
	reverse_rows: bool,
) {
	if !reverse_rows && src_stride == dst_stride && src_stride == row_bytes {
		dst[..height * row_bytes].copy_from_slice(&src[..height * row_bytes]);
		return;
	}
	for dst_y in 0..height {
		let src_y = if reverse_rows { height - 1 - dst_y } else { dst_y };
		dst[dst_y * dst_stride..dst_y * dst_stride + row_bytes]
			.copy_from_slice(&src[src_y * src_stride..src_y * src_stride + row_bytes]);
	}
}

/// Spells a codec's four-character code, such as `ap4h` for ProRes 4444, replacing bytes that aren't printable.
#[cfg(any(target_os = "macos", target_os = "windows"))]
fn four_character_code(code: [u8; 4]) -> String {
	code.iter().map(|&byte| if byte.is_ascii_graphic() { byte as char } else { '?' }).collect()
}

/// Decodes one PNG image directly into `dst` (row stride `dst_stride` bytes) as straight-alpha 8-bit RGBA.
///
/// When `expected_extent` is `Some`, rejects images with different dimensions before decoding any scanlines.
pub(crate) fn decode_png_rgba8_into(
	png_bytes: &[u8],
	expected_extent: Option<Extent>,
	dst: &mut [u8],
	dst_stride: usize,
) -> Result<Extent, String> {
	// On macOS, ImageIO runs native Apple-optimized PNG/zlib decoding even in unoptimized debug builds.
	#[cfg(target_os = "macos")]
	if let Some(extent) = decode_png_rgba8_macos(png_bytes, expected_extent, dst, dst_stride) {
		return Ok(extent);
	}
	decode_png_rgba8_rust(png_bytes, expected_extent, dst, dst_stride)
}

/// Decodes an 8-bit straight-alpha RGBA or RGB PNG using macOS ImageIO, returning `None` to fall back to the Rust
/// `png` decoder for any other layout or error.
#[cfg(target_os = "macos")]
fn decode_png_rgba8_macos(
	png_bytes: &[u8],
	expected_extent: Option<Extent>,
	dst: &mut [u8],
	dst_stride: usize,
) -> Option<Extent> {
	use objc2_core_foundation::CFData;
	use objc2_core_graphics::{CGDataProvider, CGImage, CGImageAlphaInfo, CGImageByteOrderInfo};
	use objc2_image_io::CGImageSource;

	let cf_data = CFData::from_bytes(png_bytes);
	// SAFETY: `cf_data` is a live immutable `CFData` and no options dictionary is passed.
	let source = unsafe { CGImageSource::with_data(&cf_data, None) }?;
	// SAFETY: `source` is a live `CGImageSource` created above.
	let image = unsafe { source.image_at_index(0, None) }?;

	let width = CGImage::width(Some(&image));
	let height = CGImage::height(Some(&image));
	if width == 0 || height == 0 {
		return None;
	}
	let extent = Extent::rectangle(u32::try_from(width).ok()?, u32::try_from(height).ok()?);
	if let Some(expected) = expected_extent
		&& extent != expected
	{
		return None;
	}
	let row_bytes = width.checked_mul(4)?;
	let needed_dst = height.saturating_sub(1).checked_mul(dst_stride)?.checked_add(row_bytes)?;
	if dst_stride < row_bytes || dst.len() < needed_dst {
		return None;
	}

	if CGImage::bits_per_component(Some(&image)) != 8 {
		return None;
	}
	let bpp = CGImage::bits_per_pixel(Some(&image));
	let alpha = CGImage::alpha_info(Some(&image));
	let byte_order = CGImage::byte_order_info(Some(&image));
	if byte_order != CGImageByteOrderInfo::OrderDefault && byte_order != CGImageByteOrderInfo::Order32Big {
		return None;
	}
	let is_straight_rgba = bpp == 32 && alpha == CGImageAlphaInfo::Last;
	let is_rgbx = bpp == 32 && alpha == CGImageAlphaInfo::NoneSkipLast;
	let is_rgb = bpp == 24 && alpha == CGImageAlphaInfo::None;
	if !is_straight_rgba && !is_rgbx && !is_rgb {
		return None;
	}

	let provider = CGImage::data_provider(Some(&image))?;
	let data = CGDataProvider::data(Some(&provider))?;
	let src_stride = CGImage::bytes_per_row(Some(&image));
	let src_row_bytes = width.checked_mul(bpp / 8)?;
	let needed_src = height.saturating_sub(1).checked_mul(src_stride)?.checked_add(src_row_bytes)?;
	// SAFETY: `data` is an immutable `CFData` owned by this function for the duration of the copy below.
	let src = unsafe { data.as_bytes_unchecked() };
	if src_stride < src_row_bytes || src.len() < needed_src {
		return None;
	}

	if is_straight_rgba {
		copy_strided_rows(src, src_stride, dst, dst_stride, row_bytes, height, false);
	} else if is_rgbx {
		for y in 0..height {
			let src_row = &src[y * src_stride..y * src_stride + row_bytes];
			let dst_row = &mut dst[y * dst_stride..y * dst_stride + row_bytes];
			dst_row.copy_from_slice(src_row);
			for texel in dst_row.as_chunks_mut::<4>().0 {
				texel[3] = 255;
			}
		}
	} else {
		for y in 0..height {
			let src_row = &src[y * src_stride..y * src_stride + src_row_bytes];
			let dst_row = &mut dst[y * dst_stride..y * dst_stride + row_bytes];
			expand_png_row(png::ColorType::Rgb, src_row, dst_row);
		}
	}

	Some(extent)
}

/// Cross-platform pure-Rust PNG decoder into `dst` (row stride `dst_stride` bytes) as straight-alpha 8-bit RGBA.
fn decode_png_rgba8_rust(
	png_bytes: &[u8],
	expected_extent: Option<Extent>,
	dst: &mut [u8],
	dst_stride: usize,
) -> Result<Extent, String> {
	let mut decoder = png::Decoder::new(std::io::Cursor::new(png_bytes));
	decoder.set_transformations(png::Transformations::EXPAND | png::Transformations::STRIP_16);
	let mut reader = decoder.read_info().map_err(|error| error.to_string())?;
	let width = reader.info().width;
	let height = reader.info().height;
	let extent = Extent::rectangle(width, height);
	if let Some(expected) = expected_extent
		&& extent != expected
	{
		return Err(format!("it's {width}×{height}"));
	}
	let row_bytes = width as usize * 4;
	let height_usize = height as usize;
	if dst_stride < row_bytes || dst.len() < height_usize.saturating_sub(1) * dst_stride + row_bytes {
		return Err("destination buffer is too small for the decoded frame".into());
	}

	let (color_type, bit_depth) = reader.output_color_type();
	if bit_depth != png::BitDepth::Eight {
		return Err(format!("unsupported PNG bit depth {bit_depth:?}"));
	}

	// Fast path: 8-bit RGBA with compact destination decodes straight into `dst` with zero intermediate copy.
	if color_type == png::ColorType::Rgba && dst_stride == row_bytes && !reader.info().interlaced {
		reader
			.next_frame(&mut dst[..height_usize * row_bytes])
			.map_err(|error| error.to_string())?;
		return Ok(extent);
	}

	// Interlaced PNGs cannot stream row-by-row via `next_row`; decode to a buffer and expand.
	if reader.info().interlaced {
		let size = reader.output_buffer_size().ok_or_else(|| "PNG buffer size overflow".to_string())?;
		let mut raw = vec![0u8; size];
		reader.next_frame(&mut raw).map_err(|error| error.to_string())?;
		let src_bpp = match color_type {
			png::ColorType::Rgba => 4,
			png::ColorType::Rgb => 3,
			png::ColorType::GrayscaleAlpha => 2,
			png::ColorType::Grayscale => 1,
			_ => return Err(format!("unsupported PNG color type {color_type:?}")),
		};
		let src_row_bytes = width as usize * src_bpp;
		for y in 0..height_usize {
			expand_png_row(
				color_type,
				&raw[y * src_row_bytes..(y + 1) * src_row_bytes],
				&mut dst[y * dst_stride..y * dst_stride + row_bytes],
			);
		}
		return Ok(extent);
	}

	for y in 0..height_usize {
		let row = reader
			.next_row()
			.map_err(|error| error.to_string())?
			.ok_or_else(|| "PNG ended before all scanlines were decoded".to_string())?;
		expand_png_row(
			color_type,
			row.data(),
			&mut dst[y * dst_stride..y * dst_stride + row_bytes],
		);
	}
	Ok(extent)
}

/// Expands one decoded 8-bit PNG scanline into RGBA8 bytes.
fn expand_png_row(color_type: png::ColorType, src: &[u8], dst: &mut [u8]) {
	match color_type {
		png::ColorType::Rgba => dst.copy_from_slice(src),
		png::ColorType::Rgb => {
			for (out, &[r, g, b]) in dst.as_chunks_mut::<4>().0.iter_mut().zip(src.as_chunks::<3>().0) {
				*out = [r, g, b, 255];
			}
		}
		png::ColorType::GrayscaleAlpha => {
			for (out, &[l, a]) in dst.as_chunks_mut::<4>().0.iter_mut().zip(src.as_chunks::<2>().0) {
				*out = [l, l, l, a];
			}
		}
		png::ColorType::Grayscale => {
			for (out, &l) in dst.as_chunks_mut::<4>().0.iter_mut().zip(src) {
				*out = [l, l, l, 255];
			}
		}
		_ => unreachable!("unsupported PNG color types are rejected before scanning"),
	}
}

/// The `TemporaryFile` struct keeps a copy of a video source on disk while a platform framework reads it, and removes
/// it when the reader is dropped.
#[cfg(any(target_os = "macos", target_os = "windows"))]
struct TemporaryFile {
	path: std::path::PathBuf,
}

#[cfg(any(target_os = "macos", target_os = "windows"))]
impl TemporaryFile {
	/// Writes `source` to a file in the system's temporary directory that no other reader in any process shares.
	fn write(source: &[u8], extension: &str) -> Result<Self, VideoError> {
		// The process, the thread, and the time keep concurrent bakes, in this process or another, from sharing a file.
		let nanos = std::time::SystemTime::now()
			.duration_since(std::time::UNIX_EPOCH)
			.map_or(0, |time| time.as_nanos());
		let thread = format!("{:?}", std::thread::current().id());
		let thread: String = thread.chars().filter(char::is_ascii_digit).collect();
		let path = std::env::temp_dir().join(format!(
			"byte-engine-video-{}-{thread}-{nanos}.{extension}",
			std::process::id()
		));
		std::fs::write(&path, source).map_err(|error| VideoError::Unreadable(format!("writing a temporary copy failed: {error}")))?;
		Ok(Self { path })
	}
}

#[cfg(any(target_os = "macos", target_os = "windows"))]
impl Drop for TemporaryFile {
	fn drop(&mut self) {
		// A leftover file in the temporary directory is harmless, so a failed removal isn't reported.
		let _ = std::fs::remove_file(&self.path);
	}
}

#[cfg(all(test, target_os = "macos"))]
mod tests {
	use super::*;

	/// The solid color of each frame the tests write and expect back.
	const FRAMES: [[u8; 4]; 4] = [[255, 0, 0, 255], [0, 255, 0, 192], [0, 0, 255, 128], [255, 255, 255, 64]];

	/// Writes a 16×16, 12 fps clip of [`FRAMES`] in `codec`, then reads every frame and returns the first texel of each.
	fn round_trip(codec: TestCodec) -> (VideoInfo, Vec<[u8; 4]>) {
		let source = write_test_video(codec, 16, 16, 12, &FRAMES);
		let mut reader = VideoReader::open(&source, "mov").expect("the generated clip should open");
		let mut frame = Vec::new();
		let mut texels = Vec::new();
		while reader.read_frame(&mut frame).expect("every frame should decode") {
			assert_eq!(frame.len(), 16 * 16 * 4);
			texels.push(frame[..4].try_into().unwrap());
		}
		(reader.info(), texels)
	}

	fn close(texel: [u8; 4], expected: [u8; 4], tolerance: u8) -> bool {
		texel.iter().zip(expected).all(|(&value, expected)| value.abs_diff(expected) <= tolerance)
	}

	#[test]
	fn prores_4444_decodes_every_frame_with_its_alpha() {
		let (info, texels) = round_trip(TestCodec::ProRes4444);
		assert_eq!((info.extent.width(), info.extent.height()), (16, 16));
		assert!((info.frames_per_second - 12.0).abs() < 0.01);
		assert_eq!(texels.len(), FRAMES.len());
		for (texel, expected) in texels.into_iter().zip(FRAMES) {
			assert!(close(texel, expected, 4), "decoded {texel:?}, expected about {expected:?}");
		}
	}

	#[test]
	fn h264_decodes_opaque_frames() {
		let (_, texels) = round_trip(TestCodec::H264);
		assert_eq!(texels.len(), FRAMES.len());
		assert!(texels.iter().all(|texel| texel[3] == 255));
		assert!(close(texels[0], [255, 0, 0, 255], 24), "decoded {:?}", texels[0]);
	}

	#[test]
	fn a_file_that_isnt_a_video_is_rejected() {
		assert!(VideoReader::open(b"not a movie", "mov").is_err());
	}
}

#[cfg(test)]
mod png_tests {
	use super::*;

	/// Encodes a `width`×`height` PNG filled with `texel`.
	fn png(width: u32, height: u32, texel: [u8; 4]) -> Vec<u8> {
		let image = image::RgbaImage::from_pixel(width, height, image::Rgba(texel));
		let mut encoded = std::io::Cursor::new(Vec::new());
		image.write_to(&mut encoded, image::ImageFormat::Png).expect("encoding a test frame should succeed");
		encoded.into_inner()
	}

	#[test]
	fn a_png_track_decodes_every_frame_exactly_on_every_platform() {
		let colors = [[255, 0, 0, 255], [0, 255, 0, 128], [0, 0, 255, 0]];
		let frames: Vec<Vec<u8>> = colors.iter().map(|&color| png(8, 4, color)).collect();
		let source = quicktime::write_test_movie(*b"png ", 8, 4, 24, &frames);

		let mut reader = VideoReader::open(&source, "mov").expect("the generated clip should open");
		assert_eq!(reader.info().extent, Extent::rectangle(8, 4));
		assert!((reader.info().frames_per_second - 24.0).abs() < 1e-9);
		let mut frame = Vec::new();
		for color in colors {
			assert!(reader.read_frame(&mut frame).expect("every frame should decode"));
			assert_eq!(frame.len(), 8 * 4 * 4);
			assert!(frame.as_chunks::<4>().0.iter().all(|&texel| texel == color), "decoded {:?}, expected {color:?}", &frame[..4]);
		}
		assert!(!reader.read_frame(&mut frame).expect("the end of the track isn't an error"));
	}

	#[test]
	fn a_png_frame_of_another_size_is_rejected() {
		let source = quicktime::write_test_movie(*b"png ", 8, 4, 24, &[png(4, 4, [0, 0, 0, 255])]);
		let mut reader = VideoReader::open(&source, "mov").expect("the generated clip should open");
		assert!(matches!(reader.read_frame(&mut Vec::new()), Err(VideoError::Unreadable(_))));
	}

	#[cfg(target_os = "macos")]
	#[test]
	fn macos_imageio_png_decode_matches_rust_png_decoder_exactly() {
		let mut pixels = Vec::with_capacity(17 * 13 * 4);
		for y in 0..13u8 {
			for x in 0..17u8 {
				pixels.extend_from_slice(&[x * 15, y * 19, x.wrapping_mul(y), x.wrapping_add(y).wrapping_mul(9)]);
			}
		}
		let mut encoded = Vec::new();
		{
			let mut encoder = png::Encoder::new(&mut encoded, 17, 13);
			encoder.set_color(png::ColorType::Rgba);
			encoder.set_depth(png::BitDepth::Eight);
			let mut writer = encoder.write_header().unwrap();
			writer.write_image_data(&pixels).unwrap();
		}
		let extent = Extent::rectangle(17, 13);
		let stride = 17 * 4 + 16;
		let mut macos_dst = vec![0xAAu8; 13 * stride];
		let mut rust_dst = vec![0xAAu8; 13 * stride];
		assert_eq!(decode_png_rgba8_macos(&encoded, Some(extent), &mut macos_dst, stride), Some(extent));
		assert_eq!(decode_png_rgba8_rust(&encoded, Some(extent), &mut rust_dst, stride), Ok(extent));
		assert_eq!(macos_dst, rust_dst);
	}
}
