//! Decodes video files into frames, for baking flipbooks.
//!
//! A track whose frames are whole PNG images decodes on every platform: [`quicktime`] locates each frame in the file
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
				decode_png(&source[sample.clone()], track.extent, rgba8).map_err(|reason| {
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

/// Spells a codec's four-character code, such as `ap4h` for ProRes 4444, replacing bytes that aren't printable.
#[cfg(any(target_os = "macos", target_os = "windows"))]
fn four_character_code(code: [u8; 4]) -> String {
	code.iter().map(|&byte| if byte.is_ascii_graphic() { byte as char } else { '?' }).collect()
}

/// Decodes one PNG frame of `extent` into `rgba8`, decoding in place when the image already is 8-bit RGBA.
fn decode_png(png: &[u8], extent: Extent, rgba8: &mut Vec<u8>) -> Result<(), String> {
	use image::ImageDecoder;

	let decoder = image::codecs::png::PngDecoder::new(std::io::Cursor::new(png)).map_err(|error| error.to_string())?;
	if decoder.dimensions() != (extent.width(), extent.height()) {
		let (width, height) = decoder.dimensions();
		return Err(format!("it's {width}×{height}"));
	}
	if decoder.color_type() == image::ColorType::Rgba8 {
		rgba8.resize(decoder.total_bytes() as usize, 0);
		decoder.read_image(rgba8).map_err(|error| error.to_string())
	} else {
		// Other layouts, such as RGB or 16-bit channels, convert through a temporary image.
		let image = image::DynamicImage::from_decoder(decoder).map_err(|error| error.to_string())?;
		rgba8.clear();
		rgba8.extend_from_slice(image.to_rgba8().as_raw());
		Ok(())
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
}
