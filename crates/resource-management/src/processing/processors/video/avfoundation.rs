//! Video decoding through AVFoundation.
//!
//! An `AVAssetReader` pulls decoded frames from the asset's first video track. AVFoundation decodes through
//! VideoToolbox, which uses the media engine's hardware decoders for ProRes, HEVC, and H.264 where the machine has them.

use std::path::Path;

use objc2::{AnyThread as _, rc::Retained, runtime::AnyObject};
use objc2_av_foundation::{
	AVAssetReader, AVAssetReaderStatus, AVAssetReaderTrackOutput, AVMediaTypeVideo, AVURLAsset,
};
use objc2_core_media::CMFormatDescription;
use objc2_core_video::{
	CVPixelBufferGetBaseAddress, CVPixelBufferGetBytesPerRow, CVPixelBufferGetHeight, CVPixelBufferGetPixelFormatType,
	CVPixelBufferGetWidth, CVPixelBufferLockBaseAddress, CVPixelBufferLockFlags, CVPixelBufferUnlockBaseAddress,
	kCVPixelBufferPixelFormatTypeKey, kCVPixelFormatType_32BGRA, kCVReturnSuccess,
};
use objc2_foundation::{NSDictionary, NSNumber, NSString, NSURL};
use utils::Extent;

use super::{FramePixels, VideoError, VideoInfo, copy_strided_rows, four_character_code, quicktime::MAX_VIDEO_DIMENSION};

/// The `Reader` struct holds the AVFoundation objects that decode one track, so frames are read on demand.
pub(super) struct Reader {
	reader: Retained<AVAssetReader>,
	output: Retained<AVAssetReaderTrackOutput>,
	info: VideoInfo,
}

impl Reader {
	/// Opens the first video track of the file at `path` and starts decoding it.
	///
	/// Each `unsafe` call below passes live, correctly typed Objective-C objects, and every object it returns is owned
	/// by a `Retained`.
	pub(super) fn open(path: &Path) -> Result<Self, VideoError> {
		let path = path.to_str().ok_or_else(|| VideoError::Unreadable("the temporary path isn't UTF-8".into()))?;
		let url = NSURL::fileURLWithPath(&NSString::from_str(path));
		// SAFETY: `url` is a live file URL, and no options are passed.
		let asset = unsafe { AVURLAsset::URLAssetWithURL_options(&url, None) };
		// SAFETY: AVFoundation defines the media type constant for the life of the process.
		let video = unsafe { AVMediaTypeVideo }.ok_or(VideoError::NoVideoTrack)?;
		// SAFETY: `asset` and `video` are live. The synchronous query blocks until the track list loads, which suits a
		// bake worker.
		#[expect(deprecated, reason = "The asynchronous track loader needs a run loop that bake workers don't have.")]
		let tracks = unsafe { asset.tracksWithMediaType(video) };
		let track = tracks.firstObject().ok_or(VideoError::NoVideoTrack)?;

		// The codec only names the failure when the track can't be decoded.
		// SAFETY: `track` is live.
		let descriptions = unsafe { track.formatDescriptions() };
		let codec = descriptions.firstObject().map_or(0, |description| {
			let description = Retained::as_ptr(&description).cast::<CMFormatDescription>();
			// SAFETY: A track's format descriptions are `CMFormatDescription` objects, which are also Objective-C
			// objects, so the pointer may be reinterpreted; `descriptions` keeps it alive.
			let description = unsafe { &*description };
			// SAFETY: `description` is a live format description.
			unsafe { description.media_sub_type() }
		});

		// SAFETY: `track` is live.
		let size = unsafe { track.naturalSize() };
		let width = size.width.round();
		let height = size.height.round();
		if !width.is_finite()
			|| !height.is_finite()
			|| width < 1.0
			|| height < 1.0
			|| width > f64::from(MAX_VIDEO_DIMENSION)
			|| height > f64::from(MAX_VIDEO_DIMENSION)
		{
			return Err(VideoError::Unreadable(format!(
				"a video track has invalid dimensions {width}×{height}"
			)));
		}
		// SAFETY: `track` is live.
		let frames_per_second = f64::from(unsafe { track.nominalFrameRate() });
		let info = VideoInfo {
			extent: Extent::rectangle(width as u32, height as u32),
			frames_per_second: if frames_per_second.is_finite() && frames_per_second > 0.0 {
				frames_per_second
			} else {
				30.0
			},
		};

		// BGRA keeps ProRes 4444's alpha.
		// SAFETY: Core Video defines the key for the life of the process.
		let key = unsafe { kCVPixelBufferPixelFormatTypeKey };
		// SAFETY: The key is a `CFString`, toll-free bridged to `NSString`.
		let key = unsafe { &*std::ptr::from_ref(key).cast::<NSString>() };
		let format = NSNumber::new_u32(kCVPixelFormatType_32BGRA);
		let settings = NSDictionary::<NSString, AnyObject>::from_slices(&[key], &[&*format as &AnyObject]);

		// SAFETY: `track` is live, and the settings name only a pixel format.
		let output = unsafe { AVAssetReaderTrackOutput::assetReaderTrackOutputWithTrack_outputSettings(&track, Some(&settings)) };
		// Frames are read once and converted right away, so AVFoundation may hand over its own buffers.
		// SAFETY: `output` is live and not yet reading.
		unsafe { output.setAlwaysCopiesSampleData(false) };

		// SAFETY: `asset` is live.
		let reader = unsafe { AVAssetReader::assetReaderWithAsset_error(&asset) }
			.map_err(|error| VideoError::Unreadable(error.localizedDescription().to_string()))?;
		// SAFETY: `reader` and `output` are live.
		if !unsafe { reader.canAddOutput(&output) } {
			return Err(VideoError::UnsupportedCodec(four_character_code(codec.to_be_bytes())));
		}
		// SAFETY: `reader` accepts `output`, as checked above.
		unsafe { reader.addOutput(&output) };
		// SAFETY: `reader` is live and has its output.
		if !unsafe { reader.startReading() } {
			return Err(reader_error(&reader, codec));
		}

		Ok(Self { reader, output, info })
	}

	pub(super) fn info(&self) -> VideoInfo {
		self.info
	}

	/// Advances past the next decoded sample without locking or copying its pixel buffer.
	pub(super) fn skip_frame(&mut self) -> Result<bool, VideoError> {
		// SAFETY: The output is live and its reader is reading.
		let Some(_sample) = (unsafe { self.output.copyNextSampleBuffer() }) else {
			// SAFETY: The reader is live.
			return match unsafe { self.reader.status() } {
				AVAssetReaderStatus::Failed => Err(reader_error(&self.reader, 0)),
				_ => Ok(false),
			};
		};
		Ok(true)
	}

	/// Decodes the next frame directly into `dst` (row stride `dst_stride` bytes) as raw BGRA8, avoiding per-pixel CPU
	/// swizzling when the caller can swizzle on the GPU or during preparation.
	pub(super) fn read_frame_into(&mut self, dst: &mut [u8], dst_stride: usize) -> Result<Option<FramePixels>, VideoError> {
		// SAFETY: The output is live and its reader is reading.
		let Some(sample) = (unsafe { self.output.copyNextSampleBuffer() }) else {
			// SAFETY: The reader is live.
			return match unsafe { self.reader.status() } {
				AVAssetReaderStatus::Failed => Err(reader_error(&self.reader, 0)),
				_ => Ok(None),
			};
		};
		// SAFETY: `sample` is a live sample buffer.
		let pixels = unsafe { sample.image_buffer() }.ok_or_else(|| VideoError::Unreadable("a frame carried no image".into()))?;

		// SAFETY: `pixels` is a live pixel buffer; every lock below is matched by an unlock.
		if unsafe { CVPixelBufferLockBaseAddress(&pixels, CVPixelBufferLockFlags::ReadOnly) } != kCVReturnSuccess {
			return Err(VideoError::Unreadable("a frame's pixels couldn't be locked".into()));
		}
		let (width, height) = (CVPixelBufferGetWidth(&pixels), CVPixelBufferGetHeight(&pixels));
		let stride = CVPixelBufferGetBytesPerRow(&pixels);
		let base = CVPixelBufferGetBaseAddress(&pixels).cast::<u8>().cast_const();
		let format = CVPixelBufferGetPixelFormatType(&pixels);

		let copied = (|| -> Result<(), VideoError> {
			if format != kCVPixelFormatType_32BGRA {
				return Err(VideoError::Unreadable("a frame arrived in another pixel format than BGRA".into()));
			}
			if width == 0 || height == 0 {
				return Err(VideoError::Unreadable("a frame has zero width or height".into()));
			}
			if base.is_null() {
				return Err(VideoError::Unreadable("a frame's pixel buffer has a null base address".into()));
			}
			if (u32::try_from(width).ok(), u32::try_from(height).ok())
				!= (Some(self.info.extent.width()), Some(self.info.extent.height()))
			{
				return Err(VideoError::Unreadable(format!(
					"a frame is {width}×{height} pixels, not the track's {}×{}",
					self.info.extent.width(),
					self.info.extent.height()
				)));
			}
			let row_bytes = width
				.checked_mul(4)
				.ok_or_else(|| VideoError::Unreadable("a frame's row size overflows".into()))?;
			if stride < row_bytes {
				return Err(VideoError::Unreadable("a frame's row stride is smaller than its width".into()));
			}
			let src_len = stride
				.checked_mul(height)
				.ok_or_else(|| VideoError::Unreadable("a frame's buffer size overflows".into()))?;
			let dst_needed = height
				.saturating_sub(1)
				.checked_mul(dst_stride)
				.and_then(|offset| offset.checked_add(row_bytes))
				.ok_or_else(|| VideoError::Unreadable("destination stride overflows".into()))?;
			if dst_stride < row_bytes || dst.len() < dst_needed {
				return Err(VideoError::Unreadable("destination buffer is too small for the frame".into()));
			}
			// SAFETY: The buffer is locked, `base` is non-null, `stride >= row_bytes`, and `src_len == stride * height`
			// fits in `usize`, so `base` points at `src_len` readable bytes until unlock.
			let bytes = unsafe { std::slice::from_raw_parts(base, src_len) };
			copy_strided_rows(bytes, stride, dst, dst_stride, row_bytes, height, false);
			Ok(())
		})();
		// SAFETY: The buffer was locked above with the same flags.
		unsafe { CVPixelBufferUnlockBaseAddress(&pixels, CVPixelBufferLockFlags::ReadOnly) };
		copied?;
		Ok(Some(FramePixels::Bgra8))
	}

	/// Decodes the next frame into `rgba8`, or returns `false` at the end of the track.
	pub(super) fn read_frame(&mut self, rgba8: &mut Vec<u8>) -> Result<bool, VideoError> {
		let row_bytes = (self.info.extent.width() as usize)
			.checked_mul(4)
			.ok_or_else(|| VideoError::Unreadable("frame dimensions overflow buffer size".into()))?;
		let byte_len = row_bytes
			.checked_mul(self.info.extent.height() as usize)
			.ok_or_else(|| VideoError::Unreadable("frame dimensions overflow buffer size".into()))?;
		let previous_len = rgba8.len();
		if previous_len < byte_len {
			rgba8
				.try_reserve(byte_len - previous_len)
				.map_err(|_| VideoError::Unreadable("not enough memory for decoded frame".into()))?;
			rgba8.resize(byte_len, 0);
		}
		let Some(format) = self.read_frame_into(&mut rgba8[..byte_len], row_bytes)? else {
			rgba8.truncate(previous_len);
			return Ok(false);
		};
		rgba8.truncate(byte_len);
		if format == FramePixels::Bgra8 {
			for texel in rgba8.as_chunks_mut::<4>().0 {
				texel.swap(0, 2);
			}
		}
		Ok(true)
	}
}

/// Turns a failed reader into the error that best explains it.
fn reader_error(reader: &AVAssetReader, codec: u32) -> VideoError {
	// SAFETY: The reader is live.
	let reason = unsafe { reader.error() }.map(|error| error.localizedDescription().to_string());
	match reason {
		Some(reason) if codec == 0 => VideoError::Unreadable(reason),
		Some(_) | None => VideoError::UnsupportedCodec(four_character_code(codec.to_be_bytes())),
	}
}

/// The `TestCodec` enum names the codecs tests write their video fixtures in.
#[cfg(test)]
#[derive(Clone, Copy)]
pub(crate) enum TestCodec {
	/// Keeps alpha.
	ProRes4444,
	/// Drops alpha.
	H264,
}

/// Writes a QuickTime clip of solid-color `frames`, each `width × height` straight-alpha RGBA8, at `frames_per_second`,
/// and returns its file bytes. Tests generate fixtures with it instead of keeping video files in the repository.
#[cfg(test)]
pub(crate) fn write_test_video(codec: TestCodec, width: u32, height: u32, frames_per_second: i32, frames: &[[u8; 4]]) -> Vec<u8> {
	use objc2_av_foundation::{
		AVAssetWriter, AVAssetWriterInput, AVAssetWriterInputPixelBufferAdaptor, AVFileTypeQuickTimeMovie,
		AVVideoCodecKey, AVVideoCodecTypeAppleProRes4444, AVVideoCodecTypeH264, AVVideoColorPrimariesKey,
		AVVideoColorPrimaries_ITU_R_709_2, AVVideoColorPropertiesKey, AVVideoHeightKey, AVVideoTransferFunctionKey,
		AVVideoTransferFunction_ITU_R_709_2, AVVideoWidthKey, AVVideoYCbCrMatrixKey, AVVideoYCbCrMatrix_ITU_R_709_2,
	};
	use objc2_core_foundation::CFRetained;
	use objc2_core_media::CMTime;
	use objc2_core_video::{CVPixelBuffer, CVPixelBufferCreate};

	let path = std::env::temp_dir().join(format!(
		"byte-engine-test-video-{}-{:?}.mov",
		std::process::id(),
		std::thread::current().id()
	));
	let _ = std::fs::remove_file(&path);

	// Each `unsafe` call below passes live, correctly typed objects; the constants are defined for the life of the
	// process.
	let url = NSURL::fileURLWithPath(&NSString::from_str(path.to_str().unwrap()));
	// SAFETY: The constant is defined for the life of the process.
	let file_type = unsafe { AVFileTypeQuickTimeMovie }.unwrap();
	// SAFETY: `url` names a file that doesn't exist yet.
	let writer = unsafe { AVAssetWriter::assetWriterWithURL_fileType_error(&url, file_type) }.unwrap();
	let codec = match codec {
		// SAFETY: The constant is defined for the life of the process.
		TestCodec::ProRes4444 => unsafe { AVVideoCodecTypeAppleProRes4444 },
		// SAFETY: The constant is defined for the life of the process.
		TestCodec::H264 => unsafe { AVVideoCodecTypeH264 },
	}
	.unwrap();
	// SAFETY: The constants are defined for the life of the process.
	let keys = unsafe {
		[
			AVVideoColorPrimariesKey,
			AVVideoTransferFunctionKey,
			AVVideoYCbCrMatrixKey,
			AVVideoColorPrimaries_ITU_R_709_2,
			AVVideoTransferFunction_ITU_R_709_2,
			AVVideoYCbCrMatrix_ITU_R_709_2,
			AVVideoCodecKey,
			AVVideoWidthKey,
			AVVideoHeightKey,
			AVVideoColorPropertiesKey,
			AVMediaTypeVideo,
		]
	}
	.map(Option::unwrap);
	let [primaries_key, transfer_key, matrix_key, primaries, transfer, matrix, codec_key, width_key, height_key, color_key, video] =
		keys;
	let (width_number, height_number) = (NSNumber::new_u32(width), NSNumber::new_u32(height));
	// Rec. 709 shares sRGB's primaries, so tagging the clip keeps saturated colors where the test wrote them.
	let color = NSDictionary::<NSString, AnyObject>::from_slices(
		&[primaries_key, transfer_key, matrix_key],
		&[&**primaries as &AnyObject, &**transfer as &AnyObject, &**matrix as &AnyObject],
	);
	let settings = NSDictionary::<NSString, AnyObject>::from_slices(
		&[codec_key, width_key, height_key, color_key],
		&[&**codec as &AnyObject, &*width_number as &AnyObject, &*height_number as &AnyObject, &*color as &AnyObject],
	);
	// SAFETY: The settings name a codec, a size, and color properties AVFoundation accepts.
	let input = unsafe { AVAssetWriterInput::assetWriterInputWithMediaType_outputSettings(video, Some(&settings)) };
	// SAFETY: `input` is live and not yet added to a writer.
	let adaptor = unsafe {
		AVAssetWriterInputPixelBufferAdaptor::assetWriterInputPixelBufferAdaptorWithAssetWriterInput_sourcePixelBufferAttributes(&input, None)
	};
	// SAFETY: `writer` hasn't started.
	unsafe { writer.addInput(&input) };
	// SAFETY: `writer` has its input.
	assert!(unsafe { writer.startWriting() });
	let time = |frame: i64| {
		// SAFETY: A positive timescale makes a valid time.
		unsafe { CMTime::new(frame, frames_per_second) }
	};
	// SAFETY: `writer` is writing.
	unsafe { writer.startSessionAtSourceTime(time(0)) };

	for (index, color) in frames.iter().enumerate() {
		let mut pixels: *mut CVPixelBuffer = std::ptr::null_mut();
		// SAFETY: `pixels` receives the created buffer.
		let created = unsafe {
			CVPixelBufferCreate(None, width as usize, height as usize, kCVPixelFormatType_32BGRA, None, std::ptr::NonNull::from(&mut pixels))
		};
		assert_eq!(created, kCVReturnSuccess);
		// SAFETY: A created buffer comes with one retain, which `CFRetained` takes over.
		let pixels = unsafe { CFRetained::from_raw(std::ptr::NonNull::new(pixels).unwrap()) };
		// SAFETY: `pixels` is live; the lock is matched by the unlock below.
		unsafe { CVPixelBufferLockBaseAddress(&pixels, CVPixelBufferLockFlags(0)) };
		let stride = CVPixelBufferGetBytesPerRow(&pixels);
		let base = CVPixelBufferGetBaseAddress(&pixels).cast::<u8>();
		// SAFETY: The buffer is locked, so its base address points at `bytes_per_row × height` writable bytes until the
		// unlock below.
		let bytes = unsafe { std::slice::from_raw_parts_mut(base, stride * height as usize) };
		for row in bytes.chunks_exact_mut(stride) {
			for texel in row[..width as usize * 4].as_chunks_mut::<4>().0 {
				*texel = [color[2], color[1], color[0], color[3]];
			}
		}
		// SAFETY: The buffer was locked above with the same flags.
		unsafe { CVPixelBufferUnlockBaseAddress(&pixels, CVPixelBufferLockFlags(0)) };
		// SAFETY: `input` is live.
		while !unsafe { input.isReadyForMoreMediaData() } {
			std::thread::yield_now();
		}
		// SAFETY: `pixels` is a live, unlocked buffer and `input` is ready for it.
		assert!(unsafe { adaptor.appendPixelBuffer_withPresentationTime(&pixels, time(index as i64)) });
	}
	// SAFETY: `input` is live.
	unsafe { input.markAsFinished() };
	// SAFETY: `writer` is writing, and its input is finished.
	#[expect(deprecated, reason = "The completion-handler form needs a run loop that tests don't have.")]
	let finished = unsafe { writer.finishWriting() };
	assert!(finished, "the test clip should finish writing");

	let bytes = std::fs::read(&path).unwrap();
	let _ = std::fs::remove_file(&path);
	bytes
}
