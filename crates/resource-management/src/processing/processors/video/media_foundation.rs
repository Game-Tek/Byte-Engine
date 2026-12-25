//! Video decoding through Media Foundation.
//!
//! A source reader pulls the first video stream through the platform's decoder and its video processor, which convert
//! frames to 32-bit RGB. Hardware transforms are enabled, so decoders backed by the GPU's video engine (DXVA) are used
//! where the codec allows. Media Foundation keeps no alpha, so every frame is opaque.

use std::path::Path;

use windows::{
	Win32::{
		Media::MediaFoundation::{
			IMFAttributes, IMFSourceReader, MF_MT_DEFAULT_STRIDE, MF_MT_FRAME_RATE, MF_MT_FRAME_SIZE, MF_MT_MAJOR_TYPE,
			MF_MT_SUBTYPE, MF_READWRITE_ENABLE_HARDWARE_TRANSFORMS, MF_SOURCE_READER_ALL_STREAMS,
			MF_SOURCE_READER_ENABLE_ADVANCED_VIDEO_PROCESSING, MF_SOURCE_READER_FIRST_VIDEO_STREAM,
			MF_SOURCE_READERF_ENDOFSTREAM, MF_VERSION, MFCreateAttributes, MFCreateMediaType, MFCreateSourceReaderFromURL,
			MFMediaType_Video, MFSTARTUP_NOSOCKET, MFShutdown, MFStartup, MFVideoFormat_RGB32,
		},
		System::Com::{COINIT_MULTITHREADED, CoInitializeEx, CoUninitialize},
	},
	core::HSTRING,
};

use utils::Extent;

use super::{FramePixels, VideoError, VideoInfo, copy_strided_rows, four_character_code, quicktime::MAX_VIDEO_DIMENSION};

/// The first video stream, as the source reader's stream index parameters take it.
const VIDEO_STREAM: u32 = MF_SOURCE_READER_FIRST_VIDEO_STREAM.0 as u32;

/// The `Reader` struct holds the source reader that decodes one stream, and the library state it needs, so frames are
/// read on demand.
pub(super) struct Reader {
	// Declared first so it's released before Media Foundation and COM shut down.
	reader: IMFSourceReader,
	info: VideoInfo,
	/// The distance between rows in a decoded frame, in bytes; negative when rows run bottom-up.
	stride: i32,
	_runtime: Runtime,
}

impl Reader {
	/// Opens the first video stream of the file at `path`, asking for 32-bit RGB frames.
	pub(super) fn open(path: &Path) -> Result<Self, VideoError> {
		let runtime = Runtime::start()?;
		let failed = |error: windows::core::Error| VideoError::Unreadable(error.message());
		// SAFETY: Every call passes live COM objects and valid pointers to locals, after Media Foundation started.
		unsafe {
			let mut attributes: Option<IMFAttributes> = None;
			MFCreateAttributes(&mut attributes, 2).map_err(failed)?;
			let attributes = attributes.ok_or_else(|| VideoError::Unreadable("no attribute store".into()))?;
			attributes.SetUINT32(&MF_READWRITE_ENABLE_HARDWARE_TRANSFORMS, 1).map_err(failed)?;
			// The advanced processor converts any decoded format, such as NV12, to RGB, on the GPU when it can.
			attributes.SetUINT32(&MF_SOURCE_READER_ENABLE_ADVANCED_VIDEO_PROCESSING, 1).map_err(failed)?;

			let reader = MFCreateSourceReaderFromURL(&HSTRING::from(path.as_os_str()), &attributes).map_err(failed)?;
			reader.SetStreamSelection(MF_SOURCE_READER_ALL_STREAMS.0 as u32, false).map_err(failed)?;
			reader
				.SetStreamSelection(VIDEO_STREAM, true)
				.map_err(|_| VideoError::NoVideoTrack)?;

			let codec = reader
				.GetNativeMediaType(VIDEO_STREAM, 0)
				.and_then(|native| native.GetGUID(&MF_MT_SUBTYPE))
				.map(|subtype| subtype.data1)
				.map_err(|_| VideoError::NoVideoTrack)?;

			let output = MFCreateMediaType().map_err(failed)?;
			output.SetGUID(&MF_MT_MAJOR_TYPE, &MFMediaType_Video).map_err(failed)?;
			output.SetGUID(&MF_MT_SUBTYPE, &MFVideoFormat_RGB32).map_err(failed)?;
			// The reader refuses an output it can't reach, which means no decoder for the codec is installed.
			reader
				.SetCurrentMediaType(VIDEO_STREAM, None, &output)
				.map_err(|_| VideoError::UnsupportedCodec(four_character_code(codec.to_le_bytes())))?;

			let current = reader.GetCurrentMediaType(VIDEO_STREAM).map_err(failed)?;
			let size = current.GetUINT64(&MF_MT_FRAME_SIZE).map_err(failed)?;
			let (width, height) = ((size >> 32) as u32, size as u32);
			if width == 0 || height == 0 || width > MAX_VIDEO_DIMENSION || height > MAX_VIDEO_DIMENSION {
				return Err(VideoError::Unreadable(format!(
					"a video stream has invalid dimensions {width}×{height}"
				)));
			}
			let frames_per_second = current
				.GetUINT64(&MF_MT_FRAME_RATE)
				.ok()
				.and_then(|rate| {
					let (numerator, denominator) = ((rate >> 32) as u32, rate as u32);
					(numerator > 0 && denominator > 0).then(|| f64::from(numerator) / f64::from(denominator))
				})
				.unwrap_or(30.0);
			let default_stride = i32::try_from(width)
				.ok()
				.and_then(|width| width.checked_mul(4))
				.ok_or_else(|| VideoError::Unreadable("video stream stride overflows".into()))?;
			let stride = current
				.GetUINT32(&MF_MT_DEFAULT_STRIDE)
				.map_or(default_stride, |stride| stride as i32);

			Ok(Self {
				reader,
				info: VideoInfo {
					extent: Extent::rectangle(width, height),
					frames_per_second,
				},
				stride,
				_runtime: runtime,
			})
		}
	}

	pub(super) fn info(&self) -> VideoInfo {
		self.info
	}

	/// Advances past the next sample without locking or copying its pixel buffer.
	pub(super) fn skip_frame(&mut self) -> Result<bool, VideoError> {
		let failed = |error: windows::core::Error| VideoError::Unreadable(error.message());
		// SAFETY: The reader is live.
		unsafe {
			loop {
				let mut flags = 0u32;
				let mut sample = None;
				self.reader
					.ReadSample(VIDEO_STREAM, 0, None, Some(&mut flags), None, Some(&mut sample))
					.map_err(failed)?;
				if flags & MF_SOURCE_READERF_ENDOFSTREAM.0 as u32 != 0 {
					return Ok(false);
				}
				if sample.is_some() {
					return Ok(true);
				}
			}
		}
	}

	/// Decodes the next frame directly into `dst` (row stride `dst_stride` bytes) as top-down BGRX8.
	pub(super) fn read_frame_into(&mut self, dst: &mut [u8], dst_stride: usize) -> Result<Option<FramePixels>, VideoError> {
		let failed = |error: windows::core::Error| VideoError::Unreadable(error.message());
		let (width, height) = (self.info.extent.width() as usize, self.info.extent.height() as usize);
		if width == 0 || height == 0 {
			return Err(VideoError::Unreadable("a frame has zero width or height".into()));
		}
		let row_bytes = width
			.checked_mul(4)
			.ok_or_else(|| VideoError::Unreadable("a frame's row size overflows".into()))?;
		let row_size = self.stride.unsigned_abs() as usize;
		if row_size < row_bytes {
			return Err(VideoError::Unreadable("a frame's row stride is smaller than its width".into()));
		}
		let src_len = row_size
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
		// SAFETY: The reader is live; the buffer stays locked while it's read, `data` is checked non-null, and every
		// row read stays within the locked length, which is checked against `src_len == row_size * height` first.
		unsafe {
			let sample = loop {
				let mut flags = 0u32;
				let mut sample = None;
				self.reader
					.ReadSample(VIDEO_STREAM, 0, None, Some(&mut flags), None, Some(&mut sample))
					.map_err(failed)?;
				if flags & MF_SOURCE_READERF_ENDOFSTREAM.0 as u32 != 0 {
					return Ok(None);
				}
				if let Some(sample) = sample {
					break sample;
				}
			};

			let buffer = sample.ConvertToContiguousBuffer().map_err(failed)?;
			let mut data = std::ptr::null_mut();
			let mut length = 0u32;
			buffer.Lock(&mut data, None, Some(&mut length)).map_err(failed)?;
			if data.is_null() || (length as usize) < src_len {
				let _ = buffer.Unlock();
				return Err(VideoError::Unreadable("a decoded frame is smaller than its size says".into()));
			}
			let bytes = std::slice::from_raw_parts(data, src_len);
			copy_strided_rows(bytes, row_size, dst, dst_stride, row_bytes, height, self.stride < 0);
			buffer.Unlock().map_err(failed)?;
			Ok(Some(FramePixels::Bgrx8))
		}
	}

	/// Decodes the next frame into `rgba8`, or returns `false` at the end of the stream.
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
		let Some(_) = self.read_frame_into(&mut rgba8[..byte_len], row_bytes)? else {
			rgba8.truncate(previous_len);
			return Ok(false);
		};
		rgba8.truncate(byte_len);
		for texel in rgba8.as_chunks_mut::<4>().0 {
			texel.swap(0, 2);
			texel[3] = 255;
		}
		Ok(true)
	}
}

/// The `Runtime` struct keeps COM and Media Foundation started while a reader uses them, and stops them after.
struct Runtime {
	/// Whether this thread's COM initialization is this runtime's to undo.
	uninitialize_com: bool,
}

impl Runtime {
	fn start() -> Result<Self, VideoError> {
		// SAFETY: Initialization is balanced by `Drop`. A thread that already chose another COM model keeps it, which
		// Media Foundation accepts, and isn't uninitialized here.
		unsafe {
			let uninitialize_com = CoInitializeEx(None, COINIT_MULTITHREADED).is_ok();
			if let Err(error) = MFStartup(MF_VERSION, MFSTARTUP_NOSOCKET) {
				if uninitialize_com {
					CoUninitialize();
				}
				return Err(VideoError::Unreadable(format!("Media Foundation didn't start: {}", error.message())));
			}
			Ok(Self { uninitialize_com })
		}
	}
}

impl Drop for Runtime {
	fn drop(&mut self) {
		// SAFETY: Media Foundation started in `start`, and COM is only uninitialized when `start` initialized it.
		unsafe {
			let _ = MFShutdown();
			if self.uninitialize_com {
				CoUninitialize();
			}
		}
	}
}
