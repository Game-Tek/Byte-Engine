//! Reads the sample table of a QuickTime (`.mov`) or MPEG-4 (`.mp4`) file's first video track.
//!
//! Both containers share the ISO base media file format: nested boxes, each a size, a four-character type, and a body.
//! A track's sample table says where each frame's bytes sit in the file and how long each frame lasts. Codecs that
//! store each frame as a whole image, such as PNG, need nothing else to decode, so [`super::VideoReader`] reads them
//! without a platform framework. This module only locates samples; it never decodes them.

use std::ops::Range;

use utils::Extent;

use super::VideoError;

/// Maximum width or height accepted for a video track.
pub(super) const MAX_VIDEO_DIMENSION: u32 = 16_384;
/// Maximum number of samples accepted in a single video track sample table.
const MAX_SAMPLE_COUNT: usize = 1 << 20;

/// The `Track` struct locates every frame of a video track in its file, so a reader can decode frames one at a time.
#[derive(Debug, Clone, PartialEq)]
pub(super) struct Track {
	/// The sample description's format, such as `png ` or `avc1`.
	pub codec: [u8; 4],
	/// The width and height the sample description gives every frame.
	pub extent: Extent,
	/// The track's nominal frame rate: its time scale over its first sample duration.
	pub frames_per_second: f64,
	/// The byte range of each sample in the file, in decoding order.
	pub samples: Vec<Range<usize>>,
}

/// Returns the sample table of the first video track in `file`.
///
/// Fails with [`VideoError::NoVideoTrack`] when no track has a video handler, and with [`VideoError::Unreadable`] when
/// the boxes are cut short or point outside the file.
pub(super) fn video_track(file: &[u8]) -> Result<Track, VideoError> {
	let movie = child(file, *b"moov")?.ok_or(VideoError::NoVideoTrack)?;
	for track in children(movie).filter_map(|entry| entry.ok()).filter(|(kind, _)| kind == b"trak").map(|(_, body)| body) {
		let Some(media) = child(track, *b"mdia")? else { continue };
		let Some(handler) = child(media, *b"hdlr")? else { continue };
		// A handler is version and flags, a predefined field, then the handler type.
		if bytes(handler, 8..12)? != b"vide" {
			continue;
		}
		return read_track(file, media);
	}
	Err(VideoError::NoVideoTrack)
}

/// Reads the sample table of a video track's media box.
fn read_track(file: &[u8], media: &[u8]) -> Result<Track, VideoError> {
	let header = child(media, *b"mdhd")?.ok_or_else(|| damaged("a track has no media header"))?;
	// Version 1 widens the creation and modification times to 64 bits, which moves the time scale.
	let time_scale = if bytes(header, 0..1)?[0] == 1 { be32(header, 20)? } else { be32(header, 12)? };

	let table = child(media, *b"minf")?
		.and_then(|information| child(information, *b"stbl").transpose())
		.transpose()?
		.ok_or_else(|| damaged("a track has no sample table"))?;

	// The first sample description: version and flags, entry count, then the entry's size and format. A visual entry
	// holds its width and height 32 bytes into the entry.
	let description = child(table, *b"stsd")?.ok_or_else(|| damaged("a track has no sample description"))?;
	let entry = description.get(8..).ok_or_else(|| damaged("the sample description is cut short"))?;
	let codec: [u8; 4] = bytes(entry, 4..8)?.try_into().expect("The range is four bytes long.");
	let width = u32::from(be16(entry, 32)?);
	let height = u32::from(be16(entry, 34)?);
	if width == 0 || height == 0 {
		return Err(damaged("a track has zero width or height"));
	}
	if width > MAX_VIDEO_DIMENSION || height > MAX_VIDEO_DIMENSION {
		return Err(damaged(&format!(
			"a track's {width}×{height} extent exceeds the {MAX_VIDEO_DIMENSION}×{MAX_VIDEO_DIMENSION} limit"
		)));
	}
	let extent = Extent::rectangle(width, height);

	let durations = child(table, *b"stts")?.ok_or_else(|| damaged("a track has no sample durations"))?;
	let first_duration = if be32(durations, 4)? > 0 { be32(durations, 12)? } else { 0 };
	let frames_per_second = if time_scale > 0 && first_duration > 0 {
		f64::from(time_scale) / f64::from(first_duration)
	} else {
		30.0
	};

	let samples = sample_ranges(table, file.len())?;

	Ok(Track {
		codec,
		extent,
		frames_per_second,
		samples,
	})
}

/// Returns the byte range of every sample, from the sample sizes, the chunk offsets, and the samples of each chunk.
fn sample_ranges(table: &[u8], file_len: usize) -> Result<Vec<Range<usize>>, VideoError> {
	let sizes = child(table, *b"stsz")?.ok_or_else(|| damaged("a track has no sample sizes"))?;
	// Sample sizes: version and flags, one size shared by every sample or 0, the sample count, then each size when
	// none is shared.
	let shared_size = be32(sizes, 4)?;
	let sample_count = be32(sizes, 8)? as usize;
	if sample_count > MAX_SAMPLE_COUNT {
		return Err(damaged(&format!(
			"the sample count ({sample_count}) exceeds the {MAX_SAMPLE_COUNT} limit"
		)));
	}
	if shared_size == 0 {
		let required_sizes_bytes = sample_count
			.checked_mul(4)
			.and_then(|bytes| bytes.checked_add(12))
			.ok_or_else(|| damaged("the sample size table overflows"))?;
		if sizes.len() < required_sizes_bytes {
			return Err(damaged("the sample size table is cut short"));
		}
	}
	let size = |sample: usize| -> Result<usize, VideoError> {
		Ok(if shared_size != 0 {
			shared_size as usize
		} else {
			let offset = sample
				.checked_mul(4)
				.and_then(|bytes| bytes.checked_add(12))
				.ok_or_else(|| damaged("a sample size offset overflows"))?;
			be32(sizes, offset)? as usize
		})
	};

	// Chunk offsets are 32 bits wide, or 64 bits in large files.
	let (offsets, wide) = match child(table, *b"stco")? {
		Some(offsets) => (offsets, false),
		None => (child(table, *b"co64")?.ok_or_else(|| damaged("a track has no chunk offsets"))?, true),
	};
	let chunk_count = be32(offsets, 4)? as usize;
	let offset_entry_size = if wide { 8 } else { 4 };
	let required_offsets_bytes = chunk_count
		.checked_mul(offset_entry_size)
		.and_then(|bytes| bytes.checked_add(8))
		.ok_or_else(|| damaged("the chunk offset table overflows"))?;
	if offsets.len() < required_offsets_bytes {
		return Err(damaged("the chunk offset table is cut short"));
	}
	let chunk_offset = |chunk: usize| -> Result<usize, VideoError> {
		let entry = chunk
			.checked_mul(offset_entry_size)
			.and_then(|bytes| bytes.checked_add(8))
			.ok_or_else(|| damaged("a chunk offset index overflows"))?;
		if wide {
			usize::try_from(be64(offsets, entry)?).map_err(|_| damaged("a 64-bit chunk offset exceeds platform limits"))
		} else {
			Ok(be32(offsets, entry)? as usize)
		}
	};

	// Each sample-to-chunk entry gives the first chunk, counted from 1, from which chunks hold its sample count.
	let runs = child(table, *b"stsc")?.ok_or_else(|| damaged("a track has no sample-to-chunk table"))?;
	let run_count = be32(runs, 4)? as usize;
	let required_runs_bytes = run_count
		.checked_mul(12)
		.and_then(|bytes| bytes.checked_add(8))
		.ok_or_else(|| damaged("the sample-to-chunk table overflows"))?;
	if runs.len() < required_runs_bytes {
		return Err(damaged("the sample-to-chunk table is cut short"));
	}
	let run = |index: usize| -> Result<(usize, usize), VideoError> {
		let entry = index
			.checked_mul(12)
			.and_then(|bytes| bytes.checked_add(8))
			.ok_or_else(|| damaged("a sample-to-chunk index overflows"))?;
		Ok((be32(runs, entry)? as usize, be32(runs, entry + 4)? as usize))
	};

	let mut samples = Vec::new();
	samples
		.try_reserve(sample_count.min(4_096))
		.map_err(|_| damaged("not enough memory for sample table"))?;
	let mut run_index = 0;
	for chunk in 0..chunk_count {
		if samples.len() == sample_count {
			break;
		}
		// Move to the last run that starts at or before this chunk.
		while run_index + 1 < run_count && run(run_index + 1)?.0 <= chunk + 1 {
			run_index += 1;
		}
		let per_chunk = if run_count > 0 { run(run_index)?.1 } else { 0 };
		let mut offset = chunk_offset(chunk)?;
		for _ in 0..per_chunk {
			if samples.len() == sample_count {
				break;
			}
			let length = size(samples.len())?;
			let end = offset.checked_add(length).ok_or_else(|| damaged("a sample's size overflows"))?;
			if end > file_len {
				return Err(damaged(&format!("a sample ends at byte {end}, past the file's end")));
			}
			samples.push(offset..end);
			offset = end;
		}
	}
	if samples.len() != sample_count {
		return Err(damaged(&format!("the chunks hold {} of {sample_count} samples", samples.len())));
	}
	Ok(samples)
}

/// Iterates the boxes laid back to back in `data`, yielding each one's type and body.
fn children(data: &[u8]) -> impl Iterator<Item = Result<([u8; 4], &[u8]), VideoError>> {
	let mut offset = 0;
	std::iter::from_fn(move || {
		if offset + 8 > data.len() {
			return None;
		}
		let parsed = (|| {
			let size = be32(data, offset)? as usize;
			let kind: [u8; 4] = bytes(data, offset + 4..offset + 8)?.try_into().expect("The range is four bytes long.");
			// A size of 1 means a 64-bit size follows the type; 0 means the box runs to the end of its parent.
			let (header, size) = match size {
				1 => (16, be64(data, offset + 8)? as usize),
				0 => (8, data.len() - offset),
				size => (8, size),
			};
			let end = offset.checked_add(size).filter(|&end| end <= data.len() && size >= header);
			let end = end.ok_or_else(|| damaged(&format!("the `{}` box runs past its parent", String::from_utf8_lossy(&kind))))?;
			Ok((kind, offset + header, end))
		})();
		match parsed {
			Ok((kind, body, end)) => {
				offset = end;
				Some(Ok((kind, &data[body..end])))
			}
			Err(error) => {
				// A damaged box ends the walk; nothing after it can be located.
				offset = data.len();
				Some(Err(error))
			}
		}
	})
}

/// Returns the body of the first box of type `kind` in `data`.
fn child(data: &[u8], kind: [u8; 4]) -> Result<Option<&[u8]>, VideoError> {
	for entry in children(data) {
		let (found, body) = entry?;
		if found == kind {
			return Ok(Some(body));
		}
	}
	Ok(None)
}

fn bytes(data: &[u8], range: Range<usize>) -> Result<&[u8], VideoError> {
	data.get(range).ok_or_else(|| damaged("a box is cut short"))
}

fn be16(data: &[u8], at: usize) -> Result<u16, VideoError> {
	Ok(u16::from_be_bytes(bytes(data, at..at + 2)?.try_into().expect("The range is two bytes long.")))
}

fn be32(data: &[u8], at: usize) -> Result<u32, VideoError> {
	Ok(u32::from_be_bytes(bytes(data, at..at + 4)?.try_into().expect("The range is four bytes long.")))
}

fn be64(data: &[u8], at: usize) -> Result<u64, VideoError> {
	Ok(u64::from_be_bytes(bytes(data, at..at + 8)?.try_into().expect("The range is eight bytes long.")))
}

fn damaged(reason: &str) -> VideoError {
	VideoError::Unreadable(format!("its sample table is damaged: {reason}"))
}

/// Writes a minimal QuickTime file whose one video track holds `frames`, each sample a whole encoded image, so tests
/// generate their clips instead of committing them.
#[cfg(test)]
pub(crate) fn write_test_movie(codec: [u8; 4], width: u16, height: u16, frames_per_second: u32, frames: &[Vec<u8>]) -> Vec<u8> {
	fn boxed(kind: &[u8; 4], body: &[u8]) -> Vec<u8> {
		let mut out = ((body.len() + 8) as u32).to_be_bytes().to_vec();
		out.extend_from_slice(kind);
		out.extend_from_slice(body);
		out
	}
	fn full(kind: &[u8; 4], body: &[u8]) -> Vec<u8> {
		boxed(kind, &[&[0u8; 4][..], body].concat())
	}
	let words = |values: &[u32]| values.iter().flat_map(|value| value.to_be_bytes()).collect::<Vec<u8>>();

	let mut file = boxed(b"ftyp", b"qt  \0\0\x02\0qt  ");
	// The media data box comes first, so sample offsets are known before the movie box is written.
	let mut offset = file.len() + 8;
	let mut offsets = Vec::new();
	for frame in frames {
		offsets.push(offset as u32);
		offset += frame.len();
	}
	file.extend(boxed(b"mdat", &frames.concat()));

	let time_scale = frames_per_second * 100;
	let mut entry = vec![0u8; 6];
	entry.extend_from_slice(&1u16.to_be_bytes()); // Data reference index.
	entry.extend_from_slice(&[0u8; 16]); // Version, revision, vendor, temporal and spatial quality.
	entry.extend_from_slice(&width.to_be_bytes());
	entry.extend_from_slice(&height.to_be_bytes());
	entry.extend_from_slice(&[0u8; 50]); // Resolution, data size, frame count, compressor name, depth, color table.
	let mut description = words(&[1]);
	description.extend(boxed(&codec, &entry));

	let mut sizes = words(&[0, frames.len() as u32]);
	sizes.extend(words(&frames.iter().map(|frame| frame.len() as u32).collect::<Vec<_>>()));
	let table = [
		full(b"stsd", &description),
		full(b"stts", &words(&[1, frames.len() as u32, 100])),
		full(b"stsc", &words(&[1, 1, 1, 1])),
		full(b"stsz", &sizes),
		full(b"stco", &[words(&[offsets.len() as u32]), words(&offsets)].concat()),
	]
	.concat();
	let mut handler = words(&[0]);
	handler.extend_from_slice(b"vide");
	handler.extend_from_slice(&[0u8; 13]);
	let media = [
		full(b"mdhd", &words(&[0, 0, time_scale, frames.len() as u32 * 100, 0])),
		full(b"hdlr", &handler),
		boxed(b"minf", &boxed(b"stbl", &table)),
	]
	.concat();
	file.extend(boxed(b"moov", &boxed(b"trak", &boxed(b"mdia", &media))));
	file
}

#[cfg(test)]
mod tests {
	use super::*;

	#[test]
	fn a_movie_locates_every_sample_of_its_video_track() {
		let frames = [vec![1u8; 5], vec![2u8; 9], vec![3u8; 2]];
		let file = write_test_movie(*b"png ", 64, 32, 24, &frames);
		let track = video_track(&file).expect("the written movie should parse");
		assert_eq!(&track.codec, b"png ");
		assert_eq!((track.extent.width(), track.extent.height()), (64, 32));
		assert!((track.frames_per_second - 24.0).abs() < 1e-9);
		let samples: Vec<&[u8]> = track.samples.iter().map(|range| &file[range.clone()]).collect();
		assert_eq!(samples, frames.iter().map(Vec::as_slice).collect::<Vec<_>>());
	}

	#[test]
	fn a_cut_short_movie_is_reported_damaged() {
		let file = write_test_movie(*b"png ", 8, 8, 24, &[vec![0u8; 16]]);
		// Drop the end of the movie box, so a box inside it runs past its parent.
		let cut = &file[..file.len() - 10];
		assert!(matches!(video_track(cut), Err(VideoError::Unreadable(_))));
		// A well-formed file without a movie box has no video track.
		assert_eq!(video_track(b"\0\0\0\x08free"), Err(VideoError::NoVideoTrack));
	}

	#[test]
	fn oversized_sample_table_and_invalid_dimensions_are_rejected_without_allocating() {
		fn boxed(kind: &[u8; 4], body: &[u8]) -> Vec<u8> {
			let mut out = ((body.len() + 8) as u32).to_be_bytes().to_vec();
			out.extend_from_slice(kind);
			out.extend_from_slice(body);
			out
		}
		fn full(kind: &[u8; 4], body: &[u8]) -> Vec<u8> {
			boxed(kind, &[&[0u8; 4][..], body].concat())
		}
		let words = |values: &[u32]| values.iter().flat_map(|v| v.to_be_bytes()).collect::<Vec<u8>>();

		let build_bomb = |width: u16, height: u16, shared_size: u32, sample_count: u32, per_chunk: u32| {
			let mut entry = vec![0u8; 6];
			entry.extend_from_slice(&1u16.to_be_bytes());
			entry.extend_from_slice(&[0u8; 16]);
			entry.extend_from_slice(&width.to_be_bytes());
			entry.extend_from_slice(&height.to_be_bytes());
			entry.extend_from_slice(&[0u8; 50]);
			let mut description = words(&[1]);
			description.extend(boxed(b"png ", &entry));

			let table = [
				full(b"stsd", &description),
				full(b"stts", &words(&[1, 1, 100])),
				full(b"stsc", &words(&[1, 1, per_chunk, 1])),
				full(b"stsz", &words(&[shared_size, sample_count])),
				full(b"stco", &words(&[1, 0])),
			]
			.concat();
			let mut handler = words(&[0]);
			handler.extend_from_slice(b"vide");
			handler.extend_from_slice(&[0u8; 13]);
			let media = [
				full(b"mdhd", &words(&[0, 0, 2400, 100, 0])),
				full(b"hdlr", &handler),
				boxed(b"minf", &boxed(b"stbl", &table)),
			]
			.concat();
			boxed(b"moov", &boxed(b"trak", &boxed(b"mdia", &media)))
		};

		// 1 billion sample count in a ~200-byte file must fail immediately instead of allocating 16+ GiB.
		let huge_count = build_bomb(64, 64, 16, 1_000_000_000, 1_000_000_000);
		assert!(matches!(video_track(&huge_count), Err(VideoError::Unreadable(_))));

		// Sample count within limit but pointing past EOF must fail inside the loop before accumulating ranges.
		let past_eof = build_bomb(64, 64, 1024, 500_000, 500_000);
		assert!(matches!(video_track(&past_eof), Err(VideoError::Unreadable(_))));

		// Zero or oversized dimensions must be rejected.
		assert!(matches!(
			video_track(&build_bomb(0, 64, 0, 0, 0)),
			Err(VideoError::Unreadable(_))
		));
		assert!(matches!(
			video_track(&build_bomb(64, 0, 0, 0, 0)),
			Err(VideoError::Unreadable(_))
		));
		assert!(matches!(
			video_track(&build_bomb(20_000, 64, 0, 0, 0)),
			Err(VideoError::Unreadable(_))
		));
	}
}
