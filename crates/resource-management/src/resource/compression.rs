//! Compress complete CPU-readable resource payloads without changing their client-facing bytes.
//!
//! A [`ResourcePayloadEncoding::Cpu`] payload is a block table followed by one block per segment of the decoded
//! payload. Segments end at every stream boundary, so a reader decodes only the blocks a requested stream covers.
//!
//! A segment that is one stream of like elements, which its [`StreamDescription`] records an element size for, is coded
//! by the [`array`] coder. Every other segment uses LZ4.

use std::ops::Range;

use super::array;
use crate::StreamDescription;

/// Payloads below this size rarely repay compression setup and metadata costs.
pub(crate) const MINIMUM_COMPRESSION_SIZE: usize = 1024;
const MINIMUM_SAVINGS_DIVISOR: usize = 8;

/// Bytes in each window the compressibility probe compresses.
const PROBE_WINDOW_SIZE: usize = 16 * 1024;
/// Windows the probe spreads over a payload, from its first byte to its last.
const PROBE_WINDOWS: usize = 4;

/// Bytes in the block count that opens a CPU payload.
const BLOCK_COUNT_SIZE: usize = 4;
/// Bytes in each block table entry: the decoded size, the stored size, then the element size.
const BLOCK_ENTRY_SIZE: usize = 24;
/// Maximum decoded byte size accepted for any single compressed block (64 MiB).
pub(crate) const MAX_BLOCK_DECODED_SIZE: usize = 64 * 1024 * 1024;
/// Maximum expansion ratio accepted for a single LZ4-compressed block.
const MAX_LZ4_EXPANSION_RATIO: usize = 256;
/// Maximum expansion ratio accepted for a single meshopt array-coded block.
const MAX_ARRAY_EXPANSION_RATIO: usize = 1024;

/// Selects the explicit storage and delivery encoding for one resource payload.
///
/// Read [`SerializableResource::encoding`](crate::SerializableResource::encoding)
/// before constructing the payload reader.
#[derive(
	Clone,
	Copy,
	Debug,
	Default,
	PartialEq,
	Eq,
	serde::Serialize,
	serde::Deserialize,
	rkyv::Archive,
	rkyv::Serialize,
	rkyv::Deserialize,
)]
pub enum ResourcePayloadEncoding {
	/// Stores the resource bytes as authored.
	#[default]
	Raw,
	/// Stores a block table and one block per stream segment, each raw, LZ4, or array coded, so streams decode
	/// independently.
	Cpu,
	/// Stores one Metal I/O LZ4 container that transfers directly into a GPU resource.
	MetalIoLz4,
	/// Stores a block table and independent GDeflate or raw bands in D3D12 copy-footprint layout, which DirectStorage
	/// decompresses on the GPU straight into an image. See [`crate::resource::gpu_payload`].
	DirectStorageGDeflate,
}

impl ResourcePayloadEncoding {
	/// Returns the stable name used by inspection tools.
	pub const fn as_str(self) -> &'static str {
		match self {
			Self::Raw => "raw",
			Self::Cpu => "cpu",
			Self::MetalIoLz4 => "metal-io-lz4",
			Self::DirectStorageGDeflate => "dstorage-gdeflate",
		}
	}

	/// Returns whether clients must receive decoded bytes through CPU decompression.
	pub const fn requires_cpu_decompression(self) -> bool {
		matches!(self, Self::Cpu)
	}

	/// Returns whether the payload must be transferred through native GPU resource I/O.
	pub const fn is_gpu_backed(self) -> bool {
		matches!(self, Self::MetalIoLz4 | Self::DirectStorageGDeflate)
	}
}

/// Controls whether a complete resource payload may use CPU compression.
///
/// Pass this policy to [`ProcessedAsset::with_compression`](crate::ProcessedAsset::with_compression)
/// before a whole-resource store call.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub enum ResourceCompressionPolicy {
	/// Applies the size and savings heuristic before storing a compressed payload.
	#[default]
	Enabled,
	/// Stores the resource without CPU compression.
	Disabled,
}

/// The `PreparedCompression` struct carries one CPU payload and the identity of its decoded bytes.
pub(crate) struct PreparedCompression {
	pub(crate) bytes: Vec<u8>,
	pub(crate) decoded_hash: u64,
	pub(crate) decoded_size: usize,
}

/// Builds a CPU payload with one block per stream segment, compressing each segment that is large enough and saves
/// more than 12.5%.
///
/// Returns `None` when no segment compresses, so the caller stores the payload raw.
pub(crate) fn prepare(
	data: &[u8],
	streams: Option<&[StreamDescription]>,
	policy: ResourceCompressionPolicy,
) -> Option<PreparedCompression> {
	let mut scratch = Vec::new();
	prepare_into(data, streams, policy, &mut scratch)
}

/// Like [`prepare`], but compresses into caller-owned `scratch` so repeated calls on a worker thread avoid allocating
/// a worst-case bound buffer per resource, cloning only the exact compressed output slice when compression wins.
pub(crate) fn prepare_in(
	data: &[u8],
	streams: Option<&[StreamDescription]>,
	policy: ResourceCompressionPolicy,
	scratch: &mut Vec<u8>,
) -> Option<PreparedCompression> {
	prepare_into(data, streams, policy, scratch)
}

fn prepare_into(
	data: &[u8],
	streams: Option<&[StreamDescription]>,
	policy: ResourceCompressionPolicy,
	scratch: &mut Vec<u8>,
) -> Option<PreparedCompression> {
	if policy == ResourceCompressionPolicy::Disabled || data.len() < MINIMUM_COMPRESSION_SIZE {
		return None;
	}

	let boundaries = segment_boundaries(data.len(), streams);
	let segments = || boundaries.windows(2).map(|window| window[0]..window[1]);
	let block_count = boundaries.len() - 1;

	// Decide how to code each segment before allocating the output buffer, so incompressible payloads (such as dense
	// BC5/BC7 textures) pay zero heap allocation and zero memcpy.
	let codings: smallvec::SmallVec<[Coding; 16]> = segments()
		.map(|segment| choose_coding(data, segment, streams.unwrap_or_default()))
		.collect();
	if codings.iter().all(|coding| matches!(coding, Coding::Raw)) {
		return None;
	}

	// Only reserve the encoder bounds for segments we will actually attempt to compress; raw segments need exact
	// length only.
	let Some(maximum_size) = segments().zip(&codings).try_fold(
		BLOCK_COUNT_SIZE.checked_add(BLOCK_ENTRY_SIZE.checked_mul(block_count)?)?,
		|total, (segment, coding)| total.checked_add(coding.maximum_size(segment.len())?),
	) else {
		log::warn!(
			"Resource compression was skipped. The most likely cause is that the complete payload is too large for this platform. Store the resource with `ResourceCompressionPolicy::Disabled`."
		);
		return None;
	};
	scratch.clear();
	if scratch.capacity() < maximum_size && scratch.try_reserve_exact(maximum_size - scratch.len()).is_err() {
		log::warn!(
			"Resource compression was skipped. The most likely cause is insufficient memory for the temporary compressed output. Free memory or store the resource with `ResourceCompressionPolicy::Disabled`."
		);
		return None;
	}

	scratch.extend_from_slice(&u32::try_from(block_count).ok()?.to_le_bytes());
	scratch.resize(BLOCK_COUNT_SIZE + BLOCK_ENTRY_SIZE * block_count, 0);
	let mut compressed_any = false;
	for (index, (segment, coding)) in segments().zip(codings).enumerate() {
		let decoded_size = segment.len();
		let (stored_size, element_size) = append_block(scratch, &data[segment], coding);
		compressed_any |= stored_size != decoded_size;

		let entry = BLOCK_COUNT_SIZE + BLOCK_ENTRY_SIZE * index;
		let sizes = [decoded_size, stored_size, element_size].map(|size| (size as u64).to_le_bytes());
		scratch[entry..entry + BLOCK_ENTRY_SIZE].copy_from_slice(sizes.as_flattened());
	}

	if !compressed_any {
		return None;
	}

	// Copy only the tight compressed length out when the caller reuses `scratch`, keeping in-flight memory small.
	let bytes = scratch.to_vec();
	Some(PreparedCompression {
		bytes,
		decoded_hash: payload_hash(data),
		decoded_size: data.len(),
	})
}

/// Returns the sorted, distinct offsets where segments start and end: 0, `size`, and every stream's start and end.
///
/// Stream ranges past the payload are clamped to it, so malformed descriptions can't create out-of-range segments.
fn segment_boundaries(size: usize, streams: Option<&[StreamDescription]>) -> smallvec::SmallVec<[usize; 16]> {
	let streams = streams.unwrap_or_default();
	let mut boundaries = smallvec::SmallVec::with_capacity(2 + streams.len() * 2);
	boundaries.extend([0, size]);
	for stream in streams {
		let start = stream.offset().min(size);
		boundaries.extend([start, stream.offset().saturating_add(stream.size()).min(size)]);
	}
	boundaries.sort_unstable();
	boundaries.dedup();
	boundaries
}

/// How [`prepare`] codes one segment.
#[derive(Clone, Copy)]
enum Coding {
	Raw,
	Lz4,
	/// Elements of this many bytes each, coded by [`array`], or by LZ4 when that saves too little.
	Array(usize),
}

impl Coding {
	/// Returns the most bytes [`append_block`] writes while coding a segment of `size` bytes, or `None` on overflow.
	fn maximum_size(self, size: usize) -> Option<usize> {
		match self {
			Self::Raw => Some(size),
			Self::Lz4 => maximum_compressed_size(size),
			Self::Array(element) => Some(maximum_compressed_size(size)?.max(array::maximum_encoded_size(size, element)?)),
		}
	}
}

/// Chooses how to code the `segment` of `data`.
///
/// A segment is an array when it is exactly one of `streams` and that stream records an element size supported by the
/// array coder. Arrays of floats or integers look dense to the LZ4 probe however well their coder does, so they skip it.
fn choose_coding(data: &[u8], segment: Range<usize>, streams: &[StreamDescription]) -> Coding {
	if segment.len() < MINIMUM_COMPRESSION_SIZE {
		return Coding::Raw;
	}
	let element_size = streams
		.iter()
		.filter(|stream| stream.offset() == segment.start && stream.size() == segment.len())
		.find_map(StreamDescription::element_size)
		.filter(|&element_size| array::is_supported(segment.len(), element_size));
	match element_size {
		Some(element_size) => Coding::Array(element_size),
		None if probe_suggests_savings(&data[segment]) => Coding::Lz4,
		None => Coding::Raw,
	}
}

/// Appends one segment's block to `payload` and returns its stored size and its table entry's element size, which is
/// zero unless the block is array coded.
///
/// The block holds the segment's raw bytes when `coding` saves too few bytes. `payload` must already have capacity for
/// [`Coding::maximum_size`].
fn append_block(payload: &mut Vec<u8>, segment: &[u8], coding: Coding) -> (usize, usize) {
	let start = payload.len();
	if let Coding::Array(element_size) = coding
		&& let Some(bound) = array::maximum_encoded_size(segment.len(), element_size)
	{
		payload.resize(start + bound, 0);
		if let Some(size) = array::encode(segment, element_size, &mut payload[start..])
			&& is_worthwhile(segment.len(), size)
		{
			payload.truncate(start + size);
			return (size, element_size);
		}
		payload.truncate(start);
	}
	if !matches!(coding, Coding::Raw)
		&& let Some(bound) = maximum_compressed_size(segment.len())
	{
		payload.resize(start + bound, 0);
		if let Ok(size) = lz4_flex::block::compress_into(segment, &mut payload[start..])
			&& is_worthwhile(segment.len(), size)
		{
			payload.truncate(start + size);
			return (size, 0);
		}
		payload.truncate(start);
	}

	payload.extend_from_slice(segment);
	(segment.len(), 0)
}

/// Validates the block table of a CPU payload without allocating, returning the total decoded byte size.
pub(crate) fn validated_decoded_size(payload: &[u8]) -> Result<usize, ()> {
	let mut blocks = Blocks::parse(payload)?;
	for block in &mut blocks {
		let _ = block?;
	}
	if blocks.has_undecoded_bytes() {
		return Err(());
	}
	Ok(blocks.decoded_offset)
}

/// Decodes a complete CPU payload into the exact post-decompression buffer.
pub(crate) fn decompress_into(payload: &[u8], output: &mut [u8]) -> Result<(), ()> {
	let mut blocks = Blocks::parse(payload)?;
	let mut decoded_end = 0;
	for block in &mut blocks {
		let block = block?;
		block.decode_into(output.get_mut(block.decoded.clone()).ok_or(())?)?;
		decoded_end = block.decoded.end;
	}
	if decoded_end != output.len() || blocks.has_undecoded_bytes() {
		return Err(());
	}
	Ok(())
}

/// Decodes the `range` of decoded bytes into `output`, which must be exactly `range.len()` long, touching only the
/// blocks that overlap it.
///
/// A block that `range` covers completely is decoded straight into `output`. A block it covers only in part is
/// decoded into `scratch` first, which callers reuse across reads to avoid one allocation per block.
pub(crate) fn decode_range_into(
	payload: &[u8],
	range: Range<usize>,
	output: &mut [u8],
	scratch: &mut Vec<u8>,
) -> Result<(), ()> {
	debug_assert_eq!(range.len(), output.len());
	if range.is_empty() {
		return Ok(());
	}

	for block in Blocks::parse(payload)? {
		let block = block?;
		if block.decoded.end <= range.start {
			continue;
		}

		let start = block.decoded.start.max(range.start);
		let end = block.decoded.end.min(range.end);
		let destination = &mut output[start - range.start..end - range.start];
		if start == block.decoded.start && end == block.decoded.end {
			block.decode_into(destination)?;
		} else {
			scratch.clear();
			scratch.try_reserve(block.decoded.len()).map_err(|_| ())?;
			scratch.resize(block.decoded.len(), 0);
			block.decode_into(scratch)?;
			destination.copy_from_slice(&scratch[start - block.decoded.start..end - block.decoded.start]);
		}

		if block.decoded.end >= range.end {
			return Ok(());
		}
	}

	// The table ended before the range did.
	Err(())
}

/// The `Block` struct locates one stored block of a CPU payload and the decoded range it expands to.
struct Block<'a> {
	decoded: Range<usize>,
	stored: &'a [u8],
	/// Bytes in each element of an array-coded block; zero for an LZ4 block.
	element_size: usize,
}

impl Block<'_> {
	/// Writes the block's decoded bytes into `output`, which must be exactly the block's decoded size.
	fn decode_into(&self, output: &mut [u8]) -> Result<(), ()> {
		if output.len() != self.decoded.len() {
			return Err(());
		}
		// A block stored at its decoded size holds raw bytes, because a kept compressed block is always smaller.
		if self.stored.len() == output.len() {
			output.copy_from_slice(self.stored);
			return Ok(());
		}
		if self.element_size != 0 {
			return array::decode(self.stored, self.element_size, output);
		}
		let written = lz4_flex::block::decompress_into(self.stored, output).map_err(|_| ())?;
		if written != output.len() {
			return Err(());
		}
		Ok(())
	}
}

/// The `Blocks` struct walks a CPU payload's block table in decoded order without allocating.
struct Blocks<'a> {
	table: &'a [u8],
	data: &'a [u8],
	decoded_offset: usize,
}

impl<'a> Blocks<'a> {
	/// Returns whether block bytes remain that no block of the table decoded, which a well-formed payload never has.
	fn has_undecoded_bytes(&self) -> bool {
		!self.data.is_empty()
	}

	/// Splits a payload into its block table and block bytes.
	fn parse(payload: &'a [u8]) -> Result<Self, ()> {
		let (count, rest) = payload.split_first_chunk::<BLOCK_COUNT_SIZE>().ok_or(())?;
		let table_size = usize::try_from(u32::from_le_bytes(*count))
			.ok()
			.and_then(|count| count.checked_mul(BLOCK_ENTRY_SIZE))
			.ok_or(())?;
		let (table, data) = rest.split_at_checked(table_size).ok_or(())?;
		Ok(Self {
			table,
			data,
			decoded_offset: 0,
		})
	}
}

impl<'a> Iterator for Blocks<'a> {
	type Item = Result<Block<'a>, ()>;

	fn next(&mut self) -> Option<Self::Item> {
		let (entry, table) = self.table.split_first_chunk::<BLOCK_ENTRY_SIZE>()?;
		self.table = table;
		let size = |bytes: &[u8]| usize::try_from(u64::from_le_bytes(bytes.try_into().unwrap())).map_err(|_| ());
		let block = (|| {
			let decoded_size = size(&entry[..8])?;
			let stored_size = size(&entry[8..16])?;
			let element_size = size(&entry[16..])?;
			// A compressed block larger than its decoded bytes is never kept, and zero stored bytes cannot decode into
			// non-empty output.
			if stored_size > decoded_size || (stored_size == 0 && decoded_size > 0) {
				return Err(());
			}
			// Guard against decompression bombs in compressed blocks before allocating scratch or output buffers.
			if stored_size < decoded_size {
				if decoded_size > MAX_BLOCK_DECODED_SIZE {
					return Err(());
				}
				let max_ratio = if element_size != 0 {
					if !array::is_supported(decoded_size, element_size) {
						return Err(());
					}
					MAX_ARRAY_EXPANSION_RATIO
				} else {
					MAX_LZ4_EXPANSION_RATIO
				};
				if decoded_size > stored_size.saturating_mul(max_ratio) {
					return Err(());
				}
			}
			let (stored, data) = self.data.split_at_checked(stored_size).ok_or(())?;
			let decoded_end = self.decoded_offset.checked_add(decoded_size).ok_or(())?;
			let block = Block {
				decoded: self.decoded_offset..decoded_end,
				stored,
				element_size,
			};
			self.data = data;
			self.decoded_offset = decoded_end;
			Ok(block)
		})();
		if block.is_err() {
			// Stop after the first corrupt entry, because later offsets depend on it.
			self.table = &[];
		}
		Some(block)
	}
}

/// Returns whether compression saves enough storage to repay decoding work.
fn is_worthwhile(decoded_size: usize, compressed_size: usize) -> bool {
	compressed_size < decoded_size - decoded_size / MINIMUM_SAVINGS_DIVISOR
}

/// Predicts from a few spread-out windows whether compressing all of one segment can save enough to keep the result.
///
/// Block-compressed textures and other dense payloads rarely compress, and trying costs a full pass over them.
/// Each window sees fewer earlier matches than the whole payload does, so it compresses slightly worse, and the probe
/// rejects only payloads whose windows save less than half the required amount. Payloads too small for the windows to
/// be much cheaper than a full attempt always get one.
fn probe_suggests_savings(data: &[u8]) -> bool {
	if data.len() < PROBE_WINDOW_SIZE * PROBE_WINDOWS * 2 {
		return true;
	}

	// The encoder's output bound for one window, so the probe needs no heap allocation.
	let mut scratch = [0_u8; lz4_flex::block::get_maximum_output_size(PROBE_WINDOW_SIZE)];
	let last_start = data.len() - PROBE_WINDOW_SIZE;
	let mut compressed = 0;
	for window in 0..PROBE_WINDOWS {
		let start = last_start * window / (PROBE_WINDOWS - 1);
		let Ok(size) = lz4_flex::block::compress_into(&data[start..start + PROBE_WINDOW_SIZE], &mut scratch) else {
			return true;
		};
		compressed += size;
	}
	let sampled = PROBE_WINDOW_SIZE * PROBE_WINDOWS;
	compressed < sampled - sampled / (MINIMUM_SAVINGS_DIVISOR * 2)
}

/// Computes the encoder's 110% plus 20-byte output bound without integer overflow.
fn maximum_compressed_size(input_size: usize) -> Option<usize> {
	input_size.checked_mul(110)?.checked_div(100)?.checked_add(20)
}

/// Returns the identity hash of a complete payload, the same value the resource writer computes while streaming it.
///
/// It's rapidhash V3 with the reference secrets, whose output stays the same across crate versions and platforms.
pub(crate) fn payload_hash(data: &[u8]) -> u64 {
	rapidhash::v3::rapidhash_v3(data)
}

#[cfg(test)]
mod tests {
	use super::{ResourceCompressionPolicy, decode_range_into, decompress_into, payload_hash, prepare};
	use crate::StreamDescription;

	/// Returns deterministic bytes that no general-purpose compressor can shrink.
	fn noise(len: usize) -> Vec<u8> {
		let mut state = 0x9E37_79B9_7F4A_7C15_u64;
		(0..len)
			.map(|_| {
				state ^= state << 13;
				state ^= state >> 7;
				state ^= state << 17;
				(state >> 32) as u8
			})
			.collect()
	}

	#[test]
	fn incompressible_payloads_are_stored_raw() {
		assert!(prepare(&noise(512 * 1024), None, ResourceCompressionPolicy::Enabled).is_none());
	}

	#[test]
	fn payloads_that_compress_are_compressed_even_when_their_start_does_not() {
		// A noisy header followed by a long repetitive body must still compress, because the probe samples the
		// whole payload rather than only its first bytes.
		let mut data = noise(64 * 1024);
		data.extend(std::iter::repeat_n([12_u8, 34, 56, 255], 256 * 1024).flatten());

		let prepared =
			prepare(&data, None, ResourceCompressionPolicy::Enabled).expect("a mostly repetitive payload should compress");

		assert!(prepared.bytes.len() < data.len() / 2);
		assert_eq!(prepared.decoded_size, data.len());
		assert_eq!(prepared.decoded_hash, payload_hash(&data));
	}

	#[test]
	fn streams_that_do_not_compress_are_stored_raw_beside_streams_that_do() {
		let mut data = noise(64 * 1024);
		data.extend(std::iter::repeat_n(9_u8, 64 * 1024));
		let streams = [
			StreamDescription::new("noise", 64 * 1024, 0),
			StreamDescription::new("runs", 64 * 1024, 64 * 1024),
		];

		let prepared =
			prepare(&data, Some(&streams), ResourceCompressionPolicy::Enabled).expect("the repetitive stream should compress");

		// The noise stream keeps its full size, and the runs stream shrinks to almost nothing.
		assert!(prepared.bytes.len() > 64 * 1024);
		assert!(prepared.bytes.len() < 64 * 1024 + 1024);
		let mut decoded = vec![0; data.len()];
		decompress_into(&prepared.bytes, &mut decoded).unwrap();
		assert_eq!(decoded, data);
	}

	/// Returns `count` elements of three integers that each step a little from the one before, as positions along a
	/// surface do. Their bytes never repeat in runs, so LZ4 gains nothing from them.
	fn positions(count: usize) -> Vec<u8> {
		let mut position = [70_000_i32, -40_000, 9_000];
		noise(count * 3)
			.as_chunks::<3>()
			.0
			.iter()
			.flat_map(|steps| {
				for (coordinate, step) in position.iter_mut().zip(steps) {
					*coordinate += i32::from(*step as i8);
				}
				position
			})
			.flat_map(i32::to_le_bytes)
			.collect()
	}

	#[test]
	fn array_streams_compress_where_the_same_bytes_without_an_element_size_do_not() {
		let data = positions(20_000);
		let plain = StreamDescription::new("positions", data.len(), 0);
		let array = plain.clone().with_element_size(12);

		let as_bytes = prepare(&data, Some(&[plain]), ResourceCompressionPolicy::Enabled);
		let prepared = prepare(&data, Some(&[array]), ResourceCompressionPolicy::Enabled).expect("small steps should compress");

		assert!(prepared.bytes.len() < data.len() / 2);
		assert!(as_bytes.is_none_or(|as_bytes| as_bytes.bytes.len() > prepared.bytes.len() * 3 / 2));
		let mut decoded = vec![0; data.len()];
		decompress_into(&prepared.bytes, &mut decoded).unwrap();
		assert_eq!(decoded, data);
	}

	#[test]
	fn a_range_inside_an_array_stream_decodes_to_the_authored_bytes() {
		let mut data = noise(2_048);
		data.extend(positions(5_000));
		let streams = [
			StreamDescription::new("noise", 2_048, 0),
			StreamDescription::new("positions", 60_000, 2_048).with_element_size(12),
		];
		let prepared = prepare(&data, Some(&streams), ResourceCompressionPolicy::Enabled).expect("small steps should compress");

		let mut scratch = Vec::new();
		// Across both streams, the whole array, and bytes that start and end inside an element.
		for range in [1_000..3_000, 2_048..data.len(), 7_001..7_010] {
			let mut decoded = vec![0; range.len()];
			decode_range_into(&prepared.bytes, range.clone(), &mut decoded, &mut scratch).unwrap();
			assert_eq!(decoded, data[range]);
		}
	}

	#[test]
	fn an_array_stream_its_coder_gains_nothing_from_falls_back_to_lz4_or_raw() {
		// A repeating block of noise: every element differs from the one before in every bit, which the array coder
		// can't use, while LZ4 finds the repeats.
		let data = noise(1_200).repeat(40);
		let stream = StreamDescription::new("repeats", data.len(), 0).with_element_size(12);
		let prepared = prepare(&data, Some(&[stream]), ResourceCompressionPolicy::Enabled).expect("repeats should compress");
		assert!(prepared.bytes.len() < data.len() / 8);
		let mut decoded = vec![0; data.len()];
		decompress_into(&prepared.bytes, &mut decoded).unwrap();
		assert_eq!(decoded, data);

		let dense = noise(12_000);
		let stream = StreamDescription::new("dense", dense.len(), 0).with_element_size(12);
		assert!(prepare(&dense, Some(&[stream]), ResourceCompressionPolicy::Enabled).is_none());
	}

	#[test]
	fn corrupt_array_blocks_are_rejected() {
		let data = positions(5_000);
		let stream = StreamDescription::new("positions", data.len(), 0).with_element_size(12);
		let prepared =
			prepare(&data, Some(&[stream]), ResourceCompressionPolicy::Enabled).expect("small steps should compress");
		let mut decoded = vec![0; data.len()];

		// The only entry's element size lies after the block count, the decoded size, and the stored size.
		for element_size in [7_u64, 260, 100_000] {
			let mut bytes = prepared.bytes.clone();
			bytes[20..28].copy_from_slice(&element_size.to_le_bytes());
			assert!(
				decompress_into(&bytes, &mut decoded).is_err(),
				"an element size of {element_size} decoded"
			);
		}
		let mut bytes = prepared.bytes;
		bytes[28] = 0;
		assert!(decompress_into(&bytes, &mut decoded).is_err());
	}

	#[test]
	fn zero_stored_and_oversized_block_bombs_are_rejected() {
		let make_single_block = |decoded_size: u64, stored_size: u64, element_size: u64, data: &[u8]| {
			let mut bytes = Vec::new();
			bytes.extend_from_slice(&1_u32.to_le_bytes());
			bytes.extend_from_slice(&decoded_size.to_le_bytes());
			bytes.extend_from_slice(&stored_size.to_le_bytes());
			bytes.extend_from_slice(&element_size.to_le_bytes());
			bytes.extend_from_slice(data);
			bytes
		};

		// stored_size == 0 with decoded_size > 0 must be rejected.
		let zero_stored = make_single_block(4096, 0, 0, &[]);
		assert!(super::validated_decoded_size(&zero_stored).is_err());
		let mut out = vec![0u8; 4096];
		assert!(decompress_into(&zero_stored, &mut out).is_err());
		let mut scratch = Vec::new();
		assert!(decode_range_into(&zero_stored, 0..16, &mut out[..16], &mut scratch).is_err());

		// Single block exceeding MAX_BLOCK_DECODED_SIZE must be rejected before allocation.
		let huge_block = make_single_block((super::MAX_BLOCK_DECODED_SIZE as u64) + 4096, 16, 0, &[0u8; 16]);
		assert!(super::validated_decoded_size(&huge_block).is_err());

		// Extreme expansion ratio (> 256x for LZ4) must be rejected.
		let ratio_bomb = make_single_block(100_000, 16, 0, &[0u8; 16]);
		assert!(super::validated_decoded_size(&ratio_bomb).is_err());
	}

	#[test]
	fn unsupported_stream_element_sizes_fall_back_safely_without_ffi_ub() {
		let data = vec![42_u8; 4_099];
		let mut out = vec![0_u8; 8_192];
		for element_size in [0, 3, 5, 260, 1024] {
			assert_eq!(super::array::maximum_encoded_size(data.len(), element_size), None);
			assert_eq!(super::array::encode(&data, element_size, &mut out), None);
		}
		// Even if a StreamDescription with an unsupported element_size arrives via deserialization or truncation,
		// `prepare` must fall back to LZ4 instead of passing an invalid element size to C++ meshopt FFI.
		for element_size in [3_u16, 5, 260, 1024] {
			let stream: StreamDescription = serde_json::from_str(&format!(
				r#"{{"name":"odd","size":{},"offset":0,"element_size":{element_size}}}"#,
				data.len()
			))
			.unwrap();
			let prepared = prepare(&data, Some(&[stream]), ResourceCompressionPolicy::Enabled)
				.expect("repetitive data should fall back to LZ4");
			let mut decoded = vec![0; data.len()];
			decompress_into(&prepared.bytes, &mut decoded).unwrap();
			assert_eq!(decoded, data);
		}
	}
}
