//! Code arrays of like elements, such as positions or normals, without loss.
//!
//! Neighboring elements of such arrays differ by little, byte for byte, which meshoptimizer's vertex codec stores in few
//! bits and a general-purpose compressor doesn't see. [`super::compression`] uses it for streams that record an
//! [element size](crate::StreamDescription::with_element_size).

use meshopt::ffi;

/// The largest element the codec takes, in bytes.
const MAXIMUM_ELEMENT_SIZE: usize = 256;
/// The codec's slowest level, which codes smallest. Every level decodes equally fast.
const LEVEL: i32 = 3;
/// The codec's bitstream version, named so a library update can't change what stores hold.
const VERSION: i32 = 1;

/// Returns whether arrays of `size` bytes can hold elements of `element_size` bytes each.
pub(crate) fn is_supported(size: usize, element_size: usize) -> bool {
	(1..=MAXIMUM_ELEMENT_SIZE).contains(&element_size) && element_size.is_multiple_of(4) && size.is_multiple_of(element_size)
}

/// Returns the most bytes [`encode`] writes for an array of `size` bytes, or `None` when the geometry is unsupported.
pub(crate) fn maximum_encoded_size(size: usize, element_size: usize) -> Option<usize> {
	if !is_supported(size, element_size) {
		return None;
	}
	// SAFETY: `is_supported` guarantees `element_size` is a multiple of 4 in `1..=256` and `size` is a multiple of
	// `element_size`.
	Some(unsafe { ffi::meshopt_encodeVertexBufferBound(size / element_size, element_size) })
}

/// Codes `array`, whose elements are `element_size` bytes each, at the start of `output` and returns how many bytes it
/// wrote, or `None` when the geometry is unsupported or `output` is too short. [`maximum_encoded_size`] bytes are
/// always enough.
pub(crate) fn encode(array: &[u8], element_size: usize, output: &mut [u8]) -> Option<usize> {
	if !is_supported(array.len(), element_size) {
		return None;
	}
	// SAFETY: `is_supported` validated `element_size` and divisibility; both pointers come with the length of the
	// slice behind them, which the encoder stays within. It reads the array byte by byte, so no alignment is required.
	let written = unsafe {
		ffi::meshopt_encodeVertexBufferLevel(
			output.as_mut_ptr(),
			output.len(),
			array.as_ptr().cast(),
			array.len() / element_size,
			element_size,
			LEVEL,
			VERSION,
		)
	};
	(written != 0).then_some(written)
}

/// Decodes what [`encode`] wrote into `array`, which must be exactly the size of the array that was coded.
pub(crate) fn decode(encoded: &[u8], element_size: usize, array: &mut [u8]) -> Result<(), ()> {
	// Both sizes come from stored metadata, which can be corrupt.
	if !is_supported(array.len(), element_size) {
		return Err(());
	}
	// SAFETY: Both pointers come with the length of the slice behind them, which the decoder stays within for any input,
	// corrupt ones included. It copies elements in as bytes, so the slice needs no alignment.
	let result = unsafe {
		ffi::meshopt_decodeVertexBuffer(
			array.as_mut_ptr().cast(),
			array.len() / element_size,
			element_size,
			encoded.as_ptr(),
			encoded.len(),
		)
	};
	if result == 0 { Ok(()) } else { Err(()) }
}
