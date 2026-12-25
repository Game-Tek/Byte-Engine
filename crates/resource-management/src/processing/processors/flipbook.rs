//! Turns decoded frames into the layers of a flipbook's frame image.
//!
//! These functions know nothing about where frames come from (a video decoder or a list of images) or how the frame
//! image is stored. A flipbook handler selects frames with [`source_frame`], prepares each kept frame with
//! [`prepare_frame`] (or on the GPU through [`crate::processing::processors::ImageProcessor`]), and stores them all
//! through [`crate::processing::processors::ImageProcessor`].

use utils::Extent;

use super::{OwnedImageSource, SourceChannels, SourceEncoding};
use crate::resources::image::mips::{LINEAR_TO_SRGB8_THRESHOLDS, SRGB8_TO_LINEAR, encode_srgb8};

/// Returns the extent a frame of `extent` is stored at so neither side exceeds `max_extent`.
///
/// The frame scales down uniformly, never up, and each side is then rounded up to a multiple of 4 so block
/// compression covers whole blocks.
pub fn fit_extent(extent: Extent, max_extent: u32) -> Extent {
	let (width, height) = (extent.width().max(1), extent.height().max(1));
	let largest = width.max(height);
	let scale = |side: u32| {
		if largest <= max_extent {
			side
		} else {
			// Round to nearest so a 1920×1080 frame fit to 512 keeps its aspect ratio as closely as integers allow.
			((u64::from(side) * u64::from(max_extent) + u64::from(largest) / 2) / u64::from(largest)).max(1) as u32
		}
	};
	let round_up = |side: u32| side.checked_next_multiple_of(4).unwrap_or(u32::MAX & !3);
	Extent::rectangle(round_up(scale(width)), round_up(scale(height)))
}

/// Returns the source frame index that output frame `output` shows, or `None` when it falls at or past `end`.
///
/// Output frame `i` shows the source frame at time `i / target_fps` after `start`: the nearest source frame at or
/// before that time, counted at `source_fps`.
pub fn source_frame(output: u32, start: u32, end: Option<u32>, source_fps: f64, target_fps: u32) -> Option<u32> {
	if !source_fps.is_finite() || source_fps <= 0.0 || target_fps == 0 {
		return None;
	}
	// A tiny bias keeps exact boundaries, such as 30 fps resampled to 15 fps, from flooring one frame early.
	let raw = (f64::from(output) * source_fps / f64::from(target_fps) + 1e-9).floor();
	if !raw.is_finite() || raw < 0.0 || raw > f64::from(u32::MAX) {
		return None;
	}
	let frame = u64::from(start).checked_add(raw as u64)?;
	let frame = u32::try_from(frame).ok()?;
	(end.is_none_or(|end| frame < end)).then_some(frame)
}

/// Prepares one decoded frame for storage: premultiplies its alpha and scales it to `output`.
///
/// `rgba8` holds `extent` straight-alpha sRGB RGBA8 texels. The result holds `output` premultiplied sRGB RGBA8 texels,
/// allocated with `allocator`, ready for [`super::ImageProcessor::process_layers_in`]. Premultiplying and filtering
/// happen in linear light, so edges against transparency neither darken nor fringe, and the sampler's sRGB decode
/// returns linear color already multiplied by alpha.
pub fn prepare_frame<A: std::alloc::Allocator>(rgba8: &[u8], extent: Extent, output: Extent, allocator: A) -> OwnedImageSource<A> {
	prepare_frame_from(rgba8, extent.width() as usize * 4, extent, output, false, false, allocator)
}

/// Prepares one decoded frame with arbitrary row stride and optional BGRA swizzle or opaque alpha override.
///
/// Used by CPU flipbook baking so video decoders (BGRA8/BGRX8) and strided buffers avoid an extra intermediate copy.
pub(crate) fn prepare_frame_from<A: std::alloc::Allocator>(
	src: &[u8],
	src_stride: usize,
	extent: Extent,
	output: Extent,
	swizzle_bgra: bool,
	force_opaque: bool,
	allocator: A,
) -> OwnedImageSource<A> {
	let (src_w, src_h) = (extent.width() as usize, extent.height() as usize);
	let (dst_w, dst_h) = (output.width() as usize, output.height() as usize);
	assert!(
		src_stride >= src_w * 4 && src.len() >= src_h.saturating_sub(1) * src_stride + src_w * 4,
		"Frame texel count matches its extent. The most likely cause is a decoder that returned a short frame."
	);

	let mut data = Vec::with_capacity_in(dst_w * dst_h * 4, allocator);
	data.resize(dst_w * dst_h * 4, 0);

	if dst_w == src_w && dst_h == src_h {
		premultiply_same_size(src, src_stride, src_w, src_h, swizzle_bgra, force_opaque, &mut data);
	} else {
		premultiply_and_resize(
			src,
			src_stride,
			src_w,
			src_h,
			dst_w,
			dst_h,
			swizzle_bgra,
			force_opaque,
			&mut data,
		);
	}

	OwnedImageSource {
		extent: output,
		channels: SourceChannels::RGBA,
		encoding: SourceEncoding::U8,
		data,
	}
}

/// Premultiplies straight-alpha sRGB texels in linear light when source and destination extents match.
fn premultiply_same_size(
	src: &[u8],
	src_stride: usize,
	width: usize,
	height: usize,
	swizzle_bgra: bool,
	force_opaque: bool,
	dst: &mut [u8],
) {
	let dst_stride = width * 4;
	for y in 0..height {
		let src_row = &src[y * src_stride..y * src_stride + dst_stride];
		let dst_row = &mut dst[y * dst_stride..y * dst_stride + dst_stride];
		if force_opaque && !swizzle_bgra {
			dst_row.copy_from_slice(src_row);
			for texel in dst_row.as_chunks_mut::<4>().0 {
				texel[3] = 255;
			}
			continue;
		}
		for (in_texel, out_texel) in src_row.as_chunks::<4>().0.iter().zip(dst_row.as_chunks_mut::<4>().0) {
			let [r, g, b, a] = if swizzle_bgra {
				[in_texel[2], in_texel[1], in_texel[0], if force_opaque { 255 } else { in_texel[3] }]
			} else {
				[in_texel[0], in_texel[1], in_texel[2], if force_opaque { 255 } else { in_texel[3] }]
			};
			*out_texel = match a {
				0 => [0, 0, 0, 0],
				255 => [r, g, b, 255],
				alpha => {
					let scale = f32::from(alpha) * (1.0 / 255.0);
					[
						encode_srgb8(SRGB8_TO_LINEAR[usize::from(r)] * scale, &LINEAR_TO_SRGB8_THRESHOLDS),
						encode_srgb8(SRGB8_TO_LINEAR[usize::from(g)] * scale, &LINEAR_TO_SRGB8_THRESHOLDS),
						encode_srgb8(SRGB8_TO_LINEAR[usize::from(b)] * scale, &LINEAR_TO_SRGB8_THRESHOLDS),
						alpha,
					]
				}
			};
		}
	}
}

/// Precomputed 1D triangle-filter tap weights for resampling `src_len` texels into `dst_len` texels.
struct TriangleTaps {
	/// For each destination index: `(first_src_index, tap_count, offset_into_weights)`.
	spans: Vec<(usize, usize, usize)>,
	/// Normalized weights for every span laid back to back.
	weights: Vec<f32>,
}

impl TriangleTaps {
	fn build(src_len: usize, dst_len: usize) -> Self {
		let ratio = src_len as f32 / dst_len as f32;
		let scale = ratio.max(1.0);
		let max_taps = (2.0 * scale).ceil() as usize + 2;
		let mut spans = Vec::with_capacity(dst_len);
		let mut weights = Vec::with_capacity(dst_len * max_taps);

		for out in 0..dst_len {
			let center = (out as f32 + 0.5) * ratio;
			let left = (center - scale).floor().max(0.0) as usize;
			let right = ((center + scale).ceil() as usize).min(src_len);
			let offset = weights.len();
			let mut sum = 0.0_f32;
			for i in left..right {
				let dist = ((i as f32 + 0.5) - center).abs() / scale;
				let weight = (1.0 - dist).max(0.0);
				weights.push(weight);
				sum += weight;
			}
			let inv_sum = if sum > 0.0 { 1.0 / sum } else { 0.0 };
			for weight in &mut weights[offset..] {
				*weight *= inv_sum;
			}
			// Trim zero-weight taps at both ends to skip useless work in the inner loop.
			let mut start = left;
			let mut trim_head = 0;
			let mut count = right - left;
			while count > 0 && weights[offset + trim_head] == 0.0 {
				trim_head += 1;
				start += 1;
				count -= 1;
			}
			while count > 0 && weights[offset + trim_head + count - 1] == 0.0 {
				count -= 1;
			}
			spans.push((start, count, offset + trim_head));
		}

		Self { spans, weights }
	}
}

/// Premultiplies and scales a frame in linear light using a separable triangle (tent) filter.
#[allow(clippy::too_many_arguments)]
fn premultiply_and_resize(
	src: &[u8],
	src_stride: usize,
	src_w: usize,
	src_h: usize,
	dst_w: usize,
	dst_h: usize,
	swizzle_bgra: bool,
	force_opaque: bool,
	dst: &mut [u8],
) {
	let h_taps = TriangleTaps::build(src_w, dst_w);
	let v_taps = TriangleTaps::build(src_h, dst_h);

	// Horizontal pass writes linear premultiplied RGBA into a `dst_w × src_h` strip (much smaller than `src_w × src_h`).
	let mut horiz = vec![[0.0_f32; 4]; dst_w * src_h];
	for y in 0..src_h {
		let src_row = src[y * src_stride..y * src_stride + src_w * 4].as_chunks::<4>().0;
		let horiz_row = &mut horiz[y * dst_w..(y + 1) * dst_w];
		for (x, &(start, count, w_offset)) in h_taps.spans.iter().enumerate() {
			let weights = &h_taps.weights[w_offset..w_offset + count];
			let mut acc = [0.0_f32; 4];
			for (&texel, &weight) in src_row[start..start + count].iter().zip(weights) {
				let alpha_u8 = if force_opaque { 255 } else { texel[3] };
				if alpha_u8 == 0 {
					continue;
				}
				let (r, g, b) = if swizzle_bgra {
					(texel[2], texel[1], texel[0])
				} else {
					(texel[0], texel[1], texel[2])
				};
				let a = f32::from(alpha_u8) * (1.0 / 255.0);
				let aw = a * weight;
				acc[0] += SRGB8_TO_LINEAR[usize::from(r)] * aw;
				acc[1] += SRGB8_TO_LINEAR[usize::from(g)] * aw;
				acc[2] += SRGB8_TO_LINEAR[usize::from(b)] * aw;
				acc[3] += aw;
			}
			horiz_row[x] = acc;
		}
	}

	// Vertical pass accumulates rows in contiguous row order for cache locality, then encodes sRGB once per output row.
	let mut accum_row = vec![[0.0_f32; 4]; dst_w];
	for (y, &(start, count, w_offset)) in v_taps.spans.iter().enumerate() {
		accum_row.fill([0.0; 4]);
		let weights = &v_taps.weights[w_offset..w_offset + count];
		for (tap, &weight) in weights.iter().enumerate() {
			let src_row = &horiz[(start + tap) * dst_w..(start + tap + 1) * dst_w];
			for (acc, sample) in accum_row.iter_mut().zip(src_row) {
				acc[0] += sample[0] * weight;
				acc[1] += sample[1] * weight;
				acc[2] += sample[2] * weight;
				acc[3] += sample[3] * weight;
			}
		}
		let dst_row = dst[y * dst_w * 4..(y + 1) * dst_w * 4].as_chunks_mut::<4>().0;
		for (out, acc) in dst_row.iter_mut().zip(&accum_row) {
			if acc[3] <= 0.0 {
				*out = [0, 0, 0, 0];
			} else {
				*out = [
					encode_srgb8(acc[0].clamp(0.0, 1.0), &LINEAR_TO_SRGB8_THRESHOLDS),
					encode_srgb8(acc[1].clamp(0.0, 1.0), &LINEAR_TO_SRGB8_THRESHOLDS),
					encode_srgb8(acc[2].clamp(0.0, 1.0), &LINEAR_TO_SRGB8_THRESHOLDS),
					(acc[3].clamp(0.0, 1.0) * 255.0).round() as u8,
				];
			}
		}
	}
}

#[cfg(test)]
mod tests {
	use std::alloc::Global;

	use utils::color;

	use super::*;

	#[test]
	fn fitting_scales_down_keeps_aspect_and_rounds_to_blocks() {
		let fit = |width, height, max| {
			let extent = fit_extent(Extent::rectangle(width, height), max);
			(extent.width(), extent.height())
		};
		assert_eq!(fit(1920, 1080, 512), (512, 288));
		assert_eq!(fit(1080, 1920, 512), (288, 512));
		// Frames are never scaled up, only rounded up to whole blocks.
		assert_eq!(fit(30, 17, 512), (32, 20));
		assert_eq!(fit(4096, 1, 256), (256, 4));
	}

	#[test]
	fn selection_resamples_by_time_within_the_range() {
		let frames = |start, end, source_fps, target_fps| {
			(0..).map_while(|i| source_frame(i, start, end, source_fps, target_fps)).take(8).collect::<Vec<_>>()
		};
		assert_eq!(frames(0, Some(5), 30.0, 30), [0, 1, 2, 3, 4]);
		assert_eq!(frames(2, Some(10), 30.0, 15), [2, 4, 6, 8]);
		// Upsampling repeats the frame at or before each output time.
		assert_eq!(frames(0, Some(3), 12.0, 24), [0, 0, 1, 1, 2, 2]);
		// NTSC rates keep exact boundaries.
		assert_eq!(frames(0, Some(4), 29.97, 30), [0, 0, 1, 2, 3]);
		assert_eq!(source_frame(7, 0, None, 24.0, 24), Some(7));
	}

	#[test]
	fn preparing_premultiplies_in_linear_light() {
		let extent = Extent::rectangle(1, 1);
		// Opaque texels keep their color, transparent ones turn black, and half alpha halves linear light.
		assert_eq!(prepare_frame(&[200, 100, 50, 255], extent, extent, Global).data, [200, 100, 50, 255]);
		assert_eq!(prepare_frame(&[200, 100, 50, 0], extent, extent, Global).data, [0, 0, 0, 0]);
		let [red, .., alpha] = prepare_frame(&[255, 0, 0, 128], extent, extent, Global).data[..] else {
			unreachable!()
		};
		assert_eq!(alpha, 128);
		assert_eq!(red, (color::linear_to_srgb(128.0 / 255.0) * 255.0).round() as u8);
	}

	#[test]
	fn layered_levels_hold_every_layer_back_to_back() {
		use crate::{StreamDescription, processing::processors::layered_streams};

		let layer = [StreamDescription::new("mip[0]", 64, 0), StreamDescription::new("mip[1]", 16, 64)];
		let layered = layered_streams(&layer, 3);
		let spans: Vec<_> = layered.iter().map(|stream| (stream.name(), stream.offset(), stream.size())).collect();
		assert_eq!(spans, [("mip[0]", 0, 192), ("mip[1]", 192, 48)]);
	}

	#[test]
	fn scaling_averages_premultiplied_texels() {
		// An opaque white texel beside a transparent one averages to half-transparent white, not grey.
		let prepared = prepare_frame(&[255, 255, 255, 255, 0, 0, 0, 0], Extent::rectangle(2, 1), Extent::rectangle(1, 1), Global).data;
		assert_eq!(prepared[3], 128);
		assert_eq!(prepared[0], (color::linear_to_srgb(0.5) * 255.0).round() as u8);
	}

	#[test]
	fn fit_extent_and_source_frame_guard_extreme_and_invalid_inputs() {
		let max_fit = fit_extent(Extent::rectangle(u32::MAX, 4), u32::MAX);
		assert_eq!(max_fit.width() % 4, 0);
		assert_eq!(max_fit.height(), 4);

		for (source_fps, target_fps) in [
			(30.0, 0),
			(0.0, 30),
			(-24.0, 30),
			(f64::NAN, 30),
			(f64::INFINITY, 30),
			(f64::NEG_INFINITY, 30),
		] {
			assert_eq!(
				source_frame(1, 0, None, source_fps, target_fps),
				None,
				"source_fps={source_fps}, target_fps={target_fps}"
			);
		}
	}
}
