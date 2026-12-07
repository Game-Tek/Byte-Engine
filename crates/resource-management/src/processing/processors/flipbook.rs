//! Turns decoded frames into the layers of a flipbook's frame image.
//!
//! These functions know nothing about where frames come from (a video decoder or a list of images) or how the frame
//! image is stored. A flipbook handler selects frames with [`source_frame`], prepares each kept frame with
//! [`prepare_frame`], and stores them all through [`crate::processing::processors::ImageProcessor::process_layers_in`].

use utils::{Extent, color};

use super::{OwnedImageSource, SourceChannels, SourceEncoding};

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
	Extent::rectangle(scale(width).next_multiple_of(4), scale(height).next_multiple_of(4))
}

/// Returns the source frame index that output frame `output` shows, or `None` when it falls at or past `end`.
///
/// Output frame `i` shows the source frame at time `i / target_fps` after `start`: the nearest source frame at or
/// before that time, counted at `source_fps`.
pub fn source_frame(output: u32, start: u32, end: Option<u32>, source_fps: f64, target_fps: u32) -> Option<u32> {
	// A tiny bias keeps exact boundaries, such as 30 fps resampled to 15 fps, from flooring one frame early.
	let offset = (f64::from(output) * source_fps / f64::from(target_fps) + 1e-9).floor() as u64;
	let frame = u64::from(start) + offset;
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
	// Decoding once through a table avoids a `powf` per channel of every texel.
	let decode: [f32; 256] = std::array::from_fn(|value| color::srgb_to_linear(value as f32 / 255.0));
	let premultiply = |&[red, green, blue, alpha]: &[u8; 4]| {
		let alpha = f32::from(alpha) / 255.0;
		[
			decode[usize::from(red)] * alpha,
			decode[usize::from(green)] * alpha,
			decode[usize::from(blue)] * alpha,
			alpha,
		]
	};
	let encode = |[red, green, blue, alpha]: [f32; 4]| {
		let channel = |value: f32| (color::linear_to_srgb(value.clamp(0.0, 1.0)) * 255.0).round() as u8;
		[channel(red), channel(green), channel(blue), (alpha.clamp(0.0, 1.0) * 255.0).round() as u8]
	};

	let texels = rgba8.as_chunks::<4>().0;
	let mut data = Vec::with_capacity_in(output.width() as usize * output.height() as usize * 4, allocator);
	if output.width() == extent.width() && output.height() == extent.height() {
		// Without scaling, each texel is premultiplied and written straight into the stored frame.
		data.extend(texels.iter().flat_map(|texel| encode(premultiply(texel))));
	} else {
		let linear: Vec<f32> = texels.iter().flat_map(premultiply).collect();
		let surface = image::ImageBuffer::<image::Rgba<f32>, _>::from_raw(extent.width(), extent.height(), linear)
			.expect("Frame texel count matches its extent. The most likely cause is a decoder that returned a short frame.");
		let scaled = image::imageops::resize(&surface, output.width(), output.height(), image::imageops::FilterType::Triangle);
		data.extend(scaled.as_chunks::<4>().0.iter().flat_map(|&texel| encode(texel)));
	}

	OwnedImageSource {
		extent: output,
		channels: SourceChannels::RGBA,
		encoding: SourceEncoding::U8,
		data,
	}
}

#[cfg(test)]
mod tests {
	use std::alloc::Global;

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
}
