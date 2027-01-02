//! Decode a source image into a small RGBA8 picture for a tool to show, such as an editor's texture preview.

use super::decode::{ImageDecodeError, decode_rgba16f_in};
use crate::formats::bemx::usd::linear_to_srgb8;

/// The `Preview` struct is a source image decoded small enough for a tool to show, with the size of the image it
/// shows.
pub struct Preview {
	/// The picture's width, in pixels.
	pub width: u32,
	/// The picture's height, in pixels.
	pub height: u32,
	/// The picture's RGBA8 pixels, row by row from the top.
	pub pixels: Vec<u8>,
	/// The source image's width and height, in pixels, before it was scaled down.
	pub source: [u32; 2],
}

impl Preview {
	/// Takes `image` scaled down until its longer side is at most `longest` pixels, keeping its aspect.
	pub(crate) fn scaled(image: image::DynamicImage, longest: u32) -> Self {
		let source = [image.width(), image.height()];
		// `thumbnail` scales down to fit and keeps the aspect; a smaller image keeps its size.
		let image = if image.width() > longest || image.height() > longest {
			image.thumbnail(longest, longest)
		} else {
			image
		};
		let pixels = image.into_rgba8();
		Self {
			width: pixels.width(),
			height: pixels.height(),
			source,
			pixels: pixels.into_raw(),
		}
	}
}

/// Decodes the PNG, JPEG, EXR, or other source image in `encoded` into a [`Preview`] whose longer side is at most
/// `longest` pixels.
///
/// The picture is for a person to look at, not to sample: it keeps the image's aspect, scales down only, and clamps
/// high-dynamic-range values to the displayable range. Call it off any hot path, since a large image takes tens of
/// milliseconds to decode.
pub fn preview_rgba8(encoded: &[u8], longest: u32) -> Result<Preview, String> {
	let refused = |error: &dyn std::fmt::Display| {
		format!(
			"The image could not be decoded for a preview. The most likely cause is a format the engine doesn't read, or a damaged file ({error}). Save it as a PNG or JPEG."
		)
	};
	let image = if image::guess_format(encoded).is_ok_and(|format| format == image::ImageFormat::OpenExr) {
		displayable(encoded).map_err(|error| refused(&error))?
	} else {
		image::load_from_memory(encoded).map_err(|error| refused(&error))?
	};
	Ok(Preview::scaled(image, longest))
}

/// Decodes the EXR in `encoded`, which holds linear light, and encodes it for display.
fn displayable(encoded: &[u8]) -> Result<image::DynamicImage, ImageDecodeError> {
	let decoded = decode_rgba16f_in(encoded, &std::alloc::Global, |_| 0)?;
	let extent = decoded.extent();
	let mut pixels = Vec::with_capacity(decoded.data().len() / 2);
	for texel in decoded.data().as_chunks::<8>().0 {
		let channel = |index: usize| exr::prelude::f16::from_le_bytes([texel[index * 2], texel[index * 2 + 1]]).to_f32();
		pixels.extend(linear_to_srgb8([channel(0), channel(1), channel(2)]));
		pixels.push((channel(3).clamp(0.0, 1.0) * 255.0).round() as u8);
	}
	image::RgbaImage::from_raw(extent.width(), extent.height(), pixels)
		.map(image::DynamicImage::ImageRgba8)
		.ok_or(ImageDecodeError::InvalidData)
}

#[cfg(test)]
mod tests {
	use super::preview_rgba8;

	/// Encodes a `width` by `height` red PNG.
	fn red_png(width: u32, height: u32) -> Vec<u8> {
		let pixels = image::RgbaImage::from_pixel(width, height, image::Rgba([255, 0, 0, 255]));
		let mut encoded = std::io::Cursor::new(Vec::new());
		pixels.write_to(&mut encoded, image::ImageFormat::Png).unwrap();
		encoded.into_inner()
	}

	#[test]
	fn a_large_image_scales_down_to_fit_keeping_its_aspect() {
		let preview = preview_rgba8(&red_png(64, 32), 16).unwrap();
		assert_eq!((preview.width, preview.height), (16, 8));
		assert_eq!(preview.source, [64, 32]);
		assert_eq!(preview.pixels.len(), 16 * 8 * 4);
		assert_eq!(&preview.pixels[..4], [255, 0, 0, 255]);
	}

	#[test]
	fn an_exr_shows_its_linear_light_as_a_screen_does() {
		use exr::prelude::WritableImage as _;

		let mut encoded = std::io::Cursor::new(Vec::new());
		exr::prelude::Image::from_channels(
			(2, 1),
			exr::prelude::SpecificChannels::rgba(|at: exr::prelude::Vec2<usize>| {
				let light = if at.x() == 0 { 0.214 } else { 40.0 };
				(light, light, light, 1.0f32)
			}),
		)
		.write()
		.to_buffered(&mut encoded)
		.unwrap();
		let preview = preview_rgba8(encoded.get_ref(), 16).unwrap();
		assert_eq!(preview.source, [2, 1]);
		assert_eq!(preview.pixels, [127, 127, 127, 255, 255, 255, 255, 255]);
	}

	#[test]
	fn a_small_image_keeps_its_size() {
		let preview = preview_rgba8(&red_png(4, 2), 16).unwrap();
		assert_eq!((preview.width, preview.height), (4, 2));
	}

	#[test]
	fn bytes_that_are_not_an_image_fail() {
		assert!(preview_rgba8(b"{ nodes: [] }", 16).is_err());
	}
}
