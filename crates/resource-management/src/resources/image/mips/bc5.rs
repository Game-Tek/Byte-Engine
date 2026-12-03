//! Provide the BESL BC5 block encoder that the GPU material mip worker runs after filtering.
//!
//! The kernel encodes one 4x4 block per invocation with the BC4 search of Intel's ISPC texture compressor, the one the
//! CPU path's `intel_tex_2` encoder runs. [`crate::resources::image::mips::gpu::MaterialMipGenerator`] compiles it for the
//! active graphics backend and dispatches it over every level of a normal map's mip chain.

/// The BESL source of the BC5 encoder kernel.
///
/// It binds the same resources and push constant as [`super::bc7::BC7_ENCODER`]: the level to encode as a `Texture2D`
/// at slot 0, the output as a `vec4u[]` storage buffer at slot 1, and the level size in texels and blocks with the
/// index of the level's first block in the output. Dispatch one invocation per block.
pub(crate) const BC5_ENCODER: &str = include_str!("bc5.besl");

#[cfg(test)]
mod tests {
	use super::BC5_ENCODER;
	use crate::resources::image::mips::bc7::tests::{encode_with_kernel_in_vm, test_image};

	/// Encodes an RGBA8 image with the CPU encoder, which repeats edge texels into partial blocks.
	fn encode_on_cpu(width: u32, height: u32, rgba: &[u8]) -> Vec<[u8; 16]> {
		let mut blocks = vec![[0; 16]; (width.div_ceil(4) * height.div_ceil(4)) as usize];
		crate::resources::image::mips::encode_level_in(
			crate::types::Formats::BC5,
			utils::Extent::rectangle(width, height),
			rgba,
			blocks.as_flattened_mut(),
			std::alloc::Global,
		);
		blocks
	}

	/// Decodes one BC4 block of a BC5 block, the first for red and the second for green, into its 16 texel values.
	fn decode_channel(block: &[u8; 8]) -> [u8; 16] {
		let (first, second) = (u32::from(block[0]), u32::from(block[1]));
		let palette: [u32; 8] = if first > second {
			std::array::from_fn(|index| match index {
				0 => first,
				1 => second,
				index => ((8 - index as u32) * first + (index as u32 - 1) * second + 3) / 7,
			})
		} else {
			std::array::from_fn(|index| match index {
				0 => first,
				1 => second,
				6 => 0,
				7 => 255,
				index => ((6 - index as u32) * first + (index as u32 - 1) * second + 2) / 5,
			})
		};
		let indices = u64::from_le_bytes([block[2], block[3], block[4], block[5], block[6], block[7], 0, 0]);
		std::array::from_fn(|texel| palette[(indices >> (texel * 3)) as usize & 7] as u8)
	}

	#[test]
	fn images_encode_exactly_as_the_cpu_encoder_does() {
		// Partial edge blocks repeat the level's last row and column on both paths.
		for (width, height) in [(16, 16), (16, 8), (5, 3), (1, 1)] {
			let rgba = test_image(width, height, true);

			assert_eq!(
				encode_with_kernel_in_vm(BC5_ENCODER, width, height, &rgba),
				encode_on_cpu(width, height, &rgba),
				"a {width}x{height} image should encode to the CPU encoder's blocks"
			);
		}
	}

	#[test]
	fn uniform_channels_decode_exactly() {
		for color in [[37_u8, 200, 0, 255], [0, 255, 9, 9], [128, 128, 128, 128]] {
			let blocks = encode_with_kernel_in_vm(BC5_ENCODER, 4, 4, &color.repeat(16));
			let (red, green) = blocks[0].split_at(8);

			assert_eq!(decode_channel(red.try_into().unwrap()), [color[0]; 16]);
			assert_eq!(decode_channel(green.try_into().unwrap()), [color[1]; 16]);
		}
	}

	#[test]
	fn blue_and_alpha_do_not_change_the_blocks() {
		let opaque = test_image(8, 8, false);
		let mut cleared = opaque.clone();
		for texel in cleared.as_chunks_mut::<4>().0 {
			texel[2] = 0;
			texel[3] = 0;
		}

		assert_eq!(
			encode_with_kernel_in_vm(BC5_ENCODER, 8, 8, &opaque),
			encode_with_kernel_in_vm(BC5_ENCODER, 8, 8, &cleared)
		);
	}
}
