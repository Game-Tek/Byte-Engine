//! The CPU half of a proxy surface bake: turning the sums each texel's rays left into the three textures the
//! [levels reference](/docs/reference/assets/levels#baked-surfaces) specifies.
//!
//! [`resolve`] is a pure function, so the GPU driver only traces and reads back.

use resource_management::asset::proxy::ProxySurface;

use crate::rendering::impostors::atlas::{DilateScratch, dilate_tile_wavefront, encode_linear, encode_srgb, encode_unorm};
use crate::rendering::lighting::lightmaps::texels::LightmapTexel;

/// The `TexelSums` struct is what the transfer shader left for each traced texel, in the order of the texels.
pub(crate) struct TexelSums<'a> {
	/// The sum of the stopped rays' linear base colors, and how many rays stopped.
	pub(crate) color: &'a [[f32; 4]],
	/// The sum of the stopped rays' normals, and how many rays ended clear.
	pub(crate) normal: &'a [[f32; 4]],
	/// The sums of the stopped rays' occlusion, roughness, and metalness.
	pub(crate) surface: &'a [[f32; 4]],
}

/// Returns the textures of a proxy `side` texels wide: each traced texel's mean and coverage at the texel `texels`
/// names for it, every other texel filled from its neighbors, encoded as [`ProxySurface`] holds them.
pub(crate) fn resolve(side: u32, texels: &[LightmapTexel], sums: &TexelSums<'_>) -> ProxySurface {
	let count = (side * side) as usize;
	let mut layers: [Vec<[f32; 4]>; 3] = std::array::from_fn(|_| vec![[0.0; 4]; count]);
	// The texels that hold a value of their own, and those whose rays all ended clear, which hold only a coverage.
	let mut valued = vec![false; count];
	let mut clear_texels = Vec::new();
	for (index, texel) in texels.iter().enumerate() {
		let pixel = texel.pixel as usize;
		let [red, green, blue, covered] = sums.color[index];
		let [x, y, z, clear] = sums.normal[index];
		if covered <= 0.0 {
			if clear > 0.0 {
				clear_texels.push(pixel);
			}
			continue;
		}
		let length = (x * x + y * y + z * z).sqrt();
		// Normals that cancel out leave the proxy's own.
		let normal = if length > 1e-6 {
			[x / length, y / length, z / length]
		} else {
			texel.normal
		};
		let [occlusion, roughness, metalness, _] = sums.surface[index];
		layers[0][pixel] = [red / covered, green / covered, blue / covered, covered / (covered + clear)];
		layers[1][pixel] = [normal[0] * 0.5 + 0.5, normal[1] * 0.5 + 0.5, normal[2] * 0.5 + 0.5, 1.0];
		layers[2][pixel] = [occlusion / covered, roughness / covered, metalness / covered, 1.0];
		valued[pixel] = true;
	}

	// The whole texture is one tile, and a filled texel's coverage is its neighbors' mean, as its color is.
	let mut scratch = DilateScratch::new(side as usize);
	let [albedo, normal, surface] = &mut layers;
	dilate_tile_wavefront(
		[albedo, normal, surface],
		Some(&valued),
		false,
		side as usize,
		0,
		side as usize,
		&mut scratch,
	);
	// A clear texel takes its color from its neighbors, so a bilinear read across a mask's edge stays the surface's
	// color, but it lets every pixel through.
	for pixel in clear_texels {
		layers[0][pixel][3] = 0.0;
	}

	let [albedo, normal, surface] = layers;
	ProxySurface {
		layers: [
			albedo
				.iter()
				.flat_map(|&[r, g, b, a]| [encode_srgb(r), encode_srgb(g), encode_srgb(b), encode_unorm(a)])
				.collect(),
			encode_linear(&normal),
			encode_linear(&surface),
		],
	}
}

#[cfg(test)]
mod tests {
	use super::*;

	fn texel(pixel: u32) -> LightmapTexel {
		LightmapTexel {
			position: [0.0; 3],
			pixel,
			normal: [0.0, 1.0, 0.0],
			offset: 0.0,
		}
	}

	fn rgba(surface: &ProxySurface, layer: usize, pixel: usize) -> &[u8] {
		&surface.layers[layer][pixel * 4..pixel * 4 + 4]
	}

	#[test]
	fn a_texel_holds_the_mean_of_its_stopped_rays_and_their_share() {
		// Two of the texel's rays stopped and two ended clear.
		let surface = resolve(
			2,
			&[texel(0)],
			&TexelSums {
				color: &[[2.0, 1.0, 0.0, 2.0]],
				normal: &[[0.0, 0.0, 2.0, 2.0]],
				surface: &[[2.0, 1.0, 0.0, 0.0]],
			},
		);
		assert_eq!(rgba(&surface, 0, 0), &[255, 188, 0, 128]);
		assert_eq!(rgba(&surface, 1, 0), &[128, 128, 255, 255]);
		assert_eq!(rgba(&surface, 2, 0), &[255, 128, 0, 255]);
	}

	#[test]
	fn empty_texels_take_their_neighbors_value_and_coverage() {
		let surface = resolve(
			2,
			&[texel(0)],
			&TexelSums {
				color: &[[4.0, 0.0, 0.0, 4.0]],
				normal: &[[0.0, 4.0, 0.0, 0.0]],
				surface: &[[4.0, 2.0, 0.0, 0.0]],
			},
		);
		for layer in 0..3 {
			assert_eq!(rgba(&surface, layer, 3), rgba(&surface, layer, 0));
		}
		assert_eq!(rgba(&surface, 0, 3), &[255, 0, 0, 255]);
	}

	#[test]
	fn a_texel_whose_rays_all_ended_clear_keeps_no_coverage_but_takes_a_color() {
		let surface = resolve(
			2,
			&[texel(0), texel(1)],
			&TexelSums {
				color: &[[0.0, 4.0, 0.0, 4.0], [0.0; 4]],
				normal: &[[0.0, 4.0, 0.0, 0.0], [0.0, 0.0, 0.0, 4.0]],
				surface: &[[4.0, 4.0, 0.0, 0.0], [0.0; 4]],
			},
		);
		assert_eq!(rgba(&surface, 0, 1), &[0, 255, 0, 0]);
	}

	#[test]
	fn normals_that_cancel_out_leave_the_proxys_own() {
		let surface = resolve(
			1,
			&[texel(0)],
			&TexelSums {
				color: &[[1.0, 1.0, 1.0, 2.0]],
				normal: &[[0.0; 4]],
				surface: &[[2.0, 2.0, 0.0, 0.0]],
			},
		);
		assert_eq!(rgba(&surface, 1, 0), &[128, 255, 128, 255]);
	}
}
