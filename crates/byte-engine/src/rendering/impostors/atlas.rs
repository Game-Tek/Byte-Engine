//! The CPU half of an impostor bake: turning the surfaces each frame's draw read back into the three atlas layers the
//! [impostors reference](/docs/reference/rendering/impostors#atlas-layers) specifies.
//!
//! These are pure functions, so the GPU driver only draws and reads back.

use resource_management::processing::processors::impostor::ImpostorAtlas;

/// The `FrameSurfaces` struct is what one frame's draw read back: one value per texel of the frame's square tile, rows
/// from the top.
pub(crate) struct FrameSurfaces<'a> {
	/// Linear base color, as the bake's first target holds it.
	pub(crate) albedo: &'a [[f32; 4]],
	/// The shading normal in mesh space, unit length where a surface covers the texel, and in its alpha the reverse-Z
	/// depth of the frame's orthographic view: 1 at its near plane, 0 at its far plane and where nothing covers the
	/// texel.
	pub(crate) normal: &'a [[f32; 4]],
	/// Roughness, metalness, and occlusion.
	pub(crate) surface: &'a [[f32; 4]],
}

/// The `AtlasBuilder` struct gathers the frames of one impostor into its layers as linear values, then dilates and
/// encodes them.
pub(crate) struct AtlasBuilder {
	resolution: u32,
	frames: u32,
	/// Per texel, in [`ImpostorLayer::ALL`](resource_management::processing::processors::impostor::ImpostorLayer::ALL)
	/// order: albedo and coverage, normal and depth, then roughness, metalness, and occlusion.
	layers: [Vec<[f32; 4]>; 3],
}

impl AtlasBuilder {
	/// Creates the layers of an atlas of `resolution × resolution` texels in `frames × frames` frames, empty.
	pub(crate) fn new(resolution: u32, frames: u32) -> Self {
		let texels = (resolution * resolution) as usize;
		Self {
			resolution,
			frames,
			layers: std::array::from_fn(|_| vec![[0.0; 4]; texels]),
		}
	}

	/// Writes the surfaces of frame `frame`, its column and row, into its tile.
	pub(crate) fn write_frame(&mut self, frame: [u32; 2], surfaces: &FrameSurfaces<'_>) {
		let side = self.resolution / self.frames;
		debug_assert_eq!(surfaces.normal.len(), (side * side) as usize, "a frame's draw is one tile");
		for y in 0..side {
			for x in 0..side {
				let source = (y * side + x) as usize;
				let target = self.texel([frame[0] * side + x, frame[1] * side + y]);
				let [nx, ny, nz, depth] = surfaces.normal[source];
				// The far plane lies a sphere's radius behind its center, so no covered texel sits at depth 0.
				let covered = depth > 0.0;
				if !covered {
					continue;
				}
				let [r, g, b, _] = surfaces.albedo[source];
				let [roughness, metalness, occlusion, _] = surfaces.surface[source];
				self.layers[0][target] = [r, g, b, 1.0];
				// The signed distance from the frame plane along the view, over the radius, from -1 to 1 remapped to 0 to
				// 1, is one minus the reverse-Z depth of a view whose planes lie a radius on either side.
				self.layers[1][target] = [nx * 0.5 + 0.5, ny * 0.5 + 0.5, nz * 0.5 + 0.5, 1.0 - depth];
				self.layers[2][target] = [roughness, metalness, occlusion, 0.0];
			}
		}
	}

	/// Dilates every tile, then encodes the layers as 8-bit RGBA, the albedo's color as sRGB.
	pub(crate) fn finish(mut self) -> ImpostorAtlas {
		let side = self.resolution / self.frames;
		let coverage: Vec<bool> = self.layers[0].iter().map(|texel| texel[3] > 0.0).collect();
		let mut scratch = Vec::new();
		for row in 0..self.frames {
			for column in 0..self.frames {
				let origin = [column * side, row * side];
				for (index, layer) in self.layers.iter_mut().enumerate() {
					// The albedo layer's alpha is coverage, which filled texels never gain.
					let keeps_alpha = index == 0;
					dilate_tile(layer, &coverage, keeps_alpha, self.resolution, origin, side, &mut scratch);
				}
			}
		}
		let [albedo, normal_depth, surface] = self.layers;
		ImpostorAtlas {
			resolution: self.resolution,
			layers: [
				albedo
					.iter()
					.flat_map(|&[r, g, b, a]| [encode_srgb(r), encode_srgb(g), encode_srgb(b), encode_unorm(a)])
					.collect(),
				encode_linear(&normal_depth),
				encode_linear(&surface),
			],
		}
	}

	fn texel(&self, [x, y]: [u32; 2]) -> usize {
		(y * self.resolution + x) as usize
	}
}

/// Gives every texel of the tile at `origin` that holds no surface the mean of its covered or already filled
/// neighbors in the tile, pass after pass, until every texel holds a value (Brucks 2018). With `keeps_alpha`, filled
/// texels keep their alpha, as the albedo layer's coverage must. A tile without coverage stays empty.
pub(crate) fn dilate_tile(
	layer: &mut [[f32; 4]],
	coverage: &[bool],
	keeps_alpha: bool,
	resolution: u32,
	origin: [u32; 2],
	side: u32,
	scratch: &mut Vec<(usize, [f32; 4])>,
) {
	let index = |x: u32, y: u32| ((origin[1] + y) * resolution + origin[0] + x) as usize;
	let mut filled: Vec<bool> = (0..side * side)
		.map(|texel| coverage[index(texel % side, texel / side)])
		.collect();
	if !filled.iter().any(|&filled| filled) {
		return;
	}
	while filled.iter().any(|&filled| !filled) {
		scratch.clear();
		for y in 0..side {
			for x in 0..side {
				if filled[(y * side + x) as usize] {
					continue;
				}
				let mut sum = [0.0f32; 4];
				let mut count = 0.0;
				for (dx, dy) in [(-1, -1), (0, -1), (1, -1), (-1, 0), (1, 0), (-1, 1), (0, 1), (1, 1)] {
					let (nx, ny) = (x as i32 + dx, y as i32 + dy);
					if nx < 0
						|| ny < 0 || nx >= side as i32
						|| ny >= side as i32
						|| !filled[(ny as u32 * side + nx as u32) as usize]
					{
						continue;
					}
					let neighbor = layer[index(nx as u32, ny as u32)];
					for channel in 0..4 {
						sum[channel] += neighbor[channel];
					}
					count += 1.0;
				}
				if count > 0.0 {
					scratch.push(((y * side + x) as usize, sum.map(|value| value / count)));
				}
			}
		}
		for &(texel, value) in scratch.iter() {
			let target = index(texel as u32 % side, texel as u32 / side);
			let alpha = layer[target][3];
			layer[target] = value;
			if keeps_alpha {
				layer[target][3] = alpha;
			}
			filled[texel] = true;
		}
	}
}

/// Encodes a value from 0 through 1 in 8 bits.
pub(crate) fn encode_unorm(value: f32) -> u8 {
	(value.clamp(0.0, 1.0) * 255.0).round() as u8
}

/// Encodes a linear value with the sRGB transfer function.
pub(crate) fn encode_srgb(value: f32) -> u8 {
	encode_unorm(utils::color::linear_to_srgb(value.clamp(0.0, 1.0)))
}

/// Encodes every channel of `texels` in 8 bits, without a transfer function.
pub(crate) fn encode_linear(texels: &[[f32; 4]]) -> Vec<u8> {
	texels.iter().flat_map(|texel| texel.map(encode_unorm)).collect()
}

#[cfg(test)]
mod tests {
	use super::*;

	/// Draws one 4 × 4 frame whose top-left 2 × 2 texels hold a surface.
	fn corner_frame(builder: &mut AtlasBuilder, frame: [u32; 2]) {
		let albedo = [[0.5, 0.25, 1.0, 0.0]; 16];
		let mut normal = [[0.0, 1.0, 0.0, 0.0]; 16];
		let surface = [[0.25, 0.0, 1.0, 0.0]; 16];
		for texel in [0, 1, 4, 5] {
			normal[texel][3] = 0.75;
		}
		builder.write_frame(
			frame,
			&FrameSurfaces {
				albedo: &albedo,
				normal: &normal,
				surface: &surface,
			},
		);
	}

	#[test]
	fn covered_texels_hold_their_surface_and_depth() {
		let mut builder = AtlasBuilder::new(8, 2);
		corner_frame(&mut builder, [1, 0]);
		let atlas = builder.finish();
		let texel = |layer: usize, x: usize, y: usize| &atlas.layers[layer][(y * 8 + x) * 4..(y * 8 + x) * 4 + 4];
		// Frame (1, 0) starts at column 4.
		assert_eq!(texel(0, 4, 0)[3], 255);
		assert_eq!(texel(1, 4, 0), &[128, 255, 128, 64]);
		assert_eq!(texel(2, 5, 1), &[64, 0, 255, 0]);
	}

	#[test]
	fn dilation_fills_a_tile_without_covering_it() {
		let mut builder = AtlasBuilder::new(8, 2);
		corner_frame(&mut builder, [0, 0]);
		let atlas = builder.finish();
		let texel = |layer: usize, x: usize, y: usize| &atlas.layers[layer][(y * 8 + x) * 4..(y * 8 + x) * 4 + 4];
		// The far corner of the tile takes the surface's color, but no coverage.
		assert_eq!(&texel(0, 3, 3)[..3], &texel(0, 0, 0)[..3]);
		assert_eq!(texel(0, 3, 3)[3], 0);
		assert_eq!(texel(1, 3, 3), texel(1, 0, 0));
		// Dilation stays in its tile: the empty tile beside it keeps nothing.
		assert_eq!(texel(0, 4, 0), &[0, 0, 0, 0]);
	}

	#[test]
	fn albedo_is_stored_as_srgb() {
		assert_eq!(encode_srgb(0.5), 188);
		assert_eq!(encode_srgb(0.0), 0);
		assert_eq!(encode_srgb(1.0), 255);
	}
}
