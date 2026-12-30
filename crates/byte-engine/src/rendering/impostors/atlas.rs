//! The CPU half of an impostor bake: turning the surfaces each frame's draw read back into the three atlas layers the
//! [impostors reference](/docs/reference/rendering/impostors#atlas-layers) specifies.
//!
//! These are pure functions, so the GPU driver only draws and reads back.

use resource_management::processing::processors::impostor::ImpostorAtlas;

/// The `FrameSurfaces` struct is what one frame's draw read back: one value per texel of the frame's square tile, rows
/// from the top.
#[cfg(test)]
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
	#[cfg(test)]
	pub(crate) fn write_frame(&mut self, frame: [u32; 2], surfaces: &FrameSurfaces<'_>) {
		let side = self.resolution / self.frames;
		debug_assert_eq!(surfaces.normal.len(), (side * side) as usize, "a frame's draw is one tile");
		for y in 0..side {
			for x in 0..side {
				let source = (y * side + x) as usize;
				let target = self.texel([frame[0] * side + x, frame[1] * side + y]);
				let [nx, ny, nz, depth] = surfaces.normal[source];
				// The far plane lies a sphere's radius behind its center, so no covered texel sits at depth 0.
				if depth.is_nan() || depth <= 0.0 {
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

	/// Decodes one frame's three `RGBA16F` readback buffers directly into its tile, skipping background texels before
	/// decoding albedo and surface channels.
	pub(crate) fn write_frame_f16(&mut self, frame: [u32; 2], readbacks: [(&[u8], usize); 3]) {
		let side = (self.resolution / self.frames) as usize;
		let resolution = self.resolution as usize;
		let origin_x = frame[0] as usize * side;
		let origin_y = frame[1] as usize * side;
		let [(albedo_bytes, albedo_pitch), (normal_bytes, normal_pitch), (surface_bytes, surface_pitch)] = readbacks;
		let [albedo_layer, normal_layer, surface_layer] = &mut self.layers;

		for y in 0..side {
			let dst_row = (origin_y + y) * resolution + origin_x;
			let albedo_row = &albedo_bytes[y * albedo_pitch..][..side * 8];
			let normal_row = &normal_bytes[y * normal_pitch..][..side * 8];
			let surface_row = &surface_bytes[y * surface_pitch..][..side * 8];
			let albedo_chunks = albedo_row.as_chunks::<8>().0;
			let normal_chunks = normal_row.as_chunks::<8>().0;
			let surface_chunks = surface_row.as_chunks::<8>().0;

			for x in 0..side {
				let n = &normal_chunks[x];
				// Fast reject uncovered texels (depth == 0.0, negative, or NaN/Inf) before decoding 11 other half-floats.
				let depth_bits = u16::from_le_bytes([n[6], n[7]]);
				if depth_bits == 0 || depth_bits >= 0x7c00 {
					continue;
				}
				let depth = half::f16::from_bits(depth_bits).to_f32();
				let nx = f16_at(n, 0);
				let ny = f16_at(n, 2);
				let nz = f16_at(n, 4);
				let a = &albedo_chunks[x];
				let s = &surface_chunks[x];

				let target = dst_row + x;
				albedo_layer[target] = [f16_at(a, 0), f16_at(a, 2), f16_at(a, 4), 1.0];
				normal_layer[target] = [nx * 0.5 + 0.5, ny * 0.5 + 0.5, nz * 0.5 + 0.5, 1.0 - depth];
				surface_layer[target] = [f16_at(s, 0), f16_at(s, 2), f16_at(s, 4), 0.0];
			}
		}
	}

	/// Dilates every tile across all three layers in one wavefront pass per tile, then encodes the layers as 8-bit RGBA
	/// (albedo RGB as sRGB), parallelized across disjoint tile rows.
	pub(crate) fn finish(self) -> ImpostorAtlas {
		let resolution = self.resolution as usize;
		let frames = self.frames as usize;
		let side = resolution / frames;
		let [mut albedo, mut normal_depth, mut surface] = self.layers;

		let texels = resolution * resolution;
		let mut out_albedo = vec![0u8; texels * 4];
		let mut out_normal = vec![0u8; texels * 4];
		let mut out_surface = vec![0u8; texels * 4];

		let workers = std::thread::available_parallelism()
			.map_or(1, std::num::NonZeroUsize::get)
			.min(frames)
			.max(1);
		let rows_per_worker = frames.div_ceil(workers);
		let band_texels = rows_per_worker * side * resolution;
		let band_bytes = band_texels * 4;

		std::thread::scope(|scope| {
			let bands = albedo
				.chunks_mut(band_texels)
				.zip(normal_depth.chunks_mut(band_texels))
				.zip(surface.chunks_mut(band_texels))
				.zip(out_albedo.chunks_mut(band_bytes))
				.zip(out_normal.chunks_mut(band_bytes))
				.zip(out_surface.chunks_mut(band_bytes));

			for (((((albedo_band, normal_band), surface_band), dst_albedo), dst_normal), dst_surface) in bands {
				scope.spawn(move || {
					let tile_rows = albedo_band.len() / (side * resolution);
					let mut scratch = DilateScratch::new(side);
					for tile_row in 0..tile_rows {
						let row_base = tile_row * side * resolution;
						for column in 0..frames {
							dilate_tile_wavefront(
								[albedo_band, normal_band, surface_band],
								None,
								true,
								resolution,
								row_base + column * side,
								side,
								&mut scratch,
							);
						}
					}
					for (src, dst) in albedo_band.iter().zip(dst_albedo.as_chunks_mut::<4>().0) {
						dst[0] = encode_srgb(src[0]);
						dst[1] = encode_srgb(src[1]);
						dst[2] = encode_srgb(src[2]);
						dst[3] = encode_unorm(src[3]);
					}
					for (src, dst) in normal_band.iter().zip(dst_normal.as_chunks_mut::<4>().0) {
						dst[0] = encode_unorm(src[0]);
						dst[1] = encode_unorm(src[1]);
						dst[2] = encode_unorm(src[2]);
						dst[3] = encode_unorm(src[3]);
					}
					for (src, dst) in surface_band.iter().zip(dst_surface.as_chunks_mut::<4>().0) {
						dst[0] = encode_unorm(src[0]);
						dst[1] = encode_unorm(src[1]);
						dst[2] = encode_unorm(src[2]);
						dst[3] = encode_unorm(src[3]);
					}
				});
			}
		});

		ImpostorAtlas {
			resolution: self.resolution,
			layers: [out_albedo, out_normal, out_surface],
		}
	}

	#[cfg(test)]
	fn texel(&self, [x, y]: [u32; 2]) -> usize {
		(y * self.resolution + x) as usize
	}
}

#[inline]
fn f16_at(bytes: &[u8; 8], offset: usize) -> f32 {
	half::f16::from_le_bytes([bytes[offset], bytes[offset + 1]]).to_f32()
}

/// Reusable per-thread buffers for [`dilate_tile_wavefront`], avoiding allocations per tile.
pub(crate) struct DilateScratch {
	/// Per-texel state in the current tile: `0 = empty`, `1 = queued in frontier`, `2 = filled`.
	state: Vec<u8>,
	frontier: Vec<u32>,
	next_frontier: Vec<u32>,
	pending: Vec<(u32, [f32; 4], [f32; 4], [f32; 4])>,
}

impl DilateScratch {
	pub(crate) fn new(side: usize) -> Self {
		let tile_texels = side * side;
		Self {
			state: vec![0; tile_texels],
			frontier: Vec::with_capacity(side * 4),
			next_frontier: Vec::with_capacity(side * 4),
			pending: Vec::with_capacity(side * 4),
		}
	}
}

/// Gives every uncovered texel of one `side × side` tile (starting at `tile_origin` in rows of stride `resolution`) the
/// ring-by-ring mean of its covered or already-filled 8-neighbors across all three layers at once (Brucks 2018), in
/// `O(side²)` time instead of rescanning the whole tile per ring.
///
/// When `valued` is `None`, initial coverage is read from `layers[0][texel][3] > 0.0`. When `keep_albedo_alpha` is set,
/// dilated texels keep `layers[0]`'s original alpha (`0.0`); otherwise all four channels of all three layers average
/// their neighbors. A tile with no initially covered texels stays empty.
pub(crate) fn dilate_tile_wavefront(
	layers: [&mut [[f32; 4]]; 3],
	valued: Option<&[bool]>,
	keep_albedo_alpha: bool,
	resolution: usize,
	tile_origin: usize,
	side: usize,
	scratch: &mut DilateScratch,
) {
	let [albedo, normal_depth, surface] = layers;
	let tile_texels = side * side;
	let mut filled_count = 0usize;

	// Mark initially covered texels from `valued` if provided, otherwise from albedo alpha.
	for y in 0..side {
		let row_start = tile_origin + y * resolution;
		let state_row = &mut scratch.state[y * side..(y + 1) * side];
		if let Some(valued) = valued {
			let valued_row = &valued[row_start..row_start + side];
			for x in 0..side {
				if valued_row[x] {
					state_row[x] = 2;
					filled_count += 1;
				} else {
					state_row[x] = 0;
				}
			}
		} else {
			for x in 0..side {
				if albedo[row_start + x][3] > 0.0 {
					state_row[x] = 2;
					filled_count += 1;
				} else {
					state_row[x] = 0;
				}
			}
		}
	}
	if filled_count == 0 || filled_count == tile_texels {
		return;
	}

	// Seed the first ring: every uncovered texel adjacent (8-connected) to a covered texel.
	scratch.frontier.clear();
	let max_coord = side - 1;
	for y in 0..side {
		let y_lo = y.saturating_sub(1);
		let y_hi = (y + 1).min(max_coord);
		for x in 0..side {
			let idx = y * side + x;
			if scratch.state[idx] != 0 {
				continue;
			}
			let x_lo = x.saturating_sub(1);
			let x_hi = (x + 1).min(max_coord);
			let mut adjacent = false;
			'neighbor_check: for ny in y_lo..=y_hi {
				let n_row = ny * side;
				for nx in x_lo..=x_hi {
					if scratch.state[n_row + nx] == 2 {
						adjacent = true;
						break 'neighbor_check;
					}
				}
			}
			if adjacent {
				scratch.state[idx] = 1;
				scratch.frontier.push(idx as u32);
			}
		}
	}

	while !scratch.frontier.is_empty() {
		scratch.pending.clear();
		for &idx_u32 in &scratch.frontier {
			let idx = idx_u32 as usize;
			let x = idx % side;
			let y = idx / side;
			let x_lo = x.saturating_sub(1);
			let x_hi = (x + 1).min(max_coord);
			let y_lo = y.saturating_sub(1);
			let y_hi = (y + 1).min(max_coord);

			let mut sum0 = [0.0f32; 4];
			let mut sum1 = [0.0f32; 4];
			let mut sum2 = [0.0f32; 4];
			let mut count = 0.0f32;
			for ny in y_lo..=y_hi {
				let state_row = ny * side;
				let atlas_row = tile_origin + ny * resolution;
				for nx in x_lo..=x_hi {
					if scratch.state[state_row + nx] != 2 {
						continue;
					}
					let target = atlas_row + nx;
					let a = albedo[target];
					let n = normal_depth[target];
					let s = surface[target];
					for channel in 0..4 {
						sum0[channel] += a[channel];
						sum1[channel] += n[channel];
						sum2[channel] += s[channel];
					}
					count += 1.0;
				}
			}
			scratch.pending.push((
				idx_u32,
				sum0.map(|value| value / count),
				sum1.map(|value| value / count),
				sum2.map(|value| value / count),
			));
		}

		scratch.next_frontier.clear();
		for &(idx_u32, mut v0, v1, v2) in &scratch.pending {
			let idx = idx_u32 as usize;
			let x = idx % side;
			let y = idx / side;
			let target = tile_origin + y * resolution + x;
			if keep_albedo_alpha {
				v0[3] = albedo[target][3];
			}
			albedo[target] = v0;
			normal_depth[target] = v1;
			surface[target] = v2;
			scratch.state[idx] = 2;

			let x_lo = x.saturating_sub(1);
			let x_hi = (x + 1).min(max_coord);
			let y_lo = y.saturating_sub(1);
			let y_hi = (y + 1).min(max_coord);
			for ny in y_lo..=y_hi {
				let state_row = ny * side;
				for nx in x_lo..=x_hi {
					let n_idx = state_row + nx;
					if scratch.state[n_idx] == 0 {
						scratch.state[n_idx] = 1;
						scratch.next_frontier.push(n_idx as u32);
					}
				}
			}
		}

		std::mem::swap(&mut scratch.frontier, &mut scratch.next_frontier);
	}
}

/// Encodes linear RGBA texels as 8-bit normalized values.
pub(crate) fn encode_linear(texels: &[[f32; 4]]) -> Vec<u8> {
	texels
		.iter()
		.flat_map(|channels| channels.map(encode_unorm))
		.collect()
}

/// Encodes a value from 0 through 1 in 8 bits.
pub(crate) fn encode_unorm(value: f32) -> u8 {
	(value.clamp(0.0, 1.0) * 255.0).round() as u8
}

/// Encodes a linear value with the sRGB transfer function.
pub(crate) fn encode_srgb(value: f32) -> u8 {
	encode_unorm(utils::color::linear_to_srgb(value.clamp(0.0, 1.0)))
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

	/// Reference O(side³) ring-by-ring dilation used to verify [`dilate_tile_wavefront`] is bit-for-bit identical.
	fn dilate_reference(layer: &mut [[f32; 4]], coverage: &[bool], keeps_alpha: bool, side: usize) {
		let mut filled = coverage.to_vec();
		if !filled.iter().any(|&v| v) {
			return;
		}
		let mut scratch = Vec::new();
		while filled.iter().any(|&v| !v) {
			scratch.clear();
			for y in 0..side {
				for x in 0..side {
					if filled[y * side + x] {
						continue;
					}
					let mut sum = [0.0f32; 4];
					let mut count = 0.0;
					for dy in -1i32..=1 {
						for dx in -1i32..=1 {
							if dx == 0 && dy == 0 {
								continue;
							}
							let (nx, ny) = (x as i32 + dx, y as i32 + dy);
							if nx < 0 || ny < 0 || nx >= side as i32 || ny >= side as i32 {
								continue;
							}
							let n = ny as usize * side + nx as usize;
							if !filled[n] {
								continue;
							}
							for c in 0..4 {
								sum[c] += layer[n][c];
							}
							count += 1.0;
						}
					}
					if count > 0.0 {
						scratch.push((y * side + x, sum.map(|v| v / count)));
					}
				}
			}
			for &(idx, value) in &scratch {
				let alpha = layer[idx][3];
				layer[idx] = value;
				if keeps_alpha {
					layer[idx][3] = alpha;
				}
				filled[idx] = true;
			}
		}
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
	fn wavefront_dilation_matches_reference_bit_for_bit() {
		let side = 16;
		let mut albedo = vec![[0.0; 4]; side * side];
		let mut normal = vec![[0.0; 4]; side * side];
		let mut surface = vec![[0.0; 4]; side * side];
		let mut coverage = vec![false; side * side];

		// Two separated islands with distinct colors/normals so wavefront rings meet and blend.
		for (x, y, a, n, s) in [
			(2, 3, [1.0, 0.2, 0.1, 1.0], [0.2, 0.8, 0.5, 0.4], [0.3, 0.1, 0.9, 0.0]),
			(3, 3, [0.8, 0.4, 0.2, 1.0], [0.4, 0.6, 0.7, 0.6], [0.5, 0.2, 0.8, 0.0]),
			(13, 12, [0.1, 0.9, 0.6, 1.0], [0.9, 0.1, 0.3, 0.2], [0.8, 0.7, 0.4, 0.0]),
		] {
			let i = y * side + x;
			albedo[i] = a;
			normal[i] = n;
			surface[i] = s;
			coverage[i] = true;
		}

		let (mut ref_a, mut ref_n, mut ref_s) = (albedo.clone(), normal.clone(), surface.clone());
		dilate_reference(&mut ref_a, &coverage, true, side);
		dilate_reference(&mut ref_n, &coverage, false, side);
		dilate_reference(&mut ref_s, &coverage, false, side);

		let mut scratch = DilateScratch::new(side);
		dilate_tile_wavefront([&mut albedo, &mut normal, &mut surface], None, true, side, 0, side, &mut scratch);

		assert_eq!(albedo, ref_a);
		assert_eq!(normal, ref_n);
		assert_eq!(surface, ref_s);
	}

	#[test]
	fn albedo_is_stored_as_srgb() {
		assert_eq!(encode_srgb(0.5), 188);
		assert_eq!(encode_srgb(0.0), 0);
		assert_eq!(encode_srgb(1.0), 255);
	}
}
