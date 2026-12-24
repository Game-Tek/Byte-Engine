//! Film grain that imitates scanned 35 mm, 16 mm, and 8 mm stock, applied to the display-encoded picture.
//!
//! The grain model follows cinegrain2 by mr-berndt, as published under the MIT license up to commit `fd9e8f3`; see
//! `THIRD_PARTY_NOTICES.md`. White noise is shaped like the scans' grain, a narrow Gaussian blur minus a wide one,
//! pre-baked once on the CPU into a tileable 256×256 `R16F` texture, and changes the picture's density
//! multiplicatively with a five-zone equalizer over luma. Install it with
//! `crate::application::graphics::GraphicsApplication::setup_film_grain_render_pass`.

use ghi::{context::ContextCreate as _, submission::frame::Frame as _};

use crate::{
	core::Entity,
	rendering::{
		Sink,
		render_pass::{RenderFeature, RenderPassBuilder, simple_tile},
		shaders::lookup_textures::create_lookup_texture,
	},
};

/// The `FilmGrainPassSettings` struct sets how strong and how coarse the grain is, and how its strength follows the
/// picture's brightness.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct FilmGrainPassSettings {
	/// The grain strength. `1` matches the scans of real stock on a 50 % grey card; `0` turns the grain off.
	pub level: f32,
	/// The grain size: the narrow blur's standard deviation in pixels of a 2160-pixel-tall picture, scaled with the
	/// sink's height. About `0.4` looks like 35 mm, `1.2` like 16 mm, and `2.7` like 8 mm.
	pub size: f32,
	/// The equalizer gains of the Black, Shadow, Mid, High, and White zones, at luma 0, 0.13, 0.30, 0.60, and 1. `0`
	/// keeps the grain as strong as at mid grey, `-1` removes it, and `3` makes it four times as strong.
	pub zone_gains: [f32; 5],
}

impl Default for FilmGrainPassSettings {
	/// The 35 mm look: fine grain that thins in the highlights, as on the scans.
	fn default() -> Self {
		Self {
			level: 1.0,
			size: 0.37,
			zone_gains: [0.0, 0.65, 0.0, -0.65, -2.0],
		}
	}
}

/// The `FilmGrainShaderData` struct mirrors `FilmGrainParameters` in `film_grain/layouts/grain.besl`.
#[repr(C)]
#[derive(Clone, Copy, Debug, bytemuck::Pod, bytemuck::Zeroable)]
struct FilmGrainShaderData {
	zone_weights: [f32; 4],
	white_weight: f32,
	amplitude: f32,
	uv_scale: f32,
	symmetry: u32,
	offset: [f32; 2],
	_padding: [f32; 2],
}

/// Side length of the periodic two-band film grain texture in texels (power of two; 256×256 `R16F` = 128 KiB).
const GRAIN_TILE_SIDE: usize = 256;
/// Quarter-resolution cell grid side for the periodic wide blur (`GRAIN_TILE_SIDE / 4`).
const WIDE_CELL_SIDE: usize = GRAIN_TILE_SIDE / 4;
/// The picture height, in pixels, at which `size` is measured and the scans were taken.
const REFERENCE_HEIGHT: f32 = 2160.0;
/// How many times wider the wide blur is than the narrow one, fitted to the scans' power spectra.
const WIDE_SCALE: f32 = 8.4;
/// The wide part's share of the difference of blurs, fitted to the scans.
const WIDE_SHARE: f32 = 0.95;
/// The variance, in square pixels, that averaging 4x4 blocks and filtering them back up adds to the wide blur.
const WIDE_FLOOR: f32 = 3.92;
/// Below this standard deviation, in quarter-resolution cells, the wide blur changes nothing visible and is skipped.
const MIN_WIDE_SIGMA: f32 = 0.3;
const MAX_NARROW_RADIUS: usize = 8;
const MAX_WIDE_RADIUS: usize = 16;
/// The smallest narrow standard deviation, in pixels, so the weights stay finite.
const MIN_NARROW_SIGMA: f32 = 0.05;
/// The density exponent per unit-variance grain at level 1 on a 50 % grey card: cinegrain2's grain scale of 0.405
/// times its level reference of 0.210.
const LEVEL_SCALE: f32 = 0.405 * 0.210;

/// PCG output permutation hash for deterministic grain generation and per-frame UV offsets.
fn grain_hash(value: u32) -> u32 {
	let state = value.wrapping_mul(747_796_405).wrapping_add(2_891_336_453);
	let word = ((state >> ((state >> 28).wrapping_add(4))) ^ state).wrapping_mul(277_803_737);
	(word >> 22) ^ word
}

/// Returns one zero-mean, ~1/3-variance draw from four centered 8-bit uniform values.
fn grain_draw(x: usize, y: usize, seed: u32) -> f32 {
	let h = grain_hash((x as u32) ^ grain_hash((y as u32) ^ seed));
	let sum = (h & 255) + ((h >> 8) & 255) + ((h >> 16) & 255) + (h >> 24);
	(sum as f32 + 2.0) * 0.003_906_25 - 2.0
}

/// Computes symmetric 1-D Gaussian weights `[w(0), w(1), ..., w(radius)]` normalized to sum to 1.
fn gaussian_kernel(sigma: f32, radius: usize) -> Vec<f32> {
	let mut weights = Vec::with_capacity(radius + 1);
	let mut total = 1.0f32;
	weights.push(1.0);
	for d in 1..=radius {
		let w = (-0.5 * (d * d) as f32 / (sigma * sigma)).exp();
		weights.push(w);
		total += 2.0 * w;
	}
	for w in &mut weights {
		*w /= total;
	}
	weights
}

/// Runs a periodic separable 2-D Gaussian blur over a `side × side` power-of-two field.
fn periodic_separable_blur(input: &[f32], side: usize, kernel: &[f32]) -> Vec<f32> {
	let mask = side - 1;
	let radius = kernel.len() - 1;
	let mut rows = vec![0.0f32; side * side];
	for y in 0..side {
		let base = y * side;
		for x in 0..side {
			let mut sum = input[base + x] * kernel[0];
			for (d, &w) in kernel.iter().enumerate().skip(1) {
				sum += (input[base + ((x.wrapping_sub(d)) & mask)] + input[base + ((x + d) & mask)]) * w;
			}
			rows[base + x] = sum;
		}
	}
	if radius == 0 {
		return rows;
	}
	let mut out = vec![0.0f32; side * side];
	for y in 0..side {
		for x in 0..side {
			let mut sum = rows[y * side + x] * kernel[0];
			for (d, &w) in kernel.iter().enumerate().skip(1) {
				sum += (rows[((y.wrapping_sub(d)) & mask) * side + x] + rows[((y + d) & mask) * side + x]) * w;
			}
			out[y * side + x] = sum;
		}
	}
	out
}

/// Pre-bakes a periodic `GRAIN_TILE_SIDE × GRAIN_TILE_SIDE` two-band scanned film-grain field at the 2160-pixel
/// reference height, normalized to exact zero mean and unit variance.
fn generate_grain_field(size: f32) -> Vec<f32> {
	let narrow_sigma = size.max(MIN_NARROW_SIGMA);
	let narrow_radius = ((2.5 * narrow_sigma).ceil() as usize).min(MAX_NARROW_RADIUS);

	let wide_pixels = WIDE_SCALE * narrow_sigma;
	let wide_sigma = (wide_pixels * wide_pixels - WIDE_FLOOR).max(0.0).sqrt() * 0.25;
	let (wide_sigma, wide_radius) = if wide_sigma < MIN_WIDE_SIGMA {
		(1.0, 0)
	} else {
		(wide_sigma, ((2.5 * wide_sigma).ceil() as usize).min(MAX_WIDE_RADIUS))
	};

	let mut noise = vec![0.0f32; GRAIN_TILE_SIDE * GRAIN_TILE_SIDE];
	for y in 0..GRAIN_TILE_SIDE {
		for x in 0..GRAIN_TILE_SIDE {
			noise[y * GRAIN_TILE_SIDE + x] = grain_draw(x, y, 0x51A7_E9C3);
		}
	}
	// Downsample into 64×64 quarter-resolution cells for the periodic wide band.
	let mut cells = vec![0.0f32; WIDE_CELL_SIDE * WIDE_CELL_SIDE];
	for cy in 0..WIDE_CELL_SIDE {
		for cx in 0..WIDE_CELL_SIDE {
			let mut sum = 0.0f32;
			for dy in 0..4 {
				let row = (cy * 4 + dy) * GRAIN_TILE_SIDE + cx * 4;
				sum += noise[row] + noise[row + 1] + noise[row + 2] + noise[row + 3];
			}
			cells[cy * WIDE_CELL_SIDE + cx] = sum * 0.0625;
		}
	}

	let narrow = periodic_separable_blur(&noise, GRAIN_TILE_SIDE, &gaussian_kernel(narrow_sigma, narrow_radius));
	let wide_cells = periodic_separable_blur(&cells, WIDE_CELL_SIDE, &gaussian_kernel(wide_sigma, wide_radius));

	let wide_mask = WIDE_CELL_SIDE - 1;
	let mut field = vec![0.0f32; GRAIN_TILE_SIDE * GRAIN_TILE_SIDE];
	let mut sum = 0.0f64;
	for y in 0..GRAIN_TILE_SIDE {
		let wy = (y as f32 + 0.5) * 0.25 - 0.5;
		let y0 = wy.floor() as isize;
		let fy = wy - y0 as f32;
		let cy0 = (y0 as usize) & wide_mask;
		let cy1 = (y0 + 1) as usize & wide_mask;
		for x in 0..GRAIN_TILE_SIDE {
			let wx = (x as f32 + 0.5) * 0.25 - 0.5;
			let x0 = wx.floor() as isize;
			let fx = wx - x0 as f32;
			let cx0 = (x0 as usize) & wide_mask;
			let cx1 = (x0 + 1) as usize & wide_mask;
			let top = wide_cells[cy0 * WIDE_CELL_SIDE + cx0] * (1.0 - fx) + wide_cells[cy0 * WIDE_CELL_SIDE + cx1] * fx;
			let bot = wide_cells[cy1 * WIDE_CELL_SIDE + cx0] * (1.0 - fx) + wide_cells[cy1 * WIDE_CELL_SIDE + cx1] * fx;
			let wide = top * (1.0 - fy) + bot * fy;
			let value = narrow[y * GRAIN_TILE_SIDE + x] - WIDE_SHARE * wide;
			field[y * GRAIN_TILE_SIDE + x] = value;
			sum += f64::from(value);
		}
	}

	let count = field.len() as f64;
	let mean = sum / count;
	let variance = field
		.iter()
		.map(|&v| {
			let d = f64::from(v) - mean;
			d * d
		})
		.sum::<f64>()
		/ count;
	let inv_std = variance.max(1e-12).sqrt().recip() as f32;
	let mean = mean as f32;
	for v in &mut field {
		*v = (*v - mean) * inv_std;
	}
	field
}

/// Encodes a grain field into compact `R16F` bytes for [`create_lookup_texture`].
fn encode_grain_r16f(field: &[f32]) -> Vec<u8> {
	let mut bytes = Vec::with_capacity(field.len() * 2);
	for &value in field {
		bytes.extend_from_slice(&half::f16::from_f32(value).to_le_bytes());
	}
	bytes
}

/// Builds the grain constants for a sink `height` pixels tall, for the frame numbered `frame`.
fn film_grain_shader_data(settings: &FilmGrainPassSettings, height: u32, frame: u32) -> FilmGrainShaderData {
	let [black, shadow, mid, high, white] = settings.zone_gains.map(|gain| 1.0 + gain);
	let mid_grey = zone_weight_at_mid_grey(mid, high).max(0.05);
	let seed = frame.wrapping_mul(0x9E37_79B9);
	let hash = grain_hash(seed);
	let ox = (hash & (GRAIN_TILE_SIDE as u32 - 1)) as f32 / GRAIN_TILE_SIDE as f32;
	let oy = ((hash >> 8) & (GRAIN_TILE_SIDE as u32 - 1)) as f32 / GRAIN_TILE_SIDE as f32;

	FilmGrainShaderData {
		zone_weights: [black / mid_grey, shadow / mid_grey, mid / mid_grey, high / mid_grey],
		white_weight: white / mid_grey,
		amplitude: settings.level.max(0.0) * LEVEL_SCALE * downscale_retention(settings.size, height),
		uv_scale: (REFERENCE_HEIGHT / height.max(1) as f32) / GRAIN_TILE_SIDE as f32,
		symmetry: (hash >> 16) & 7,
		offset: [ox, oy],
		_padding: [0.0; 2],
	}
}

/// Returns the equalizer weight at luma 0.5, which lies between the Mid zone at 0.30 and the High zone at 0.60.
fn zone_weight_at_mid_grey(mid: f32, high: f32) -> f32 {
	let t: f32 = (0.5 - 0.30) / 0.30;
	let eased = t * t * (3.0 - 2.0 * t);
	(mid + (high - mid) * eased).max(0.0)
}

/// Returns the share of the 2160-pixel grain's standard deviation that a picture `height` pixels tall can show.
fn downscale_retention(size: f32, height: u32) -> f32 {
	const MAX_TAPS: usize = 24;
	const MAX_RADIUS: usize = MAX_NARROW_RADIUS;

	let factor = REFERENCE_HEIGHT / height.max(1) as f32;
	if factor <= 1.0 {
		return 1.0;
	}
	let factor = factor.min(0.5 * (MAX_TAPS - 2) as f32);
	let sigma = size.max(MIN_NARROW_SIGMA);
	let radius = ((2.5 * sigma).ceil() as usize).min(MAX_RADIUS);

	let weight = |distance: usize| (-0.5 * (distance * distance) as f32 / (sigma * sigma)).exp();
	let mut correlation = [0.0f32; 2 * MAX_RADIUS + 1];
	for (lag, value) in correlation.iter_mut().enumerate().take(2 * radius + 1) {
		*value = (-(radius as isize)..=radius as isize)
			.filter(|tap| (tap + lag as isize).unsigned_abs() <= radius)
			.map(|tap| weight(tap.unsigned_abs()) * weight((tap + lag as isize).unsigned_abs()))
			.sum();
	}
	let zero_lag = correlation[0];
	correlation.iter_mut().for_each(|value| *value /= zero_lag);

	let hermite = |x: f32| {
		let x = x.abs();
		if x < 1.0 { (2.0 * x - 3.0) * x * x + 1.0 } else { 0.0 }
	};
	let variance: f32 = (0..8)
		.map(|phase| {
			let center = (phase as f32 + 0.5) / 8.0;
			let first = (center - factor).floor() as isize + 1;
			let mut taps = [0.0f32; MAX_TAPS];
			for (index, tap) in taps.iter_mut().enumerate() {
				*tap = hermite(((first + index as isize) as f32 - center) / factor);
			}
			let total: f32 = taps.iter().sum();
			let mut sample = 0.0;
			for (t, a) in taps.iter().enumerate() {
				for (u, b) in taps.iter().enumerate() {
					let lag = t.abs_diff(u);
					if lag <= 2 * radius {
						sample += a * b * correlation[lag];
					}
				}
			}
			sample / (total * total)
		})
		.sum();
	(variance / 8.0).clamp(0.0, 1.0)
}

/// The `FilmGrainPass` struct gives a finished, display-encoded picture the grain of scanned film stock.
///
/// It is the last image effect before overlays: install it with
/// `crate::application::graphics::GraphicsApplication::setup_film_grain_render_pass` after tone mapping, color grading, and
/// anti-aliasing, so none of them smooths the grain away, and before the UI, so the UI stays clean. Each frame shifts
/// and rotates a pre-baked tileable 256×256 `R16F` two-band grain texture, avoiding per-tile workgroup memory and
/// barriers in fused post-process passes. Toggle it at runtime with `render.pass.film-grain`.
pub struct FilmGrainPass {
	settings: FilmGrainPassSettings,
	resources: [simple_tile::Resource; 2],
	parameters: ghi::BufferHandle<FilmGrainShaderData>,
	frame: u32,
	/// Cached height-dependent grain constants, recomputed only when the sink height changes.
	cached: Option<(u32, FilmGrainShaderData)>,
}

impl Entity for FilmGrainPass {}

/// The `FilmGrain` struct registers film grain with the settings every sink's [`FilmGrainPass`] draws with.
///
/// Register it with `crate::rendering::Renderer::add_pixel_step` and [`FilmGrainPass::PIPELINE`], or with
/// `crate::application::graphics::GraphicsApplication::setup_film_grain_render_pass`.
pub struct FilmGrain {
	pub settings: FilmGrainPassSettings,
}

impl RenderFeature for FilmGrain {
	type Pass = FilmGrainPass;

	fn name(&self) -> &'static str {
		"film-grain"
	}

	fn create_pass(&mut self, builder: &mut RenderPassBuilder) -> FilmGrainPass {
		FilmGrainPass::new(builder, self.settings)
	}
}

impl FilmGrainPass {
	/// The step's own pipeline, which fusions name it by.
	pub const PIPELINE: &'static str = "byte_engine/rendering/film_grain/apply.pipeline";

	/// Creates the grain step with `settings` and uploads its tileable 256×256 `R16F` two-band grain texture.
	pub fn new(render_pass_builder: &mut RenderPassBuilder, settings: FilmGrainPassSettings) -> Self {
		let parameters = render_pass_builder.create_parameters("Film Grain Parameters");
		let field = generate_grain_field(settings.size);
		let bytes = encode_grain_r16f(&field);
		let (context, pending) = render_pass_builder.context_and_pending();
		let texture = create_lookup_texture(
			context,
			pending,
			ghi::resources::image::Builder::new(ghi::Formats::R16F, ghi::Uses::Image)
				.name("Film Grain Tile")
				.extent(utils::Extent::rectangle(GRAIN_TILE_SIDE as u32, GRAIN_TILE_SIDE as u32)),
			&bytes,
		);
		let sampler = context.build_sampler(
			ghi::resources::sampler::Builder::new()
				.filtering_mode(ghi::FilteringModes::Linear)
				.mip_map_mode(ghi::FilteringModes::Closest)
				.addressing_mode(ghi::SamplerAddressingModes::Repeat),
		);
		Self {
			settings,
			resources: [
				simple_tile::Resource::buffer("grain_parameters", parameters),
				simple_tile::Resource::combined_image_sampler("grain_texture", texture, sampler, ghi::Layouts::Read),
			],
			parameters,
			frame: 0,
			cached: None,
		}
	}
}

impl crate::rendering::render_pass::pixel_steps::PixelStep<FilmGrain> for FilmGrainPass {
	fn output(&self) -> &'static str {
		"Film Grain"
	}

	fn resources(&self) -> &[simple_tile::Resource] {
		&self.resources
	}

	fn prepare(&mut self, _feature: &mut FilmGrain, frame: &mut ghi::implementation::Frame, sink: &Sink) -> bool {
		if self.settings.level <= 0.0 {
			return false;
		}
		let height = sink.extent().height();
		self.frame = self.frame.wrapping_add(1);
		let mut data = match self.cached {
			Some((cached_height, data)) if cached_height == height => data,
			_ => {
				let data = film_grain_shader_data(&self.settings, height, self.frame);
				self.cached = Some((height, data));
				data
			}
		};
		let hash = grain_hash(self.frame.wrapping_mul(0x9E37_79B9));
		data.offset = [
			(hash & (GRAIN_TILE_SIDE as u32 - 1)) as f32 / GRAIN_TILE_SIDE as f32,
			((hash >> 8) & (GRAIN_TILE_SIDE as u32 - 1)) as f32 / GRAIN_TILE_SIDE as f32,
		];
		data.symmetry = (hash >> 16) & 7;
		*frame.map(self.parameters) = data;
		true
	}
}

#[cfg(test)]
mod tests {
	use besl::vm::{Texture, Value};

	use super::*;
	use crate::rendering::shaders::shader_vm_test::{
		compile, empty_image, link_pixel_chain, rgba, tile_config, tile_lanes, tiles,
	};

	/// The tile and lanes per side of the grain pass, as `apply.besl.bead` declares them.
	const TILE: u32 = 16;

	/// Runs the grain pixel step over a `size` by `size` scene with `settings` and `data`, as `FilmGrainPass` records it.
	fn grain(size: u32, scene: &[[f32; 4]], settings: &FilmGrainPassSettings, data: &FilmGrainShaderData) -> Texture {
		let builtins = besl::Builtins::new();
		let linked = link_pixel_chain(&builtins, &["film_grain/apply.besl"]);
		let program = compile(&linked);
		let mut parameters = program.buffer("grain_parameters");
		for (name, value) in [
			("zone_weights", Value::Vec4F(data.zone_weights)),
			("white_weight", Value::F32(data.white_weight)),
			("amplitude", Value::F32(data.amplitude)),
			("uv_scale", Value::F32(data.uv_scale)),
			("symmetry", Value::U32(data.symmetry)),
			("offset", Value::Vec2F(data.offset)),
		] {
			parameters.write(name, value).expect(
				"Failed to initialize film grain parameters. The most likely cause is a changed production buffer layout.",
			);
		}

		let field = generate_grain_field(settings.size);
		let grain_texels: Vec<[f32; 4]> = field.into_iter().map(|v| [v, 0.0, 0.0, 1.0]).collect();
		let mut grain_texture = Texture::from_texels(GRAIN_TILE_SIDE as u32, GRAIN_TILE_SIDE as u32, &grain_texels);
		let mut scene = Texture::from_texels(size, size, scene);
		let mut result = empty_image(size, size);
		for position in tiles(TILE, [size, size]) {
			let mut descriptors = program.bindings();
			descriptors.bind_texture("source", &mut scene);
			descriptors.bind_output_image(0, &mut result);
			descriptors.bind_buffer("grain_parameters", &mut parameters);
			descriptors.bind_texture("grain_texture", &mut grain_texture);
			program
				.run_workgroup(
					&mut descriptors,
					&tile_config(position, TILE, [size, size]),
					&tile_lanes(position, TILE),
				)
				.expect(
					"Failed to execute a film grain tile with the BESL VM. The most likely cause is invalid shader bindings.",
				);
		}
		result
	}

	/// Verifies that on a 50 % grey card the grain changes density by `amplitude` standard deviations around no
	/// change, which is what makes level 1 as strong as the scans.
	#[test]
	fn grey_card_grain_has_unit_variance_density() {
		const SIZE: u32 = 96;
		// 16 mm grain at the scans' height, so both blurs span several texels of the small fixture.
		let settings = FilmGrainPassSettings {
			size: 1.2,
			..Default::default()
		};
		let data = film_grain_shader_data(&settings, 2160, 7);
		let result = grain(SIZE, &vec![[0.5, 0.5, 0.5, 1.0]; (SIZE * SIZE) as usize], &settings, &data);

		let grains: Vec<f32> = (0..SIZE * SIZE)
			.map(|index| (rgba(&result, [index % SIZE, index / SIZE])[1] / 0.5).ln() / data.amplitude)
			.collect();
		let mean = grains.iter().sum::<f32>() / grains.len() as f32;
		let deviation = (grains.iter().map(|grain| (grain - mean).powi(2)).sum::<f32>() / grains.len() as f32).sqrt();
		assert!(
			mean.abs() < 0.1 && (deviation - 1.0).abs() < 0.15,
			"Grey-card grain has mean {mean} and standard deviation {deviation}, not 0 and 1. The most likely cause is a normalization that no longer matches the blurs."
		);
	}

	/// Verifies that with the default zones, white takes no grain and mid grey does.
	#[test]
	fn default_zones_leave_white_clean() {
		const SIZE: u32 = 16;
		let settings = FilmGrainPassSettings::default();
		let data = film_grain_shader_data(&settings, 2160, 3);
		let scene: Vec<[f32; 4]> = (0..SIZE * SIZE)
			.map(|index| {
				if index % SIZE < SIZE / 2 {
					[1.0; 4]
				} else {
					[0.5, 0.5, 0.5, 1.0]
				}
			})
			.collect();
		let result = grain(SIZE, &scene, &settings, &data);

		for y in 0..SIZE {
			assert_eq!(rgba(&result, [1, y]), [1.0; 4], "White took grain in row {y}.");
		}
		assert!(
			(0..SIZE).any(|y| rgba(&result, [SIZE - 2, y])[1] != 0.5),
			"Mid grey took no grain. The most likely cause is a zero amplitude or zone weight."
		);
	}

	/// Verifies that a picture at the scans' height, or taller, shows all of their grain, and a shorter one shows less,
	/// fine grain losing more than coarse grain.
	#[test]
	fn shorter_pictures_show_less_fine_grain() {
		assert_eq!(downscale_retention(0.37, 2160), 1.0);
		assert_eq!(downscale_retention(0.37, 4320), 1.0);

		let fine = downscale_retention(0.37, 1080);
		let coarse = downscale_retention(2.7, 1080);
		assert!(
			0.0 < fine && fine < coarse && coarse < 1.0,
			"Downscaled grain retention is out of order: fine {fine}, coarse {coarse}. The most likely cause is an autocorrelation computed over the wrong lags. Compare it with cinegrain2's grain amplitude pass."
		);
	}
}
