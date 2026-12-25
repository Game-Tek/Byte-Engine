//! Deterministic CPU texture and sampler fixtures for VM resource operations.

use super::super::*;
use super::value::{lerp_rgba, normalized_linear_axis};
use crate::sampler::{Address, Filter, Reduction, SamplerState};

/// The `Texture` struct provides deterministic CPU texels for shader sampling, image access, and atomic assertions.
#[derive(Debug)]
pub struct Texture {
	pub(in super::super) width: u32,
	pub(in super::super) height: u32,
	pub(in super::super) depth: u32,
	texels: Vec<Texel>,
	mips: Vec<Texture>,
}

#[derive(Clone, Copy, Debug)]
enum Texel {
	Zero,
	Float([f32; 4]),
	U32(u32),
}

impl Texel {
	const fn kind(self) -> &'static str {
		match self {
			Self::Zero => "untyped zero",
			Self::Float(_) => "float RGBA",
			Self::U32(_) => "u32",
		}
	}

	fn float(self) -> Result<[f32; 4], VmError> {
		match self {
			Self::Zero => Ok([0.0; 4]),
			Self::Float(value) => Ok(value),
			value => Err(VmError::TextureFormatMismatch {
				expected: "float RGBA",
				found: value.kind(),
			}),
		}
	}

	fn u32(self) -> Result<u32, VmError> {
		match self {
			Self::Zero => Ok(0),
			Self::U32(value) => Ok(value),
			value => Err(VmError::TextureFormatMismatch {
				expected: "u32",
				found: value.kind(),
			}),
		}
	}
}

/// The `Sampler` struct supplies deterministic sampler state for combined texture bindings in VM tests.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct Sampler {
	reduction_mode: Reduction,
	nearest: bool,
	address: Address,
	/// Whether a coordinate outside `[0, 1)` reads zero instead of following `address`.
	border: bool,
}

impl Sampler {
	/// Creates a linear clamp sampler with the requested reduction mode.
	pub const fn new(reduction_mode: Reduction) -> Self {
		Self {
			reduction_mode,
			nearest: false,
			address: Address::Clamp,
			border: false,
		}
	}

	/// Creates a point clamp sampler, which returns the one texel under the coordinate, like the samplers shaders
	/// bind to read depth images by normalized position.
	pub const fn nearest() -> Self {
		Self {
			nearest: true,
			..Self::new(Reduction::Average)
		}
	}

	/// Creates a point sampler that reads zero outside the image, like the samplers a pass binds with border
	/// addressing so a read off the screen finds no surface.
	pub const fn nearest_border() -> Self {
		Self {
			border: true,
			..Self::nearest()
		}
	}

	/// Returns whether a read at `uv` falls on this sampler's border, where it returns zero.
	fn reads_border(self, uv: [f32; 2]) -> bool {
		self.border && uv.iter().any(|coordinate| !(0.0..1.0).contains(coordinate))
	}
}

/// Samples with the filter, reduction, and address a BESL `sampler` declaration fixes. The VM reads one level, so it
/// leaves the mip filter to the shader compiler.
impl From<SamplerState> for Sampler {
	fn from(state: SamplerState) -> Self {
		Self {
			reduction_mode: state.reduction,
			nearest: state.filter == Filter::Nearest,
			address: state.address,
			border: false,
		}
	}
}

/// Returns the texel that texel `index` of one axis of `size` texels reads under `address`, as GPU samplers resolve
/// indices outside the image: clamp to the edge, wrap around, or wrap with every other repetition reversed.
fn address_texel(index: i64, size: u32, address: Address) -> u32 {
	let size = i64::from(size.max(1));
	let texel = match address {
		Address::Clamp => index.clamp(0, size - 1),
		Address::Repeat => index.rem_euclid(size),
		Address::Mirror => {
			let period_texel = index.rem_euclid(2 * size);
			if period_texel < size {
				period_texel
			} else {
				2 * size - 1 - period_texel
			}
		}
	};
	texel as u32
}

/// Returns the texel a point sampler selects on one axis of `size` texels.
fn nearest_axis(uv: f32, size: u32, address: Address) -> u32 {
	let coordinate = uv * size as f32;
	if !coordinate.is_finite() {
		let index = if coordinate.is_nan() {
			0
		} else if coordinate.is_sign_negative() {
			i64::MIN
		} else {
			i64::MAX
		};
		return address_texel(index, size, address);
	}
	address_texel(coordinate.floor() as i64, size, address)
}

/// Returns the two texels a linear sampler blends on one axis of `size` texels, and the weight of the second.
fn linear_axis(uv: f32, size: u32, address: Address) -> (u32, u32, f32) {
	let coordinate = uv * size as f32 - 0.5;
	if !coordinate.is_finite() {
		let index = if coordinate.is_nan() {
			0
		} else if coordinate.is_sign_negative() {
			i64::MIN
		} else {
			i64::MAX
		};
		let texel = address_texel(index, size, address);
		return (texel, texel, 0.0);
	}
	let low = coordinate.floor();
	let low_index = low as i64;
	(
		address_texel(low_index, size, address),
		address_texel(low_index.saturating_add(1), size, address),
		(coordinate - low).clamp(0.0, 1.0),
	)
}

fn reduce_rgba(samples: [[f32; 4]; 4], reduce: fn(f32, f32) -> f32) -> [f32; 4] {
	std::array::from_fn(|channel| {
		reduce(
			reduce(samples[0][channel], samples[1][channel]),
			reduce(samples[2][channel], samples[3][channel]),
		)
	})
}

impl Texture {
	pub fn new(width: u32, height: u32) -> Result<Self, VmError> {
		Self::new_3d(width, height, 1)
	}

	/// Creates a CPU texture with three-dimensional addressing for VM texture tests.
	pub fn new_3d(width: u32, height: u32, depth: u32) -> Result<Self, VmError> {
		if width == 0 || height == 0 || depth == 0 {
			return Err(VmError::InvalidTextureDimensions { width, height, depth });
		}

		let texel_count = (width as usize)
			.checked_mul(height as usize)
			.and_then(|area| area.checked_mul(depth as usize))
			.ok_or(VmError::TextureTexelCountOverflow { width, height, depth })?;
		texel_count
			.checked_mul(std::mem::size_of::<Texel>())
			.filter(|byte_count| *byte_count <= isize::MAX as usize)
			.ok_or(VmError::TextureTexelCountOverflow { width, height, depth })?;

		// Fallible reservation keeps hostile or accidental dimensions on the VM error path.
		let mut texels = Vec::new();
		texels
			.try_reserve_exact(texel_count)
			.map_err(|_| VmError::TextureTexelCountOverflow { width, height, depth })?;
		texels.resize(texel_count, Texel::Zero);
		Ok(Self {
			width,
			height,
			depth,
			texels,
			mips: Vec::new(),
		})
	}

	/// Creates a `width` by `height` texture that holds the float `texels`, row by row from the top.
	///
	/// # Panics
	///
	/// Panics when `texels` doesn't hold exactly `width * height` texels, or when either extent is zero.
	pub fn from_texels(width: u32, height: u32, texels: &[[f32; 4]]) -> Self {
		assert_eq!(
			texels.len(),
			width as usize * height as usize,
			"Invalid VM texture texels. The most likely cause is a texel list that doesn't match the {width}x{height} extent. Pass one texel for every pixel, row by row."
		);
		let mut texture = Self::new(width, height)
			.unwrap_or_else(|error| panic!("Invalid VM texture extent: {error} Give the texture at least one texel."));
		for (texel, value) in texture.texels.iter_mut().zip(texels) {
			*texel = Texel::Float(*value);
		}
		texture
	}

	/// Adds the next explicit mip level used by CPU shader fixtures.
	pub fn add_mip(&mut self, mip: Texture) {
		self.mips.push(mip);
	}

	fn write_texel(&mut self, coord: [u32; 3], texel: Texel) -> Result<(), VmError> {
		let index = self.texel_index(coord)?;
		self.texels[index] = texel;
		Ok(())
	}

	pub fn write(&mut self, coord: [u32; 2], value: [f32; 4]) -> Result<(), VmError> {
		self.write_texel([coord[0], coord[1], 0], Texel::Float(value))
	}

	/// Writes one texel in a three-dimensional CPU texture.
	pub fn write_3d(&mut self, coord: [u32; 3], value: [f32; 4]) -> Result<(), VmError> {
		self.write_texel(coord, Texel::Float(value))
	}

	/// Writes one unsigned integer texel for integer image and atomic tests.
	pub fn write_u32(&mut self, coord: [u32; 2], value: u32) -> Result<(), VmError> {
		self.write_texel([coord[0], coord[1], 0], Texel::U32(value))
	}

	/// Writes one unsigned integer texel in a three-dimensional CPU texture, such as a lookup table of bit masks.
	pub fn write_u32_3d(&mut self, coord: [u32; 3], value: u32) -> Result<(), VmError> {
		self.write_texel(coord, Texel::U32(value))
	}

	/// Fetches one float texel of mip zero without interpolation.
	pub fn fetch(&self, coord: [u32; 2]) -> Result<[f32; 4], VmError> {
		self.fetch_texel([coord[0], coord[1], 0])
	}

	/// Fetches one float texel of a three-dimensional image without interpolation.
	pub fn fetch_3d(&self, coord: [u32; 3]) -> Result<[f32; 4], VmError> {
		self.fetch_texel(coord)
	}

	/// Fetches one texel from a two-dimensional array layer without interpolation.
	pub(in super::super) fn fetch_layer(&self, coord: [u32; 2], layer: u32) -> Result<Value, VmError> {
		Ok(Value::Vec4F(self.fetch_texel([coord[0], coord[1], layer])?))
	}

	/// Fetches one unsigned integer texel without interpolation.
	pub fn fetch_u32(&self, coord: [u32; 2]) -> Result<u32, VmError> {
		self.unsigned_texel([coord[0], coord[1], 0])
	}

	/// Fetches one texel of mip zero of an integer texture, as the `vec4u` its reads return: the texel in `x`.
	pub(in super::super) fn fetch_unsigned(&self, coord: [u32; 2]) -> Result<Value, VmError> {
		Ok(Value::Vec4U([self.unsigned_texel([coord[0], coord[1], 0])?, 0, 0, 0]))
	}

	/// Returns the four texels around `uv` in mip zero of an integer texture, in the order [`Self::gather`] returns
	/// them.
	pub(in super::super) fn gather_unsigned(&self, uv: [f32; 2]) -> Result<Value, VmError> {
		let (x0, x1, _) = normalized_linear_axis(uv[0], self.width);
		let (y0, y1, _) = normalized_linear_axis(uv[1], self.height);
		Ok(Value::Vec4U([
			self.unsigned_texel([x0, y1, 0])?,
			self.unsigned_texel([x1, y1, 0])?,
			self.unsigned_texel([x1, y0, 0])?,
			self.unsigned_texel([x0, y0, 0])?,
		]))
	}

	/// Selects mip `level`, clamping to the coarsest mip when `level` exceeds the chain.
	fn mip(&self, level: usize) -> &Self {
		match level {
			0 => self,
			level => self.mips.get(level - 1).unwrap_or_else(|| self.mips.last().unwrap_or(self)),
		}
	}

	/// Reads the texel under `uv` in the mip nearest `lod` of an integer texture, clamping to the coarsest mip.
	///
	/// Integer texels aren't filtered, so only the sampler's addressing applies.
	pub(in super::super) fn sample_unsigned(&self, uv: [f32; 2], lod: f32, sampler: Sampler) -> Result<Value, VmError> {
		if sampler.reads_border(uv) {
			return Ok(Value::Vec4U([0; 4]));
		}
		// A nearest mip filter rounds the level, with halves going to the coarser one.
		let level = if lod.is_finite() { (lod + 0.5).floor().max(0.0) as usize } else { 0 };
		let texture = self.mip(level);
		let texel = [
			nearest_axis(uv[0], texture.width, sampler.address),
			nearest_axis(uv[1], texture.height, sampler.address),
			0,
		];
		Ok(Value::Vec4U([texture.unsigned_texel(texel)?, 0, 0, 0]))
	}

	/// Reads the texel under `uvw` in a three-dimensional integer texture, clamping coordinates to its edges.
	pub(in super::super) fn sample_3d_unsigned(&self, uvw: [f32; 3]) -> Result<Value, VmError> {
		let texel = [
			nearest_axis(uvw[0], self.width, Address::Clamp),
			nearest_axis(uvw[1], self.height, Address::Clamp),
			nearest_axis(uvw[2], self.depth, Address::Clamp),
		];
		Ok(Value::Vec4U([self.unsigned_texel(texel)?, 0, 0, 0]))
	}

	/// Returns the first channel of the four texels around `uv` in mip zero of `layer`, in the order GPU gather
	/// returns them: x and y are the quad's second row, left then right, and z and w its first row, right then
	/// left, with rows ordered by v.
	pub fn gather(&self, uv: [f32; 2], layer: u32) -> Result<Value, VmError> {
		let (x0, x1, _) = normalized_linear_axis(uv[0], self.width);
		let (y0, y1, _) = normalized_linear_axis(uv[1], self.height);
		Ok(Value::Vec4F([
			self.fetch_texel([x0, y1, layer])?[0],
			self.fetch_texel([x1, y1, layer])?[0],
			self.fetch_texel([x1, y0, layer])?[0],
			self.fetch_texel([x0, y0, layer])?[0],
		]))
	}

	/// Samples `layer` of the mip that `lod` selects with `sampler`, clamping to the coarsest mip like GPU texture
	/// sampling. A plain 2D sample reads layer zero at LOD zero.
	pub(in super::super) fn sample(&self, uv: [f32; 2], layer: u32, lod: f32, sampler: Sampler) -> Result<Value, VmError> {
		let level = if lod.is_finite() { lod.max(0.0) as usize } else { 0 };
		let texture = self.mip(level);
		if sampler.reads_border(uv) {
			return Ok(Value::Vec4F([0.0; 4]));
		}
		if sampler.nearest {
			let texel = [
				nearest_axis(uv[0], texture.width, sampler.address),
				nearest_axis(uv[1], texture.height, sampler.address),
				layer,
			];
			return Ok(Value::Vec4F(texture.fetch_texel(texel)?));
		}
		let (x0, x1, tx) = linear_axis(uv[0], texture.width, sampler.address);
		let (y0, y1, ty) = linear_axis(uv[1], texture.height, sampler.address);
		let samples = [
			texture.fetch_texel([x0, y0, layer])?,
			texture.fetch_texel([x1, y0, layer])?,
			texture.fetch_texel([x0, y1, layer])?,
			texture.fetch_texel([x1, y1, layer])?,
		];
		let sampled = match sampler.reduction_mode {
			Reduction::Average => {
				let top = lerp_rgba(samples[0], samples[1], tx);
				let bottom = lerp_rgba(samples[2], samples[3], tx);
				lerp_rgba(top, bottom, ty)
			}
			Reduction::Min => reduce_rgba(samples, f32::min),
			Reduction::Max => reduce_rgba(samples, f32::max),
		};
		Ok(Value::Vec4F(sampled))
	}

	/// Samples a three-dimensional texture using trilinear interpolation.
	pub fn sample_3d(&self, uvw: [f32; 3]) -> Result<Value, VmError> {
		let (x0, x1, fx) = normalized_linear_axis(uvw[0], self.width);
		let (y0, y1, fy) = normalized_linear_axis(uvw[1], self.height);
		let (z0, z1, fz) = normalized_linear_axis(uvw[2], self.depth);
		let plane = |z| -> Result<[f32; 4], VmError> {
			Ok(lerp_rgba(
				lerp_rgba(self.fetch_texel([x0, y0, z])?, self.fetch_texel([x1, y0, z])?, fx),
				lerp_rgba(self.fetch_texel([x0, y1, z])?, self.fetch_texel([x1, y1, z])?, fx),
				fy,
			))
		};
		Ok(Value::Vec4F(lerp_rgba(plane(z0)?, plane(z1)?, fz)))
	}

	fn fetch_texel(&self, coord: [u32; 3]) -> Result<[f32; 4], VmError> {
		let index = self.texel_index(coord)?;
		self.texels[index].float()
	}

	fn unsigned_texel(&self, coord: [u32; 3]) -> Result<u32, VmError> {
		let index = self.texel_index(coord)?;
		self.texels[index].u32()
	}

	fn texel_index(&self, coord: [u32; 3]) -> Result<usize, VmError> {
		let [x, y, z] = coord;
		if x >= self.width || y >= self.height || z >= self.depth {
			return Err(VmError::TextureAccessOutOfBounds {
				x,
				y,
				z,
				width: self.width,
				height: self.height,
				depth: self.depth,
			});
		}

		Ok(((z as usize) * self.height as usize + y as usize) * self.width as usize + x as usize)
	}

	pub(in super::super) fn contains_2d(&self, coord: [u32; 2]) -> bool {
		coord[0] < self.width && coord[1] < self.height
	}

	/// Applies an atomic `operation` with `value` to the unsigned texel at `coord` and returns the texel's previous value.
	pub(in super::super) fn atomic(&mut self, operation: AtomicOperation, coord: [u32; 2], value: u32) -> Result<u32, VmError> {
		let index = self.texel_index([coord[0], coord[1], 0])?;
		let previous = self.texels[index].u32()?;
		let updated = expect_u32(&apply_atomic_operation(operation, &Value::U32(previous), &Value::U32(value))?)?;
		self.texels[index] = Texel::U32(updated);
		Ok(previous)
	}
}
