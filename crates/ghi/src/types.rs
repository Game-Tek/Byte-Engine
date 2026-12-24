#[derive(Clone, Copy, PartialEq, Eq, Hash, Debug)]
/// A resource layout required by GPU work.
pub enum Layouts {
	/// No specific layout is required.
	Undefined,
	/// The image will be used as render target.
	RenderTarget,
	/// The resource will be used in a transfer operation.
	Transfer,
	/// The resource will be used as a presentation source.
	Present,
	/// The resource will be used as a read only sample source.
	Read,
	/// The resource will be used as a read/write storage.
	General,
	/// Indirect.
	Indirect,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
/// A texture filtering mode used by samplers.
pub enum FilteringModes {
	/// Closest mode filtering. Rounds floating point coordinates to the nearest pixel.
	Closest,
	/// Linear mode filtering. Blends samples linearly across neighbouring pixels.
	Linear,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
/// A rule for combining neighboring texels during image sampling.
pub enum SamplingReductionModes {
	/// The average of the samples. Weighted by the proximity of the sample to the sample point.
	WeightedAverage,
	/// The minimum of the samples is taken.
	Min,
	/// The maximum of the samples is taken.
	Max,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
/// A sampler rule for coordinates outside an image.
pub enum SamplerAddressingModes {
	/// Repeat mode addressing.
	Repeat,
	/// Mirror mode addressing.
	Mirror,
	/// Clamp mode addressing.
	Clamp,
	/// Border mode addressing: a coordinate outside the image reads zero in every channel but alpha.
	Border {
		/// Whether the sampled image uses integer texels (e.g. [`Formats::U32`]), required for Vulkan typed border color.
		integer: bool,
	},
}

bitflags::bitflags! {
	#[derive(Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Hash, Debug)]
	/// Bit flags for the available resource uses.
	pub struct Uses : u32 {
		/// Resource will be used as a vertex buffer.
		const Vertex = 1 << 0;
		/// Resource will be used as an index buffer.
		const Index = 1 << 1;
		/// Resource will be used as a uniform buffer.
		const Uniform = 1 << 2;
		/// Resource will be used as a storage buffer.
		const Storage = 1 << 3;
		/// Resource will be used as an indirect buffer.
		const Indirect = 1 << 4;
		/// Resource will be used as an image.
		const Image = 1 << 5;
		/// Resource will be used as a render target.
		const RenderTarget = 1 << 6;
		/// Resource will be used as an input attachment.
		const InputAttachment = 1 << 15;
		/// Storage image updated via atomics (`image_atomic_max`); combine with [`Self::Storage`] (u32 images only).
		const Atomic = 1 << 16;
		/// Pass-local attachment (discard load/store, single copy) read via [`crate::submission::command_buffer::RasterizationRenderPassMode::read_attachments`]; combine with [`Self::RenderTarget`] and [`Self::InputAttachment`].
		const Transient = 1 << 17;
		/// `U8` per-tile shading-rate attachment (check [`crate::context::Context::shading_rate_support`], attach via [`crate::AttachmentInformation::shading_rate`], write via [`Self::Storage`]).
		const ShadingRate = 1 << 18;
		/// Resource will be used as a depth stencil.
		const DepthStencil = 1 << 7;
		/// Resource will be used as a transfer source.
		const TransferSource = 1 << 9;
		/// Resource will be used as a transfer destination.
		const TransferDestination = 1 << 10;
		/// The buffer holds geometry that acceleration structures are built from.
		const AccelerationStructureBuild = 1 << 13;

		const Clear = 1 << 14;

		/// Resource will be used as a source for a blit operation.
		const BlitSource = 1 << 9;
		/// Resource will be used as a destination for a blit operation.
		const BlitDestination = 1 << 10;
	}
}

bitflags::bitflags! {
	#[derive(Clone, Copy, PartialEq, Eq, Hash, Debug)]
	/// Bit flags for the available pipeline stages.
	pub struct Stages : u64 {
		/// No stage.
		const NONE = 0b0;
		/// The vertex stage.
		const VERTEX = 1 << 1;
		const INDEX = 1 << 2;
		/// The task stage.
		const TASK = 1 << 3;
		/// The mesh shader execution stage.
		const MESH = 1 << 4;
		/// The fragment stage.
		const FRAGMENT = 1 << 5;
		/// The compute stage.
		const COMPUTE = 1 << 6;
		/// The transfer stage.
		const TRANSFER = 1 << 7;
		/// The presentation stage.
		const PRESENTATION = 1 << 8;
		/// The host stage.
		const HOST = 1 << 9;
		/// The shader write stage.
		const SHADER_WRITE = 1 << 10;
		/// The ray generation stage.
		const RAYGEN = 1 << 11;
		/// The closest hit stage.
		const CLOSEST_HIT = 1 << 12;
		/// The tile stage, which runs a tile function inside a render pass. See [`ShaderTypes::Tile`].
		const TILE = 1 << 13;
		/// The acceleration structure build stage.
		const ACCELERATION_STRUCTURE_BUILD = 1 << 17;
		/// The last or bottom stage.
		const LAST = 1 << 63;
	}
}

#[derive(Clone, Copy)]
struct FormatInfo {
	encoding: Option<Encodings>,
	bits: ChannelBitSize,
	layout: ChannelLayout,
	size: usize,
}

macro_rules! define_formats {
	(
		$(#[$enum_meta:meta])*
		pub enum Formats {
			$(
				$(#[$meta:meta])*
				$variant:ident => ($encoding:expr, $bits:ident, $layout:ident, $size:expr),
			)*
		}
	) => {
		$(#[$enum_meta])*
		pub enum Formats {
			$(
				$(#[$meta])*
				$variant,
			)*
		}

		impl Formats {
			/// Every format, for backends building per-format device tables (e.g. DX12).
			pub const ALL: [Self; { 0 $(+ { let _ = Self::$variant; 1 })* }] = [$(Self::$variant),*];

			const fn info(self) -> FormatInfo {
				match self {
					$(
						Self::$variant => FormatInfo {
							encoding: $encoding,
							bits: ChannelBitSize::$bits,
							layout: ChannelLayout::$layout,
							size: $size,
						},
					)*
				}
			}
		}
	};
}

define_formats! {
	#[derive(PartialEq, Eq, Hash, Clone, Copy, Debug)]
	/// Backend-agnostic texel storage format (1–4ch 8/16/32-bit float/norm/sRGB, [`Self::RGBu11u11u10`], swapchain [`Self::BGRAu8`]/[`Self::BGRAsRGB`], depth, uint, BC5/BC7).
	/// Metal widens 3-channel formats to 4 channels and maps some 8/32-bit formats to nearest native equivalents.
	pub enum Formats {
		/// 8 bit unsigned per component floating point R.
		R8F => (Some(Encodings::FloatingPoint), Bits8, R, 1),
		/// 8 bit unsigned normalized R.
		R8UNORM => (Some(Encodings::UnsignedNormalized), Bits8, R, 1),
		/// 8 bit signed normalized R.
		R8SNORM => (Some(Encodings::SignedNormalized), Bits8, R, 1),
		/// 8 bit sRGB R.
		R8sRGB => (Some(Encodings::sRGB), Bits8, R, 1),

		/// 16 bit unsigned per component floating point R.
		R16F => (Some(Encodings::FloatingPoint), Bits16, R, 2),
		/// 16 bit unsigned normalized R.
		R16UNORM => (Some(Encodings::UnsignedNormalized), Bits16, R, 2),
		/// 16 bit signed normalized R.
		R16SNORM => (Some(Encodings::SignedNormalized), Bits16, R, 2),
		/// 16 bit sRGB R.
		R16sRGB => (Some(Encodings::sRGB), Bits16, R, 2),

		/// 32 bit unsigned per component floating point R.
		R32F => (Some(Encodings::FloatingPoint), Bits32, R, 4),
		/// 32 bit unsigned normalized R.
		R32UNORM => (Some(Encodings::UnsignedNormalized), Bits32, R, 4),
		/// 32 bit signed normalized R.
		R32SNORM => (Some(Encodings::SignedNormalized), Bits32, R, 4),
		/// 32 bit sRGB R.
		R32sRGB => (Some(Encodings::sRGB), Bits32, R, 4),

		/// 8 bit unsigned per component floating point RG.
		RG8F => (Some(Encodings::FloatingPoint), Bits8, RG, 2),
		/// 8 bit unsigned normalized RG.
		RG8UNORM => (Some(Encodings::UnsignedNormalized), Bits8, RG, 2),
		/// 8 bit signed normalized RG.
		RG8SNORM => (Some(Encodings::SignedNormalized), Bits8, RG, 2),
		/// 8 bit sRGB RG.
		RG8sRGB => (Some(Encodings::sRGB), Bits8, RG, 2),

		/// 16 bit unsigned per component floating point RG.
		RG16F => (Some(Encodings::FloatingPoint), Bits16, RG, 4),
		/// 16 bit unsigned normalized RG.
		RG16UNORM => (Some(Encodings::UnsignedNormalized), Bits16, RG, 4),
		/// 16 bit signed normalized RG.
		RG16SNORM => (Some(Encodings::SignedNormalized), Bits16, RG, 4),
		/// 16 bit sRGB RG.
		RG16sRGB => (Some(Encodings::sRGB), Bits16, RG, 4),

		/// 8 bit unsigned per component floating point RGB.
		RGB8F => (Some(Encodings::FloatingPoint), Bits8, RGB, 3),
		/// 8 bit unsigned normalized RGB.
		RGB8UNORM => (Some(Encodings::UnsignedNormalized), Bits8, RGB, 3),
		/// 8 bit signed normalized RGB.
		RGB8SNORM => (Some(Encodings::SignedNormalized), Bits8, RGB, 3),
		/// 8 bit sRGB RGB.
		RGB8sRGB => (Some(Encodings::sRGB), Bits8, RGB, 3),

		/// 16 bit unsigned per component floating point RGB.
		RGB16F => (Some(Encodings::FloatingPoint), Bits16, RGB, 6),
		/// 16 bit unsigned normalized RGB.
		RGB16UNORM => (Some(Encodings::UnsignedNormalized), Bits16, RGB, 6),
		/// 16 bit signed normalized RGB.
		RGB16SNORM => (Some(Encodings::SignedNormalized), Bits16, RGB, 6),
		/// 16 bit sRGB RGB.
		RGB16sRGB => (Some(Encodings::sRGB), Bits16, RGB, 6),

		/// 8 bit unsigned per component floating point RGBA.
		RGBA8F => (Some(Encodings::FloatingPoint), Bits8, RGBA, 4),
		/// 8 bit unsigned normalized RGBA.
		RGBA8UNORM => (Some(Encodings::UnsignedNormalized), Bits8, RGBA, 4),
		/// 8 bit signed normalized RGBA.
		RGBA8SNORM => (Some(Encodings::SignedNormalized), Bits8, RGBA, 4),
		/// 8 bit sRGB RGBA.
		RGBA8sRGB => (Some(Encodings::sRGB), Bits8, RGBA, 4),

		/// 16 bit unsigned per component floating point RGBA.
		RGBA16F => (Some(Encodings::FloatingPoint), Bits16, RGBA, 8),
		/// 16 bit unsigned normalized RGBA.
		RGBA16UNORM => (Some(Encodings::UnsignedNormalized), Bits16, RGBA, 8),
		/// 16 bit signed normalized RGBA.
		RGBA16SNORM => (Some(Encodings::SignedNormalized), Bits16, RGBA, 8),
		/// 16 bit sRGB RGBA.
		RGBA16sRGB => (Some(Encodings::sRGB), Bits16, RGBA, 8),

		/// Packed unsigned floating point RGB with 11 bit R and G and 10 bit B (R11G11B10F).
		RGBu11u11u10 => (Some(Encodings::FloatingPoint), Bits11_11_10, RGB, 4),
		/// 8 bit unsigned per component normalized BGRA.
		BGRAu8 => (Some(Encodings::UnsignedNormalized), Bits8, BGRA, 4),
		/// 8 bit sRGB RGBA.
		BGRAsRGB => (Some(Encodings::sRGB), Bits8, BGRA, 4),
		/// 16 bit unsigned normalized depth.
		Depth16 => (Some(Encodings::UnsignedNormalized), Bits16, Depth, 2),
		/// 32 bit float depth.
		Depth32 => (Some(Encodings::FloatingPoint), Bits32, Depth, 4),
		/// 32 bit unsigned integer.
		U32 => (None, Bits32, Packed, 4),
		/// 16 bit unsigned integer, such as a texel of bit flags a shader reads unfiltered.
		U16 => (None, Bits16, Packed, 2),
		/// 8 bit unsigned integer.
		U8 => (None, Bits8, Packed, 1),
		/// BC5 block compressed format (unsigned normalized).
		BC5 => (None, Compressed, BC, 1),
		/// BC5 block compressed format (signed normalized) for normal maps.
		BC5SNORM => (Some(Encodings::SignedNormalized), Compressed, BC, 1),
		/// BC7 block compressed format.
		BC7 => (None, Compressed, BC, 1),
		/// BC7 block compressed sRGB format.
		BC7SRGB => (Some(Encodings::sRGB), Compressed, BC, 1),
	}
}

impl Formats {
	/// Returns whether this format can be used as a depth attachment.
	pub const fn is_depth(self) -> bool {
		matches!(self, Self::Depth16 | Self::Depth32)
	}

	/// Returns whether texels are unsigned integers (must be sampled unfiltered via [`FilteringModes::Closest`]).
	pub const fn is_unsigned_integer(self) -> bool {
		matches!(self, Self::U32 | Self::U16 | Self::U8)
	}

	/// Returns the byte size of one compressed block for BC formats.
	pub fn bc_bytes_per_block(&self) -> Option<u32> {
		match self {
			Formats::BC5 | Formats::BC5SNORM | Formats::BC7 | Formats::BC7SRGB => Some(16),
			_ => None,
		}
	}

	/// Compact `(bytes_per_row, rows, total_bytes)` for one level (BC rounds up to 4x4 blocks, min 1); `None` on overflow.
	fn checked_compact_copy_layout(&self, width: u32, height: u32) -> Option<(usize, usize, usize)> {
		let (bytes_per_row, row_count) = match self.bc_bytes_per_block() {
			Some(bytes_per_block) => (
				usize::try_from(width.max(1).div_ceil(4))
					.ok()?
					.checked_mul(bytes_per_block as usize)?,
				usize::try_from(height.max(1).div_ceil(4)).ok()?,
			),
			None => (
				usize::try_from(width).ok()?.checked_mul(self.size())?,
				usize::try_from(height).ok()?,
			),
		};
		Some((bytes_per_row, row_count, bytes_per_row.checked_mul(row_count)?))
	}

	/// Compact `(bytes_per_row, rows, total_bytes)` for one level; use [`Self::copy_layout`] if extent may be empty.
	pub fn compact_copy_layout(&self, width: u32, height: u32) -> (usize, usize, usize) {
		self.checked_compact_copy_layout(width, height).expect(
			"Texture copy layout overflowed. The most likely cause is an image extent too large for the host address space.",
		)
	}

	/// Compact 2D copy layout clamping empty extents to 1 texel (returns `None` on overflow; pad with `image::aligned_copy_pitches`).
	pub fn copy_layout(&self, extent: utils::Extent) -> Option<(usize, usize, usize)> {
		self.checked_compact_copy_layout(extent.width().max(1), extent.height().max(1))
	}

	/// Returns the encoding of the format.
	pub fn encoding(&self) -> Option<Encodings> {
		self.info().encoding
	}

	/// Returns the channel bit size of the format.
	pub fn channel_bit_size(&self) -> ChannelBitSize {
		self.info().bits
	}

	/// Returns the channel layout of the format.
	pub fn channel_layout(&self) -> ChannelLayout {
		self.info().layout
	}
}

pub trait Size {
	fn size(&self) -> usize;
}

impl Size for Formats {
	fn size(&self) -> usize {
		self.info().size
	}
}

bitflags::bitflags! {
	#[derive(Clone, Copy, PartialEq, Eq, Hash, Debug)]
	/// Bit flags for the available access policies.
	pub struct AccessPolicies : u8 {
		/// No access.
		const NONE = 0b00000000;
		/// Read access.
		const READ = 0b00000001;
		/// Write access.
		const WRITE = 0b00000010;
		/// Read and write access.
		const READ_WRITE = Self::READ.bits() | Self::WRITE.bits();
	}
}

/// A primitive data type shared by GPU resources and shaders.
#[derive(Hash, Clone, Copy, PartialEq, Eq)]
pub enum DataTypes {
	Float,
	Float2,
	Float3,
	Float4,
	U8,
	U16,
	U32,
	Int,
	Int2,
	Int3,
	Int4,
	UInt,
	UInt2,
	UInt3,
	UInt4,
}

impl DataTypes {
	pub fn size(self) -> usize {
		match self {
			DataTypes::Float => std::mem::size_of::<f32>(),
			DataTypes::Float2 => std::mem::size_of::<f32>() * 2,
			DataTypes::Float3 => std::mem::size_of::<f32>() * 3,
			DataTypes::Float4 => std::mem::size_of::<f32>() * 4,
			DataTypes::U8 => std::mem::size_of::<u8>(),
			DataTypes::U16 => std::mem::size_of::<u16>(),
			DataTypes::U32 => std::mem::size_of::<u32>(),
			DataTypes::Int => std::mem::size_of::<i32>(),
			DataTypes::Int2 => std::mem::size_of::<i32>() * 2,
			DataTypes::Int3 => std::mem::size_of::<i32>() * 3,
			DataTypes::Int4 => std::mem::size_of::<i32>() * 4,
			DataTypes::UInt => std::mem::size_of::<u32>(),
			DataTypes::UInt2 => std::mem::size_of::<u32>() * 2,
			DataTypes::UInt3 => std::mem::size_of::<u32>() * 3,
			DataTypes::UInt4 => std::mem::size_of::<u32>() * 4,
		}
	}
}

impl Size for DataTypes {
	fn size(&self) -> usize {
		(*self).size()
	}
}

/// Declares CPU buffer access for backend memory placement; pass to [`crate::resources::buffer::Builder::host_access`], then pick [`Copies`].
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash, Default)]
pub enum HostAccess {
	/// Only GPU commands read and write the buffer.
	#[default]
	None,
	/// CPU write-only (may be write-combined/across bus, so reads are very slow); map via [`crate::submission::frame::Frame::map`] or [`crate::context::Context::map_unsynchronized`].
	Write,
	/// CPU-cached for readback or self-reads; read via [`crate::submission::frame::Frame::read`] or [`crate::context::Context::map_unsynchronized`].
	Read,
}

/// Number of resource copies so in-flight frames never race on CPU/GPU rewrites (copy `i` belongs to sequence `i`).
/// Pass to [`crate::resources::buffer::Builder::copies`] or [`crate::resources::image::Builder::copies`].
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash, Default)]
pub enum Copies {
	/// One copy that every frame uses.
	#[default]
	One,
	/// One copy per frame in flight; frame commands use their own copy and frame-offset descriptors address others.
	PerFrame,
}

impl Copies {
	/// Returns how many copies a buffer or image has when `frames` frames are in flight.
	pub(crate) fn count(self, frames: u8) -> u8 {
		match self {
			Copies::One => 1,
			Copies::PerFrame => frames,
		}
	}
}

/// A programmable shader stage.
#[derive(Clone, Copy, Debug)]
pub enum ShaderTypes {
	/// A vertex shader.
	Vertex,
	/// A fragment shader.
	Fragment,
	/// A shader that a [screen pipeline](crate::resources::pipelines::screen::Builder) runs once per pixel. Its native code is a
	/// fragment shader without interpolated inputs.
	Screen,
	/// A compute shader.
	Compute,
	Task,
	Mesh,
	/// The shader a ray tracing pipeline launches.
	RayGen,
	/// The shader a ray tracing pipeline's hit group runs on a hit.
	ClosestHit,
	/// Per-tile render-pass compute shader; requires [`crate::context::Context::supports_tile_functions`].
	Tile,
}

impl From<ShaderTypes> for Stages {
	fn from(ty: ShaderTypes) -> Self {
		match ty {
			ShaderTypes::Vertex => Self::VERTEX,
			ShaderTypes::Fragment | ShaderTypes::Screen => Self::FRAGMENT,
			ShaderTypes::Compute => Self::COMPUTE,
			ShaderTypes::Task => Self::TASK,
			ShaderTypes::Mesh => Self::MESH,
			ShaderTypes::RayGen => Self::RAYGEN,
			ShaderTypes::ClosestHit => Self::CLOSEST_HIT,
			ShaderTypes::Tile => Self::TILE,
		}
	}
}

#[derive(PartialEq, Eq, Clone, Copy, Debug)]
pub enum Encodings {
	FloatingPoint,
	UnsignedNormalized,
	SignedNormalized,
	#[allow(non_camel_case_types)]
	sRGB,
}

#[derive(PartialEq, Eq, Clone, Copy, Debug)]
/// The channel order in a pixel format.
pub enum ChannelLayout {
	/// Single channel (R).
	R,
	/// Two channels (RG).
	RG,
	/// Three channels (RGB).
	RGB,
	/// Four channels (RGBA).
	RGBA,
	/// Four channels in BGRA order.
	BGRA,
	/// Special packed format.
	Packed,
	/// Depth channel.
	Depth,
	/// Block compressed format.
	BC,
}

#[derive(PartialEq, Eq, Clone, Copy, Debug)]
/// The bit width of each channel in a pixel format.
pub enum ChannelBitSize {
	/// 8 bits per channel.
	Bits8,
	/// 16 bits per channel.
	Bits16,
	/// 32 bits per channel.
	Bits32,
	/// Special case: 11 bits for R and G, 10 bits for B.
	Bits11_11_10,
	/// Block compressed format (variable bit size).
	Compressed,
}

#[cfg(test)]
mod tests {
	use super::*;

	#[test]
	fn compact_copy_layout_preserves_texel_rows_and_bc_block_rows() {
		let cases = [
			(Formats::RGBA8UNORM, 5, 7, (20, 7, 140)),
			(Formats::RGB16UNORM, 5, 7, (30, 7, 210)),
			(Formats::RGBu11u11u10, 5, 7, (20, 7, 140)),
			(Formats::Depth16, 5, 7, (10, 7, 70)),
			(Formats::Depth32, 5, 7, (20, 7, 140)),
			(Formats::BC7, 5, 7, (32, 2, 64)),
			(Formats::BC5, 8, 4, (32, 1, 32)),
			(Formats::RGBA8UNORM, 0, 0, (0, 0, 0)),
			(Formats::BC7, 0, 0, (16, 1, 16)),
		];

		for (format, width, height, expected) in cases {
			assert_eq!(format.compact_copy_layout(width, height), expected);
		}
	}
}

bitflags::bitflags! {
	#[derive(Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Hash, Debug)]
	/// Queue workload capabilities requested via [`crate::QueueSelection`] (raster, ray tracing, compute, transfer, video, I/O).
	pub struct WorkloadTypes: u16 {
		const RASTER = 1 << 0;
		const RAY_TRACING = 1 << 1;
		const COMPUTE = 1 << 2;
		const TRANSFER = 1 << 3;
		const VIDEO = 1 << 4;
		const IO = 1 << 5;
	}
}
