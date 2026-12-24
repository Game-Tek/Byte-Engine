// Audio

#[derive(
	Debug, serde::Serialize, serde::Deserialize, rkyv::Archive, rkyv::Serialize, rkyv::Deserialize, PartialEq, Clone, Copy,
)]
pub enum BitDepths {
	Eight,
	Sixteen,
	TwentyFour,
	ThirtyTwo,
}

impl From<BitDepths> for usize {
	fn from(bit_depth: BitDepths) -> Self {
		match bit_depth {
			BitDepths::Eight => 8,
			BitDepths::Sixteen => 16,
			BitDepths::TwentyFour => 24,
			BitDepths::ThirtyTwo => 32,
		}
	}
}

/// The `AlphaMode` enum identifies how alpha affects surface visibility, from the material graph to the renderer.
#[derive(
	Debug, PartialEq, serde::Serialize, serde::Deserialize, rkyv::Archive, rkyv::Serialize, rkyv::Deserialize, Clone, Copy,
)]
pub enum AlphaMode {
	Opaque,
	Mask(f32),
	Blend,
}

impl AlphaMode {
	/// Returns the value a variant's `alpha_mode` query property holds for this mode, without a mask's cutoff, so a bake
	/// can query the variants of one mode, as the masked coverage shaders do.
	pub const fn query_value(self) -> &'static str {
		match self {
			Self::Opaque => "Opaque",
			Self::Mask(_) => "Mask",
			Self::Blend => "Blend",
		}
	}
}

/// The `ShaderTypes` enum identifies the stage for a shader resource.
#[derive(
	Clone, Copy, serde::Serialize, serde::Deserialize, rkyv::Archive, rkyv::Serialize, rkyv::Deserialize, Debug, PartialEq, Eq,
)]
pub enum ShaderTypes {
	/// A vertex shader.
	Vertex,
	/// A fragment shader.
	Fragment,
	/// A compute shader.
	Compute,
	/// A screen shader, which runs once per pixel of a screen draw. Its artifact is a fragment shader; see
	/// [`Stages::Screen`](crate::shader::generator::Stages::Screen).
	Screen,
	/// A tile shader: compute-like, with color attachments as outputs. See
	/// [`Stages::Tile`](crate::shader::generator::Stages::Tile).
	Tile,
	Task,
	Mesh,
	RayGen,
	ClosestHit,
}

impl From<crate::shader::generator::Stages> for ShaderTypes {
	/// Returns the resource stage of shaders generated for `stage`.
	fn from(stage: crate::shader::generator::Stages) -> Self {
		use crate::shader::generator::Stages;

		match stage {
			Stages::Vertex => Self::Vertex,
			Stages::Fragment { .. } => Self::Fragment,
			Stages::Screen => Self::Screen,
			Stages::Compute { .. } => Self::Compute,
			Stages::Tile { .. } => Self::Tile,
			Stages::Task { .. } => Self::Task,
			Stages::Mesh { .. } => Self::Mesh,
			Stages::RayGeneration => Self::RayGen,
			Stages::ClosestHit => Self::ClosestHit,
		}
	}
}

// Mesh

/// The `VertexSemantics` enum names what one vertex stream holds.
///
/// The declaration order is the canonical interleaved vertex layout, which mesh processing orders streams by, and
/// stored meshes encode each variant by its index, so new semantics go at the end.
#[derive(
	Clone, Copy, Debug, serde::Serialize, serde::Deserialize, rkyv::Archive, rkyv::Serialize, rkyv::Deserialize, PartialEq, Eq,
)]
pub enum VertexSemantics {
	Position,
	Normal,
	Tangent,
	BiTangent,
	UV,
	Color,
	Joints,
	Weights,
	/// A second set of texture coordinates at which no two triangles overlap, which lightmaps store light at.
	LightmapUV,
}

#[derive(
	Clone, Debug, serde::Serialize, serde::Deserialize, rkyv::Archive, rkyv::Serialize, rkyv::Deserialize, PartialEq, Eq,
)]
pub struct VertexComponent {
	pub semantic: VertexSemantics,
	pub format: String,
	pub channel: u32,
}

impl VertexComponent {
	/// Returns the stream every importer declares for `semantic`: its canonical format on channel 0.
	///
	/// Positions are whole multiples of the mesh's position step, and normals octahedral, unless the asset asks for
	/// [full normals](crate::processing::processors::mesh::NormalPrecision::Full).
	///
	/// Build importer vertex layouts from these, then pass them to
	/// [`MeshProcessorSession::new`](crate::processing::processors::mesh::MeshProcessorSession::new).
	pub fn canonical(semantic: VertexSemantics) -> Self {
		let format = match semantic {
			VertexSemantics::Position => "vec3i",
			VertexSemantics::Normal => "vec2u16",
			VertexSemantics::BiTangent => "vec3f",
			VertexSemantics::UV | VertexSemantics::LightmapUV => "vec2f",
			VertexSemantics::Joints => "vec4u16",
			VertexSemantics::Tangent | VertexSemantics::Color | VertexSemantics::Weights => "vec4f",
		};
		Self {
			semantic,
			format: format.to_string(),
			channel: 0,
		}
	}

	/// Returns the byte size of one element of this stream, or `None` when its format is not a known vertex format.
	///
	/// The size depends only on the declared format; the semantic says what the stream holds, not how it is stored.
	pub fn size(&self) -> Option<usize> {
		let (components, rest) = self.format.strip_prefix("vec")?.split_at_checked(1)?;
		let components: usize = components.parse().ok().filter(|count| (2..=4).contains(count))?;
		let component_size = match rest {
			"f" | "u" | "i" => 4,
			"f16" | "u16" | "i16" => 2,
			_ => return None,
		};
		Some(components * component_size)
	}
}

#[derive(
	Clone, Copy, Debug, serde::Serialize, serde::Deserialize, rkyv::Archive, rkyv::Serialize, rkyv::Deserialize, PartialEq, Eq,
)]
pub enum IndexStreamTypes {
	/// Each meshlet's vertices, as 16-bit [distances](crate::resources::geometry::streams::IndexDistances) that name its
	/// primitive's vertices.
	VertexIndices,
	/// Each meshlet's triangles, as three 8-bit indices per triangle into the meshlet's entries in
	/// [`Self::VertexIndices`].
	MeshletTriangles,
}

#[derive(Clone, Debug, serde::Serialize, serde::Deserialize, rkyv::Archive, rkyv::Serialize, rkyv::Deserialize)]
pub struct Stream {
	pub stream_type: Streams,
	/// The mesh detail level this stream holds, 0 for full detail. Each level has its own streams, so a renderer can
	/// read the levels it draws and leave the others on disk.
	pub level: u8,
	pub offset: usize,
	pub size: usize,
	pub stride: usize,
}

impl Stream {
	/// Returns the number of logical elements (not bytes) in the stream.
	pub fn count(&self) -> usize {
		assert!(
			self.stride > 0,
			"Stream stride is zero. The most likely cause is malformed resource metadata for a typed stream."
		);
		self.size / self.stride
	}
}

#[derive(
	Clone, Copy, Debug, serde::Serialize, serde::Deserialize, rkyv::Archive, rkyv::Serialize, rkyv::Deserialize, PartialEq, Eq,
)]
pub enum Streams {
	Vertices(VertexSemantics),
	Indices(IndexStreamTypes),
	Meshlets,
	/// The positions a coarser detail level draws its vertices at, in place of their `Vertices(Position)`, for a
	/// primitive whose levels [preserve area](crate::processing::processors::mesh::MeshLodSettings::preserve_area).
	LevelPositions,
}

// Image

#[derive(
	Clone, Copy, Debug, PartialEq, Eq, serde::Serialize, serde::Deserialize, rkyv::Archive, rkyv::Serialize, rkyv::Deserialize,
)]
pub enum Gamma {
	Linear,
	SRGB,
}

#[derive(
	Clone, Copy, Debug, PartialEq, Eq, serde::Serialize, serde::Deserialize, rkyv::Archive, rkyv::Serialize, rkyv::Deserialize,
)]
pub enum Formats {
	BC5,
	BC5SNORM,
	/// Two eight-bit channels, used for packed metallic-roughness maps.
	RG8,
	/// Two sixteen-bit channels, used for packed metallic-roughness maps from sixteen-bit sources.
	RG16,
	/// 16-bit floating-point luminous intensity per texel.
	R16F,
	RGB8,
	RGBA8,
	BC7,
	RGB16,
	RGBA16,
	BC7SRGB,
	RGBA16F,
	/// Eight-bit RGBA color encoded with the sRGB transfer function.
	RGBA8SRGB,
}

impl Formats {
	/// Returns the bytes one texel occupies, or `None` for block-compressed formats.
	///
	/// Image processors and mip generators size their buffers with this, then apply their own supported-format guard.
	pub const fn texel_bytes(self) -> Option<usize> {
		match self {
			Formats::RG8 | Formats::R16F => Some(2),
			Formats::RGB8 => Some(3),
			Formats::RGBA8 | Formats::RGBA8SRGB | Formats::RG16 => Some(4),
			Formats::RGB16 => Some(6),
			Formats::RGBA16 | Formats::RGBA16F => Some(8),
			Formats::BC5 | Formats::BC5SNORM | Formats::BC7 | Formats::BC7SRGB => None,
		}
	}

	/// Returns the bytes one level of `extent` occupies, counting whole 4x4 blocks for block-compressed formats.
	pub fn level_size(self, extent: utils::Extent) -> Option<usize> {
		let (width, height) = (extent.width() as usize, extent.height() as usize);
		match self.texel_bytes() {
			Some(texel_bytes) => width.checked_mul(height)?.checked_mul(texel_bytes),
			// Every supported block format stores one 4x4 texel block in 16 bytes.
			None => width.div_ceil(4).checked_mul(height.div_ceil(4))?.checked_mul(16),
		}
	}

	/// Returns the GHI format images of this format are created with, which GPU payloads are also baked in.
	#[cfg(feature = "gpu-processing")]
	pub fn ghi(self) -> ghi::Formats {
		match self {
			Formats::RG8 => ghi::Formats::RG8UNORM,
			Formats::RG16 => ghi::Formats::RG16UNORM,
			Formats::R16F => ghi::Formats::R16F,
			Formats::RGB8 => ghi::Formats::RGB8UNORM,
			Formats::RGB16 => ghi::Formats::RGB16UNORM,
			Formats::RGBA8 => ghi::Formats::RGBA8UNORM,
			Formats::RGBA16 => ghi::Formats::RGBA16UNORM,
			Formats::RGBA16F => ghi::Formats::RGBA16F,
			Formats::RGBA8SRGB => ghi::Formats::RGBA8sRGB,
			Formats::BC5 => ghi::Formats::BC5,
			Formats::BC5SNORM => ghi::Formats::BC5SNORM,
			Formats::BC7 => ghi::Formats::BC7,
			Formats::BC7SRGB => ghi::Formats::BC7SRGB,
		}
	}
}
