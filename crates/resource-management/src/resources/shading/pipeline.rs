//! Persisted graphics pipeline descriptions.

use crate::{Link, resources::shading::material::Shader};

/// The `Pipeline` struct exists to let render dependants request complete GPU pipelines by resource ID.
#[derive(Debug, Clone, serde::Serialize, serde::Deserialize, rkyv::Archive, rkyv::Serialize, rkyv::Deserialize)]
pub struct Pipeline {
	pub name: String,
	pub kind: PipelineKind,
}

/// The `PipelineKind` enum identifies the portable state needed by each pipeline class.
#[derive(Debug, Clone, serde::Serialize, serde::Deserialize, rkyv::Archive, rkyv::Serialize, rkyv::Deserialize)]
#[serde(tag = "type", rename_all = "snake_case")]
pub enum PipelineKind {
	Compute {
		shader: Link<Shader>,
		#[serde(default)]
		push_constants: Vec<PushConstantRange>,
	},
	Raster(Box<RasterPipeline>),
	Screen(ScreenPipeline),
	/// A screen pass whose shader is a `Tile` stage shader. The pass that runs it supplies its outputs' formats, which
	/// the pipeline is compiled for on platforms that run the shader as a tile function.
	Tile {
		shader: Link<Shader>,
		#[serde(default)]
		push_constants: Vec<PushConstantRange>,
	},
	/// A tile pipeline that a `.fusion` asset bakes from pixel step pipelines, so a renderer can record a run of those
	/// steps as one pass. Its shader runs step `i` while bit `i` of the 4-byte step mask in `push_constants` is set.
	///
	/// Renderers find these with a query for `Pipeline` resources whose `kind` is `fused`, and compile them like a
	/// [`Self::Tile`] pipeline.
	Fused {
		shader: Link<Shader>,
		/// The step pipelines' IDs, in the order the shader runs them.
		steps: Vec<Link<Pipeline>>,
		#[serde(default)]
		push_constants: Vec<PushConstantRange>,
	},
}

/// The `RasterPipeline` struct holds the portable state needed by a raster [`PipelineKind`].
#[derive(Debug, Clone, serde::Serialize, serde::Deserialize, rkyv::Archive, rkyv::Serialize, rkyv::Deserialize)]
pub struct RasterPipeline {
	pub shaders: Vec<Link<Shader>>,
	#[serde(default)]
	pub push_constants: Vec<PushConstantRange>,
	#[serde(default)]
	pub vertex_elements: Vec<VertexElement>,
	pub attachments: Vec<Attachment>,
	#[serde(default)]
	pub face_winding: FaceWinding,
	#[serde(default)]
	pub cull_mode: CullMode,
	#[serde(default)]
	pub fill_mode: FillMode,
	#[serde(default)]
	pub topology: PrimitiveTopology,
	#[serde(default = "default_depth_write")]
	pub depth_write: bool,
	#[serde(default)]
	pub depth_compare: DepthCompare,
}

/// The `ScreenPipeline` struct holds the portable state needed by a [`PipelineKind`] that runs a `Screen` stage shader once
/// per pixel of a render pass.
#[derive(Debug, Clone, serde::Serialize, serde::Deserialize, rkyv::Archive, rkyv::Serialize, rkyv::Deserialize)]
pub struct ScreenPipeline {
	/// The `Screen` stage shader, or `None` when the renderer supplies one with its request.
	#[serde(default)]
	pub shader: Option<Link<Shader>>,
	#[serde(default)]
	pub push_constants: Vec<PushConstantRange>,
	pub attachments: Vec<Attachment>,
	#[serde(default)]
	pub depth_write: bool,
	/// Compares the draw's depth, which is always the far plane, with the depth attachment.
	#[serde(default = "default_screen_depth_compare")]
	pub depth_compare: DepthCompare,
}

const fn default_screen_depth_compare() -> DepthCompare {
	DepthCompare::Always
}

impl PipelineKind {
	/// Returns the name of the kind, as the `type` field of a `.pipeline` file and the `kind` query property spell it.
	pub fn name(&self) -> &'static str {
		match self {
			Self::Compute { .. } => "compute",
			Self::Raster(_) => "raster",
			Self::Screen(_) => "screen",
			Self::Tile { .. } => "tile",
			Self::Fused { .. } => "fused",
		}
	}
}

#[derive(Debug, Clone, Copy, serde::Serialize, serde::Deserialize, rkyv::Archive, rkyv::Serialize, rkyv::Deserialize)]
pub struct PushConstantRange {
	pub offset: u32,
	pub size: u32,
}

#[derive(Debug, Clone, serde::Serialize, serde::Deserialize, rkyv::Archive, rkyv::Serialize, rkyv::Deserialize)]
pub struct VertexElement {
	pub name: String,
	pub format: Format,
	pub binding: u32,
}

#[derive(Debug, Clone, Copy, serde::Serialize, serde::Deserialize, rkyv::Archive, rkyv::Serialize, rkyv::Deserialize)]
pub struct Attachment {
	pub format: Format,
	#[serde(default)]
	pub layer: Option<u32>,
	#[serde(default)]
	pub blend: BlendMode,
	/// Whether the pipeline's draws write the attachment. A pipeline that reads attachments earlier draws of its render
	/// pass wrote, such as a deferred lighting pass reading its G-buffer, leaves them unwritten.
	#[serde(default = "writes_by_default")]
	pub writes: bool,
}

/// The default of [`Attachment::writes`]: a pipeline writes every attachment it lists.
const fn writes_by_default() -> bool {
	true
}

#[derive(Debug, Clone, Copy, serde::Serialize, serde::Deserialize, rkyv::Archive, rkyv::Serialize, rkyv::Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum Format {
	Float,
	Float2,
	Float3,
	Float4,
	U16,
	U32,
	Rgba8Unorm,
	Rgba8Srgb,
	Rgba16Unorm,
	Rgba16Float,
	Rg16Float,
	Rg11b10Float,
	Depth16,
	Depth32,
}

#[derive(
	Debug, Clone, Copy, Default, serde::Serialize, serde::Deserialize, rkyv::Archive, rkyv::Serialize, rkyv::Deserialize,
)]
#[serde(rename_all = "snake_case")]
pub enum BlendMode {
	#[default]
	None,
	Alpha,
	/// Source-over blending for color the shader already multiplied by its alpha.
	Premultiplied,
	/// Additive blending (`src + dst`) for both color and alpha.
	Additive,
}

#[derive(
	Debug, Clone, Copy, Default, serde::Serialize, serde::Deserialize, rkyv::Archive, rkyv::Serialize, rkyv::Deserialize,
)]
#[serde(rename_all = "snake_case")]
pub enum FaceWinding {
	#[default]
	Clockwise,
	CounterClockwise,
}

#[derive(
	Debug, Clone, Copy, Default, serde::Serialize, serde::Deserialize, rkyv::Archive, rkyv::Serialize, rkyv::Deserialize,
)]
#[serde(rename_all = "snake_case")]
pub enum CullMode {
	None,
	Front,
	#[default]
	Back,
}

/// The `FillMode` enum selects whether a persisted raster pipeline fills triangles or draws their edges.
#[derive(
	Debug, Clone, Copy, Default, serde::Serialize, serde::Deserialize, rkyv::Archive, rkyv::Serialize, rkyv::Deserialize,
)]
#[serde(rename_all = "snake_case")]
pub enum FillMode {
	/// Fills triangle interiors.
	#[default]
	Solid,
	/// Rasterizes triangle edges without filling their interiors.
	Wireframe,
}

/// The `PrimitiveTopology` enum selects how a persisted raster pipeline assembles vertices into primitives.
#[derive(
	Debug,
	Clone,
	Copy,
	Default,
	PartialEq,
	Eq,
	serde::Serialize,
	serde::Deserialize,
	rkyv::Archive,
	rkyv::Serialize,
	rkyv::Deserialize,
)]
#[serde(rename_all = "snake_case")]
pub enum PrimitiveTopology {
	/// Every three vertices form one independent triangle.
	#[default]
	TriangleList,
	/// Every two vertices form one independent line segment.
	LineList,
}

const fn default_depth_write() -> bool {
	true
}

/// Depth comparison function for raster pipelines, matching `ghi::resources::pipelines::raster::DepthCompare`.
#[derive(
	Debug,
	Clone,
	Copy,
	Default,
	PartialEq,
	Eq,
	serde::Serialize,
	serde::Deserialize,
	rkyv::Archive,
	rkyv::Serialize,
	rkyv::Deserialize,
)]
#[serde(rename_all = "snake_case")]
pub enum DepthCompare {
	#[default]
	GreaterEqual,
	Equal,
	NotEqual,
	Greater,
	Always,
}

super::super::impl_direct_resource!(
	Pipeline,
	"Pipeline",
	references = pipeline_references,
	queryable = pipeline_queryable_properties
);

/// The resource ID of the baked [`FusionCatalog`] listing every `.fusion` asset's step pipelines.
pub const FUSION_CATALOG_ID: &str = "byte_engine/rendering/catalog.fusions";

/// The `FusionCatalogEntry` struct records one `.fusion` asset's ID and ordered step pipeline IDs so renderers can
/// plan fused pixel-step runs without baking or reading every fused pipeline at startup.
#[derive(
	Debug,
	Clone,
	PartialEq,
	Eq,
	serde::Serialize,
	serde::Deserialize,
	rkyv::Archive,
	rkyv::Serialize,
	rkyv::Deserialize,
)]
pub struct FusionCatalogEntry {
	pub id: String,
	pub steps: Vec<String>,
}

/// The `FusionCatalog` struct lists every discoverable `.fusion` asset's step pipelines, baked once from `.fusion`
/// source files so renderers can match pixel-step sub-graphs in one store read.
#[derive(
	Debug,
	Clone,
	Default,
	PartialEq,
	Eq,
	serde::Serialize,
	serde::Deserialize,
	rkyv::Archive,
	rkyv::Serialize,
	rkyv::Deserialize,
)]
pub struct FusionCatalog {
	pub fusions: Vec<FusionCatalogEntry>,
}

super::super::impl_direct_resource!(FusionCatalog, "FusionCatalog");

/// Lists the shaders the pipeline runs, by ID, then a fused pipeline's step pipelines.
fn pipeline_references(pipeline: &Pipeline) -> Vec<&str> {
	match &pipeline.kind {
		PipelineKind::Compute { shader, .. } | PipelineKind::Tile { shader, .. } => vec![shader.id().as_str()],
		PipelineKind::Raster(raster) => raster.shaders.iter().map(|shader| shader.id().as_str()).collect(),
		PipelineKind::Screen(screen) => screen.shader.iter().map(|shader| shader.id().as_str()).collect(),
		PipelineKind::Fused { shader, steps, .. } => std::iter::once(shader.id().as_str())
			.chain(steps.iter().map(|step| step.id().as_str()))
			.collect(),
	}
}

/// Indexes a pipeline by name and by kind, so renderers can find every fused pipeline in the store.
fn pipeline_queryable_properties(pipeline: &Pipeline, id: &str) -> Vec<crate::QueryableProperty> {
	vec![
		crate::QueryableProperty {
			name: "name".to_string(),
			value: id.into(),
		},
		crate::QueryableProperty {
			name: "kind".to_string(),
			value: pipeline.kind.name().into(),
		},
	]
}
