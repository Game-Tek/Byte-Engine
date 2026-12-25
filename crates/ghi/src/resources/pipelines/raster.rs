use crate::{
	Formats, ShaderTypes,
	resources::pipelines::{ShaderParameter, VertexElement},
};

/// The `Builder` struct collects portable raster state before a backend creates its native pipeline.
pub struct Builder<'a> {
	pub(crate) name: Option<&'a str>,
	pub(crate) push_constant_ranges: &'a [crate::resources::pipelines::PushConstantRange],
	pub(crate) vertex_elements: &'a [VertexElement<'a>],
	pub(crate) render_targets: &'a [AttachmentDescriptor],
	pub(crate) shaders: &'a [ShaderParameter<'a>],
	pub(crate) face_winding: FaceWinding,
	pub(crate) cull_mode: CullMode,
	pub(crate) fill_mode: FillMode,
	pub(crate) topology: PrimitiveTopology,
	pub(crate) depth_write: bool,
	pub(crate) depth_compare: DepthCompare,
}

impl<'a> Builder<'a> {
	/// Starts a pipeline that draws geometry with `shaders`.
	///
	/// Panics if one of them is a [`ShaderTypes::Screen`] shader, which a [`super::screen::Builder`] takes.
	pub fn new(
		push_constant_ranges: &'a [crate::resources::pipelines::PushConstantRange],
		vertex_elements: &'a [VertexElement],
		shaders: &'a [ShaderParameter],
		render_targets: &'a [AttachmentDescriptor],
	) -> Self {
		let builder = Self::with_stages(push_constant_ranges, vertex_elements, shaders, render_targets);
		assert!(
			!builder.is_screen(),
			"A raster pipeline was given a screen shader. The most likely cause is a full-screen pass that still draws its own triangle. Create the pipeline with `create_screen_pipeline`. See {}.",
			utils::online_docs_url("use/ghi/screen-passes")
		);
		builder
	}

	/// Starts a pipeline without checking its stages, so a screen pipeline can become a raster one.
	pub(super) fn with_stages(
		push_constant_ranges: &'a [crate::resources::pipelines::PushConstantRange],
		vertex_elements: &'a [VertexElement],
		shaders: &'a [ShaderParameter],
		render_targets: &'a [AttachmentDescriptor],
	) -> Self {
		Self {
			name: None,
			push_constant_ranges,
			vertex_elements,
			shaders,
			render_targets,
			face_winding: FaceWinding::Clockwise,
			cull_mode: CullMode::Back,
			fill_mode: FillMode::Solid,
			topology: PrimitiveTopology::TriangleList,
			depth_write: true,
			depth_compare: DepthCompare::GreaterEqual,
		}
	}

	/// Reports whether this pipeline came from a [`super::screen::Builder`].
	pub(crate) fn is_screen(&self) -> bool {
		self.shaders.iter().any(|shader| matches!(shader.stage, ShaderTypes::Screen))
	}

	/// Names this pipeline for graphics debuggers.
	pub fn name(mut self, name: &'a str) -> Self {
		self.name = Some(name);
		self
	}

	pub fn face_winding(mut self, face_winding: FaceWinding) -> Self {
		self.face_winding = face_winding;
		self
	}

	pub fn cull_mode(mut self, cull_mode: CullMode) -> Self {
		self.cull_mode = cull_mode;
		self
	}

	/// Selects whether triangles are filled or rasterized as their edges.
	pub fn fill_mode(mut self, fill_mode: FillMode) -> Self {
		self.fill_mode = fill_mode;
		self
	}

	/// Selects how input vertices are assembled into primitives (triangles or line segments).
	pub fn topology(mut self, topology: PrimitiveTopology) -> Self {
		self.topology = topology;
		self
	}

	/// Selects whether passing depth fragments update the bound depth attachment.
	pub fn depth_write(mut self, depth_write: bool) -> Self {
		self.depth_write = depth_write;
		self
	}

	/// Selects the comparison that decides whether a fragment passes the depth test against the depth attachment.
	///
	/// Defaults to [`DepthCompare::GreaterEqual`] for reverse-Z depth. Pair [`DepthCompare::NotEqual`] or
	/// [`DepthCompare::Equal`] with `depth_write(false)` and [`crate::AttachmentInformation::read_only`] to mask draws
	/// to covered surfaces or background pixels in hardware.
	pub fn depth_compare(mut self, depth_compare: DepthCompare) -> Self {
		self.depth_compare = depth_compare;
		self
	}
}

/// The `DepthCompare` enum selects the comparison between an incoming fragment's depth and the depth attachment.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Hash)]
pub enum DepthCompare {
	/// Passes fragments at or closer than the stored reverse-Z depth.
	#[default]
	GreaterEqual,
	/// Passes fragments whose depth matches the stored value, such as background pixels at `0.0`.
	Equal,
	/// Passes fragments whose depth differs from the stored value, skipping background pixels at `0.0`.
	NotEqual,
	/// Passes fragments strictly closer than the stored reverse-Z depth.
	Greater,
	/// Passes every fragment regardless of the stored depth.
	Always,
}

#[derive(Clone, Copy, Default)]
pub enum FaceWinding {
	#[default]
	Clockwise,
	CounterClockwise,
}

#[derive(Clone, Copy, Default)]
pub enum CullMode {
	None,
	Front,
	#[default]
	Back,
}

/// The `FillMode` enum selects how a raster pipeline converts triangles into fragments.
#[derive(Clone, Copy, Default, Debug, PartialEq, Eq)]
pub enum FillMode {
	/// Fills triangle interiors.
	#[default]
	Solid,
	/// Rasterizes triangle edges without filling their interiors.
	Wireframe,
}

/// The `PrimitiveTopology` enum selects how vertex-stage draws assemble vertices into primitives.
#[derive(Clone, Copy, Default, Debug, PartialEq, Eq, Hash)]
pub enum PrimitiveTopology {
	/// Every three vertices form one independent triangle.
	#[default]
	TriangleList,
	/// Every two vertices form one independent line segment.
	LineList,
}

/// The `BlendMode` enum selects how a raster pipeline blends fragment output into a color attachment.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Hash)]
pub enum BlendMode {
	#[default]
	None,
	/// Applies straight-alpha source-over blending to both color and alpha.
	Alpha,
	/// Applies source-over blending to color that the shader already multiplied by its alpha.
	///
	/// An alpha of `0` adds the color, which suits emissive effects such as sparks, and an alpha of `1` covers what is
	/// behind it. Both kinds can share one draw without sorting against each other only when they are additive.
	Premultiplied,
	/// Adds source and destination directly (`Src = One, Dst = One, Op = Add`) for both color and alpha.
	Additive,
}

#[derive(Clone, Copy)]
/// The `AttachmentDescriptor` struct captures the render-target state a raster pipeline needs for a single attachment.
pub struct AttachmentDescriptor {
	/// The format of the attachment.
	pub(crate) format: Formats,
	/// The image layer index for the attachment.
	pub(crate) layer: Option<u32>,
	/// The blend behavior to use when writing the attachment.
	pub(crate) blend: BlendMode,
	/// Whether the pipeline's draws write the attachment. An unwritten attachment keeps its value through them, which
	/// a draw after an attachment read needs for the attachments the read names.
	pub(crate) writes: bool,
}

impl AttachmentDescriptor {
	pub fn new(format: Formats) -> Self {
		Self {
			format,
			layer: None,
			blend: BlendMode::None,
			writes: true,
		}
	}

	pub fn layer(mut self, layer: u32) -> Self {
		self.layer = Some(layer);
		self
	}

	pub fn blend(mut self, blend: BlendMode) -> Self {
		self.blend = blend;
		self
	}

	/// Keeps the pipeline's draws from writing the attachment, so it holds what earlier draws of the render pass wrote.
	///
	/// Every pipeline of a pass lists the pass's color attachments; a pipeline that reads some of them after
	/// [`crate::submission::command_buffer::RasterizationRenderPassMode::read_attachments`] marks those unwritten.
	pub fn unwritten(mut self) -> Self {
		self.writes = false;
		self
	}
}

#[cfg(test)]
mod tests {
	use super::*;

	#[test]
	fn depth_compare_defaults_to_greater_equal_and_overrides() {
		let default_builder = Builder::new(&[], &[], &[], &[]);
		assert_eq!(default_builder.depth_compare, DepthCompare::GreaterEqual);
		assert!(default_builder.depth_write);

		let masked = Builder::new(&[], &[], &[], &[])
			.depth_write(false)
			.depth_compare(DepthCompare::NotEqual);
		assert_eq!(masked.depth_compare, DepthCompare::NotEqual);
		assert!(!masked.depth_write);
	}
}
