//! Pipelines that run one shader once per pixel of a render pass, without geometry.

use super::{
	PushConstantRange, ShaderParameter,
	raster::{self, AttachmentDescriptor, CullMode, DepthCompare},
};
use crate::{
	ShaderHandle, ShaderTypes,
	device::Device,
	resources::shader::{ShaderSource, compile},
};

/// The `Builder` struct collects the state of a pipeline that shades pixels rather than geometry, such as a deferred
/// lighting or compositing pass.
///
/// Its draws cover every pixel the scissor keeps, at the far plane: a reversed depth of `0.0`. So
/// [`DepthCompare::Equal`] shades background pixels and [`DepthCompare::NotEqual`] shades covered ones.
///
/// Next, create the pipeline with [`crate::ContextCreate::create_screen_pipeline`] or [`Device::create_screen_pipeline`],
/// then bind it with [`crate::submission::command_buffer::RasterizationRenderPassMode::bind_screen_pipeline`].
pub struct Builder<'a> {
	name: Option<&'a str>,
	push_constant_ranges: &'a [PushConstantRange],
	shader: ShaderParameter<'a>,
	attachments: &'a [AttachmentDescriptor],
	depth_write: bool,
	depth_compare: DepthCompare,
}

impl<'a> Builder<'a> {
	/// Starts a pipeline that draws every pixel and leaves the depth attachment as it is. `attachments` lists the render
	/// pass's attachments, as a raster pipeline's do.
	///
	/// Panics if `shader` isn't a [`ShaderTypes::Screen`] shader.
	pub fn new(
		push_constant_ranges: &'a [PushConstantRange],
		shader: ShaderParameter<'a>,
		attachments: &'a [AttachmentDescriptor],
	) -> Self {
		assert!(
			matches!(shader.stage, ShaderTypes::Screen),
			"A screen pipeline was given a {:?} shader. The most likely cause is a shader compiled for a raster or compute pipeline. Compile it for the `Screen` stage and pass `ShaderTypes::Screen`. See {}.",
			shader.stage,
			utils::online_docs_url("use/ghi/screen-passes")
		);
		Self {
			name: None,
			push_constant_ranges,
			shader,
			attachments,
			depth_write: false,
			depth_compare: DepthCompare::Always,
		}
	}

	/// Names this pipeline for graphics debuggers.
	pub fn name(mut self, name: &'a str) -> Self {
		self.name = Some(name);
		self
	}

	/// Selects whether pixels that pass the depth test update the depth attachment, with the depth the shader returns or
	/// the far plane's.
	pub fn depth_write(mut self, depth_write: bool) -> Self {
		self.depth_write = depth_write;
		self
	}

	/// Selects the comparison that decides which pixels run the shader.
	pub fn depth_compare(mut self, depth_compare: DepthCompare) -> Self {
		self.depth_compare = depth_compare;
		self
	}

	/// Returns the stages of the raster pipeline that backends create, given the shader [`create_vertex_shader`] made.
	pub(crate) fn stages(&self, vertex: &'a ShaderHandle) -> [ShaderParameter<'a>; 2] {
		[ShaderParameter::new(vertex, ShaderTypes::Vertex), self.shader]
	}

	/// Returns the raster pipeline that backends create, with the stages from [`Self::stages`].
	pub(crate) fn raster<'b>(&self, stages: &'b [ShaderParameter<'b>]) -> raster::Builder<'b>
	where
		'a: 'b,
	{
		raster::Builder {
			name: self.name,
			cull_mode: CullMode::None,
			depth_write: self.depth_write,
			depth_compare: self.depth_compare,
			..raster::Builder::with_stages(self.push_constant_ranges, &[], stages, self.attachments)
		}
	}
}

/// The vertices of the triangle [`create_vertex_shader`]'s shader covers the render area with.
pub(crate) const VERTEX_COUNT: u32 = 3;

/// Creates the vertex shader every screen pipeline of a device shares. It places one triangle that reaches past the
/// render area, at the far plane, so no pixel lies on an inner edge. Backends call it once and keep the handle.
pub(crate) fn create_vertex_shader(device: &mut impl Device) -> ShaderHandle {
	const NAME: &str = "Screen Draw";
	let source = ShaderSource::PlatformNative {
		glsl: "#version 450
			#pragma shader_stage(vertex)
			const vec2 corners[3] = vec2[3](vec2(-1.0, 1.0), vec2(3.0, 1.0), vec2(-1.0, -3.0));
			void main() { gl_Position = vec4(corners[gl_VertexIndex], 0.0, 1.0); }",
		msl: "#include <metal_stdlib>
			using namespace metal;
			constant float2 corners[3] = { float2(-1.0, 1.0), float2(3.0, 1.0), float2(-1.0, -3.0) };
			struct ScreenPosition { float4 position [[position]]; };
			vertex ScreenPosition screen_vertex(uint index [[vertex_id]]) {
				return ScreenPosition { float4(corners[index], 0.0, 1.0) };
			}",
		msl_entry_point: "screen_vertex",
		hlsl: "static const float2 corners[3] = { float2(-1.0, 1.0), float2(3.0, 1.0), float2(-1.0, -3.0) };
			float4 screen_vertex(uint index : SV_VertexID) : SV_Position { return float4(corners[index], 0.0, 1.0); }",
		hlsl_entry_point: "screen_vertex",
	};
	compile(NAME, source)
		.and_then(|shader| {
			device
				.create_shader(Some(NAME), shader.as_source(), ShaderTypes::Vertex, [])
				.map_err(|()| "The backend rejected the shader's source.".to_string())
		})
		.unwrap_or_else(|error| {
			panic!(
				"The vertex shader of screen pipelines could not be created: {error} The most likely cause is a missing runtime shader compiler. Install the compiler the platform needs. See {}.",
				utils::online_docs_url("develop/ghi/screen-pipelines")
			)
		})
}

/// Panics because `pipeline` was bound for a screen draw but draws geometry.
pub(crate) fn not_a_screen_pipeline(pipeline: crate::PipelineHandle) -> ! {
	panic!(
		"Pipeline {pipeline:?} was bound with `bind_screen_pipeline`, but it isn't a screen pipeline. The most likely cause is a raster pipeline's handle. Create the pipeline with `create_screen_pipeline`, or bind it with `bind_raster_pipeline`. See {}.",
		utils::online_docs_url("use/ghi/screen-passes")
	)
}
