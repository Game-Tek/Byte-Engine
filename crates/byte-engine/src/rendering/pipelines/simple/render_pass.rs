//! The simple render model provides a simplified rendering model for Byte-Engine applications. Useful for debugging and prototyping.

use ghi::{
	submission::command_buffer::{
		BoundPipelineLayoutMode as _, BoundRasterizationPipelineMode as _, CommandBufferRecording as _,
		RasterizationRenderPassMode as _,
	},
	context::Context as _,
	submission::frame::Frame as _,
};
use utils::RGBA;

use crate::{
	core::Entity,
	rendering::{
		SetLayout, Sink,
		pipelines::simple::{
			CameraShaderData,
			resource_manager::{SIMPLE_INDEX_CAPACITY, SIMPLE_VERTEX_CAPACITY},
		},
		render_pass::RenderPassFunction,
		shaders::set_layout::ENGINE_MODULES,
	},
};

/// The `InstanceBatch` struct is one indexed draw over consecutive instance slots that share a mesh.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) struct InstanceBatch {
	pub(crate) base_index: usize,
	pub(crate) base_vertex: usize,
	pub(crate) instance_count: usize,
	pub(crate) index_count: usize,
	pub(crate) base_instance: usize,
}

/// The `RenderPass` struct keeps one sink's simple-pipeline draw state.
///
/// The simple `PipelineManager` creates one in `create_sink` and prepares it every frame the sink renders.
pub struct RenderPass {
	pub(super) index: usize,
	descriptor_set: ghi::DescriptorSetHandle,
	/// The sink's `main` and `depth` targets, cleared and stored by every frame's scene draw.
	attachments: [ghi::AttachmentInformation; 2],
}

/// The layer that declares the descriptor set the simple pipeline's shaders share, in `simple/layouts/scene.besl`.
const SCENE_LAYER: &str = "::byte_engine::rendering::simple::layouts::scene::Scene";

impl RenderPass {
	pub fn new(
		context: &mut ghi::implementation::Context,
		camera_data_buffer: ghi::BaseBufferHandle,
		instance_data_buffer: ghi::BaseBufferHandle,
		index: usize,
		targets: [ghi::BaseImageHandle; 2],
	) -> Self {
		let layout = SetLayout::from_layer(SCENE_LAYER, ENGINE_MODULES);
		let descriptor_set = layout.create_set(context, "Simple Scene Descriptor Set");
		let scene = layout.binder(descriptor_set);

		context.write(&[
			scene.buffer("cameras", camera_data_buffer),
			scene.buffer("instances", instance_data_buffer),
		]);

		// Reverse-Z depth clears to the far plane at 0, matching the target's optimized clear value.
		let [main, depth] = targets;
		let attachments = [
			ghi::AttachmentInformation::color(
				main,
				ghi::Layouts::RenderTarget,
				ghi::LoadOp::Clear(ghi::ClearValue::Color(RGBA::black())),
				ghi::StoreOp::Store,
			),
			ghi::AttachmentInformation::depth(
				depth,
				ghi::Layouts::RenderTarget,
				ghi::LoadOp::Clear(ghi::ClearValue::Depth(0.0)),
				ghi::StoreOp::Store,
			),
		];

		Self {
			index,
			descriptor_set,
			attachments,
		}
	}
}

impl Entity for RenderPass {}

impl RenderPass {
	pub(super) fn prepare<'a>(
		&'a self,
		frame: &mut ghi::implementation::Frame,
		sink: &Sink,
		camera_data_buffer: ghi::BufferHandle<[CameraShaderData; 8]>,
		vertex_buffer: ghi::BufferHandle<[[f32; 3]; SIMPLE_VERTEX_CAPACITY]>,
		index_buffer: ghi::BufferHandle<[u32; SIMPLE_INDEX_CAPACITY]>,
		pipeline: ghi::PipelineHandle,
		instance_batches: &'a [InstanceBatch],
		background: Option<crate::rendering::RenderPassReturn<'a>>,
	) -> impl RenderPassFunction + 'a {
		// The simple model has no transparent surfaces, so its background is drawn after every surface.
		let camera_data_buffer = frame.map(camera_data_buffer);

		camera_data_buffer[sink.index()] = CameraShaderData {
			vp: sink.view_projection().into(),
		};

		let descriptor_set = self.descriptor_set;

		let sink_index = sink.index();
		let extent = sink.extent();
		let attachments = &self.attachments;

		move |c| {
			c.bind_vertex_buffers(&[vertex_buffer.into()]);

			c.bind_index_buffer(&ghi::BufferDescriptor::new(index_buffer).index_type(ghi::DataTypes::U32));

			let render_pass = c.start_render_pass(extent, attachments);

			let render_pass = render_pass.bind_raster_pipeline(pipeline);

			render_pass.bind_descriptor_sets(&[descriptor_set]);
			// The vertex shader reads this sink's entry of the camera buffer.
			render_pass.write_push_constant(0, sink_index as u32);

			for batch in instance_batches.iter() {
				render_pass.draw_indexed(
					batch.index_count as u32,
					batch.instance_count as u32,
					batch.base_index as _,
					batch.base_vertex as _,
					batch.base_instance as _,
				);
			}

			render_pass.end_render_pass();

			if let Some(background) = background {
				background(c);
			}
		}
	}
}
