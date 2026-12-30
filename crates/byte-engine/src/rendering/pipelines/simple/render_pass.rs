//! The simple render model provides a simplified rendering model for Byte-Engine applications. Useful for debugging and prototyping.

use ghi::{
	submission::command_buffer::{
		BoundPassPipelineLayoutMode as _, BoundRasterizationPipelineMode as _, CommandBufferRecording as _,
		RasterizationRenderPassMode as _,
	},
	submission::frame::Frame as _,
};
use utils::RGBA;

use crate::{
	core::Entity,
	rendering::{
		Sink,
		pipelines::simple::{
			CameraShaderData,
			resource_manager::{SIMPLE_INDEX_CAPACITY, SIMPLE_VERTEX_CAPACITY},
		},
		render_pass::RenderPassFunction,
		shaders::set_layout::SetLayout,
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
	descriptor_set: Option<ghi::DescriptorSetHandle>,
	/// The sink's `main` and `depth` targets, cleared and stored by every frame's scene draw.
	attachments: [ghi::AttachmentInformation; 2],
}

/// The BESL path of the descriptor set the simple pipeline's shaders share, in `simple/layouts/scene.besl`.
pub(super) const SCENE_LAYER: &str = "::byte_engine::rendering::simple::layouts::scene::Scene";

impl RenderPass {
	pub fn new(index: usize, targets: [ghi::BaseImageHandle; 2]) -> Self {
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
			descriptor_set: None,
			attachments,
		}
	}
}

impl Entity for RenderPass {}

impl RenderPass {
	pub(super) fn prepare<'a>(
		&'a mut self,
		frame: &mut ghi::implementation::Frame,
		layout: &SetLayout,
		sink: &Sink,
		camera_data_buffer: ghi::BufferHandle<[CameraShaderData; 8]>,
		instance_data_buffer: ghi::BaseBufferHandle,
		vertex_buffer: ghi::BufferHandle<[[f32; 3]; SIMPLE_VERTEX_CAPACITY]>,
		index_buffer: ghi::BufferHandle<[u32; SIMPLE_INDEX_CAPACITY]>,
		pipeline: ghi::PipelineHandle,
		instance_batches: &'a [InstanceBatch],
		background: Option<crate::rendering::RenderPassReturn<'a>>,
	) -> impl RenderPassFunction + 'a {
		let descriptor_set = *self.descriptor_set.get_or_insert_with(|| {
			let set = layout.create_set(frame, "Simple Scene Descriptor Set");
			let scene = layout.binder(set);
			frame.write(&[
				scene.buffer("cameras", camera_data_buffer),
				scene.buffer("instances", instance_data_buffer),
			]);
			set
		});
		// The simple model has no transparent surfaces, so its background is drawn after every surface.
		let camera_data_buffer = frame.map(camera_data_buffer);

		camera_data_buffer[sink.index()] = CameraShaderData {
			vp: sink.view_projection().into(),
		};

		let sink_index = sink.index();
		let extent = sink.extent();
		let attachments = &self.attachments;

		move |c| {
			let mut pass = c.render_pass(extent, attachments);
			let vertex_buffer = pass.use_vertex_buffer(vertex_buffer);
			let index_buffer =
				pass.use_index_buffer(ghi::BufferDescriptor::new(index_buffer).index_type(ghi::DataTypes::U32));
			let descriptor_set = pass.use_set(descriptor_set);
			let render_pass = pass.begin();
			render_pass.bind_vertex_buffers(&[vertex_buffer]);
			render_pass.bind_index_buffer(index_buffer);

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
