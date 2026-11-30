use super::*;

impl crate::submission::command_buffer::BoundTilePipelineMode for CommandBufferRecording<'_> {
	fn dispatch_tiles(&mut self) {
		crate::resources::pipelines::tile::unsupported("Vulkan")
	}
}
