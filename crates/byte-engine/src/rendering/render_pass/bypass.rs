use crate::rendering::{
	Sink,
	render_pass::{MainRenderTarget, RenderPassReturn, simple_tile},
};

/// The `ImageBypassPass` struct copies one image into another so the `main` chain keeps flowing past a pass that
/// does not write it.
///
/// `RenderPassBuilder::create_main_render_target` builds one for a replacement that can't be the incoming `main`'s
/// image, which the renderer records in a frame the pass records nothing. The renderer also builds one to present
/// scene color when no post-scene pass replaces `main`.
///
/// Uses a tile shader (`simple_tile`) so platforms with tile functions write the destination as a render attachment
/// without requiring `Uses::Storage`, while other platforms run the same shader as compute.
pub(crate) struct ImageBypassPass {
	render_pass: simple_tile::Pass,
}

impl ImageBypassPass {
	const TILE_PIPELINE: &'static str = "byte_engine/rendering/blit/image-tile.pipeline";

	/// Creates a tile copy from the pass input to the destination target that downstream passes or presentation consume.
	///
	/// The destination needs [`simple_tile::output_uses`], which `RenderPassBuilder::create_main_render_target`
	/// and the swapchain give it.
	pub(crate) fn forwarding(
		pipeline_manager: &crate::rendering::PipelineManagerClient,
		source: impl Into<ghi::BaseImageHandle>,
		destination: MainRenderTarget,
	) -> Self {
		Self::copy(
			pipeline_manager,
			"Render Pass Bypass",
			source.into(),
			destination,
			destination.format(),
		)
	}

	/// Creates a labeled tile copy between any image or swapchain source and destination of `destination_format`.
	///
	/// The source must carry [`ghi::Uses::Image`] (or [`ghi::Uses::Storage`] on compute-fallback platforms) and the
	/// destination must carry [`simple_tile::output_uses`].
	pub(crate) fn copy(
		pipeline_manager: &crate::rendering::PipelineManagerClient,
		label: &'static str,
		source: impl Into<ghi::ImageOrSwapchain>,
		destination: impl Into<ghi::ImageOrSwapchain>,
		destination_format: ghi::Formats,
	) -> Self {
		let pipeline = simple_tile::Pipeline::compile(pipeline_manager, label, Self::TILE_PIPELINE, &[destination_format]);
		let render_pass = pipeline.bind(
			label,
			&[simple_tile::Resource::image("source", source)],
			&[simple_tile::Output::new("result", destination)],
		);

		Self { render_pass }
	}

	/// Reports whether the copy pipeline and descriptor sets are published and ready to record.
	pub(crate) fn is_ready(&mut self, frame: &mut ghi::implementation::Frame) -> bool {
		self.render_pass.ready(frame).is_some()
	}

	/// Prepares the forwarding copy for the current sink.
	pub(crate) fn prepare<'a>(
		&mut self,
		frame: &mut ghi::implementation::Frame,
		sink: &Sink,
		frame_allocator: &'a bumpalo::Bump,
	) -> Option<RenderPassReturn<'a>> {
		self.render_pass.prepare(frame, sink, frame_allocator)
	}
}

#[cfg(test)]
mod tests {
	use besl::vm::Texture;

	use crate::rendering::shaders::shader_vm_test::{
		PIXEL_TILE, assert_rgba_close, compile_source, empty_image, rgba, run_at, run_pixel,
	};

	const IMAGE_BYPASS_SHADER: &str = include_str!("../../../assets/rendering/blit/image.besl");
	const IMAGE_TILE_BYPASS_SHADER: &str = include_str!("../../../assets/rendering/blit/image-tile.besl");

	/// Verifies that the compute and the tile copy forward every pixel, and that the invocations past the image's edge,
	/// which dispatch rounding and a partial tile produce, read nothing and write nothing.
	#[test]
	fn image_bypass_besl_vm_copies_pixels_and_ignores_out_of_bounds_invocations() {
		let expected = [
			[0.1, 0.2, 0.3, 0.4],
			[0.5, 0.6, 0.7, 0.8],
			[0.9, 0.8, 0.7, 0.6],
			[0.4, 0.3, 0.2, 0.1],
		];
		for tile in [false, true] {
			let program = compile_source(if tile { IMAGE_TILE_BYPASS_SHADER } else { IMAGE_BYPASS_SHADER });
			let mut source = Texture::from_texels(2, 2, &expected);
			let mut result = empty_image(2, 2);
			for y in 0..4 {
				for x in 0..4 {
					let mut descriptors = program.bindings();
					descriptors.bind_image("source", &mut source);
					if tile {
						descriptors.bind_output_image(0, &mut result);
						run_pixel(&program, &mut descriptors, [x, y], PIXEL_TILE, [2, 2]);
					} else {
						descriptors.bind_image("result", &mut result);
						run_at(&program, &mut descriptors, [x, y]);
					}
				}
			}
			for (index, expected) in expected.into_iter().enumerate() {
				assert_rgba_close(rgba(&result, [(index % 2) as u32, (index / 2) as u32]), expected, 0.0);
			}
		}
	}
}
