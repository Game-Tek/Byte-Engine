//! The opaque scene's light behind blended surfaces, copied before the transparent phase draws over it.
//!
//! Blended materials read the scene behind them at any screen position, for refraction and depth tints. The
//! transparent dispatch writes `Lit` at its own pixel while other threads would read it at theirs, so [`BackdropPass`]
//! copies the light into an image of its own first, which material evaluation reads through its `backdrop_color`
//! binding. The copy is half the sink's size: refraction blurs what it bends, so a quarter of the texels serves it, and
//! each texel is the mean of the four pixels it covers. The depth needs no copy: `Depth` holds the opaque layer all frame, so material evaluation binds it as
//! `backdrop_depth` itself.

use ghi::context::Context as _;
use utils::Extent;

use super::{ComputeStage, Pipelines};
use crate::rendering::pipelines::visibility::layout::set_layouts;
use crate::rendering::shaders::set_layout::SetLayouts;
use crate::rendering::{PipelineManagerClient, SetBinder};

/// Creates one sink's half-resolution backdrop image, which holds the opaque scene's light, already multiplied by
/// exposure, in the scene color format. Next, give it to [`BackdropPass::new`] in the sink's [`super::SinkTargets`].
pub(crate) fn create_backdrop_target(
	render_pass_builder: &mut crate::rendering::render_pass::RenderPassBuilder<'_>,
) -> ghi::BaseImageHandle {
	render_pass_builder
		.create_scaled_render_target(
			ghi::resources::image::Builder::new(crate::rendering::SCENE_COLOR_FORMAT, ghi::Uses::Storage | ghi::Uses::Image)
				.name("Backdrop Color"),
			2,
		)
		.into()
}

/// The `BackdropPass` struct copies one sink's opaque light for the blended materials that read the scene behind
/// them.
///
/// Create it with the sink's targets, then call [`Self::prepare`] in each frame whose transparent phase reads the
/// backdrop, and record the stage after the scene background and before the transparent visibility draw.
pub(super) struct BackdropPass {
	descriptor_set: ghi::DescriptorSetHandle,
	pipelines: Pipelines<1>,
}

impl BackdropPass {
	/// Binds `lit`, this frame's light, as the source and `color` as the copy, and `color` as the material evaluation
	/// set's `backdrop_color`. The layer fixes the sampler that filters the source.
	pub(super) fn new(
		context: &mut ghi::implementation::Context,
		layouts: &SetLayouts,
		pipeline_manager: &PipelineManagerClient,
		evaluation: SetBinder<'_>,
		lit: ghi::ImageHandle,
		color: ghi::BaseImageHandle,
	) -> Self {
		let descriptor_set = layouts.create_set(context, set_layouts::BACKDROP, "Backdrop Descriptor Set", |set| {
			[set.texture("source_lit", lit), set.image("color", color)]
		});
		// The layer fixes the sampler, which filters the light.
		context.write(&[evaluation.texture("backdrop_color", color)]);

		Self {
			descriptor_set,
			pipelines: Pipelines::request(pipeline_manager, ["backdrop"]),
		}
	}

	/// Returns the copy of a sink of `extent`, one thread per texel of the half-resolution copy, or `None` while its
	/// pipeline is still compiling.
	pub(super) fn prepare(
		&self,
		pipelines: &crate::rendering::pipelines::pipeline_compilation::ComputePipelines<'_>,
		extent: Extent,
	) -> Option<ComputeStage> {
		let [pipeline] = self.pipelines.resolve(pipelines)?;

		Some(ComputeStage {
			label: "Backdrop",
			pipeline,
			descriptor_sets: [self.descriptor_set],
			extent: extent.scaled_down(2),
			workgroup: Extent::new(8, 8, 1),
		})
	}
}
