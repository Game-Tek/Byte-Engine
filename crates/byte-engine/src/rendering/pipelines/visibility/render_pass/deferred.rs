//! Deferred material evaluation: the opaque phase's surface shaders and the lighting shader in one render pass, over a
//! G-buffer that never leaves it. See [`super::super::materials::features::MaterialEvaluationMode::Deferred`].

use ghi::context::ContextCreate as _;

use super::super::layout::set_layouts;
use crate::rendering::render_pass::RenderPassBuilder;

/// The G-buffer attachments, in the order the surface shaders' outputs and the `GBuffer` layer's attachment indices
/// take them, as the rendering reference's deferred G-buffer lists them, with their names in the layer.
const GBUFFER: [(&str, &str, ghi::Formats); GBUFFER_ATTACHMENTS] = [
	("G-Buffer Albedo", "surface_albedo", ghi::Formats::RGBA8sRGB),
	("G-Buffer Normal", "surface_normal", ghi::Formats::U32),
	("G-Buffer Emission", "surface_emission", ghi::Formats::RGBu11u11u10),
	("G-Buffer Geometry", "surface_geometry", ghi::Formats::U32),
	("G-Buffer Indirect", "surface_indirect", ghi::Formats::U32),
	("G-Buffer Scattering", "surface_scattering", ghi::Formats::RGBA8UNORM),
];

/// The number of G-buffer attachments.
pub(crate) const GBUFFER_ATTACHMENTS: usize = 6;

/// The raster pipeline the lighting shader draws with, as the bake names it; the loader gives it the lighting shader as
/// the fragment.
pub(crate) const LIGHTING_PIPELINE: &str = "byte_engine/rendering/visibility/deferred-lighting.pipeline";

/// The additive raster pipeline the local-lights shader draws with, after [`LIGHTING_PIPELINE`] when local lights exist.
pub(crate) const LIGHTING_LOCAL_PIPELINE: &str = "byte_engine/rendering/visibility/deferred-lighting-local.pipeline";

/// The raster pipeline the surface shaders draw with; the loader gives each one its surface shader as the fragment.
pub(crate) const SURFACE_PIPELINE: &str = "byte_engine/rendering/visibility/deferred-surface.pipeline";

/// The raster pipeline that writes the background's motion, named as [`super::Pipelines::request`] takes it. Its
/// depth test passes only where no surface was drawn, the pixels every other draw of the pass skips.
const BACKGROUND_PIPELINES: [&str; 1] = ["deferred-background"];

/// Creates a sink's G-buffer: one transient image per attachment, which the deferred render pass alone uses.
pub(crate) fn create_gbuffer_targets(
	render_pass_builder: &mut RenderPassBuilder<'_>,
) -> [ghi::BaseImageHandle; GBUFFER_ATTACHMENTS] {
	GBUFFER.map(|(name, _, format)| {
		render_pass_builder
			.create_transient_render_target(ghi::resources::image::Builder::new(format, ghi::Uses::empty()).name(name))
			.into()
	})
}

/// The `DeferredEvaluation` struct holds what a sink's deferred render pass draws with besides material evaluation's
/// own sets and pipelines: its G-buffer and the set the lighting shader reads it and the scene's depth through.
///
/// [`super::materials::MaterialEvaluationPass`] records the pass in the opaque phase of a deferred bake.
pub(super) struct DeferredEvaluation {
	gbuffer: [ghi::BaseImageHandle; GBUFFER_ATTACHMENTS],
	lit: ghi::BaseImageHandle,
	depth: ghi::BaseImageHandle,
	gbuffer_descriptor_set: ghi::DescriptorSetHandle,
	/// The pipeline that writes the background's motion; see [`BACKGROUND_PIPELINES`].
	background: super::Pipelines<1>,
}

/// The `DeferredHandles` struct copies the GPU handles [`DeferredEvaluation`] needs during command recording.
#[derive(Clone, Copy)]
pub(super) struct DeferredHandles {
	gbuffer: [ghi::BaseImageHandle; GBUFFER_ATTACHMENTS],
	lit: ghi::BaseImageHandle,
	depth: ghi::BaseImageHandle,
	gbuffer_descriptor_set: ghi::DescriptorSetHandle,
}

impl DeferredEvaluation {
	/// Binds `gbuffer`, from [`create_gbuffer_targets`], and `depth`, the scene's reverse-Z depth, in a new `GBuffer`
	/// set, and keeps `lit` as the color attachment for deferred lighting.
	pub(super) fn new(
		context: &mut ghi::implementation::Context,
		pipeline_manager: &crate::rendering::PipelineManagerClient,
		gbuffer: [ghi::BaseImageHandle; GBUFFER_ATTACHMENTS],
		lit: ghi::ImageHandle,
		depth: ghi::ImageHandle,
	) -> Self {
		let point_sampler = context.build_sampler(super::point_sampler());
		let gbuffer_descriptor_set = set_layouts::create_set(context, set_layouts::GBUFFER, "G-Buffer Descriptor Set", |set| {
			let mut writes = [set.sampled("visibility_depth", depth, point_sampler); GBUFFER_ATTACHMENTS + 1];
			for (write, (attachment, (_, name, _))) in writes.iter_mut().zip(gbuffer.into_iter().zip(GBUFFER)) {
				*write = set.image(name, attachment);
			}
			writes
		});
		Self {
			gbuffer,
			lit: lit.into(),
			depth: depth.into(),
			gbuffer_descriptor_set,
			background: super::Pipelines::request(pipeline_manager, BACKGROUND_PIPELINES),
		}
	}

	/// Returns the compiled pipeline that writes the background's motion, or `None` while it is still compiling.
	pub(super) fn background_pipeline(
		&self,
		pipeline_manager: &crate::rendering::PipelineManagerClient,
	) -> Option<ghi::PipelineHandle> {
		self.background.resolve(pipeline_manager).map(|[pipeline]| pipeline)
	}

	/// Returns a `Copy` snapshot of the handles needed while recording commands.
	pub(super) fn handles(&self) -> DeferredHandles {
		DeferredHandles {
			gbuffer: self.gbuffer,
			lit: self.lit,
			depth: self.depth,
			gbuffer_descriptor_set: self.gbuffer_descriptor_set,
		}
	}
}

impl DeferredHandles {

	/// Records the deferred render pass over `extent`: attaches the transient G-buffer, `Lit` as color attachment 6
	/// (cleared to zero so sky pixels need no shader write), and the scene's reverse-Z depth buffer read-only so
	/// hardware Early-Z (`depth_compare = NotEqual` against `z = 0.0`) rejects all sky pixels across every surface
	/// draw and the lighting draw. `background`, in a frame that writes motion, draws last and runs only at those sky
	/// pixels.
	pub(super) fn record(
		&self,
		c: &mut ghi::implementation::CommandBufferRecording,
		extent: utils::Extent,
		surfaces: impl IntoIterator<Item = ghi::PipelineHandle>,
		lighting_pipeline: ghi::PipelineHandle,
		local_lighting_pipeline: Option<ghi::PipelineHandle>,
		background: Option<ghi::PipelineHandle>,
		descriptor_sets: [ghi::DescriptorSetHandle; 4],
		push_constant: super::super::layout::shader_data::MaterialEvaluationPushConstant,
	) {
		use ghi::submission::command_buffer::{
			BoundPipelineLayoutMode as _, BoundRasterizationPipelineMode as _, CommandBufferRecording as _,
			RasterizationRenderPassMode as _,
		};

		let mut attachments = [ghi::AttachmentInformation::depth(
			self.depth,
			ghi::Layouts::RenderTarget,
			ghi::LoadOp::Load,
			ghi::StoreOp::Discard,
		)
		.format(ghi::Formats::Depth32)
		.read_only(); GBUFFER_ATTACHMENTS + 2];
		for index in 0..GBUFFER_ATTACHMENTS {
			attachments[index] = ghi::AttachmentInformation::color(
				self.gbuffer[index],
				ghi::Layouts::RenderTarget,
				ghi::LoadOp::Discard,
				ghi::StoreOp::Discard,
			)
			.format(GBUFFER[index].2);
		}
		attachments[GBUFFER_ATTACHMENTS] = ghi::AttachmentInformation::color(
			self.lit,
			ghi::Layouts::RenderTarget,
			ghi::LoadOp::Clear(ghi::ClearValue::Color(utils::RGBA::black())),
			ghi::StoreOp::Store,
		)
		.format(crate::rendering::SCENE_COLOR_FORMAT);
		let render_pass = c.start_render_pass(extent, &attachments);
		for pipeline in surfaces {
			let bound = render_pass.bind_raster_pipeline(pipeline);
			bound.bind_descriptor_sets(&descriptor_sets);
			bound.write_push_constant(0, push_constant);
			bound.draw(3, 1, 0, 0);
		}
		render_pass.read_attachments(&[0, 1, 2, 3, 4, 5]);
		let [scene, visibility, evaluation, shadows] = descriptor_sets;
		let lighting_sets = [scene, visibility, evaluation, shadows, self.gbuffer_descriptor_set];
		let bound = render_pass.bind_raster_pipeline(lighting_pipeline);
		bound.bind_descriptor_sets(&lighting_sets);
		bound.write_push_constant(0, push_constant);
		bound.draw(3, 1, 0, 0);
		if let Some(local_pipeline) = local_lighting_pipeline {
			let bound = render_pass.bind_raster_pipeline(local_pipeline);
			bound.bind_descriptor_sets(&lighting_sets);
			bound.write_push_constant(0, push_constant);
			bound.draw(3, 1, 0, 0);
		}
		if let Some(background) = background {
			let bound = render_pass.bind_raster_pipeline(background);
			bound.bind_descriptor_sets(&descriptor_sets);
			bound.write_push_constant(0, push_constant);
			bound.draw(3, 1, 0, 0);
		}
		render_pass.end_render_pass();
	}
}
