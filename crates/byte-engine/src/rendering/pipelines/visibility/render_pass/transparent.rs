//! The transparent phase: the blended surfaces, drawn forward over the opaque scene in one render pass, then their
//! screen-space reflections, traced at half resolution, blended with the previous frame's, and added to `Lit`.
//!
//! The render pass keeps one blended layer, the nearest surface at each pixel, and shades each of its pixels once. It
//! copies the opaque `Depth` into a transient depth, draws every blended meshlet into it depth-first with the
//! visibility pipeline, then draws them again with the transparent uber shaders, testing near-or-equal without writing
//! depth, so only the nearest surface's fragments run. Raster positions are invariant, so both draws reach the same
//! depth; see `forward-mesh.besl`. Every attachment but `Lit` stays in tile memory where the device keeps it there.

use ghi::TransferRecording as _;
use utils::Extent;

use super::super::geometry::mesh_dispatch::MeshDispatch;
use super::super::layout::set_layouts;
use super::super::layout::shader_data::MaterialEvaluationPushConstant;
use super::{OcclusionPhase, Pipelines, VISIBILITY_CLEAR, record_meshlet_dispatches};
use crate::rendering::PipelineManagerClient;
use crate::rendering::shaders::set_layout::SetLayouts;

/// The raster pipeline the transparent uber shaders draw with; the loader gives each one its shader as the fragment.
pub(crate) const TRANSPARENT_FORWARD_PIPELINE: &str = "byte_engine/rendering/visibility/transparent-forward.pipeline";

/// The color attachment the transparent render pass binds `Lit` at, after the visibility IDs, which the forward
/// shaders blend their light into.
pub(crate) const TRANSPARENT_LIT_ATTACHMENT: u8 = 1;

/// The `TransparentTargets` struct names the images the transparent phase draws with, which the sink owns.
#[derive(Clone, Copy)]
pub(super) struct TransparentTargets {
	/// The scene's light, which the blended surfaces composite over.
	pub(super) lit: ghi::ImageHandle,
	/// The opaque layer's depth, which the render pass copies and the reflection composite tests against.
	pub(super) depth: ghi::ImageHandle,
	/// The visibility IDs, which a frame that takes screen queries replaces with the blended layer's.
	pub(super) visibility: ghi::BaseImageHandle,
	/// The transient IDs every other frame draws instead.
	pub(super) transient_visibility: ghi::BaseImageHandle,
	/// The transient depth the blended layer resolves in.
	pub(super) depth_copy: ghi::BaseImageHandle,
	/// The half-resolution images the blended layer's reflections trace through.
	pub(super) reflections: TransparentReflectionTargets,
}

/// The `TransparentReflectionTargets` struct names the half-resolution images one sink's transparent reflections pass
/// between the forward draw, the trace, and the composite; see `layouts/transparent_reflections.besl`.
#[derive(Clone, Copy)]
pub(crate) struct TransparentReflectionTargets {
	/// Each block's mirror ray and roughness.
	ray: ghi::BaseImageHandle,
	/// Each block's specular weight.
	specular: ghi::BaseImageHandle,
	/// The blended surface's reverse-Z depth at each block's first pixel, or zero where no blended surface covers it.
	depth: ghi::BaseImageHandle,
	/// The traced light and each ray's hit distance, which the temporal pass blends into `history`.
	output: ghi::BaseImageHandle,
	/// The traced light blended with the previous frame's, which the composite adds to `Lit` and the next frame's
	/// temporal pass reads.
	history: ghi::ImageHandle,
}

/// Creates one sink's half-resolution transparent reflection images. Next, give them to [`TransparentPass::new`] in the
/// sink's [`super::SinkTargets`].
pub(crate) fn create_transparent_reflection_targets(
	render_pass_builder: &mut crate::rendering::render_pass::RenderPassBuilder<'_>,
) -> TransparentReflectionTargets {
	let mut half = |name, format, uses| -> ghi::BaseImageHandle {
		render_pass_builder
			.create_scaled_render_target(ghi::resources::image::Builder::new(format, uses).name(name), 2)
			.into()
	};
	let ray = half("Transparent Reflection Ray", ghi::Formats::RGBA16F, ghi::Uses::Storage);
	let specular = half("Transparent Reflection Specular", ghi::Formats::RGBA16F, ghi::Uses::Storage);
	let output = half("Transparent Reflection Output", ghi::Formats::RGBA16F, ghi::Uses::Storage);
	// Cleared to zero before each draw, so the trace and the composite skip the blocks no blended surface covers.
	let depth = half("Transparent Reflection Depth", ghi::Formats::R32F, ghi::Uses::Storage);
	let history = render_pass_builder.create_history_target(
		ghi::resources::image::Builder::new(ghi::Formats::RGBA16F, ghi::Uses::Storage | ghi::Uses::Image)
			.name("Transparent Reflection History"),
		2,
	);
	TransparentReflectionTargets {
		ray,
		specular,
		depth,
		output,
		history,
	}
}

/// The `TransparentPass` struct holds what one sink's transparent phase draws with: its render pass's targets, the
/// sets its stages read, the depth copy and prepass pipelines, and the reflection pipelines.
///
/// Create it with the sink's [`TransparentTargets`], then call [`Self::prepare`] in each frame that draws a blended
/// instance and record what it returns after the backdrop copy.
pub(super) struct TransparentPass {
	targets: TransparentTargets,
	/// The set the depth copy reads `depth` through; see `layouts/depth_copy.besl`.
	depth_copy_descriptor_set: ghi::DescriptorSetHandle,
	/// The sets the task, mesh, and forward fragment stages read: the scene, the sink's occlusion culling, material
	/// evaluation, and the sun's cascades.
	descriptor_sets: [ghi::DescriptorSetHandle; 4],
	reflections_descriptor_set: ghi::DescriptorSetHandle,
	/// The depth copy, the depth prepass, the reflection trace, its temporal blend, and the reflection composite.
	pipelines: Pipelines<5>,
	/// Time the render pass, the reflection trace, its temporal blend, and the composite.
	counters: [ghi::CounterHandle; 4],
}

/// The `TransparentDraw` struct holds what [`TransparentPass::prepare`] resolved for one frame's recording.
pub(super) struct TransparentDraw<'a> {
	pass: &'a TransparentPass,
	pipelines: [ghi::PipelineHandle; 5],
	/// The pipeline of each transparent uber shader the frame's instances use.
	shaders: smallvec::SmallVec<[ghi::PipelineHandle; 2]>,
	push_constant: MaterialEvaluationPushConstant,
	dispatch: MeshDispatch,
	camera_view: usize,
	extent: Extent,
	/// Whether the frame takes screen queries, which read the blended layer's IDs from `visibility`.
	stores_visibility: bool,
}

impl TransparentPass {
	/// Binds the sink's `targets` and its stages' `descriptor_sets` (the scene, occlusion culling, material evaluation,
	/// and directional shadow sets), and requests the pipelines. `counters` time the render pass, the reflection trace,
	/// its temporal blend, and the composite.
	pub(super) fn new(
		context: &mut ghi::implementation::Context,
		layouts: &SetLayouts,
		pipeline_manager: &PipelineManagerClient,
		targets: TransparentTargets,
		descriptor_sets: [ghi::DescriptorSetHandle; 4],
		counters: [ghi::CounterHandle; 4],
	) -> Self {
		let depth_copy_descriptor_set =
			layouts.create_set(context, set_layouts::DEPTH_COPY, "Depth Copy Descriptor Set", |set| {
				[set.texture("source_depth", targets.depth)]
			});
		let reflections = targets.reflections;
		let reflections_descriptor_set = layouts.create_set(
			context,
			set_layouts::TRANSPARENT_REFLECTIONS,
			"Transparent Reflections Descriptor Set",
			|set| {
				[
					set.image("reflection_ray", reflections.ray),
					set.image("reflection_specular", reflections.specular),
					set.image("reflection_output", reflections.output),
					set.image("reflection_depth", reflections.depth),
					set.texture("opaque_depth", targets.depth),
					set.image("reflection_history", reflections.history),
					set.texture("reflection_history_sampled", reflections.history),
					// The previous frame's copy holds nothing usable after a resize or on the sink's first frame; the
					// temporal pass reads it only while the reflection parameters mark history valid.
					set.texture_with_frame("previous_reflection_history", reflections.history, -1),
				]
			},
		);

		Self {
			targets,
			depth_copy_descriptor_set,
			descriptor_sets,
			reflections_descriptor_set,
			pipelines: Pipelines::request(
				pipeline_manager,
				[
					"depth-copy",
					"transparent-prepass",
					"transparent-ssr-trace",
					"transparent-ssr-temporal",
					"transparent-ssr-composite",
				],
			),
			counters,
		}
	}

	/// Prepares one frame's transparent phase over a sink of `extent`: `dispatch` draws its blended instances, with each
	/// of `shaders`, the pipelines of the transparent uber shaders they use, and `push_constant` as material evaluation's
	/// push constant.
	///
	/// Returns `None` while a pipeline is still compiling, which holds the frame back.
	pub(super) fn prepare(
		&self,
		pipelines: &crate::rendering::pipelines::pipeline_compilation::ComputePipelines<'_>,
		shaders: smallvec::SmallVec<[ghi::PipelineHandle; 2]>,
		push_constant: MaterialEvaluationPushConstant,
		dispatch: MeshDispatch,
		camera_view: usize,
		extent: Extent,
		stores_visibility: bool,
	) -> Option<TransparentDraw<'_>> {
		Some(TransparentDraw {
			pass: self,
			pipelines: self.pipelines.resolve(pipelines)?,
			shaders,
			push_constant,
			dispatch,
			camera_view,
			extent,
			stores_visibility,
		})
	}
}

impl TransparentDraw<'_> {
	/// Records the transparent render pass, then the reflection trace, its temporal blend, and the composite.
	pub(super) fn record(&self, c: &mut ghi::implementation::CommandBufferRecording) {
		use ghi::submission::command_buffer::{
			BoundComputePipelineMode as _, BoundPassPipelineLayoutMode as _, BoundPipelineLayoutMode as _,
			BoundScreenPipelineMode as _, CommandBufferRecording as _, CommonCommandBufferMode as _,
			RasterizationRenderPassMode as _,
		};

		let pass = self.pass;
		let targets = pass.targets;
		let [depth_copy, prepass, trace, temporal, composite] = self.pipelines;
		let [draw_counter, trace_counter, temporal_counter, composite_counter] = pass.counters;
		let [scene, occlusion, evaluation, shadows] = pass.descriptor_sets;
		let lit = ghi::AttachmentInformation::color(
			targets.lit,
			ghi::Layouts::RenderTarget,
			ghi::LoadOp::Load,
			ghi::StoreOp::Store,
		)
		.format(crate::rendering::SCENE_COLOR_FORMAT);

		c.counter(draw_counter, |c| {
			c.start_region(|label| label.write_str("Transparent Draw"));
			// Blocks no blended surface covers keep this zero, which the trace and the composite skip.
			c.clear_images(&[(targets.reflections.depth, ghi::ClearValue::Color(utils::RGBA::black()))]);
			let (visibility, store) = if self.stores_visibility {
				(targets.visibility, ghi::StoreOp::Store)
			} else {
				(targets.transient_visibility, ghi::StoreOp::Discard)
			};
			// The color attachments are the IDs, then `Lit` at `TRANSPARENT_LIT_ATTACHMENT`.
			let attachments = [
				ghi::AttachmentInformation::color(visibility, ghi::Layouts::RenderTarget, VISIBILITY_CLEAR, store),
				lit,
				// The depth copy writes every pixel, so nothing needs loading or clearing first.
				ghi::AttachmentInformation::depth(
					targets.depth_copy,
					ghi::Layouts::RenderTarget,
					ghi::LoadOp::Discard,
					ghi::StoreOp::Discard,
				),
			];
			let mut render_pass = c.render_pass(self.extent, &attachments);
			let depth_copy_set = render_pass.use_set(pass.depth_copy_descriptor_set);
			let [scene_pass, occlusion_pass, evaluation_pass, shadows_pass, reflections_pass] =
				render_pass.use_sets([scene, occlusion, evaluation, shadows, pass.reflections_descriptor_set]);
			let dispatch = self.dispatch.use_in(&mut render_pass);
			let c = render_pass.begin();
			let bound = c.bind_screen_pipeline(depth_copy);
			bound.bind_descriptor_sets(&[depth_copy_set]);
			bound.draw_screen();
			// The prepass keeps the nearest blended surface in depth, against the opaque layer's occlusion pyramid. The
			// sink's camera is the one view both draws cull against.
			let ranges = [(dispatch, Some(prepass))];
			let draw = |c: &mut _, sets: &[_], ranges, push_constant| {
				record_meshlet_dispatches(
					c,
					sets,
					OcclusionPhase::Test,
					ranges,
					self.camera_view,
					1,
					0.0,
					0.0,
					self.extent,
					push_constant,
				)
			};
			draw(c, &[scene_pass, occlusion_pass], ranges, None);
			// Each shader draws every blended instance and discards the fragments of the other one's materials.
			let forward_sets = [scene_pass, occlusion_pass, evaluation_pass, shadows_pass, reflections_pass];
			for shader in &self.shaders {
				draw(c, &forward_sets, [(dispatch, Some(*shader))], Some(self.push_constant));
			}
			c.end_render_pass();
			c.end_region();
		});

		c.counter(trace_counter, |c| {
			c.start_region(|label| label.write_str("Transparent SSR Trace"));
			let bound = c.bind_compute_pipeline(trace);
			bound.bind_descriptor_sets(&[scene, evaluation, pass.reflections_descriptor_set]);
			bound.write_push_constant(0, self.camera_view as u32);
			bound.dispatch(ghi::DispatchExtent::new(self.extent.scaled_down(2), Extent::square(8)));
			c.end_region();
		});
		c.counter(temporal_counter, |c| {
			c.start_region(|label| label.write_str("Transparent SSR Temporal"));
			let bound = c.bind_compute_pipeline(temporal);
			bound.bind_descriptor_sets(&[scene, evaluation, pass.reflections_descriptor_set]);
			bound.write_push_constant(0, self.camera_view as u32);
			bound.dispatch(ghi::DispatchExtent::new(self.extent.scaled_down(2), Extent::square(8)));
			c.end_region();
		});
		c.counter(composite_counter, |c| {
			c.start_region(|label| label.write_str("Transparent SSR Composite"));
			let attachments = [lit];
			let mut render_pass = c.render_pass(self.extent, &attachments);
			let reflections_set = render_pass.use_set(pass.reflections_descriptor_set);
			let render_pass = render_pass.begin();
			let bound = render_pass.bind_screen_pipeline(composite);
			bound.bind_descriptor_sets(&[reflections_set]);
			bound.draw_screen();
			render_pass.end_render_pass();
			c.end_region();
		});
	}
}
