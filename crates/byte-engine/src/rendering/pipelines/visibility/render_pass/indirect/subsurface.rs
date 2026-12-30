//! Subsurface scattering: the diffuse light of skin, wax, and other subsurface materials, spread beneath their surface.
//!
//! Opaque material evaluation leaves each subsurface pixel's diffuse light out of the lit image and writes it to the
//! [`SubsurfaceTargets`] instead. [`SubsurfacePass`] then spreads it along Christensen and Burley's diffusion profile
//! and adds it to the lit image, before the background and the transparent phase. Build it in with
//! `render.subsurface.enabled`; see the subsurface scattering design note.

use ghi::context::ContextCreate as _;
use ghi::submission::frame::Frame as _;
use utils::Extent;

use super::super::Pipelines;
use super::super::min_depth_pyramid::{ScreenViewData, screen_view_data};
use crate::rendering::pipelines::visibility::layout::set_layouts;
use crate::rendering::pipelines::visibility::materials::features::SUBSURFACE_PIPELINES;
use crate::rendering::shaders::lookup_textures::blue_noise_slice;
use crate::rendering::shaders::set_layout::SetLayouts;
use crate::rendering::{PipelineManagerClient, Sink};

/// The `SubsurfaceTargets` struct holds the full-size images opaque material evaluation leaves for the subsurface pass.
///
/// They are render targets so the renderer sizes them with the sink and the inspector can capture them by name. Create
/// them with [`create_subsurface_targets`], then hand them to material evaluation and to [`SubsurfacePass::new`].
#[derive(Clone, Copy)]
pub(crate) struct SubsurfaceTargets {
	/// The diffuse light before scattering, weighted by the square root of the albedo and pre-exposed, named
	/// `Subsurface Diffuse`.
	pub(crate) diffuse: ghi::BaseImageHandle,
	/// The profile scale `d` per channel, in meters, named `Subsurface Shape`.
	pub(crate) shape: ghi::BaseImageHandle,
	/// The square root of the albedo, with alpha 1 at subsurface pixels, named `Subsurface Albedo`.
	pub(crate) albedo: ghi::BaseImageHandle,
}

/// Creates the subsurface targets for the sink that `render_pass_builder` sets up.
pub(crate) fn create_subsurface_targets(
	render_pass_builder: &mut crate::rendering::render_pass::RenderPassBuilder<'_>,
) -> SubsurfaceTargets {
	let mut target = |name, format| {
		render_pass_builder
			.create_scaled_render_target(
				ghi::resources::image::Builder::new(format, ghi::Uses::Storage | ghi::Uses::Image).name(name),
				1,
			)
			.into()
	};
	SubsurfaceTargets {
		diffuse: target("Subsurface Diffuse", ghi::Formats::RGBA16F),
		shape: target("Subsurface Shape", ghi::Formats::RGBA16F),
		albedo: target("Subsurface Albedo", ghi::Formats::RGBA8UNORM),
	}
}

/// The `SubsurfaceShaderParameters` struct carries the blue noise slice and whether the disk turns, as
/// `SubsurfaceParameters` in `layouts/subsurface.besl` declares them.
#[repr(C)]
#[derive(Clone, Copy, Debug, Default, bytemuck::Pod, bytemuck::Zeroable)]
struct SubsurfaceShaderParameters {
	noise_slice: u32,
	rotates: u32,
}

/// The `SubsurfaceStage` struct holds one frame's prepared fullscreen additive raster pass for [`SubsurfacePass`].
pub(in super::super) struct SubsurfaceStage {
	pipeline: ghi::PipelineHandle,
	descriptor_set: ghi::DescriptorSetHandle,
	lit: ghi::BaseImageHandle,
	depth: ghi::BaseImageHandle,
	extent: Extent,
}

impl SubsurfaceStage {
	/// Records the fullscreen additive subsurface pass over `lit`, using `depth` read-only for Early-Z sky rejection.
	pub(in super::super) fn record(&self, c: &mut ghi::implementation::CommandBufferRecording) {
		use ghi::submission::command_buffer::{
			BoundPassPipelineLayoutMode as _, BoundScreenPipelineMode as _, CommandBufferRecording as _,
			CommonCommandBufferMode as _, RasterizationRenderPassMode as _,
		};

		let attachments = [
			ghi::AttachmentInformation::color(self.lit, ghi::Layouts::RenderTarget, ghi::LoadOp::Load, ghi::StoreOp::Store)
				.format(crate::rendering::SCENE_COLOR_FORMAT),
			ghi::AttachmentInformation::depth(
				self.depth,
				ghi::Layouts::RenderTarget,
				ghi::LoadOp::Load,
				ghi::StoreOp::Discard,
			)
			.format(ghi::Formats::Depth32)
			.read_only(),
		];
		c.start_region(|label| label.write_str("Subsurface"));
		let mut pass = c.render_pass(self.extent, &attachments);
		let descriptor_set = pass.use_set(self.descriptor_set);
		let render_pass = pass.begin();
		let bound = render_pass.bind_screen_pipeline(self.pipeline);
		bound.bind_descriptor_sets(&[descriptor_set]);
		bound.draw_screen();
		render_pass.end_render_pass();
		c.end_region();
	}
}

/// The `SubsurfacePass` struct spreads the diffuse light of a sink's subsurface pixels after opaque material
/// evaluation.
pub(in super::super) struct SubsurfacePass {
	descriptor_set: ghi::DescriptorSetHandle,
	lit: ghi::BaseImageHandle,
	depth: ghi::BaseImageHandle,
	/// The full-resolution camera constants the pass rebuilds view-space distances with.
	view_data: ghi::BufferHandle<ScreenViewData>,
	parameters: ghi::BufferHandle<SubsurfaceShaderParameters>,
	pipelines: Pipelines<1>,
}

impl SubsurfacePass {
	/// Returns this pass's compiled pipelines, or `None` while one is still compiling, which holds the frame back.
	pub(in super::super) fn pipelines(
		&self,
		pipelines: &crate::rendering::pipelines::pipeline_compilation::ComputePipelines<'_>,
	) -> Option<[ghi::PipelineHandle; 1]> {
		self.pipelines.resolve(pipelines)
	}

	/// Binds this frame's `depth`, the `targets` material evaluation writes, and the engine's `blue_noise`, which turns
	/// each pixel's disk while the sink is jittered. The pass adds scattered light into `lit` as a color attachment.
	pub(in super::super) fn new(
		context: &mut ghi::implementation::Context,
		layouts: &SetLayouts,
		pipeline_manager: &PipelineManagerClient,
		depth: ghi::BaseImageHandle,
		lit: ghi::ImageHandle,
		targets: SubsurfaceTargets,
		blue_noise: ghi::ImageHandle,
	) -> Self {
		let view_data = context.build_buffer(super::super::frame_buffer("Subsurface View Data"));
		let parameters = context.build_buffer(super::super::frame_buffer("Subsurface Parameters"));
		let descriptor_set = layouts.create_set(context, set_layouts::SUBSURFACE, "Subsurface Descriptor Set", |set| {
			[
				set.buffer("view", view_data),
				set.texture("depth", depth),
				set.texture("diffuse_light", targets.diffuse),
				set.texture("profile_scale", targets.shape),
				set.texture("albedo_root", targets.albedo),
				set.buffer("parameters", parameters),
				set.texture("blue_noise", blue_noise),
			]
		});

		Self {
			descriptor_set,
			lit: lit.into(),
			depth,
			view_data,
			parameters,
			pipelines: Pipelines::request(pipeline_manager, SUBSURFACE_PIPELINES),
		}
	}

	/// Uploads this frame's full-resolution camera constants and returns the raster stage, which records after opaque
	/// material evaluation.
	pub(in super::super) fn prepare(
		&self,
		frame: &mut ghi::implementation::Frame,
		sink: &Sink,
		[pipeline]: [ghi::PipelineHandle; 1],
	) -> SubsurfaceStage {
		let extent = sink.extent();
		*frame.map(self.view_data) = screen_view_data(sink, extent);
		*frame.map(self.parameters) = SubsurfaceShaderParameters {
			noise_slice: blue_noise_slice(sink, frame.key().frame_index()),
			rotates: sink.is_jittered() as u32,
		};

		SubsurfaceStage {
			pipeline,
			descriptor_set: self.descriptor_set,
			lit: self.lit,
			depth: self.depth,
			extent,
		}
	}
}
