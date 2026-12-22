//! Ground-truth ambient occlusion and its bent normal, evaluated at half resolution from the linear depth pyramid.
//!
//! It is one of the techniques [`super`] runs; the shared denoise and upscale read what it writes.
//! Select it with `render.ambient-occlusion.technique`, and leave it out of a project's shaders with
//! `render.gtao.enabled`.

use ghi::context::ContextCreate as _;
use ghi::submission::frame::Frame as _;
use utils::Extent;

use super::super::super::{ComputeStage, Pipelines};
use super::{AMBIENT_OCCLUSION_RESOLUTION_DIVISOR, AmbientOcclusionTargets};
use crate::configuration::{Read, Setting};
use crate::rendering::field_setting;
use crate::rendering::pipelines::visibility::layout::set_layouts;
use crate::rendering::pipelines::visibility::materials::features::GTAO_PIPELINES;
use crate::rendering::shaders::lookup_textures::blue_noise_slice;
use crate::rendering::shaders::set_layout::SetLayouts;
use crate::rendering::{PipelineManagerClient, Sink};

const MIN_SAMPLES_PER_RAY: u32 = 1;
const MAX_SAMPLES_PER_RAY: u32 = 32;
const MIN_RADIAL_RAYS: u32 = 2;
const MAX_RADIAL_RAYS: u32 = 32;

/// The `GtaoSettings` struct defines the runtime quality and world-space search controls for GTAO.
#[derive(Clone, Copy, Debug, PartialEq)]
pub(crate) struct GtaoSettings {
	/// Whether the project built GTAO into its shaders, which is decided once, at startup.
	pub(crate) built_in: bool,
	pub(crate) radius: f32,
	pub(crate) samples_per_ray: u32,
	pub(crate) radial_rays: u32,
}

impl GtaoSettings {
	/// Creates the default controls of a renderer that built GTAO in when `built_in`.
	pub(crate) fn new(built_in: bool) -> Self {
		Self {
			built_in,
			radius: 1.0,
			samples_per_ray: 3,
			radial_rays: 4,
		}
	}

	/// The runtime settings, named inside the `render.gtao.` port.
	///
	/// Whether GTAO is built in is decided once, at startup. Its startup value, which every port receives, is accepted
	/// as it is; any other value is not set.
	pub(crate) const SETTINGS: &'static [Setting<Self>] = &[
		Setting::bool(
			"enabled",
			|s| Read::Bool(s.built_in),
			|s, r| {
				super::super::super::keep_built_in(
					r,
					s.built_in,
					["GTAO", "GTAO"],
					"render.ambient-occlusion.technique",
					"render.gtao.enabled",
				)
				.map(|()| s)
			},
		),
		field_setting!("radius", f32 >= 0.0, radius),
		field_setting!("samples-per-ray", u32 MIN_SAMPLES_PER_RAY, MAX_SAMPLES_PER_RAY, 1, samples_per_ray),
		field_setting!("radial-rays", u32 MIN_RADIAL_RAYS, MAX_RADIAL_RAYS, 2, radial_rays),
	];
}

#[repr(C)]
#[derive(Clone, Copy, Debug, Default, PartialEq, bytemuck::Pod, bytemuck::Zeroable)]
struct GtaoShaderParameters {
	radius: f32,
	samples_per_ray: u32,
	radial_rays: u32,
	/// The slice of the engine's blue noise the evaluation reads; see [`blue_noise_slice`].
	noise_slice: u32,
}

/// The `GtaoPass` struct evaluates ambient occlusion and its bent normal by marching horizons through the depth
/// pyramid, as one of the techniques the ambient occlusion denoise reads.
pub(in super::super::super) struct GtaoPass {
	/// The set that holds the screen view constants.
	view_descriptor_set: ghi::DescriptorSetHandle,
	gtao_descriptor_set: ghi::DescriptorSetHandle,
	/// The evaluate pipeline.
	pipelines: Pipelines<1>,
	parameters: ghi::BufferHandle<GtaoShaderParameters>,
}

impl GtaoPass {
	/// Returns this pass's compiled pipelines, or `None` while one is still compiling, which holds the frame back.
	pub(in super::super::super) fn pipelines(
		&self,
		pipelines: &crate::rendering::pipelines::pipeline_compilation::ComputePipelines<'_>,
	) -> Option<[ghi::PipelineHandle; 1]> {
		self.pipelines.resolve(pipelines)
	}

	/// Wires the evaluation to write `targets`' raw occlusion and bent normal, which
	/// [`super::create_ambient_occlusion_targets`] creates.
	///
	/// `min_depth_pyramid` and `view_descriptor_set`, the set that holds the screen view constants, come from
	/// [`super::super::super::min_depth_pyramid::MinDepthPyramidPass`], which must run first. Next, call [`Self::prepare`] each
	/// frame GTAO is the selected technique.
	pub(in super::super::super) fn new(
		context: &mut ghi::implementation::Context,
		layouts: &SetLayouts,
		pipeline_manager: &PipelineManagerClient,
		min_depth_pyramid: ghi::ImageHandle,
		view_descriptor_set: ghi::DescriptorSetHandle,
		targets: AmbientOcclusionTargets,
		blue_noise: ghi::ImageHandle,
	) -> Self {
		let parameters = context.build_buffer(super::super::super::frame_buffer("GTAO Parameters"));
		let noise_sampler = context.build_sampler(super::super::super::border_sampler());
		// The evaluation reads it texel by texel at the pixel modulo its side. GTAO keeps no history, so the slice changes
		// only while the sink is jittered, when temporal antialiasing averages the frames; see [`blue_noise_slice`].
		let gtao_descriptor_set = layouts.create_set(context, set_layouts::GTAO, "GTAO Descriptor Set", |set| {
			[
				set.buffer("gtao_parameters", parameters),
				set.texture("depth_pyramid", min_depth_pyramid),
				set.image("ao_output", targets.raw),
				set.image("bent_normal_output", targets.raw_bent_normal),
				set.sampled("blue_noise", blue_noise, noise_sampler),
			]
		});

		Self {
			view_descriptor_set,
			gtao_descriptor_set,
			pipelines: Pipelines::request(pipeline_manager, GTAO_PIPELINES),
			parameters,
		}
	}

	/// Uploads this frame's `settings` and returns the half-resolution evaluation, which reads only the depth pyramid.
	pub(in super::super::super) fn prepare(
		&self,
		frame: &mut ghi::implementation::Frame,
		sink: &Sink,
		settings: GtaoSettings,
		[gtao]: [ghi::PipelineHandle; 1],
	) -> ComputeStage<2> {
		*frame.map(self.parameters) = GtaoShaderParameters {
			radius: settings.radius,
			samples_per_ray: settings.samples_per_ray,
			radial_rays: settings.radial_rays,
			noise_slice: blue_noise_slice(sink, frame.key().frame_index()),
		};

		ComputeStage {
			label: "GTAO Evaluate",
			pipeline: gtao,
			descriptor_sets: [self.view_descriptor_set, self.gtao_descriptor_set],
			extent: sink.extent().scaled_down(AMBIENT_OCCLUSION_RESOLUTION_DIVISOR),
			workgroup: Extent::new(16, 8, 1),
		}
	}
}
