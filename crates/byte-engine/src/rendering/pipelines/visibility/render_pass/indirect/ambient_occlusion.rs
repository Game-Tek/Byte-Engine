//! Ambient occlusion and its bent normal, computed at half resolution by one of the built-in techniques, then denoised,
//! and the occlusion upscaled.
//!
//! [`gtao::GtaoPass`] and [`cortao::CortaoPass`] each write the same two half-resolution images, the
//! occlusion and the bent normal, from the min depth pyramid. [`AmbientOcclusionDenoisePass`] then filters both and
//! upscales the occlusion, whichever technique wrote them.
//!
//! Material evaluation combines the occlusion with the hit fraction of the indirect diffuse source when both run, and
//! darkens environment diffuse light by it. Specular occlusion intersects the reflection's lobe with the cone of open
//! directions around the bent normal. Turn it off with `render.ambient-occlusion.enabled`, and pick the technique with
//! `render.ambient-occlusion.technique`.

use ghi::context::ContextCreate as _;
use utils::Extent;

use crate::rendering::pipelines::visibility::materials::features::AMBIENT_OCCLUSION_PIPELINES;

// The two techniques write the targets this module creates, then its denoise and upscale read them.
pub(in super::super) mod cortao;
pub(in super::super) mod gtao;

use self::cortao::CortaoSettings;
use self::gtao::GtaoSettings;
use super::super::min_depth_pyramid::MIN_DEPTH_PYRAMID_MIP_COUNT;
use super::super::{ComputeStage, Pipelines};
use crate::configuration::{Accepts, Read, Setting};
use crate::rendering::pipelines::visibility::materials::features::{CORTAO_ENABLED_PARAMETER, GTAO_ENABLED_PARAMETER};
use crate::rendering::pipelines::visibility::{VisibilityFeatures, layout::set_layouts};
use crate::rendering::{PipelineManagerClient, Sink};

/// Every technique evaluates, and the denoise filters, at half the sink resolution.
pub(in super::super) const AMBIENT_OCCLUSION_RESOLUTION_DIVISOR: u32 = 2;

/// The `AmbientOcclusionTargets` struct holds the images the ambient occlusion stages write, so the visibility pass
/// can hand them to the technique passes and to [`AmbientOcclusionDenoisePass::new`], and bind the result in material
/// evaluation.
#[derive(Clone, Copy)]
pub(crate) struct AmbientOcclusionTargets {
	/// The noisy half-resolution evaluation a technique writes, named `Ambient Occlusion Raw`.
	pub(crate) raw: ghi::BaseImageHandle,
	/// The horizontally denoised half-resolution occlusion, named `Ambient Occlusion Blur`.
	pub(crate) blurred: ghi::BaseImageHandle,
	/// The full-resolution result material evaluation reads, named `Ambient Occlusion`.
	pub(crate) ambient_occlusion: ghi::BaseImageHandle,
	/// The noisy half-resolution bent normal a technique writes, as its two components across the view vector, named
	/// `Bent Normal Raw`.
	pub(crate) raw_bent_normal: ghi::BaseImageHandle,
	/// The horizontally denoised bent normal material evaluation reads, named `Bent Normal`.
	pub(crate) bent_normal: ghi::BaseImageHandle,
}

/// Creates the ambient occlusion render targets for the sink that `render_pass_builder` sets up.
///
/// They are render targets so the renderer sizes them with the sink and the inspector can capture them by name.
/// Material evaluation binds the result even when no technique is built in, so every sink has them.
pub(crate) fn create_ambient_occlusion_targets(
	render_pass_builder: &mut crate::rendering::render_pass::RenderPassBuilder<'_>,
) -> AmbientOcclusionTargets {
	let mut target = |name, format, resolution_divisor| {
		render_pass_builder
			.create_scaled_render_target(
				ghi::resources::image::Builder::new(format, ghi::Uses::Storage | ghi::Uses::Image).name(name),
				resolution_divisor,
			)
			.into()
	};
	let half = AMBIENT_OCCLUSION_RESOLUTION_DIVISOR;
	AmbientOcclusionTargets {
		raw: target("Ambient Occlusion Raw", ghi::Formats::R8UNORM, half),
		blurred: target("Ambient Occlusion Blur", ghi::Formats::R8UNORM, half),
		ambient_occlusion: target("Ambient Occlusion", ghi::Formats::R8UNORM, 1),
		raw_bent_normal: target("Bent Normal Raw", ghi::Formats::RG8UNORM, half),
		bent_normal: target("Bent Normal", ghi::Formats::RG8UNORM, half),
	}
}

/// The `AmbientOcclusionTechnique` enum names the techniques that can evaluate ambient occlusion.
///
/// Each writes the half-resolution occlusion and bent normal the shared denoise reads. The visibility pipeline manager
/// runs one each frame, or none.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum AmbientOcclusionTechnique {
	/// GTAO marches horizons along slices of the hemisphere through the depth pyramid.
	Gtao,
	/// CORTAO turns depth samples into circular occluders and counts the hemisphere rays they leave open.
	Cortao,
}

impl AmbientOcclusionTechnique {
	/// Every technique, in the order of the `render.ambient-occlusion.technique` words in
	/// [`AmbientOcclusionSettings::SETTINGS`].
	const ALL: [Self; 2] = [Self::Gtao, Self::Cortao];

	/// Returns the `ambient-occlusion.technique` value that selects this technique, and the startup parameter that
	/// builds it in.
	fn names(self) -> (&'static str, &'static str) {
		match self {
			Self::Gtao => ("gtao", GTAO_ENABLED_PARAMETER),
			Self::Cortao => ("cortao", CORTAO_ENABLED_PARAMETER),
		}
	}

	/// Returns whether the project built this technique into its shaders, so it can be selected.
	pub(crate) fn built_in(self, features: VisibilityFeatures) -> bool {
		match self {
			Self::Gtao => features.gtao,
			Self::Cortao => features.cortao,
		}
	}
}

/// The `AmbientOcclusionSettings` struct holds the runtime ambient occlusion controls the visibility pipeline manager
/// applies to every frame: whether a technique evaluates occlusion at all, and which one.
///
/// `gtao.enabled` and `cortao.enabled` only decide, at startup, which techniques the shaders carry; these settings pick
/// among those. Next, pair [`Self::technique`] with its own tuning in an [`AmbientOcclusion`] each frame.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) struct AmbientOcclusionSettings {
	/// Whether a technique runs. Without one, material evaluation takes occlusion from the indirect diffuse source
	/// alone, or applies none.
	pub(crate) enabled: bool,
	/// The technique that evaluates occlusion while `enabled`.
	pub(crate) technique: AmbientOcclusionTechnique,
	/// The techniques the project built into its shaders, the only ones `technique` can select.
	pub(crate) features: VisibilityFeatures,
}

impl AmbientOcclusionSettings {
	/// Creates the controls of a project built with `features`: on, with GTAO when it is built in, then CORTAO.
	pub(crate) fn new(features: VisibilityFeatures) -> Self {
		let technique = if !features.gtao && features.cortao {
			AmbientOcclusionTechnique::Cortao
		} else {
			AmbientOcclusionTechnique::Gtao
		};
		Self {
			enabled: true,
			technique,
			features,
		}
	}

	/// Returns the technique that evaluates this frame's occlusion, or `None` when the settings turn it off or the
	/// project left the selected technique out of its shaders.
	pub(crate) fn active(self) -> Option<AmbientOcclusionTechnique> {
		(self.enabled && self.technique.built_in(self.features)).then_some(self.technique)
	}

	/// The runtime settings, named inside the `render.ambient-occlusion.` port. A technique the project left out of
	/// its shaders is not selected, and the log says so.
	pub(crate) const SETTINGS: &'static [Setting<Self>] = &[
		Setting {
			name: "enabled",
			accepts: Accepts::Bool,
			value: |settings| Read::Bool(settings.enabled),
			apply: |settings, read| {
				let enabled = read.bool();
				Ok(Self { enabled, ..settings })
			},
		},
		Setting {
			name: "technique",
			// Listed in `AmbientOcclusionTechnique::ALL` order, which `apply` indexes.
			accepts: Accepts::Choice(&["gtao", "cortao"]),
			value: |settings| {
				Read::Choice(
					AmbientOcclusionTechnique::ALL
						.iter()
						.position(|technique| *technique == settings.technique)
						.unwrap_or(0),
				)
			},
			apply: |settings, read| {
				let technique = AmbientOcclusionTechnique::ALL[read.choice()];
				let (name, feature) = technique.names();
				if !technique.built_in(settings.features) {
					return Err(super::super::left_out_technique("Ambient occlusion", name, feature));
				}
				Ok(Self { technique, ..settings })
			},
		},
	];
}

/// The `AmbientOcclusion` enum carries the technique that evaluates one frame's occlusion together with its tuning, so
/// the visibility pass prepares only that technique's stages.
#[derive(Clone, Copy, Debug, PartialEq)]
pub(crate) enum AmbientOcclusion {
	Gtao(GtaoSettings),
	Cortao(CortaoSettings),
}

/// The `AmbientOcclusionPasses` struct holds the passes that evaluate and denoise ambient occlusion, so the visibility
/// pass builds them once and asks each frame for the selected technique's stages.
///
/// Create it with [`Self::new`]. Each frame, call [`Self::pipelines`] for the technique the sink selects, then
/// [`Self::prepare`] with what it returned.
pub(in super::super) struct AmbientOcclusionPasses {
	gtao: Option<gtao::GtaoPass>,
	cortao: Option<cortao::CortaoPass>,
	denoise: Option<AmbientOcclusionDenoisePass>,
}

/// The `AmbientOcclusionPipelines` struct carries one frame's technique with its compiled pipelines and the denoise's,
/// as [`AmbientOcclusionPasses::pipelines`] resolves them.
pub(in super::super) struct AmbientOcclusionPipelines {
	technique: TechniquePipelines,
	denoise: [ghi::PipelineHandle; 2],
}

/// The technique a frame evaluates, with its tuning and compiled pipelines.
enum TechniquePipelines {
	Gtao(GtaoSettings, [ghi::PipelineHandle; 1]),
	Cortao(CortaoSettings, [ghi::PipelineHandle; 2]),
}

/// The `AmbientOcclusionEvaluation` enum holds the stages the selected technique dispatches before the denoise.
#[derive(Clone, Copy)]
pub(in super::super) enum AmbientOcclusionEvaluation {
	/// GTAO evaluates in one dispatch.
	Gtao(ComputeStage<2>),
	/// CORTAO packs depth, then traces it, in that order.
	Cortao(cortao::CortaoStages),
}

/// The `AmbientOcclusionStages` struct holds one frame's ambient occlusion dispatches, so the visibility pass records
/// each alongside the other screen-space passes' stage of the same rank: the evaluation first, then the denoise.
#[derive(Clone, Copy)]
pub(in super::super) struct AmbientOcclusionStages {
	pub(in super::super) evaluation: AmbientOcclusionEvaluation,
	pub(in super::super) denoise: AmbientOcclusionDenoiseStages,
}

impl AmbientOcclusionPasses {
	/// Builds the passes the enabled features need: GTAO when `gtao` is set, CORTAO when `cortao_tables` are given, and
	/// the shared denoise when either is.
	///
	/// `min_depth_pyramid` must run before these passes each frame; `targets` come from
	/// [`create_ambient_occlusion_targets`].
	#[expect(clippy::too_many_arguments, reason = "Each argument is a resource the passes bind once.")]
	pub(in super::super) fn new(
		context: &mut ghi::implementation::Context,
		pipeline_manager: &PipelineManagerClient,
		depth: ghi::BaseImageHandle,
		min_depth_pyramid: &super::super::min_depth_pyramid::MinDepthPyramidPass,
		targets: AmbientOcclusionTargets,
		blue_noise: ghi::ImageHandle,
		gtao: bool,
		cortao_tables: Option<cortao::CortaoTables>,
	) -> Self {
		let denoised = gtao || cortao_tables.is_some();
		Self {
			gtao: gtao.then(|| {
				gtao::GtaoPass::new(
					context,
					pipeline_manager,
					min_depth_pyramid.min_depth_pyramid,
					min_depth_pyramid.view_descriptor_set,
					targets,
					blue_noise,
				)
			}),
			cortao: cortao_tables
				.map(|tables| cortao::CortaoPass::new(context, pipeline_manager, min_depth_pyramid, targets, tables)),
			denoise: denoised.then(|| {
				AmbientOcclusionDenoisePass::new(
					context,
					pipeline_manager,
					depth,
					min_depth_pyramid.min_depth_pyramid,
					min_depth_pyramid.view_descriptor_set,
					targets,
				)
			}),
		}
	}

	/// Resolves the pipelines `selected` needs. Returns `Some(None)` when no technique runs this frame, because none is
	/// selected or its pass wasn't built, and `None` while a pipeline still compiles, which holds the frame back.
	pub(in super::super) fn pipelines(
		&self,
		pipeline_manager: &PipelineManagerClient,
		selected: Option<AmbientOcclusion>,
	) -> Option<Option<AmbientOcclusionPipelines>> {
		let technique = match (selected, &self.gtao, &self.cortao) {
			(Some(AmbientOcclusion::Gtao(settings)), Some(gtao), _) => {
				TechniquePipelines::Gtao(settings, gtao.pipelines(pipeline_manager)?)
			}
			(Some(AmbientOcclusion::Cortao(settings)), _, Some(cortao)) => {
				TechniquePipelines::Cortao(settings, cortao.pipelines(pipeline_manager)?)
			}
			_ => return Some(None),
		};
		// Either technique's pass implies the denoise was built with it.
		let denoise = self.denoise.as_ref()?.pipelines(pipeline_manager)?;
		Some(Some(AmbientOcclusionPipelines { technique, denoise }))
	}

	/// Writes this frame's parameters for `sink` and returns the stages to record.
	pub(in super::super) fn prepare(
		&self,
		frame: &mut ghi::implementation::Frame,
		sink: &Sink,
		pipelines: AmbientOcclusionPipelines,
	) -> AmbientOcclusionStages {
		let evaluation = match pipelines.technique {
			TechniquePipelines::Gtao(settings, handles) => AmbientOcclusionEvaluation::Gtao(
				self.gtao
					.as_ref()
					.expect("GTAO pipelines resolve only with its pass")
					.prepare(frame, sink, settings, handles),
			),
			TechniquePipelines::Cortao(settings, handles) => AmbientOcclusionEvaluation::Cortao(
				self.cortao
					.as_ref()
					.expect("CORTAO pipelines resolve only with its pass")
					.prepare(frame, sink, settings, handles),
			),
		};
		let denoise = self
			.denoise
			.as_ref()
			.expect("denoise pipelines resolve only with its pass")
			.stages(sink, pipelines.denoise);
		AmbientOcclusionStages { evaluation, denoise }
	}
}

/// The `AmbientOcclusionDenoisePass` struct filters the occlusion and bent normal a technique evaluated and upscales
/// the occlusion, so every technique shares one denoise and material evaluation reads one result.
pub(in super::super) struct AmbientOcclusionDenoisePass {
	/// The set that holds the screen view constants, which the upscale reads.
	view_descriptor_set: ghi::DescriptorSetHandle,
	blur_descriptor_set: ghi::DescriptorSetHandle,
	upscale_descriptor_set: ghi::DescriptorSetHandle,
	/// The blur and upscale pipelines.
	pipelines: Pipelines<2>,
}

impl AmbientOcclusionDenoisePass {
	/// Returns this pass's compiled pipelines, or `None` while one is still compiling, which holds the frame back.
	pub(in super::super) fn pipelines(
		&self,
		pipeline_manager: &crate::rendering::PipelineManagerClient,
	) -> Option<[ghi::PipelineHandle; 2]> {
		self.pipelines.resolve(pipeline_manager)
	}

	/// Wires the two-stage descriptor graph through `targets`, which [`create_ambient_occlusion_targets`] creates.
	///
	/// `min_depth_pyramid` and `view_descriptor_set`, the set that holds the screen view constants, come from
	/// [`super::super::min_depth_pyramid::MinDepthPyramidPass`], which must run first. Next, call [`Self::stages`] each frame
	/// a technique ran.
	pub(in super::super) fn new(
		context: &mut ghi::implementation::Context,
		pipeline_manager: &PipelineManagerClient,
		depth: ghi::BaseImageHandle,
		min_depth_pyramid: ghi::ImageHandle,
		view_descriptor_set: ghi::DescriptorSetHandle,
		targets: AmbientOcclusionTargets,
	) -> Self {
		let depth_sampler =
			context.build_sampler(super::super::border_sampler().max_lod((MIN_DEPTH_PYRAMID_MIP_COUNT - 1) as f32));
		let ao_sampler = context.build_sampler(super::super::border_sampler());
		let blur_descriptor_set = set_layouts::create_set(
			context,
			set_layouts::AMBIENT_OCCLUSION_BLUR,
			"Ambient Occlusion Blur X Descriptor Set",
			|set| {
				[
					set.sampled("linear_depth", min_depth_pyramid, depth_sampler),
					set.sampled("ao_source", targets.raw, ao_sampler),
					set.image("ao_output", targets.blurred),
					set.sampled("bent_normal_source", targets.raw_bent_normal, ao_sampler),
					set.image("bent_normal_output", targets.bent_normal),
				]
			},
		);
		let upscale_descriptor_set = set_layouts::create_set(
			context,
			set_layouts::AMBIENT_OCCLUSION_UPSCALE,
			"Ambient Occlusion Depth-Aware Upscale Descriptor Set",
			|set| {
				[
					set.sampled("visibility_depth", depth, depth_sampler),
					set.texture("ao_source", targets.blurred),
					set.image("ao_output", targets.ambient_occlusion),
					set.texture("low_resolution_depth", min_depth_pyramid),
				]
			},
		);

		Self {
			view_descriptor_set,
			blur_descriptor_set,
			upscale_descriptor_set,
			pipelines: Pipelines::request(pipeline_manager, AMBIENT_OCCLUSION_PIPELINES),
		}
	}

	/// Returns this frame's two-stage recording for `sink`.
	pub(in super::super) fn stages(
		&self,
		sink: &Sink,
		[blur, upscale]: [ghi::PipelineHandle; 2],
	) -> AmbientOcclusionDenoiseStages {
		let extent = sink.extent();
		AmbientOcclusionDenoiseStages {
			blur: ComputeStage {
				label: "Ambient Occlusion Denoise Horizontal",
				pipeline: blur,
				descriptor_sets: [self.blur_descriptor_set],
				extent: extent.scaled_down(AMBIENT_OCCLUSION_RESOLUTION_DIVISOR),
				workgroup: Extent::new(8, 8, 1),
			},
			// Each upscale thread writes a 2x2 quad of the full-resolution image.
			upscale: ComputeStage {
				label: "Ambient Occlusion Denoise and Depth-Aware Upscale",
				pipeline: upscale,
				descriptor_sets: [self.view_descriptor_set, self.upscale_descriptor_set],
				extent: Extent::rectangle(extent.width().div_ceil(2), extent.height().div_ceil(2)),
				workgroup: Extent::new(8, 8, 1),
			},
		}
	}
}

/// The `AmbientOcclusionDenoiseStages` struct holds one frame's two denoise dispatches in order, so the visibility
/// pass can record each alongside the other screen-space passes' stage of the same rank.
#[derive(Clone, Copy)]
pub(in super::super) struct AmbientOcclusionDenoiseStages {
	/// The horizontal denoise; it reads the technique's evaluation.
	pub(in super::super) blur: ComputeStage<1>,
	/// The full-resolution denoise and upscale; it reads the blur.
	pub(in super::super) upscale: ComputeStage<2>,
}

#[cfg(test)]
mod tests {
	use super::*;
	use crate::configuration::{ConfigurationValue, apply_setting};

	fn features(gtao: bool, cortao: bool) -> VisibilityFeatures {
		VisibilityFeatures {
			gtao,
			cortao,
			..VisibilityFeatures::default()
		}
	}

	fn set(settings: AmbientOcclusionSettings, name: &str, value: &str) -> Result<AmbientOcclusionSettings, String> {
		apply_setting(
			settings,
			AmbientOcclusionSettings::SETTINGS,
			"",
			name,
			&ConfigurationValue::Text(value.to_string()),
		)
		.map(|(settings, _)| settings)
	}

	#[test]
	fn a_frame_runs_the_selected_technique_only_while_enabled_and_built_in() {
		let both = AmbientOcclusionSettings::new(features(true, true));
		assert_eq!(both.active(), Some(AmbientOcclusionTechnique::Gtao));

		let cortao = set(both, "technique", "cortao").unwrap();
		assert_eq!(cortao.active(), Some(AmbientOcclusionTechnique::Cortao));
		assert_eq!(set(cortao, "enabled", "false").unwrap().active(), None);

		// A project built with only one technique starts on it, and with neither runs none.
		let only_cortao = AmbientOcclusionSettings::new(features(false, true));
		assert_eq!(only_cortao.active(), Some(AmbientOcclusionTechnique::Cortao));
		assert_eq!(AmbientOcclusionSettings::new(features(false, false)).active(), None);
	}

	#[test]
	fn a_technique_left_out_of_the_shaders_is_refused_with_its_fix() {
		let settings = AmbientOcclusionSettings::new(features(true, false));

		let reason = set(settings, "technique", "cortao").unwrap_err();

		assert!(reason.contains("`cortao` was not selected"), "{reason}");
		assert!(reason.contains("render.cortao.enabled"), "{reason}");
		assert!(
			reason.contains("use/resources/bake#leave-render-features-out-of-the-bake"),
			"{reason}"
		);
	}
}
