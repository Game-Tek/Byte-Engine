//! Particle system asset baking.

mod generator;
mod schema;

use utils::Extent;

use super::super::{
	ResourceId,
	handler::{AssetHandler, BakeContext, LoadErrors},
	shaders::besl::parse_besl_source,
};
use crate::{
	resources::{
		shading::particle_system::ParticleSystem,
		shading::pipeline::{
			Attachment, BlendMode, CullMode, FaceWinding, FillMode, Format, Pipeline, PipelineKind, PushConstantRange,
		},
	},
	shader::ShaderGenerationSettings,
};

/// The `ParticleSystemAssetHandler` struct exists to bake `.particles` module lists into a runnable GPU particle system.
///
/// Baking `effects/sparks.particles` stores the [`ParticleSystem`] under that ID, its generated shaders under
/// `effects/sparks.particles#shaders/simulate`, `#shaders/vertex`, and `#shaders/fragment`, and the pipelines named by
/// [`ParticleSystem::simulate_pipeline`] and [`ParticleSystem::draw_pipeline`]. Requesting any of them bakes them all.
pub struct ParticleSystemAssetHandler;

impl AssetHandler for ParticleSystemAssetHandler {
	fn can_handle(&self, r#type: &str) -> bool {
		r#type == "particles"
	}

	/// Generates and compiles the system's kernels, then stores them, its pipelines, and the system itself.
	async fn bake<'a>(&'a self, context: BakeContext<'a>, id: ResourceId<'a>) -> Result<PrimaryStored, LoadErrors> {
		let container = id.get_base();
		let container = container.as_ref();
		let source = context.resolve(ResourceId::new(container)).await?;
		let system: schema::ParticleSystemSource = serde_json::from_slice(&source)
			.map_err(|error| error.to_string())
			.and_then(|system: schema::ParticleSystemSource| system.validate().map(|()| system))
			.map_err(|error| {
				context.error(format_args!(
					"Particle system '{container}' could not be read: {error} The most likely cause is an invalid `.particles` file."
				));
				LoadErrors::FailedToProcess
			})?;

		let shader = |stage: &str| format!("{container}#shaders/{stage}");
		let stages = [
			(
				"simulate",
				generator::simulate_program(&system),
				ShaderGenerationSettings::compute(Extent::line(generator::SIMULATION_WORKGROUP_SIZE)),
			),
			(
				"vertex",
				generator::vertex_program(&system),
				ShaderGenerationSettings::vertex(),
			),
			(
				"fragment",
				generator::fragment_program(&system.render.shape),
				ShaderGenerationSettings::fragment(),
			),
		];

		// The stages are independent, so their platform compiles overlap. Storing them in stage order keeps the stored
		// resources and the reported error the same as compiling one stage at a time.
		let compiled = utils::r#async::join_all(stages.map(|(stage, source, settings)| async move {
			let id = shader(stage);
			let result = match parse_besl_source(&source) {
				Ok(program) => context.compile_shader(program, settings.name(id.clone())).await,
				Err(error) => Err(error),
			};
			(stage, id, result)
		}))
		.await;

		// A request may name any part this bake stores, and the part it names gives the token.
		let mut primary = None;
		for (stage, id, result) in compiled {
			let (compiled, bytes) = result.map_err(|error| {
				context.error(format_args!(
					"Generated particle {stage} shader for '{container}' failed to compile: {error} The most likely cause is a defect in the particle shader generator."
				));
				LoadErrors::FailedToProcess
			})?;
			let (_, stored) = context
				.store_part_owned(ProcessedAsset::new(ResourceId::new(&id), compiled), bytes)
				.await?;
			primary = primary.or(stored);
		}

		let simulate_pipeline = format!("{container}#simulate");
		let draw_pipeline = format!("{container}#draw");
		for (id, kind) in [
			(
				&simulate_pipeline,
				PipelineKind::Compute {
					shader: shader("simulate"),
					push_constants: Vec::new(),
				},
			),
			(
				&draw_pipeline,
				PipelineKind::Raster {
					shaders: vec![shader("vertex"), shader("fragment")],
					push_constants: vec![PushConstantRange {
						offset: 0,
						size: generator::DRAW_PUSH_CONSTANT_SIZE,
					}],
					vertex_elements: Vec::new(),
					// Particles add their light to the scene color and test against scene depth without writing it.
					attachments: vec![
						Attachment {
							format: Format::Rg11b10Float,
							layer: None,
							blend: BlendMode::Premultiplied,
							writes: true,
						},
						Attachment {
							format: Format::Depth32,
							layer: None,
							blend: BlendMode::None,
							writes: true,
						},
					],
					face_winding: FaceWinding::default(),
					cull_mode: CullMode::None,
					fill_mode: FillMode::Solid,
					depth_write: false,
					depth_compare: Default::default(),
				},
			),
		] {
			let (_, stored) = context
				.store_part(
					ProcessedAsset::new(ResourceId::new(id), Pipeline { name: id.clone(), kind }),
					&[],
				)
				.await?;
			primary = primary.or(stored);
		}

		let system = ParticleSystem {
			capacity: system.capacity,
			longest_life: generator::longest_life(&system),
			rate: system.spawn.rate,
			burst: system.spawn.burst,
			simulate_pipeline,
			draw_pipeline,
		};
		let (_, stored) = context
			.store_part(ProcessedAsset::new(ResourceId::new(container), system), &[])
			.await?;

		stored.or(primary).ok_or_else(|| crate::asset::missing_fragment(context, id))
	}
}

#[cfg(test)]
mod tests;

use crate::{ProcessedAsset, asset::handler::PrimaryStored};
