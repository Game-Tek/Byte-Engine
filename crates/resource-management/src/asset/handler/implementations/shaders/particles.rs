//! Particle system asset baking.

mod generator;
mod schema;

use utils::Extent;

use super::super::{
	ResourceId,
	handler::{AssetHandler, BakeContext, LoadErrors},
	shaders::besl::{parse_besl_source, parse_standalone_program, read_module_files},
};
use crate::{
	resources::{
		image::{Image, flipbook::FlipbookModel},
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
/// [`ParticleSystem::simulate_pipeline`] and [`ParticleSystem::draw_pipeline`]. A lit system also stores
/// `#shaders/vertex-motion`, `#shaders/fragment-motion`, and [`ParticleSystem::motion_draw_pipeline`]. Requesting any
/// of them bakes them all.
pub struct ParticleSystemAssetHandler;

impl AssetHandler for ParticleSystemAssetHandler {
	fn can_handle(&self, r#type: &str) -> bool {
		r#type == "particles"
	}

	/// Generates and compiles the system's kernels, then stores them, its pipelines, and the system itself.
	async fn bake<'a>(&'a self, context: BakeContext<'a>, id: ResourceId<'a>) -> Result<(), LoadErrors> {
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

		// Lit particles are opaque: they replace the scene color and write depth, so they hide each other and what is
		// behind them, and they also bake a draw that writes their motion. Emissive particles add their light and test
		// depth without writing it.
		let lit = matches!(system.render.shading, schema::Shading::Lit { .. });

		// The draw stages bake the flipbook's frame count and rate in, so the flipbook bakes first.
		let flipbook = match &system.render.flipbook {
			Some(playback) => {
				let reference = context.bake_dependency::<FlipbookModel>(&playback.asset).await.inspect_err(|_| {
					context.error(format_args!(
						"Particle system '{container}' flipbook '{}' could not be baked. The most likely cause is a missing or invalid flipbook asset. Check `render.flipbook.asset`.",
						playback.asset
					));
				})?;
				let model: FlipbookModel = crate::from_slice(&reference.resource).map_err(|_| LoadErrors::FailedToProcess)?;
				let image: Image = crate::from_slice(&model.image.resource).map_err(|_| LoadErrors::FailedToProcess)?;
				let [width, height, _] = image.extent;
				Some(generator::FlipbookFrames {
					frames: image.array_layers,
					frames_per_second: model.frames_per_second,
					aspect: height as f32 / width.max(1) as f32,
				})
			}
			None => None,
		};

		// The simulation is the engine's `simulate.besl` with the system's modules in its hooks. Reading it and its modules
		// through the bake context makes each of them a dependency, so editing any of them rebakes every system.
		let kernel_error = |error: String| {
			context.error(format_args!(
				"Particle simulation kernel '{}' for '{container}' could not be loaded: {error} The most likely cause is a missing or edited engine asset in `byte_engine/rendering/particles`.",
				generator::SIMULATE_SHADER
			));
			LoadErrors::FailedToProcess
		};
		let kernel_id = ResourceId::new(generator::SIMULATE_SHADER);
		let kernel_source = context
			.resolve(kernel_id)
			.await
			.map_err(|_| kernel_error("The file could not be read.".to_string()))?;
		let kernel_source =
			String::from_utf8(kernel_source.to_vec()).map_err(|_| kernel_error("The file is not UTF-8 text.".to_string()))?;
		let kernel_modules = read_module_files(&context, kernel_id, &kernel_source)
			.await
			.map_err(kernel_error)?;
		let simulate = parse_standalone_program(&kernel_source, &kernel_modules, None)
			.and_then(|kernel| generator::simulate_program(kernel, &system));

		let shader = |stage: &str| format!("{container}#shaders/{stage}");
		let mut stages = vec![
			(
				"vertex",
				generator::vertex_program(&system, flipbook, false),
				ShaderGenerationSettings::vertex(),
			),
			(
				"fragment",
				generator::fragment_program(&system.render, false),
				ShaderGenerationSettings::fragment(),
			),
		];
		if lit {
			stages.push((
				"vertex-motion",
				generator::vertex_program(&system, flipbook, true),
				ShaderGenerationSettings::vertex(),
			));
			stages.push((
				"fragment-motion",
				generator::fragment_program(&system.render, true),
				ShaderGenerationSettings::fragment(),
			));
		}

		// The draw stages are still generated as text, which parses here so every stage compiles from a tree. The trees
		// borrow the text, so the text stays in `sources` while the settings move into the compiles.
		let (sources, settings): (Vec<_>, Vec<_>) = stages
			.into_iter()
			.map(|(stage, source, settings)| ((stage, source), settings))
			.unzip();
		let programs = std::iter::once((
			"simulate",
			simulate,
			ShaderGenerationSettings::compute(Extent::line(generator::SIMULATION_WORKGROUP_SIZE)),
		))
		.chain(
			sources
				.iter()
				.zip(settings)
				.map(|((stage, source), settings)| (*stage, parse_besl_source(source), settings)),
		);

		// The stages are independent, so their platform compiles overlap. Storing them in stage order keeps the stored
		// resources and the reported error the same as compiling one stage at a time.
		let compiled = utils::r#async::join_all(programs.map(|(stage, program, settings)| async move {
			let id = shader(stage);
			let result = match program {
				Ok(program) => context.compile_shader(program, settings.name(id.clone())).await,
				Err(error) => Err(error),
			};
			(stage, id, result)
		}))
		.await;

		for (stage, id, result) in compiled {
			let (compiled, bytes) = result.map_err(|error| {
				context.error(format_args!(
					"Generated particle {stage} shader for '{container}' failed to compile: {error} The most likely cause is a defect in the particle shader generator."
				));
				LoadErrors::FailedToProcess
			})?;
			context
				.store_owned(ProcessedAsset::new(ResourceId::new(&id), compiled), bytes)
				.await?;
		}

		let (blend, depth_write) = if lit {
			(BlendMode::None, true)
		} else {
			(BlendMode::Premultiplied, false)
		};
		let color = Attachment {
			format: Format::Rg11b10Float,
			layer: None,
			blend,
			writes: true,
		};
		let depth = Attachment {
			format: Format::Depth32,
			layer: None,
			blend: BlendMode::None,
			writes: true,
		};
		// Every draw shares one push constant and one rasterizer state; only the shaders and attachments differ.
		let raster = |vertex: &str, fragment: &str, attachments: Vec<Attachment>| PipelineKind::Raster {
			shaders: vec![shader(vertex), shader(fragment)],
			push_constants: vec![PushConstantRange {
				offset: 0,
				size: generator::DRAW_PUSH_CONSTANT_SIZE,
			}],
			vertex_elements: Vec::new(),
			attachments,
			face_winding: FaceWinding::default(),
			cull_mode: CullMode::None,
			fill_mode: FillMode::Solid,
			depth_write,
			depth_compare: Default::default(),
		};

		let simulate_pipeline = format!("{container}#simulate");
		let draw_pipeline = format!("{container}#draw");
		let motion_draw_pipeline = lit.then(|| format!("{container}#draw-motion"));
		let mut pipelines = vec![
			(
				simulate_pipeline.clone(),
				PipelineKind::Compute {
					shader: shader("simulate"),
					push_constants: Vec::new(),
				},
			),
			(
				draw_pipeline.clone(),
				raster("vertex", "fragment", vec![color, depth]),
			),
		];
		if let Some(id) = &motion_draw_pipeline {
			// The motion attachment sits between color and depth, where the fragment's second output lands.
			let motion = Attachment {
				format: Format::Rg16Float,
				layer: None,
				blend: BlendMode::None,
				writes: true,
			};
			pipelines.push((
				id.clone(),
				raster("vertex-motion", "fragment-motion", vec![color, motion, depth]),
			));
		}
		for (id, kind) in pipelines {
			context
				.store(
					ProcessedAsset::new(ResourceId::new(&id), Pipeline { name: id.clone(), kind }),
					&[],
				)
				.await?;
		}

		let system = ParticleSystem {
			capacity: system.capacity,
			longest_life: generator::longest_life(&system),
			rate: system.spawn.rate,
			burst: system.spawn.burst,
			lit,
			collides: system.collides(),
			simulate_pipeline,
			draw_pipeline,
			motion_draw_pipeline,
			flipbook: system.render.flipbook.as_ref().map(|playback| playback.asset.clone()),
		};
		context
			.store(ProcessedAsset::new(ResourceId::new(container), system), &[])
			.await
			.map(drop)
	}
}

#[cfg(test)]
mod tests;

use crate::ProcessedAsset;
