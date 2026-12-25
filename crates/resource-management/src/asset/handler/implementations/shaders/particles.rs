//! Particle system asset baking.

mod generator;
mod schema;

use super::super::{
	ResourceId,
	handler::{AssetHandler, BakeContext, LoadErrors},
	shaders::besl::{parse_standalone_program, read_module_files},
};
use crate::resources::{
	image::{Image, flipbook::FlipbookModel},
	shading::{material::Shader, particle_system::ParticleSystem},
	shading::pipeline::{
		Attachment, BlendMode, CullMode, FaceWinding, FillMode, Format, Pipeline, PipelineKind, PushConstantRange, RasterPipeline,
	},
};

/// The `ParticleSystemAssetHandler` struct exists to bake `.particles` module lists into a runnable GPU particle system.
///
/// Baking `effects/sparks.particles` stores the [`ParticleSystem`] under that ID, its shaders under
/// `effects/sparks.particles#shaders/simulate`, `#shaders/vertex`, and `#shaders/fragment`, and the pipelines named by
/// [`ParticleSystem::simulate_pipeline`] and [`ParticleSystem::draw_pipeline`]. A lit system also stores
/// `#shaders/vertex-motion`, `#shaders/fragment-motion`, and [`ParticleSystem::motion_draw_pipeline`]. Requesting any
/// of them bakes them all.
pub struct ParticleSystemAssetHandler;

impl AssetHandler for ParticleSystemAssetHandler {
	fn can_handle(&self, r#type: &str) -> bool {
		r#type == "particles"
	}

	/// Fills in and compiles the system's stages, then stores them, its pipelines, and the system itself.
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
		let mut flipbook_link = None;
		let flipbook = match &system.render.flipbook {
			Some(playback) => {
				let reference = context.bake_dependency::<FlipbookModel>(&playback.asset).await.inspect_err(|_| {
					context.error(format_args!(
						"Particle system '{container}' flipbook '{}' could not be baked. The most likely cause is a missing or invalid flipbook asset. Check `render.flipbook.asset`.",
						playback.asset
					));
				})?;
				let model = context.model(&reference).await?;
				let image = context.model(&model.image).await?;
				flipbook_link = Some(reference);
				let [width, height, _] = image.extent;
				Some(generator::FlipbookFrames {
					frames: image.array_layers,
					frames_per_second: model.frames_per_second,
					aspect: height as f32 / width.max(1) as f32,
				})
			}
			None => None,
		};

		// Every stage is an engine file with the system's modules in its hooks. Reading the files and their modules
		// through the bake context makes each of them a dependency, so editing any of them rebakes every system. The
		// parsed trees borrow the text, so every file is read before any of them parses.
		let stages = generator::stages(&system, flipbook);
		let files = utils::r#async::join_all(stages.iter().map(|stage| read_stage_file(&context, &stage.file))).await;

		let shader = |stage: &str| format!("{container}#shaders/{stage}");
		// This bake stores the stage shaders itself, so nothing else has to start their bakes.
		let shader_link = |stage: &str| Link::<Shader>::new(shader(stage));
		// The stages are independent, so their platform compiles overlap. Storing them in stage order keeps the stored
		// resources and the reported error the same as compiling one stage at a time.
		let compiled = utils::r#async::join_all(stages.into_iter().zip(&files).map(|(stage, file)| async move {
			let id = shader(stage.name);
			let program = file
				.as_ref()
				.map_err(Clone::clone)
				.and_then(|(source, modules)| parse_standalone_program(source, modules, |program| program))
				.and_then(|program| generator::fill_hooks(program, &stage.file, stage.hooks))
				.map_err(|error| {
					format!(
						"Particle {} stage '{}' for '{container}' could not be loaded: {error} The most likely cause is a missing or edited engine asset in `byte_engine/rendering/particles`.",
						stage.name, stage.file
					)
				});
			let result = match program {
				Ok(program) => context.compile_shader(program, stage.settings.name(id.clone())).await.map_err(|error| {
					format!(
						"Particle {} shader for '{container}' failed to compile: {error} The most likely cause is a defect in the engine's '{}' or in the particle hooks the bake fills in.",
						stage.name, stage.file
					)
				}),
				Err(error) => Err(error),
			};
			(id, result)
		}))
		.await;

		for (id, result) in compiled {
			let (compiled, bytes) = result.map_err(|error| {
				context.error(format_args!("{error}"));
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
		let raster = |vertex: &str, fragment: &str, attachments: Vec<Attachment>| {
			PipelineKind::Raster(Box::new(RasterPipeline {
				shaders: vec![shader_link(vertex), shader_link(fragment)],
				push_constants: vec![PushConstantRange {
					offset: 0,
					size: generator::DRAW_PUSH_CONSTANT_SIZE,
				}],
				vertex_elements: Vec::new(),
				attachments,
				face_winding: FaceWinding::default(),
				cull_mode: CullMode::None,
				fill_mode: FillMode::Solid,
				topology: Default::default(),
				depth_write,
				depth_compare: Default::default(),
			}))
		};

		// Stores one of the system's pipelines and returns how the system names it.
		let store_pipeline = |fragment: &'static str, kind: PipelineKind| async move {
			let id = format!("{container}#{fragment}");
			context
				.store(ProcessedAsset::new(ResourceId::new(&id), Pipeline { name: id.clone(), kind }), &[])
				.await
				.map(Link::<Pipeline>::from)
		};
		let simulate_pipeline = store_pipeline(
			"simulate",
			PipelineKind::Compute {
				shader: shader_link("simulate"),
				push_constants: Vec::new(),
			},
		)
		.await?;
		let draw_pipeline = store_pipeline("draw", raster("vertex", "fragment", vec![color, depth])).await?;
		let motion_draw_pipeline = if lit {
			// The motion attachment sits between color and depth, where the fragment's second output lands.
			let motion = Attachment {
				format: Format::Rg16Float,
				layer: None,
				blend: BlendMode::None,
				writes: true,
			};
			let kind = raster("vertex-motion", "fragment-motion", vec![color, motion, depth]);
			Some(store_pipeline("draw-motion", kind).await?)
		} else {
			None
		};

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
			flipbook: flipbook_link,
		};
		context
			.store(ProcessedAsset::new(ResourceId::new(container), system), &[])
			.await
			.map(drop)
	}
}

/// Reads the engine stage `file` and the module files it uses, as text.
async fn read_stage_file(context: &BakeContext<'_>, file: &str) -> Result<(String, Vec<besl::LoadedModule>), String> {
	let id = ResourceId::new(file);
	let source = context
		.resolve(id)
		.await
		.map_err(|_| "The file could not be read.".to_string())?;
	let source = String::from_utf8(source.to_vec()).map_err(|_| "The file is not UTF-8 text.".to_string())?;
	let modules = read_module_files(context, id, &source).await?;
	Ok((source, modules))
}

#[cfg(test)]
mod tests;

use crate::{Link, ProcessedAsset};
