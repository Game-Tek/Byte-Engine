//! Pipeline asset baking.

/// The `PipelineAssetHandler` struct exists to persist portable `.pipeline` descriptions.
pub struct PipelineAssetHandler;

impl AssetHandler for PipelineAssetHandler {
	fn can_handle(&self, r#type: &str) -> bool {
		r#type == "pipeline"
	}

	async fn bake<'a>(&'a self, context: BakeContext<'a>, id: ResourceId<'a>) -> Result<(), LoadErrors> {
		let source = context.resolve(id).await.inspect_err(|error| {
			if error.blames_source() {
				context.error(format_args!(
					"Pipeline asset '{}' could not be loaded. The most likely cause is that the application's assets/byte_engine link does not expose the engine asset directory. See {}.",
					id.as_ref(),
					crate::online_docs_url("use/resources/bake")
				));
			}
		})?;

		let mut pipeline: Pipeline = serde_json::from_slice(&source).map_err(|error| {
			log::error!(
				"Pipeline asset could not be parsed for '{}': {error}. The most likely cause is invalid pipeline JSON.",
				id.as_ref()
			);

			LoadErrors::FailedToProcess
		})?;

		match &mut pipeline.kind {
			PipelineKind::Compute { shader, .. } | PipelineKind::Tile { shader, .. } => {
				*shader = context.bake_dependency::<Shader>(shader.as_str()).await?;
			}
			PipelineKind::Raster(raster) => {
				let shaders = &mut raster.shaders;
				let mut stages = Vec::with_capacity(shaders.len());
				let ids = shaders.iter().map(|shader| shader.to_string()).collect::<Vec<_>>();
				for stage in context.bake_dependencies::<Shader>(&ids, 8).await? {
					stages.push(context.solve(stage).await.map_err(|_| LoadErrors::FailedToProcess)?);
				}
				let producer = stages.iter().map(|stage| stage.resource()).find(|shader| {
					matches!(shader.stage, ShaderTypes::Vertex | ShaderTypes::Mesh)
				});
				let fragment = stages.iter().position(|stage| stage.resource().stage == ShaderTypes::Fragment);
				if let (Some(producer), Some(index)) = (producer, fragment) {
					let fragment = stages[index].resource();
					fragment.interface.validate_fragment_inputs(producer).map_err(|error| {
						context.error(format_args!("Pipeline '{}' has incompatible raster stages. {error}", id.as_ref()));
						LoadErrors::FailedToProcess
					})?;
					if cfg!(target_os = "windows") && !fragment.interface.varyings.is_empty() {
						// One fragment can serve producers with different register layouts. Store the linked binary
						// under the pipeline so baking another pipeline cannot replace it.
						// A standalone shader's ID is its source file's.
						let source_id = ResourceId::new(stages[index].id());
						let source = context.resolve(source_id).await?;
						let source = std::str::from_utf8(&source).map_err(|_| LoadErrors::FailedToProcess)?;
						let spec = context.load_sidecar(source_id).await?;
						let linked_id = format!("{}#linked-fragment", id.as_ref());
						let fail = |error: String| {
							context.error(format_args!("Pipeline '{}' could not bake its linked fragment. {error}", id.as_ref()));
							LoadErrors::FailedToProcess
						};
						let settings = super::besl::parse_shader_settings(spec.as_ref())
							.map_err(fail)?
							.name(linked_id.clone());
						let modules = super::besl::read_module_files(&context, source_id, source)
							.await
							.map_err(fail)?;
						let program = super::besl::parse_standalone_program(source, &modules, |program| {
							context.transform_program(program)
						})
						.map_err(fail)?;
						let mut prepared = context.prepare_shader(program, &settings).map_err(fail)?;
						prepared.link_fragment(producer).map_err(fail)?;
						let (shader, bytes) = context.compile_prepared(&linked_id, prepared).await.map_err(fail)?;
						shaders[index] = context
							.store_owned(ProcessedAsset::new(ResourceId::new(&linked_id), shader), bytes)
							.await?
							.into();
					}
				}
			}
			PipelineKind::Fused { .. } => {
				context.error(format_args!(
					"Pipeline asset '{}' has the type `fused`. The most likely cause is a fusion written as a `.pipeline` file, but only a `.fusion` asset bakes a fused pipeline. Move its steps to a `.fusion` file. See {}.",
					id.as_ref(),
					crate::online_docs_url("reference/assets#fusions")
				));
				return Err(LoadErrors::FailedToProcess);
			}
		}

		context.store(ProcessedAsset::new(id, pipeline), &[]).await.map(drop)
	}
}

use super::super::{
	ResourceId,
	handler::{AssetHandler, BakeContext, LoadErrors},
};
use crate::{
	ProcessedAsset,
	resources::shading::material::Shader,
	resources::shading::pipeline::{Pipeline, PipelineKind},
	types::ShaderTypes,
};
