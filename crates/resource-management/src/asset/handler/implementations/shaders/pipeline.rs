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
			PipelineKind::Screen(screen) => {
				if let Some(shader) = &mut screen.shader {
					let baked = context.bake_dependency::<Shader>(shader.as_str()).await?;
					let resource = context.solve(baked.clone()).await.map_err(|_| LoadErrors::FailedToProcess)?;
					if resource.resource().stage != ShaderTypes::Screen {
						context.error(format_args!(
							"Screen pipeline '{}' runs shader '{}', which isn't a `Screen` stage shader. The most likely cause is a `.besl.bead` file that names another stage. Set the shader's `stage` to `Screen`. See {}.",
							id.as_ref(),
							resource.id(),
							crate::online_docs_url("reference/besl/interface#screen-entry-points")
						));
						return Err(LoadErrors::FailedToProcess);
					}
					*shader = baked;
				}
			}
			PipelineKind::Raster(raster) => {
				let shaders = &mut raster.shaders;
				let mut stages = Vec::with_capacity(shaders.len());
				let ids = shaders.iter().map(|shader| shader.to_string()).collect::<Vec<_>>();
				for stage in context.bake_dependencies::<Shader>(&ids, 8).await? {
					stages.push(context.solve(stage).await.map_err(|_| LoadErrors::FailedToProcess)?);
				}
				if let Some(screen) = stages.iter().find(|stage| stage.resource().stage == ShaderTypes::Screen) {
					context.error(format_args!(
						"Raster pipeline '{}' lists the `Screen` stage shader '{}'. The most likely cause is a full-screen pass that still has the `raster` type. Set the pipeline's `type` to `screen` and name the shader in its `shader` field. See {}.",
						id.as_ref(),
						screen.id(),
						crate::online_docs_url("reference/assets#pipelines")
					));
					return Err(LoadErrors::FailedToProcess);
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

#[cfg(test)]
mod tests {
	use super::super::besl::BESLShaderAssetHandler;
	use super::*;
	use crate::{
		asset::{manager::AssetManager, storage_backend::tests::TestStorageBackend as AssetTestStorageBackend},
		r#async,
		resource::{resource_manager::ResourceManager, storage_backend::MemoryStorageBackend},
		shader::program::LinkingShaderCompiler,
	};

	/// Bakes a pipeline of the kind `kind` whose shader `pass.besl` has the stage `stage`, and returns the baked kind, or `None` if
	/// it doesn't bake.
	async fn bake(stage: &str, kind: &str) -> Option<PipelineKind> {
		let assets = AssetTestStorageBackend::new();
		// The test storage keeps every file for the whole test run.
		assets.add_file(
			"pass.besl",
			b"main: fn (input: StageInput) -> output { color: vec4f } { return { color: vec4f(1.0, 0.0, 0.0, 1.0) }; }",
		);
		assets.add_file("pass.besl.bead", format!(r#"{{ "stage": "{stage}" }}"#).leak().as_bytes());
		assets.add_file(
			"pass.pipeline",
			format!(r#"{{ "name": "Pass", "kind": {kind} }}"#).leak().as_bytes(),
		);
		let mut manager = AssetManager::new(assets, MemoryStorageBackend::new());
		manager.set_shader_compiler(LinkingShaderCompiler);
		manager.add_asset_handler(BESLShaderAssetHandler);
		manager.add_asset_handler(PipelineAssetHandler);
		manager.bake("pass.pipeline").await.ok()?;

		let resources = ResourceManager::from_boxed(manager.into_storage().1);
		let pipeline = resources
			.request::<Pipeline>("pass.pipeline")
			.await
			.expect("the baked pipeline should be stored");
		Some(pipeline.resource().kind.clone())
	}

	const SCREEN: &str = r#"{ "type": "screen", "shader": "pass.besl", "attachments": [{ "format": "rgba16_float" }] }"#;
	const RASTER: &str = r#"{ "type": "raster", "shaders": ["pass.besl"], "attachments": [{ "format": "rgba16_float" }] }"#;

	#[r#async::test]
	async fn a_screen_pipeline_covers_every_pixel_and_keeps_depth_unless_it_says_otherwise() {
		let PipelineKind::Screen(screen) = bake("Screen", SCREEN).await.expect("the pipeline should bake") else {
			panic!("A `screen` pipeline baked as another kind.");
		};
		assert_eq!(screen.shader.expect("the pipeline names its shader").as_str(), "pass.besl");
		assert_eq!(screen.depth_compare, crate::resources::shading::pipeline::DepthCompare::Always);
		assert!(!screen.depth_write);
	}

	#[r#async::test]
	async fn a_screen_pipeline_may_leave_its_shader_to_the_request() {
		let kind = r#"{ "type": "screen", "attachments": [{ "format": "rgba16_float" }], "depth_compare": "not_equal" }"#;
		assert!(matches!(bake("Screen", kind).await, Some(PipelineKind::Screen(screen)) if screen.shader.is_none()));
	}

	#[r#async::test]
	async fn screen_shaders_and_screen_pipelines_only_go_together() {
		assert!(bake("Fragment", SCREEN).await.is_none());
		assert!(bake("Screen", RASTER).await.is_none());
	}
}
