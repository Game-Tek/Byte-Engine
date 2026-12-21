//! Baking `.lightmap.bead` files into lightmaps.

use resource_management::{
	AssetHandler, BakeContext, ProcessedAsset, ResourceId,
	asset::handler::LoadErrors,
	processing::processors::{ImageProcessorSettings, OwnedImageSource, Semantic, SourceChannels, SourceEncoding},
	resources::{
		geometry::level::Level,
		geometry::lightmap::LightmapModel,
		geometry::mesh::{Mesh, MeshModel},
		image::Image,
		shading::material::{Shader, ValueModel, Variant, VariantModel},
		shading::pipeline::Pipeline,
	},
	types::Gamma,
};
use resource_management::{Reference, resource::reader::read_target::ReadTargetsMut};
use utils::Extent;

use crate::core::{
	execution::alley::Alley,
	factory::CreateMessage,
	handle::Handle,
	messaging::listener::{DefaultListener, Listener},
	messaging::message_bus::MessageScope,
};
use crate::gameplay::{
	Spawner,
	level::{Loaded, Placement},
};
use crate::rendering::baking::{BakeJob, bake_on};
use crate::rendering::lighting::lightmaps::bead::LightmapBead;
use crate::rendering::lighting::lightmaps::gpu::{LIGHTMAP_DILATE_PIPELINE, LIGHTMAP_TRACE_SHADER, TraceSettings, trace};
use crate::rendering::lighting::lightmaps::scene::{LevelScene, SceneMesh};
use crate::rendering::lighting::lights::Lights;
use crate::rendering::pipelines::visibility::{
	geometry::GENERATED_MESH_MATERIAL, layout::MAX_LIGHTMAP_PAGES, ray_tracing::DEFAULT_HIT_SHADER,
};
use crate::rendering::pipelines::visibility::{scene::light_data, shadows::shadow_selection::LightShadow};
use crate::rendering::scene::renderable::mesh::MeshSource;
use crate::rendering::scene::renderable::mesh::RenderableMesh;
use crate::rendering::{ConeLight, DirectionalLight, Lightmap, PointLight};
use crate::simulation::space::Transform;

const DOCS_PATH: &str = "reference/assets#lightmaps";
const LIGHTMAP_UVS_DOCS_PATH: &str = "reference/assets#lightmap-uvs";

/// The `LightmapAssetHandler` struct lets an asset manager bake `.lightmap.bead` files into the lightmaps that light a
/// level's static meshes when `render.gi.technique` is `baked`.
///
/// Baking a lightmap bakes its level and everything the level draws first, then path traces the light on the GPU with
/// the same meshes, materials, and closest-hit shaders the renderer uses, and stores one
/// [`Lightmap`](resource_management::resources::geometry::lightmap::Lightmap) under the file's ID. It needs a GPU that traces
/// rays. `configure_default_baking` registers it
/// when `render.baked-gi.enabled` is set; next, name the lightmap in the level with the `lightmap` kind.
#[derive(Clone)]
pub struct LightmapAssetHandler {
	/// Where the traces run, from [`spawn_bake_worker`](crate::rendering::baking::spawn_bake_worker).
	pub(crate) worker: flume::Sender<BakeJob>,
}

impl AssetHandler for LightmapAssetHandler {
	fn can_handle(&self, r#type: &str) -> bool {
		r#type.eq_ignore_ascii_case("lightmap.bead")
	}

	/// Parses the file, bakes what it lights, traces its light on the GPU, and stores the image and the lightmap.
	async fn bake<'a>(&'a self, context: BakeContext<'a>, id: ResourceId<'a>) -> Result<(), LoadErrors> {
		let source = context.resolve(id).await?;
		let invalid = |cause: &str| {
			context.error(format_args!(
				"Lightmap '{}' is invalid. The most likely cause is {cause}. Fix the file or its level as the format specifies; see {}.",
				id.as_ref(),
				utils::online_docs_url(DOCS_PATH)
			));
			LoadErrors::FailedToProcess
		};
		let bead = LightmapBead::parse(&source).map_err(|cause| invalid(&cause))?;

		// The level and everything it draws bake first, so the trace loads the resources the renderer loads.
		context.bake_dependency::<Level>(&bead.level).await?;
		let level = context
			.request::<Level>(&bead.level)
			.await
			.map_err(|_| invalid(&format!("that the level '{}' isn't baked", bead.level)))?;
		let (level, payload) = load_level(level, &bead.level).await.map_err(|cause| invalid(&cause))?;
		let scene = collect_level(id.as_ref(), level, payload).map_err(|cause| invalid(&cause))?;
		let mut meshes = Vec::new();
		let mut materials = Vec::new();
		// These dedupe distinct mesh and material IDs, not entities: a level's thousands of props reuse a few dozen
		// meshes and materials, and the loop runs once per lightmap bake.
		for mesh in &scene.meshes {
			match &mesh.source {
				MeshSource::Resource(mesh) if !meshes.iter().any(|known: &String| known == mesh.as_ref()) => {
					meshes.push(mesh.to_string());
				}
				// A mesh already listed bakes once.
				MeshSource::Resource(_) => {}
				MeshSource::Generated(generator) => {
					let material = generator.material().unwrap_or(GENERATED_MESH_MATERIAL).to_string();
					if !materials.contains(&material) {
						materials.push(material);
					}
				}
			}
		}
		context.bake_dependencies::<MeshModel>(&meshes, 8).await?;
		// A mesh's variants bake with it, and the trace reads them too.
		for mesh in &meshes {
			let mesh = context
				.request::<Mesh>(mesh)
				.await
				.map_err(|_| invalid(&format!("that the mesh '{mesh}' isn't baked")))?;
			for variant in &mesh.resource().materials {
				let variant = variant.id();
				if !materials.iter().any(|known| known == variant.as_ref()) {
					materials.push(variant.to_string());
				}
			}
		}
		context.bake_dependencies::<VariantModel>(&materials, 8).await?;
		// A variant only links its images, so they may still be baking; the trace reads them, so make them current.
		let mut textures = Vec::new();
		for variant in &materials {
			let variant = context
				.request::<Variant>(variant)
				.await
				.map_err(|_| invalid(&format!("that the material '{variant}' isn't baked")))?;
			for variable in &variant.resource().variables {
				if let ValueModel::Image(image) = &variable.value
					&& !textures.iter().any(|known: &String| known == image.id().as_ref())
				{
					textures.push(image.id().to_string());
				}
			}
		}
		context.bake_dependencies::<Image>(&textures, 8).await?;
		if let Some(environment) = &bead.environment {
			context.bake_dependency::<Image>(environment).await?;
		}
		context.bake_dependency::<Shader>(LIGHTMAP_TRACE_SHADER).await?;
		context.bake_dependency::<Shader>(DEFAULT_HIT_SHADER).await?;
		context.bake_dependency::<Pipeline>(LIGHTMAP_DILATE_PIPELINE).await?;

		let holder = scene.holder;
		let settings = TraceSettings {
			samples: bead.samples,
			bounces: bead.bounces,
			texel_density: bead.texel_density,
			max_extent: bead.max_extent,
			environment: bead.environment.clone(),
			illuminance: bead.illuminance,
		};
		context.info(format_args!(
			"Tracing lightmap '{}' with {} paths per texel.",
			id.as_ref(),
			settings.samples
		));
		// The trace blocks on the GPU, so it runs on a thread of its own while this bake serves what it reads.
		let traced = context
			.with_resource_thread("Lightmap Bake", {
				let worker = self.worker.clone();
				move |resources| bake_on(&worker, move |gpu| trace(gpu, resources, scene, settings))
			})
			.await?
			.map_err(|cause| {
				context.error(format_args!(
					"Lightmap '{}' could not be traced. The most likely cause is {cause}. Bake it on a machine whose GPU traces rays, or check the level's resources; see {}.",
					id.as_ref(),
					utils::online_docs_url(DOCS_PATH)
				));
				LoadErrors::FailedToProcess
			})?;

		for unlit in &traced.unlit {
			context.warn(format_args!(
				"Lightmap '{}' leaves {} opaque primitives of mesh '{}' to the environment's light. The most likely cause is a mesh baked without lightmap UVs, or one whose BEAD file turns them off. Bake the mesh with `lightmap_uvs` on unless it's meant to go without; see {}.",
				id.as_ref(),
				unlit.primitives,
				unlit.mesh,
				utils::online_docs_url(LIGHTMAP_UVS_DOCS_PATH)
			));
		}
		if let Some(factor) = traced.shrunk {
			context.warn(format_args!(
				"Lightmap '{}' holds {:.2} texels per meter instead of {}. The most likely cause is that the level's surfaces need more than {MAX_LIGHTMAP_PAGES} pages of {} × {} texels at the requested density. Raise `max_extent` or lower `texel_density`; see {}.",
				id.as_ref(),
				bead.texel_density * factor,
				bead.texel_density,
				bead.max_extent,
				bead.max_extent,
				utils::online_docs_url(DOCS_PATH)
			));
		}
		if traced.clamped > 0 {
			context.warn(format_args!(
				"Lightmap '{}' gives {} primitives fewer texels per meter than {}. The most likely cause is primitives whose surfaces need more than a {} × {} page at the requested density. Raise `max_extent`, or split the large meshes; see {}.",
				id.as_ref(),
				traced.clamped,
				bead.texel_density,
				bead.max_extent,
				bead.max_extent,
				utils::online_docs_url(DOCS_PATH)
			));
		}

		// Each page is stored as half floats, without mips: the renderer reads it texel for texel.
		let mut pages = Vec::with_capacity(traced.pages.len());
		for (index, page) in traced.pages.into_iter().enumerate() {
			let mut data = Vec::with_capacity_in(page.light.len(), context.allocator());
			data.extend_from_slice(&page.light);
			drop(page.light);
			let image = context
				.image_processor()
				.process_owned_in(
					Semantic::Other,
					Gamma::Linear,
					ImageProcessorSettings::LOOKUP,
					|| {
						Ok(OwnedImageSource {
							extent: Extent::square(page.extent),
							channels: SourceChannels::RGBA,
							encoding: SourceEncoding::F16LittleEndian,
							data,
						})
					},
					context.allocator(),
				)
				.await?;
			let image_id = format!("{}#page{index}", id.as_ref());
			let (asset, data) = image.into_asset(ResourceId::new(&image_id));
			pages.push(context.store(asset, &data).await?.into());
		}
		let lightmap = LightmapModel {
			holder,
			pages,
			instances: traced.instances,
		};
		context.store(ProcessedAsset::new(id, lightmap), &[]).await.map(drop)
	}
}

/// Loads the payload of the baked level `id`, which `level` refers to, or returns the most likely cause of why it can't.
pub(crate) async fn load_level(mut level: Reference<Level>, id: &str) -> Result<(Level, Vec<u8>), String> {
	let payload = level
		.load(ReadTargetsMut::backing_storage())
		.await
		.map_err(|_| format!("that the payload of the level '{id}' can't be read"))?;
	let payload = payload
		.buffer()
		.ok_or_else(|| format!("that the payload of the level '{id}' isn't held in memory"))?
		.to_vec();
	Ok((level.resource().clone(), payload))
}

/// Spawns `level`, whose loaded payload is `payload`, into a world of its own and collects its meshes and lights, and
/// the entity whose `lightmap` kind names `lightmap_id`.
///
/// Kinds the engine doesn't know are skipped, since only the engine's kinds draw or light anything. Returns the most
/// likely cause of what is wrong with the level.
///
/// A level whose instances place prefabs fails, since the bake doesn't load or light prefabs.
pub(crate) fn collect_level(lightmap_id: &str, level: Level, payload: Vec<u8>) -> Result<LevelScene, String> {
	let mut spawner = Spawner::with_engine_kinds();
	for kind in &level.kinds {
		// An application kind holds nothing the bake reads; an engine kind is already registered and stays.
		let _ = spawner.ignore(kind.name.clone());
	}
	let world = MessageScope::standalone("lightmap bake");
	// Listeners see only what is published after they exist, so they come first.
	let mut meshes = world.factory::<RenderableMesh>().listener();
	let mut transforms = world.factory::<Transform>().listener();
	let mut directional_lights = world.factory::<DirectionalLight>().listener();
	let mut point_lights = world.factory::<PointLight>().listener();
	let mut cone_lights = world.factory::<ConeLight>().listener();
	let mut lightmaps = world.factory::<Lightmap>().listener();
	let loaded = Loaded::level(lightmap_id, level, payload);
	// The bake runs on an asset worker, away from the application and its alley. A level decodes in milliseconds
	// beside a trace that takes seconds, so one lane, on this thread, is enough.
	let mut alley = Alley::with_parallelism(1);
	let root = spawner
		.spawn(&world, &loaded, Placement::default(), &mut alley)
		.map_err(|error| format!("that the level doesn't spawn: {error}"))?;
	// A spawn places entity `n` at the `n`-th handle after the root.
	let entity = |handle: Handle| handle.id() - root.id() - 1;

	let transforms = drain(&mut transforms);
	let transform_of = |handle: Handle| {
		transforms
			.iter()
			.find(|(transform_handle, _)| *transform_handle == handle)
			.map_or_else(Transform::default, |(_, transform)| transform.clone())
	};

	let holders = drain(&mut lightmaps)
		.into_iter()
		.filter(|(_, lightmap)| lightmap.resource_id() == lightmap_id)
		.map(|(handle, _)| entity(handle))
		.collect::<Vec<_>>();
	let holder = match holders.as_slice() {
		[holder] => *holder,
		[] => {
			return Err(format!(
				"that no entity of the level has a `lightmap` component naming '{lightmap_id}', so the renderer would never load it"
			));
		}
		_ => {
			return Err(format!(
				"that {} entities of the level have a `lightmap` component naming '{lightmap_id}', where one must",
				holders.len()
			));
		}
	};

	let meshes = drain(&mut meshes)
		.into_iter()
		.map(|(handle, mesh)| SceneMesh {
			entity: entity(handle),
			source: mesh.source().clone(),
			transform: transform_of(handle),
		})
		.collect();

	let mut lights = Vec::new();
	let mut add_light = |handle: Handle, light: Lights| {
		lights.push(light_data(&light, &transform_of(handle), LightShadow::None, None));
	};
	for (handle, light) in drain(&mut directional_lights) {
		add_light(handle, light.into());
	}
	for (handle, light) in drain(&mut point_lights) {
		add_light(handle, light.into());
	}
	for (handle, light) in drain(&mut cone_lights) {
		add_light(handle, light.into());
	}

	Ok(LevelScene { holder, meshes, lights })
}

/// Reads every component `listener` saw created, with its entity's handle, in publication order.
fn drain<T: Clone + Send + Sync + 'static>(listener: &mut DefaultListener<CreateMessage<T>>) -> Vec<(Handle, T)> {
	std::iter::from_fn(|| listener.read())
		.map(|creation| (creation.handle(), creation.into_data()))
		.collect()
}

#[cfg(test)]
mod tests {
	use math::Point;
	use resource_management::asset::handler::implementations::models::level::bake_level;

	use super::collect_level;
	use crate::rendering::scene::renderable::mesh::MeshSource;
	use crate::simulation::space::Transform;

	const LEVEL: &str = r#"{ entities: [
		{ components: { name: "sun", directional_light: { color: { kelvin: 5500 }, intensity: { illuminance: { lux: 1000 } } } } },
		{ components: { transform: { position: [0, 0, 2] }, mesh: { box: { half_extents: [1, 1, 1] } } } },
		{ components: { mesh: { resource: { "$resource": "crate.glb" } }, team: 3 } },
		{ components: { lightmap: { "$resource": "arena.lightmap.bead" } } },
	] }"#;

	#[test]
	fn a_level_yields_its_meshes_lights_and_lightmap_holder_by_spawn_index() {
		let (level, payload, _) = bake_level(LEVEL.as_bytes()).expect("the test level should bake");

		let scene = collect_level("arena.lightmap.bead", level, payload).expect("the level should be collected");

		assert_eq!(scene.holder, 3);
		assert_eq!(scene.lights.len(), 1);
		let entities: Vec<_> = scene.meshes.iter().map(|mesh| mesh.entity).collect();
		assert_eq!(entities, [1, 2]);
		assert_eq!(scene.meshes[0].transform, Transform::from_position(Point::new(0.0, 0.0, 2.0)));
		assert!(matches!(&scene.meshes[1].source, MeshSource::Resource(id) if id.as_ref() == "crate.glb"));
	}

	#[test]
	fn a_level_that_doesnt_name_the_lightmap_fails() {
		let (level, payload, _) = bake_level(LEVEL.as_bytes()).expect("the test level should bake");

		assert!(collect_level("other.lightmap.bead", level, payload).is_err());
	}
}
