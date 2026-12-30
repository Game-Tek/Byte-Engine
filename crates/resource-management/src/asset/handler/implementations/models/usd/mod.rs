//! OpenUSD stage baking, as the [USD reference](/docs/reference/assets/usd) specifies.
//!
//! A stage bakes in five kinds of resource, each in its own bake:
//! - The stage itself, `<stage>`, composes on a thread of its own ([`stage`]), because OpenUSD composition reads
//!   layers synchronously. It becomes a level of placed meshes, laid out by the same code as `.level` files.
//! - The meshes of one layer, `<layer>#meshes`, which reads the layer once, reads each mesh spec ([`mesh`]), and packs it
//!   through the shared mesh processor into `<layer>#mesh<path>`. A layer can hold thousands of meshes, and parsing it
//!   costs far more than packing one of them.
//! - One mesh, `<layer>#mesh<path>`, only when the bake of its layer's meshes left it out, to report why.
//! - Each cell of a stage [cut into cells](super::cells), `<stage>#cells/<step>/<column>/<row>`, and its proxy.
//! - Each display color material, `<rrggbb>.display_color#material.variant`, is generated from its name. It belongs to no
//!   layer, so the meshes of a whole stage share one material for each color instead of drawing with one for each layer.

use openusd::{sdf, usd_utils};

mod axes;
mod mesh;
mod resolver;
mod stage;

use super::super::{ResourceId, commit_model_mesh, mesh_settings};
use super::cells;
use super::level::{EntitySource, LaidOut, Object, Value, lay_out, start_linked_bakes};
use crate::{
	ProcessedAsset, Link,
	asset::handler::shaders::bema::{GeneratedMaterial, MaterialSource, resolve_container_materials},
	asset::handler::{AssetHandler, BakeContext, LoadErrors, STORE_GROUP_RESOURCES},
	asset::{BEADType, finish_mesh, import::Outline},
	formats::bemx::usd::{display_color_material, display_color_name, linear_to_srgb8, parse_display_color_name},
	processing::processors::mesh::{MeshPrimitiveProcessingError, MeshProcessorSession, MeshSettings},
	resources::shading::material::VariantModel,
	types::{VertexComponent, VertexSemantics},
};

/// The fragment prefix of a mesh a layer authors, followed by the spec's path.
const MESH_FRAGMENT_PREFIX: &str = "mesh";

/// The fragment whose bake stores every mesh of a layer.
const LAYER_MESHES_FRAGMENT: &str = "meshes";

/// The payload bytes of a layer's meshes that wait to be stored before a group is stored early, so a layer of large
/// meshes holds few of them at once.
const GROUP_PAYLOAD_BYTES: usize = 64 * 1024 * 1024;

/// The asset type of a display color material, which names its color instead of a file.
const DISPLAY_COLOR_TYPE: &str = "display_color";

/// The color of a mesh that authors no display color: 18% gray, as `linear_to_srgb8([0.18; 3])` encodes it.
const DEFAULT_DISPLAY_COLOR: [u8; 3] = [0x76, 0x76, 0x76];

/// The `UsdAssetHandler` struct lets an application spawn OpenUSD stages, such as scenes exported from a DCC tool or
/// published data sets, without converting them first.
///
/// Register it with [`AssetManager::add_asset_handler`](crate::asset::manager::AssetManager::add_asset_handler). A
/// stage bakes into a [`Level`](crate::resources::geometry::level::Level), which the application then spawns like a
/// `.level` file.
#[derive(Default)]
pub struct UsdAssetHandler;

impl AssetHandler for UsdAssetHandler {
	fn can_handle(&self, r#type: &str) -> bool {
		matches!(r#type, "usd" | "usda" | "usdc" | DISPLAY_COLOR_TYPE)
	}

	fn imports(&self) -> &'static [&'static str] {
		&["usd", "usda", "usdc"]
	}

	/// Lists every layer that a layer names, in any variant. The bake reads no other file.
	fn outline(&self, name: ResourceId<'_>, bytes: &[u8]) -> Result<Outline, String> {
		let damaged = |error: String| {
			format!("Its USD layer can't be read: {error}. The most likely cause is a damaged file. Export it again.")
		};
		let layer = sdf::Layer::from_bytes(name.as_ref(), bytes.to_vec()).map_err(|error| damaged(error.to_string()))?;
		let layer = sdf::LayerRegistry::default()
			.adopt(layer)
			.map_err(|error| damaged(error.to_string()))?;
		let mut files = Vec::new();
		let list = |path: &str| {
			if self.imports().contains(&ResourceId::new(path).get_asset_type()) {
				files.push(path.to_string());
			}
			// The walk rewrites paths, and keeping each leaves the layer as it is.
			path.to_string()
		};
		usd_utils::modify_asset_paths(&layer, list, true).map_err(|error| damaged(error.to_string()))?;
		Ok(Outline {
			files,
			..Outline::default()
		})
	}

	fn classes(&self, r#type: &str) -> &'static [&'static str] {
		if r#type == DISPLAY_COLOR_TYPE { &[] } else { &["Level"] }
	}

	/// The bake of a layer's meshes stores each of them, and the bake of a cell's proxy what its surface draws with.
	fn producer(&self, id: ResourceId<'_>) -> Option<String> {
		if let Some(proxy) = cells::surface_producer(id) {
			return Some(proxy);
		}
		mesh_path(id.get_fragment()?.as_ref()).map(|_| format!("{}#{LAYER_MESHES_FRAGMENT}", id.get_base().as_ref()))
	}

	async fn bake<'a>(&'a self, context: BakeContext<'a>, id: ResourceId<'a>) -> Result<(), LoadErrors> {
		if id.get_asset_type() == DISPLAY_COLOR_TYPE {
			return bake_material(context, id).await;
		}
		let fragment = id.get_fragment().map(|fragment| fragment.as_ref().to_string());
		match fragment.as_deref() {
			None => bake_stage(context, id).await,
			Some(LAYER_MESHES_FRAGMENT) => bake_layer_meshes(context, id).await,
			Some(fragment) if let Some(path) = mesh_path(fragment) => bake_mesh(context, id, path).await,
			Some(fragment) if cells::is_cell_fragment(fragment) => cells::bake_cell_resource(context, id).await,
			Some(fragment) => {
				context.error(format_args!(
					"USD resource '{}' names fragment '{fragment}', which a USD layer doesn't produce. The most likely cause is a mistyped ID. Use `#mesh/<prim path>` or the ID of a cell; see {}.",
					id.as_ref(),
					crate::online_docs_url("reference/assets/usd#resources")
				));
				Err(LoadErrors::FailedToProcess)
			}
		}
	}
}

/// Returns the path of the mesh spec `fragment` names, or `None` when it names something else.
fn mesh_path(fragment: &str) -> Option<&str> {
	fragment
		.strip_prefix(MESH_FRAGMENT_PREFIX)
		.filter(|path| path.starts_with('/'))
}

/// Composes the stage `id` and stores it as a level with one entity for each mesh it places, or cut into cells when its
/// settings ask for them.
async fn bake_stage(context: BakeContext<'_>, id: ResourceId<'_>) -> Result<(), LoadErrors> {
	let settings = cells::cell_settings(&context, id).await?;
	let (root, bounds) = (id.as_ref().to_string(), settings.is_some());
	let placements = context
		.with_source_thread("usd-stage", move |reader| stage::place_meshes(reader, &root, bounds))
		.await?
		.map_err(|cause| {
			context.error(format_args!(
				"USD stage '{}' could not be baked, because {cause}. Fix or restore the layer the message names; see {}.",
				id.as_ref(),
				crate::online_docs_url("reference/assets/usd#composition")
			));
			LoadErrors::FailedToProcess
		})?;
	for warning in &placements.warnings {
		log::warn!("USD stage '{}': {warning}", id.as_ref());
	}

	log::info!("USD stage '{}' places {} meshes.", id.as_ref(), placements.placed.len());
	let entity = |index: usize| placed_entity(&placements, &placements.placed[index]);
	let entities = match settings {
		Some(settings) => {
			let boxes = placements
				.placed
				.iter()
				.map(|placed| {
					Some(
						placed
							.placement
							.to_placement()?
							.bounds(&placements.meshes[placed.mesh].bounds?),
					)
				})
				.collect::<Vec<_>>();
			cells::cut(&context, id, settings, &boxes, entity).await?
		}
		None => (0..placements.placed.len()).map(entity).collect(),
	};
	let LaidOut { level, payload, .. } = lay_out(&entities, None).map_err(|cause| {
		context.error(format_args!(
			"USD stage '{}' could not be laid out as a level. {cause}",
			id.as_ref()
		));
		LoadErrors::FailedToProcess
	})?;
	start_linked_bakes(&context, &level);

	context.store_owned(ProcessedAsset::new(id, level), payload).await.map(drop)
}

/// Returns the level entity that draws `placed`, one of the meshes `stage` places: a `transform` and a `mesh` that names its geometry.
fn placed_entity(stage: &stage::StagePlacements, placed: &stage::PlacedMesh) -> EntitySource {
	let floats = |values: &[f64]| Value::Sequence(values.iter().map(|&value| Value::Float(value)).collect());
	let placement = &placed.placement;
	let transform = Object::new(vec![
		("position".into(), floats(&placement.position)),
		("orientation".into(), floats(&placement.orientation)),
		("scale".into(), floats(&placement.scale)),
	]);
	let resource = Object::new(vec![(
		"$resource".into(),
		Value::String(stage.meshes[placed.mesh].id.clone()),
	)]);
	let mesh = Object::new(vec![("resource".into(), Value::Object(resource))]);
	EntitySource::with_components(Object::new(vec![
		("transform".into(), Value::Object(transform)),
		("mesh".into(), Value::Object(mesh)),
	]))
}

/// The `LayerMesh` struct is one mesh of a layer, read and ready to pack.
struct LayerMesh {
	triangles: mesh::TriangleMesh,
	/// The display color, in sRGB.
	color: [u8; 3],
}

/// Reads the mesh spec at `path` from `layer`.
fn read_layer_mesh(layer: &openusd::sdf::Layer, path: &openusd::sdf::Path) -> Result<LayerMesh, String> {
	let (spec, axes) = mesh::read_mesh_spec(layer, path)?;
	Ok(LayerMesh {
		triangles: mesh::triangulate(&spec, &axes)?,
		color: spec.display_color.map_or(DEFAULT_DISPLAY_COLOR, linear_to_srgb8),
	})
}

/// Parses the layer `id` names.
async fn read_layer(context: &BakeContext<'_>, id: ResourceId<'_>) -> Result<openusd::sdf::Layer, LoadErrors> {
	let bytes = context.resolve(id).await?;
	openusd::sdf::Layer::from_bytes(id.as_ref(), bytes.as_ref().to_vec()).map_err(|error| {
		context.error(format_args!(
			"USD layer '{}' doesn't parse: {error}. The most likely cause is a damaged or unfinished file. Export or download it again; see {}.",
			id.as_ref(),
			crate::online_docs_url("reference/assets/usd#files")
		));
		LoadErrors::FailedToProcess
	})
}

/// Stores every mesh of the layer `id` names, and `id` itself as an empty level that stands for having done so.
///
/// A mesh that can't be read is left out. Nothing may place it, so [`bake_mesh`] reports why once something requests it.
async fn bake_layer_meshes(context: BakeContext<'_>, id: ResourceId<'_>) -> Result<(), LoadErrors> {
	let base = id.get_base();
	let layer_id = ResourceId::new(base.as_ref());
	let settings = layer_mesh_settings(&context, layer_id).await?;
	// The layer can't cross an await, because the bake moves between threads, so every mesh is read before any is stored.
	let meshes: Vec<(String, LayerMesh)> = {
		let layer = read_layer(&context, layer_id).await?;
		let data = layer.data();
		let mut meshes = Vec::new();
		for path in data.spec_paths() {
			// Only specs that author faces are meshes; points and curves have points alone.
			let authors = |name: &str| path.append_property(name).is_ok_and(|property| data.has_spec(&property));
			if !authors("points") || !authors("faceVertexIndices") {
				continue;
			}
			match read_layer_mesh(&layer, &path) {
				Ok(mesh) => meshes.push((format!("{}#{MESH_FRAGMENT_PREFIX}{path}", base.as_ref()), mesh)),
				Err(cause) => log::debug!("USD layer '{}' leaves out a mesh, because {cause}.", base.as_ref()),
			}
		}
		meshes
	};
	// The meshes are stored in groups, each with one write of the store's index. A write for each mesh would make the
	// index the limit of a bake with many small meshes.
	let mut group = Vec::new();
	let mut group_bytes = 0;
	// The variant of each display color met so far. A layer has few, so a search beats hashing.
	let mut materials = Vec::<([u8; 3], Link<VariantModel>)>::new();
	for (mesh_id, mesh) in meshes {
		let session = match pack_mesh(&mesh, settings) {
			Ok(session) => session,
			Err(cause) => {
				log::debug!("USD layer '{}' leaves out a mesh, because {cause}.", base.as_ref());
				continue;
			}
		};
		let material = match materials.iter().position(|(color, _)| *color == mesh.color) {
			Some(material) => material,
			None => {
				materials.push((mesh.color, display_color_variant(&context, mesh.color).await?));
				materials.len() - 1
			}
		};
		// A display color is opaque, so no slot is masked.
		let (mesh, payload) = finish_mesh(ResourceId::new(&mesh_id), session, std::slice::from_ref(&materials[material].1), &[]);
		group_bytes += payload.len();
		group.push((mesh, payload));
		if group.len() == STORE_GROUP_RESOURCES || group_bytes >= GROUP_PAYLOAD_BYTES {
			context.store_group(std::mem::take(&mut group)).await?;
			group_bytes = 0;
		}
	}

	// The layer's own resource goes last, so it's only there once every mesh is.
	let LaidOut { level, payload, .. } = lay_out(&[], None).map_err(|_| LoadErrors::FailedToProcess)?;
	group.push((ProcessedAsset::new(id, level), payload.into_boxed_slice()));
	context.store_group(group).await
}

/// Bakes the mesh spec at `path` in the layer `id` names by itself, for one that [`bake_layer_meshes`] didn't store. It
/// fails with the reason that one left it out for.
async fn bake_mesh(context: BakeContext<'_>, id: ResourceId<'_>, path: &str) -> Result<(), LoadErrors> {
	let base = id.get_base();
	let layer_id = ResourceId::new(base.as_ref());
	let settings = layer_mesh_settings(&context, layer_id).await?;
	let (session, color) = {
		let layer = read_layer(&context, layer_id).await?;
		openusd::sdf::Path::new(path)
			.map_err(|error| format!("'{path}' isn't a prim path: {error}"))
			.and_then(|path| read_layer_mesh(&layer, &path))
			.and_then(|mesh| Ok((pack_mesh(&mesh, settings)?, mesh.color)))
			.map_err(|cause| {
				context.error(format_args!(
					"USD mesh '{}' could not be baked, because {cause}. Fix the mesh in its layer; see {}.",
					id.as_ref(),
					crate::online_docs_url("reference/assets/usd#geometry")
				));
				LoadErrors::FailedToProcess
			})?
	};
	store_mesh(&context, id, session, color).await
}

/// Returns the settings the meshes of the layer `id` names bake with.
async fn layer_mesh_settings(context: &BakeContext<'_>, id: ResourceId<'_>) -> Result<MeshSettings, LoadErrors> {
	let sidecar: Option<BEADType> = context.load_sidecar(id).await?;
	mesh_settings(sidecar.as_ref(), false).map_err(|cause| {
		context.error(format_args!(
			"The meshes of USD layer '{}' could not be baked, because {cause}. Fix the settings in its BEAD file; see {}.",
			id.as_ref(),
			crate::online_docs_url("reference/assets/usd#geometry")
		));
		LoadErrors::FailedToProcess
	})
}

/// Packs the triangles of `mesh` through the shared mesh processor.
fn pack_mesh(mesh: &LayerMesh, settings: MeshSettings) -> Result<MeshProcessorSession, String> {
	let layout = vec![VertexComponent::canonical(VertexSemantics::Position)];
	let mut session = MeshProcessorSession::new(layout, None, Vec::new(), settings);
	session.push_primitive(&mesh.triangles).map_err(|error| match error {
		MeshPrimitiveProcessingError::Processing(error) => error.to_string(),
		MeshPrimitiveProcessingError::Source(never) => match never {},
	})?;
	Ok(session)
}

/// Stores the packed mesh `session` as `id`, with the display color material of `color`, in sRGB.
async fn store_mesh(
	context: &BakeContext<'_>,
	id: ResourceId<'_>,
	session: MeshProcessorSession,
	color: [u8; 3],
) -> Result<(), LoadErrors> {
	let material = display_color_variant(context, color).await?;
	commit_model_mesh(*context, id, None, session, &[material]).await
}

/// Bakes the display color material of `color`, in sRGB, and returns its variant.
async fn display_color_variant(context: &BakeContext<'_>, color: [u8; 3]) -> Result<Link<VariantModel>, LoadErrors> {
	let material = format!("{}#material.variant", display_color_name(color));
	context.bake_dependency::<VariantModel>(&material).await
}

/// Bakes the display color material `id` names.
async fn bake_material(context: BakeContext<'_>, id: ResourceId<'_>) -> Result<(), LoadErrors> {
	let base = id.get_base();
	let name = base.as_ref();
	let color = parse_display_color_name(name).ok_or_else(|| {
		context.error(format_args!(
			"'{}' isn't a display color material. The most likely cause is a mistyped ID. Use `<rrggbb>.display_color#material.variant` with six lowercase hexadecimal digits; see {}.",
			id.as_ref(),
			crate::online_docs_url("reference/assets/usd#materials")
		));
		LoadErrors::FailedToProcess
	})?;
	let material = display_color_material(color).map_err(|error| {
		log::error!(
			"The material '{name}' could not be built. The most likely cause is a bug in the material graph builder: {error}. Report it."
		);
		LoadErrors::FailedToProcess
	})?;
	let generated = MaterialSource::Generated(GeneratedMaterial {
		base_id: format!("{name}#material"),
		material,
	});
	resolve_container_materials(context, ResourceId::new(name), &[], vec![generated])
		.await
		.map(drop)
}

#[cfg(test)]
mod tests;
