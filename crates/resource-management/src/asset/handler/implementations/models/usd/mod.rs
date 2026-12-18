//! OpenUSD stage baking, as the [USD reference](/docs/reference/assets/usd) specifies.
//!
//! A stage bakes in four kinds of resource, each in its own bake:
//! - The stage itself, `<stage>`, composes on a thread of its own ([`stage`]), because OpenUSD composition reads
//!   layers synchronously. It becomes a level of placed meshes, laid out by the same code as `.level` files.
//! - Each mesh, `<layer>#mesh<path>`, reads one spec from one layer ([`mesh`]) and packs it through the shared mesh
//!   processor.
//! - Each cell of a stage [cut into cells](super::cells), `<stage>#cells/<step>/<column>/<row>`, and its proxy.
//! - Each display color material, `<layer>#materials/display_color_<rrggbb>.variant`, is generated from its name.

mod axes;
mod mesh;
mod resolver;
mod stage;

use super::super::{MATERIAL_FRAGMENT_PREFIX, ResourceId, commit_model_mesh, mesh_settings};
use super::cells;
use super::level::{EntitySource, LaidOut, Object, Value, lay_out, start_linked_bakes};
use crate::{
	ProcessedAsset,
	asset::handler::shaders::bema::{GeneratedMaterial, MaterialSource, resolve_container_materials},
	asset::handler::{AssetHandler, BakeContext, LoadErrors},
	formats::bemx::usd::{display_color_material, display_color_name, linear_to_srgb8, parse_display_color_name},
	processing::processors::mesh::{MeshPrimitiveProcessingError, MeshProcessorSession},
	types::{VertexComponent, VertexSemantics},
};

/// The fragment prefix of a mesh a layer authors, followed by the spec's path.
const MESH_FRAGMENT_PREFIX: &str = "mesh";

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
		matches!(r#type, "usd" | "usda" | "usdc")
	}

	async fn bake<'a>(&'a self, context: BakeContext<'a>, id: ResourceId<'a>) -> Result<(), LoadErrors> {
		let fragment = id.get_fragment().map(|fragment| fragment.as_ref().to_string());
		match fragment.as_deref() {
			None => bake_stage(context, id).await,
			Some(fragment)
				if fragment.starts_with(MESH_FRAGMENT_PREFIX) && fragment[MESH_FRAGMENT_PREFIX.len()..].starts_with('/') =>
			{
				bake_mesh(context, id, &fragment[MESH_FRAGMENT_PREFIX.len()..]).await
			}
			Some(fragment) if cells::is_cell_fragment(fragment) => cells::bake_cell_resource(context, id).await,
			Some(fragment) if fragment.starts_with(MATERIAL_FRAGMENT_PREFIX) => bake_material(context, id).await,
			Some(fragment) => {
				context.error(format_args!(
					"USD resource '{}' names fragment '{fragment}', which a USD layer doesn't produce. The most likely cause is a mistyped ID. Use `#mesh/<prim path>`, `#materials/display_color_<rrggbb>.variant`, or the ID of a cell; see {}.",
					id.as_ref(),
					crate::online_docs_url("reference/assets/usd#resources")
				));
				Err(LoadErrors::FailedToProcess)
			}
		}
	}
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

/// Bakes the mesh spec at `path` in the layer `id` names, with its display color material.
async fn bake_mesh(context: BakeContext<'_>, id: ResourceId<'_>, path: &str) -> Result<(), LoadErrors> {
	let base = id.get_base();
	let layer_id = ResourceId::new(base.as_ref());
	let fail = |cause: String| {
		context.error(format_args!(
			"USD mesh '{}' could not be baked, because {cause}. Fix the mesh in its layer; see {}.",
			id.as_ref(),
			crate::online_docs_url("reference/assets/usd#geometry")
		));
		LoadErrors::FailedToProcess
	};
	let bytes = context.resolve(layer_id).await?;
	let spec = context.load_sidecar(layer_id).await?;
	// The layer's values don't cross an await, so the bake future stays `Send`.
	let (triangles, color) = {
		let layer = openusd::sdf::Layer::from_bytes(layer_id.as_ref(), bytes.as_ref().to_vec())
			.map_err(|error| fail(format!("its layer doesn't parse: {error}")))?;
		let path = openusd::sdf::Path::new(path).map_err(|error| fail(format!("'{path}' isn't a prim path: {error}")))?;
		let (spec, axes) = mesh::read_mesh_spec(&layer, &path).map_err(fail)?;
		let color = spec.display_color.map_or(DEFAULT_DISPLAY_COLOR, linear_to_srgb8);
		(mesh::flat_triangles(&spec, &axes).map_err(fail)?, color)
	};

	let settings = mesh_settings(spec.as_ref(), false).map_err(fail)?;
	let layout = vec![
		VertexComponent::canonical(VertexSemantics::Position),
		VertexComponent::canonical(VertexSemantics::Normal),
		VertexComponent::canonical(VertexSemantics::UV),
	];
	let mut session = MeshProcessorSession::new(layout, None, Vec::new(), settings);
	session.push_primitive(&triangles).map_err(|error| match error {
		MeshPrimitiveProcessingError::Processing(error) => fail(error.to_string()),
		MeshPrimitiveProcessingError::Source(never) => match never {},
	})?;

	let materials = resolve_container_materials(context, layer_id, &[], vec![generated_material(layer_id, color)?]).await?;
	commit_model_mesh(context, id, None, session, &materials).await
}

/// Bakes the display color material `id` names, without a mesh.
async fn bake_material(context: BakeContext<'_>, id: ResourceId<'_>) -> Result<(), LoadErrors> {
	let base = id.get_base();
	let layer_id = ResourceId::new(base.as_ref());
	let color = id
		.get_fragment()
		.and_then(|fragment| {
			let name = fragment.as_ref().strip_prefix(MATERIAL_FRAGMENT_PREFIX)?;
			let name = name.strip_suffix(".variant").or_else(|| name.strip_suffix(".material"))?;
			parse_display_color_name(name)
		})
		.ok_or_else(|| super::super::missing_generated_material(context, id))?;
	resolve_container_materials(context, layer_id, &[], vec![generated_material(layer_id, color)?])
		.await
		.map(drop)
}

/// Returns the generated display color material of `srgb` in the layer `layer_id`.
fn generated_material(layer_id: ResourceId<'_>, srgb: [u8; 3]) -> Result<MaterialSource, LoadErrors> {
	let material = display_color_material(srgb).map_err(|error| {
		log::error!(
			"The display color material {} of '{}' could not be built. The most likely cause is a bug in the material graph builder: {error}. Report it.",
			display_color_name(srgb),
			layer_id.as_ref()
		);
		LoadErrors::FailedToProcess
	})?;
	Ok(MaterialSource::Generated(GeneratedMaterial {
		base_id: format!("{}#{MATERIAL_FRAGMENT_PREFIX}{}", layer_id.as_ref(), display_color_name(srgb)),
		material,
	}))
}

#[cfg(test)]
mod tests;
