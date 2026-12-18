//! Composing a USD stage and finding the meshes it places.
//!
//! This layer only reads the composed scene: it names each placed mesh by the layer and spec path that author its
//! points, and converts its world transform to the engine's axes. Turning those placements into a level, and baking
//! the geometry they name, happen in the handler.

use std::collections::HashMap;

use openusd::{sdf, usd, vt};
use openusd_schemas::geom;

use super::{
	axes::{EnginePlacement, LayerAxes},
	resolver::SourceResolver,
};
use crate::asset::handler::SourceReader;

/// The `PlacedMesh` struct is one mesh a stage places: which geometry it draws and where.
#[derive(Debug, PartialEq)]
pub(super) struct PlacedMesh {
	/// The resource ID of the geometry, `<layer>#mesh<path>`.
	pub(super) mesh: String,
	pub(super) placement: EnginePlacement,
}

/// The `StagePlacements` struct is everything composing one stage produced: its placed meshes, in traversal order,
/// and the warnings to report.
#[derive(Debug, Default)]
pub(super) struct StagePlacements {
	pub(super) meshes: Vec<PlacedMesh>,
	pub(super) warnings: Vec<String>,
}

/// The time the bake reads attributes at: a value's earliest time sample, or its default when it has none.
const READ_TIME: usd::TimeCode = usd::TimeCode::EARLIEST;

/// Composes the stage whose root layer is the resource `root`, reading layers through `reader`, and returns the
/// meshes it places, as the [placed meshes](/docs/reference/assets/usd#placed-meshes) rules define.
///
/// Fails with a message that names the cause when the root layer doesn't open or a layer the stage reaches doesn't
/// compose.
pub(super) fn place_meshes(reader: SourceReader, root: &str) -> Result<StagePlacements, String> {
	let stage = usd::Stage::builder()
		.resolver(SourceResolver::new(reader))
		.schema_registry(openusd_schemas::schema_registry())
		.open(root)
		.map_err(|error| format!("its root layer doesn't open: {error}"))?;
	let axes = layer_axes(&stage.root_layer());
	// Each layer that authors points converts them with its own metadata, read once.
	let mut mesh_axes: HashMap<String, LayerAxes> = HashMap::new();

	let mut placements = StagePlacements::default();
	let mut transforms = geom::XformCache::new(READ_TIME);
	// Instance proxies place their own meshes, as if the prims weren't instanceable.
	let predicate = usd::PrimPredicate::DEFAULT.with_instance_proxies(true);
	let fail = |error: openusd::Error| format!("a prim doesn't compose: {error}");
	let root_prim = stage
		.prim(sdf::Path::abs_root())
		.map_err(|error| format!("the stage has no root prim: {error}"))?;
	// Each prim carries the purpose it inherits. Children are pushed in reverse, so they pop in namespace order.
	let mut pending: Vec<(usd::Prim, Purpose)> = root_prim
		.filtered_children(predicate)
		.map_err(fail)?
		.into_iter()
		.rev()
		.map(|prim| (prim, Purpose::Default))
		.collect();

	while let Some((prim, inherited)) = pending.pop() {
		if token(&prim, "visibility")?.as_deref() == Some("invisible") {
			continue;
		}
		let purpose = match authored_token(&prim, "purpose")?.as_deref() {
			Some("default") => Purpose::Default,
			Some("render") => Purpose::Render,
			Some(_) => continue,
			None => inherited,
		};

		if prim.type_name().map_err(fail)?.as_ref().map(|name| name.as_str()) == Some("Mesh") {
			if let Some((layer, mesh)) = geometry_site(&prim)? {
				let world = transforms
					.local_to_world_transform(&prim)
					.map_err(|error| format!("the transform of '{}' doesn't compose: {error}", prim.path()))?;
				let mesh_layer_axes = *mesh_axes
					.entry(layer.identifier().to_string())
					.or_insert_with(|| layer_axes(&layer));
				match axes.placement(&mesh_layer_axes, world) {
					Some(placement) => {
						if placement.sheared {
							placements.warnings.push(format!(
								"Mesh '{}' is sheared, which a placement can't hold. The most likely cause is an uneven scale above a rotation in its transforms. The placement keeps its closest rotation and scale; scale evenly, or bake the shear into the points.",
								prim.path()
							));
						}
						placements.meshes.push(PlacedMesh { mesh, placement });
					}
					None => placements.warnings.push(format!(
						"Mesh '{}' places nothing, because its transform has a zero scale. The most likely cause is a collapsed axis in its transforms. Give every axis a scale other than zero.",
						prim.path()
					)),
				}
			}
		}

		pending.extend(
			prim.filtered_children(predicate)
				.map_err(fail)?
				.into_iter()
				.rev()
				.map(|child| (child, purpose)),
		);
	}

	if let Some(error) = stage.composition_errors().first() {
		return Err(format!("a layer it reaches doesn't compose: {error}"));
	}
	Ok(placements)
}

/// The `Purpose` enum is the purpose of a placed prim. Prims of other purposes, and their descendants, place nothing.
#[derive(Clone, Copy)]
enum Purpose {
	Default,
	Render,
}

/// Returns the layer that authors the strongest `points` value of the mesh `prim`, with the resource ID of its
/// geometry, `<layer>#mesh<path>`, or `None` when no layer authors one.
fn geometry_site(prim: &usd::Prim) -> Result<Option<(sdf::LayerHandle, String)>, String> {
	let info = prim
		.attribute("points")
		.resolve_info_at(READ_TIME)
		.map_err(|error| format!("the points of '{}' don't resolve: {error}", prim.path()))?;
	Ok(info.spec_site().map(|site| {
		let id = format!("{}#mesh{}", site.layer.identifier(), site.path.prim_path());
		(site.layer.clone(), id)
	}))
}

/// Returns the change of basis of `layer`, from its metadata.
fn layer_axes(layer: &sdf::LayerHandle) -> LayerAxes {
	let root = layer.pseudo_root().ok().flatten();
	LayerAxes::from_metadata(|name| root.as_ref().and_then(|root| root.field(name).ok().flatten()))
}

/// Returns the token value of the attribute `name` of `prim`, its schema's fallback included.
fn token(prim: &usd::Prim, name: &str) -> Result<Option<String>, String> {
	let value: Option<vt::Value> = prim
		.attribute(name)
		.get_at(READ_TIME)
		.map_err(|error| format!("the `{name}` of '{}' doesn't resolve: {error}", prim.path()))?;
	Ok(match value {
		Some(vt::Value::Token(token)) => Some(token.as_str().to_string()),
		_ => None,
	})
}

/// Returns the token value of the attribute `name` of `prim` when a layer authors one, and `None` when only the
/// schema's fallback holds it.
fn authored_token(prim: &usd::Prim, name: &str) -> Result<Option<String>, String> {
	let attribute = prim.attribute(name);
	let authored = attribute
		.has_authored_value()
		.map_err(|error| format!("the `{name}` of '{}' doesn't resolve: {error}", prim.path()))?;
	if !authored {
		return Ok(None);
	}
	token(prim, name)
}
