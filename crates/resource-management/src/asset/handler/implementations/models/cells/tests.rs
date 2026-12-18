//! Cuts small levels and stages written in the tests and checks the levels and meshes they produce against the
//! [cells reference](/docs/reference/assets/levels#cells).

use serde_json::json;

use super::{CellSettings, stored_components};
use crate::{
	asset::{
		self,
		handler::implementations::{
			models::{
				level::{LevelAssetHandler, Object, Value},
				usd::UsdAssetHandler,
			},
			shaders::bema::tests::MinimalTestShaderGenerator,
		},
		manager::AssetManager,
	},
	r#async, resource,
	resource::{reader::read_target::ReadTargetsMut, resource_manager::ResourceManager},
	resources::geometry::{level::Level, mesh::Mesh},
};

/// A cube one meter wide around its origin.
const BOX: &str = r#"#usda 1.0
( upAxis = "Y" metersPerUnit = 1 )
def Mesh "box"
{
    point3f[] points = [(-0.5, -0.5, -0.5), (0.5, -0.5, -0.5), (0.5, 0.5, -0.5), (-0.5, 0.5, -0.5), (-0.5, -0.5, 0.5), (0.5, -0.5, 0.5), (0.5, 0.5, 0.5), (-0.5, 0.5, 0.5)]
    int[] faceVertexCounts = [4, 4, 4, 4, 4, 4]
    int[] faceVertexIndices = [0, 3, 2, 1, 4, 5, 6, 7, 0, 1, 5, 4, 1, 2, 6, 5, 2, 3, 7, 6, 3, 0, 4, 7]
}
"#;

const BOX_MESH: &str = "box.usda#mesh/box";

/// Returns an asset manager holding `files` and `box.usda`, with the handlers of levels and stages.
fn asset_manager(files: &[(&'static str, &str)]) -> AssetManager {
	let assets = asset::storage_backend::tests::TestStorageBackend::new();
	assets.add_file("box.usda", BOX.as_bytes());
	for (name, source) in files {
		assets.add_file(name, source.as_bytes());
	}
	let mut manager = AssetManager::new(assets, resource::storage_backend::MemoryStorageBackend::new());
	manager.set_program_generator("World", MinimalTestShaderGenerator);
	manager.add_asset_handler(UsdAssetHandler);
	manager.add_asset_handler(LevelAssetHandler::default());
	manager
}

/// Bakes each of `ids` from `files` and returns the resources.
async fn bake(files: &[(&'static str, &str)], ids: &[&str]) -> ResourceManager {
	let manager = asset_manager(files);
	for id in ids {
		manager
			.bake(id)
			.await
			.unwrap_or_else(|error| panic!("'{id}' should bake: {error:?}"));
	}
	ResourceManager::from_boxed(manager.into_storage().1)
}

/// Returns the components of each entity of the stored level `id`.
async fn entities(resources: &ResourceManager, id: &str) -> Vec<serde_json::Value> {
	fn read(value: &Value) -> serde_json::Value {
		match value {
			Value::Null => json!(null),
			Value::Bool(value) => json!(value),
			Value::Unsigned(value) => json!(*value as f64),
			Value::Signed(value) => json!(*value as f64),
			Value::Float(value) => json!((value * 1000.0).round() / 1000.0),
			Value::String(value) => json!(value),
			Value::Sequence(values) => values.iter().map(read).collect(),
			Value::Object(object) => fields(object),
		}
	}
	fn fields(object: &Object) -> serde_json::Value {
		object.fields().map(|(key, value)| (key.to_string(), read(value))).collect()
	}
	let mut level = resources
		.request::<Level>(id)
		.await
		.unwrap_or_else(|_| panic!("level '{id}' should be stored"));
	let payload = level
		.load(ReadTargetsMut::backing_storage())
		.await
		.expect("the level's payload should load")
		.buffer()
		.expect("a level payload is one buffer")
		.to_vec();
	stored_components(level.resource(), &payload)
		.expect("the level should read back")
		.iter()
		.map(|entity| fields(entity.components()))
		.collect()
}

async fn mesh(resources: &ResourceManager, id: &str) -> Mesh {
	resources
		.request::<Mesh>(id)
		.await
		.unwrap_or_else(|_| panic!("mesh '{id}' should be stored"))
		.into_resource()
}

/// Returns how many triangles `mesh` has at full detail, from the size of its plain triangle lists.
fn triangles(mesh: &Mesh) -> usize {
	use crate::types::{IndexStreamTypes, Streams};
	mesh.stream(Streams::Indices(IndexStreamTypes::FlatTriangles), 0)
		.map_or(0, |stream| stream.size / 6)
}

/// Returns a Y-up stage in meters that places the box at each position with each scale.
fn stage(boxes: impl IntoIterator<Item = ([f64; 3], f64)>) -> String {
	let mut source = String::from("#usda 1.0\n( upAxis = \"Y\" metersPerUnit = 1 )\n");
	for (index, ([x, y, z], scale)) in boxes.into_iter().enumerate() {
		source += &format!(
			"def \"b{index}\" (references = @./box.usda@</box>) {{ double3 xformOp:translate = ({x}, {y}, {z}) float3 xformOp:scale = ({scale}, {scale}, {scale}) uniform token[] xformOpOrder = [\"xformOp:translate\", \"xformOp:scale\"] }}\n"
		);
	}
	source
}

/// Returns a `.level` entity that places the box at `position`.
fn placed_box(position: [f64; 3]) -> String {
	format!(
		"{{ components: {{ mesh: {{ resource: {{ \"$resource\": \"{BOX_MESH}\" }} }}, transform: {{ position: {position:?} }} }} }}"
	)
}

/// Returns the entity of the cell at `column` and `row` of `level`.
fn segment(level: &str, column: i32, row: i32, bounds: [[f64; 3]; 2], distance: f64) -> serde_json::Value {
	json!({ "segment": {
		"proxy": { "$resource": format!("{level}#proxies/{column}/{row}") },
		"level": { "$resource": format!("{level}#cells/{column}/{row}") },
		"bounds": bounds,
		"distance": distance,
	} })
}

#[r#async::test]
async fn a_stage_is_cut_into_a_segment_for_each_square_with_placements() {
	// The stage's +Z is the engine's -Z. The last box is 20 m wide, so no 10 m cell can hold it.
	let source = stage([
		([15.0, 0.0, -5.0], 1.0),
		([1.0, 0.0, 1.0], 1.0),
		([3.0, 2.0, 1.0], 1.0),
		([0.0, 0.0, 0.0], 20.0),
	]);
	let files = [
		("town.usda", source.as_str()),
		("town.usda.bead", "{ cells: { size: 10, distance: 30 } }"),
	];
	let resources = bake(&files, &["town.usda"]).await;

	let town = entities(&resources, "town.usda").await;
	assert_eq!(town.len(), 3, "{town:#?}");
	assert_eq!(town[0]["mesh"]["resource"]["$resource"], BOX_MESH);
	assert_eq!(town[0]["transform"]["scale"], json!([20.0, 20.0, 20.0]));
	// By row, then by column.
	assert_eq!(
		town[1],
		segment("town.usda", 0, -1, [[0.5, -0.5, -1.5], [3.5, 2.5, -0.5]], 30.0)
	);
	assert_eq!(
		town[2],
		segment("town.usda", 1, 0, [[14.5, -0.5, 4.5], [15.5, 0.5, 5.5]], 30.0)
	);

	let cell = entities(&resources, "town.usda#cells/0/-1").await;
	let positions: Vec<_> = cell.iter().map(|entity| &entity["transform"]["position"]).collect();
	assert_eq!(positions, [&json!([1.0, 0.0, -1.0]), &json!([3.0, 2.0, -1.0])]);
	assert!(cell.iter().all(|entity| entity["mesh"]["resource"]["$resource"] == BOX_MESH));
	assert_eq!(entities(&resources, "town.usda#cells/1/0").await.len(), 1);
}

#[r#async::test]
async fn only_placements_with_static_meshes_leave_a_level() {
	let source = format!(
		r#"{{ entities: [
			{{ id: "door", components: {{ mesh: {{ resource: {{ "$resource": "{BOX_MESH}" }} }} }} }},
			{},
			{{ parent: "door", components: {{ mesh: {{ resource: {{ "$resource": "{BOX_MESH}" }} }} }} }},
			{{ components: {{ name: "sign", mesh: {{ resource: {{ "$resource": "{BOX_MESH}" }} }} }} }},
			{{ components: {{ mesh: {{ resource: {{ "$resource": "missing.usda#mesh/none" }} }} }} }},
			{},
		] }}"#,
		placed_box([2.0, 0.0, 2.0]),
		placed_box([-2.0, 0.0, 2.0]),
	);
	let files = [
		("town.level", source.as_str()),
		("town.level.bead", "{ cells: { size: 10 } }"),
	];
	let resources = bake(&files, &["town.level"]).await;

	let town = entities(&resources, "town.level").await;
	assert_eq!(town.len(), 6, "{town:#?}");
	assert!(town[..4].iter().all(|entity| entity.get("mesh").is_some()), "{town:#?}");
	assert_eq!(
		town[4],
		segment("town.level", -1, 0, [[-2.5, -0.5, 1.5], [-1.5, 0.5, 2.5]], 10.0)
	);
	assert_eq!(
		town[5],
		segment("town.level", 0, 0, [[1.5, -0.5, 1.5], [2.5, 0.5, 2.5]], 10.0)
	);
}

#[r#async::test]
async fn cells_and_proxies_bake_when_requested_before_their_level() {
	let source = stage([([1.0, 0.0, 1.0], 1.0), ([3.0, 0.0, 1.0], 1.0)]);
	let files = [("town.usda", source.as_str()), ("town.usda.bead", "{ cells: { size: 10 } }")];

	let resources = bake(&files, &["town.usda#cells/0/-1"]).await;
	assert_eq!(entities(&resources, "town.usda#cells/0/-1").await.len(), 2);

	let resources = bake(&files, &["town.usda#proxies/0/-1"]).await;
	let proxy = mesh(&resources, "town.usda#proxies/0/-1").await;
	// Both cubes are far larger than the default error of 1 cm, so the proxy is their twelve triangles each.
	assert_eq!(triangles(&proxy), 24);
	assert_eq!(proxy.primitives.len(), 1);
	assert_eq!(proxy.materials.len(), 1);
	let bounds = proxy.bounding_box().expect("the proxy has primitives");
	for (actual, expected) in [(bounds.min(), [0.5, -0.5, -1.5]), (bounds.max(), [3.5, 0.5, -0.5])] {
		assert!(
			actual.to_array().iter().zip(expected).all(|(a, e)| (a - e).abs() < 1e-4),
			"{bounds:?}"
		);
	}
}

#[r#async::test]
async fn a_cell_without_placements_fails_to_bake() {
	let source = stage([([1.0, 0.0, 1.0], 1.0)]);
	let cut = asset_manager(&[("town.usda", &source), ("town.usda.bead", "{ cells: { size: 10 } }")]);
	for id in [
		"town.usda#cells/4/4",
		"town.usda#proxies/4/4",
		"town.usda#proxies/00/-1",
		"town.usda#cells/0",
	] {
		assert!(cut.bake(id).await.is_err(), "{id}");
	}
	let whole = asset_manager(&[("town.usda", &source)]);
	for id in ["town.usda#cells/0/-1", "town.usda#proxies/0/-1"] {
		assert!(whole.bake(id).await.is_err(), "{id}");
	}
}

#[r#async::test]
async fn a_proxy_leaves_out_small_placements_and_doubles_its_error_until_it_fits() {
	// A large box among 400 boxes of 0.5 m: 4,812 triangles in all, over a budget of 1,000.
	let small = (0..400).map(|index| ([f64::from(index % 20), 0.0, -f64::from(index / 20)], 0.5));
	let source = stage(small.chain([([10.0, 5.0, -10.0], 8.0)]));
	let settings = "{ cells: { size: 64, proxy: { error: 0.1, triangles: 1000 } } }";
	let files = [("town.usda", source.as_str()), ("town.usda.bead", settings)];
	let resources = bake(&files, &["town.usda#proxies/0/0"]).await;

	// The small boxes are 0.87 m across, so they're gone at an error of 1.6 m, where the large one still stands.
	let proxy = mesh(&resources, "town.usda#proxies/0/0").await;
	assert_eq!(triangles(&proxy), 12);
	let extent = proxy
		.bounding_box()
		.map(|bounds| (bounds.max() - bounds.min()).to_array())
		.unwrap();
	assert!(extent.iter().all(|axis| (axis - 8.0).abs() < 0.01), "{extent:?}");
	// The caster radius is the large box's own.
	let radius = proxy.primitives[0]
		.caster_radius
		.expect("a proxy records its largest placement");
	assert!((radius - 4.0 * 3.0f32.sqrt()).abs() < 0.05, "{radius}");
}

#[r#async::test]
async fn a_proxy_over_budget_joins_pieces_that_lie_close_together() {
	// A wall of 30 by 30 boxes that touch: 10,800 triangles, and no box can lose one without disappearing.
	let source = stage((0..900).map(|index| ([f64::from(index % 30), f64::from(index / 30), -8.0], 1.0)));
	let settings = "{ cells: { size: 64, proxy: { error: 0.1, triangles: 2000 } } }";
	let files = [("town.usda", source.as_str()), ("town.usda.bead", settings)];
	let resources = bake(&files, &["town.usda#proxies/0/0"]).await;

	let proxy = mesh(&resources, "town.usda#proxies/0/0").await;
	assert!((1..=2000).contains(&triangles(&proxy)), "{}", triangles(&proxy));
	// The wall still stands where it did, give or take the error it took.
	let bounds = proxy.bounding_box().unwrap();
	for (actual, expected) in [(bounds.min(), [-0.5, -0.5, 7.5]), (bounds.max(), [29.5, 29.5, 8.5])] {
		assert!(
			actual.to_array().iter().zip(expected).all(|(a, e)| (a - e).abs() < 2.0),
			"{bounds:?}"
		);
	}
}

#[r#async::test]
async fn a_cell_of_things_smaller_than_the_error_still_has_a_proxy() {
	let source = stage([([1.0, 0.0, 1.0], 0.01), ([2.0, 0.0, 1.0], 0.02)]);
	let files = [
		("town.usda", source.as_str()),
		("town.usda.bead", "{ cells: { size: 10, proxy: { error: 0.5 } } }"),
	];
	let resources = bake(&files, &["town.usda#proxies/0/-1"]).await;
	let proxy = mesh(&resources, "town.usda#proxies/0/-1").await;
	assert_eq!(triangles(&proxy), 12);
}

#[r#async::test]
async fn invalid_settings_fail_the_bake() {
	let source = stage([([1.0, 0.0, 1.0], 1.0)]);
	for settings in [
		"{ cells: {} }",
		"{ cells: { size: 0 } }",
		"{ cells: { size: 10, distance: -1 } }",
		"{ cells: { size: 10, width: 4 } }",
		"{ cells: { size: 10, proxy: { error: 0 } } }",
		"{ cells: { size: 10, proxy: { triangles: 999 } } }",
		"{ cells: { size: 10, proxy: { triangles: 1000001 } } }",
	] {
		let manager = asset_manager(&[("town.usda", &source), ("town.usda.bead", settings)]);
		assert!(manager.bake("town.usda").await.is_err(), "{settings}");
	}
}

#[test]
fn settings_default_from_the_cell_size() {
	let settings = CellSettings::read(Some(&json!({ "cells": { "size": 128 } })))
		.unwrap()
		.unwrap();
	assert_eq!(
		settings,
		CellSettings {
			size: 128.0,
			distance: 128.0,
			error: 0.128,
			triangles: 50_000,
		}
	);
	assert_eq!(CellSettings::read(Some(&json!({ "lods": {} }))), Ok(None));
	assert_eq!(CellSettings::read(None), Ok(None));
}
