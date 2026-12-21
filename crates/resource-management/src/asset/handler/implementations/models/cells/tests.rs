//! Cuts small levels and stages written in the tests and checks the levels and meshes they produce against the
//! [cells reference](/docs/reference/assets/levels#cells).

use serde_json::json;

use super::{CellSettings, ProxySurfaceSource, stored_components};
use crate::{
	asset::{
		self,
		handler::implementations::{
			models::{
				level::{LevelAssetHandler, Object, Value},
				usd::UsdAssetHandler,
			},
			shaders::{
				bema::{BEMAAssetHandler, tests::MinimalTestShaderGenerator},
				besl::BESLShaderAssetHandler,
			},
		},
		manager::AssetManager,
		provenance::BakeInput,
		proxy::{ProxyLayer, ProxySurface, ProxySurfaceBaker, ProxySurfaceRequest, proxy_layer_id, proxy_material_id},
	},
	r#async,
	processing::processors::mesh::MeshPrecision,
	resource,
	resource::{reader::read_target::ReadTargetsMut, resource_manager::ResourceManager},
	resources::{
		geometry::{level::Level, mesh::Mesh},
		image::Image,
		shading::material::Variant,
	},
	shader::{
		ShaderGenerationSettings,
		program::{AssembledArm, AssembledMaterial, LinkingShaderCompiler, MaterialParameter, ProgramGenerator, ProgramModules},
	},
	types::{AlphaMode, Streams, VertexSemantics},
};

/// The assets a surface bake reads besides the level: the ray generation shader, and the material of baked surfaces.
const TRACE_SHADER: &str = "trace.besl";
const HIT_SHADER: &str = "hit.uber";
const PROXY_MATERIAL: &str = "proxy.bema";

/// The `SurfaceTestGenerator` struct builds empty programs for the test materials, and assembles [`HIT_SHADER`] from
/// them, so a surface bake runs without a renderer.
struct SurfaceTestGenerator;

impl ProgramGenerator for SurfaceTestGenerator {
	fn identity(&self) -> u64 {
		0
	}

	fn generate<'a>(
		&self,
		graph: &'a crate::formats::bemx::Graph,
		parameters: &'a [MaterialParameter],
		embedded: &'a [AssembledArm<'a>],
		modules: &'a ProgramModules,
		read: &mut dyn FnMut(&str),
	) -> Result<Option<(besl::parser::Node<'a>, ShaderGenerationSettings)>, String> {
		MinimalTestShaderGenerator.generate(graph, parameters, embedded, modules, read)
	}

	fn assembles(&self, id: &str) -> bool {
		id == HIT_SHADER
	}

	fn assembled_key(&self, _: &str, material: &AssembledMaterial<'_>) -> Result<Option<u32>, String> {
		Ok(Some(material.identity as u32))
	}

	fn generate_assembled<'a>(
		&self,
		_: &str,
		_: &'a [AssembledArm<'a>],
		_: &'a ProgramModules,
		_: &mut dyn FnMut(&str),
	) -> Result<(besl::parser::Node<'a>, ShaderGenerationSettings), String> {
		Ok((
			besl::parser::Node::root_with_children(vec![besl::parser::Node::main_function(Vec::new())]),
			ShaderGenerationSettings::compute(utils::Extent::square(8)),
		))
	}
}

/// The `PaintingBaker` struct stands in for the renderer's baker: it fills every texture with one value, and its
/// albedo's coverage with `coverage`.
struct PaintingBaker {
	coverage: u8,
}

impl ProxySurfaceBaker for PaintingBaker {
	fn identity(&self) -> u64 {
		0
	}

	fn ray_generation(&self) -> &'static str {
		TRACE_SHADER
	}

	fn hit_shader(&self) -> &'static str {
		HIT_SHADER
	}

	fn material(&self) -> &'static str {
		PROXY_MATERIAL
	}

	fn bake(&self, request: ProxySurfaceRequest) -> Box<dyn FnOnce(ResourceManager) -> Result<ProxySurface, String> + Send> {
		let coverage = self.coverage;
		Box::new(move |_| {
			let vertices = request.positions.len();
			if request.indices.is_empty() || request.normals.len() != vertices || request.uvs.len() != vertices {
				return Err("that the request holds no unwrapped triangles".to_string());
			}
			if request.sources.is_empty() || request.hit_shader.keys.is_empty() {
				return Err("that the request names no sources or no materials".to_string());
			}
			let texels = (request.sampling.side * request.sampling.side) as usize;
			let fill = |texel: [u8; 4]| texel.repeat(texels);
			Ok(ProxySurface {
				layers: [
					fill([200, 100, 50, coverage]),
					fill([128, 128, 255, 255]),
					fill([255, 128, 0, 255]),
				],
			})
		})
	}
}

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

/// Returns an asset manager holding `files` and `box.usda`, with the handlers of levels and stages, and a baker
/// that paints the surfaces of proxies with full coverage.
fn asset_manager(files: &[(&'static str, &str)]) -> AssetManager {
	let mut manager = asset_manager_without_baker(files);
	manager.set_proxy_surface_baker(PaintingBaker { coverage: 255 });
	manager
}

/// Returns an asset manager holding `files`, `box.usda`, and what a surface bake reads, with the handlers of levels
/// and stages but no proxy surface baker.
fn asset_manager_without_baker(files: &[(&'static str, &str)]) -> AssetManager {
	let assets = asset::storage_backend::tests::TestStorageBackend::new();
	assets.add_file("box.usda", BOX.as_bytes());
	assets.add_file(TRACE_SHADER, b"main: fn () -> void {}\n");
	assets.add_file("trace.besl.bead", br#"{ "stage": "RayGeneration" }"#);
	// The stand-in for the engine's proxy material declares no textures, so the tests need no image handler.
	assets.add_file(PROXY_MATERIAL, br#"{ "domain": "World", "graph": "proxy.bemx", "variables": [] }"#);
	assets.add_file(
		"proxy.bemx",
		br#"{ nodes: [
			{ name: "color", node: "constant", value: [1, 1, 1] },
			{ name: "surface", node: "surface", base_color: "color" },
		] }"#,
	);
	for (name, source) in files {
		assets.add_file(name, source.as_bytes());
	}
	let mut manager = AssetManager::new(assets, resource::storage_backend::MemoryStorageBackend::new());
	manager.set_program_generator("World", SurfaceTestGenerator);
	manager.set_shader_compiler(LinkingShaderCompiler);
	manager.add_asset_handler(UsdAssetHandler);
	manager.add_asset_handler(LevelAssetHandler::default());
	manager.add_asset_handler(BEMAAssetHandler);
	manager.add_asset_handler(BESLShaderAssetHandler);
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

/// Returns how many triangles `mesh` has at full detail, at three stored corners each.
fn triangles(mesh: &Mesh) -> usize {
	use crate::types::{IndexStreamTypes, Streams};
	mesh.stream(Streams::Indices(IndexStreamTypes::MeshletTriangles), 0)
		.map_or(0, |stream| stream.size / 3)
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

/// Returns the entity of the cell `cell`, as `<step>/<column>/<row>`, of `level`.
fn segment(level: &str, cell: &str, bounds: [[f64; 3]; 2], distance: f64) -> serde_json::Value {
	json!({ "segment": {
		"proxy": { "$resource": format!("{level}#proxies/{cell}") },
		"level": { "$resource": format!("{level}#cells/{cell}") },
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
		segment("town.usda", "0/0/-1", [[0.5, -0.5, -1.5], [3.5, 2.5, -0.5]], 30.0)
	);
	assert_eq!(
		town[2],
		segment("town.usda", "0/1/0", [[14.5, -0.5, 4.5], [15.5, 0.5, 5.5]], 30.0)
	);

	let cell = entities(&resources, "town.usda#cells/0/0/-1").await;
	let positions: Vec<_> = cell.iter().map(|entity| &entity["transform"]["position"]).collect();
	assert_eq!(positions, [&json!([1.0, 0.0, -1.0]), &json!([3.0, 2.0, -1.0])]);
	assert!(cell.iter().all(|entity| entity["mesh"]["resource"]["$resource"] == BOX_MESH));
	assert_eq!(entities(&resources, "town.usda#cells/0/1/0").await.len(), 1);
}

#[r#async::test]
async fn cells_nest_until_few_remain() {
	// Five small boxes in a row of 10 m squares, the first two in neighbors, and one 15 m long that only fits the next
	// step's 20 m squares.
	let small = [5.0, 15.0, 25.0, 45.0, 65.0].map(|x| ([x, 0.0, -5.0], 1.0));
	let source = stage(small.into_iter().chain([([30.0, 0.0, -10.0], 15.0)]));
	let files = [("town.usda", source.as_str()), ("town.usda.bead", "{ cells: { size: 10 } }")];
	let small = |x: f64| [[x - 0.5, -0.5, 4.5], [x + 0.5, 0.5, 5.5]];

	let resources = bake(&files, &["town.usda"]).await;
	let town = entities(&resources, "town.usda").await;
	assert_eq!(
		town,
		[
			segment("town.usda", "1/0/0", [[4.5, -0.5, 4.5], [15.5, 0.5, 5.5]], 80.0),
			segment("town.usda", "1/1/0", [[22.5, -7.5, 2.5], [37.5, 7.5, 17.5]], 80.0),
			segment("town.usda", "1/2/0", small(45.0), 80.0),
			segment("town.usda", "1/3/0", small(65.0), 80.0),
		]
	);
	let pair = entities(&resources, "town.usda#cells/1/0/0").await;
	assert_eq!(
		pair,
		[
			segment("town.usda", "0/0/0", small(5.0), 40.0),
			segment("town.usda", "0/1/0", small(15.0), 40.0),
		]
	);
	let mixed = entities(&resources, "town.usda#cells/1/1/0").await;
	assert_eq!(mixed[0]["transform"]["scale"], json!([15.0, 15.0, 15.0]));
	assert_eq!(mixed[1..], [segment("town.usda", "0/2/0", small(25.0), 40.0)]);

	// A cell that only its parent names bakes on its own, and one between others that holds nothing doesn't.
	let resources = bake(&files, &["town.usda#cells/0/1/0"]).await;
	assert_eq!(entities(&resources, "town.usda#cells/0/1/0").await.len(), 1);
	assert!(asset_manager(&files).bake("town.usda#cells/0/3/0").await.is_err());
}

#[r#async::test]
async fn a_parents_proxy_shows_its_placements_and_its_cells_proxies() {
	let small = [5.0, 15.0, 25.0, 45.0, 65.0].map(|x| ([x, 0.0, -5.0], 1.0));
	let source = stage(small.into_iter().chain([([30.0, 0.0, -10.0], 15.0)]));
	let files = [("town.usda", source.as_str()), ("town.usda.bead", "{ cells: { size: 10 } }")];
	let resources = bake(&files, &["town.usda#proxies/1/0/0", "town.usda#proxies/1/1/0"]).await;
	for (id, low, high) in [
		("town.usda#proxies/1/0/0", [4.5, -0.5, 4.5], [15.5, 0.5, 5.5]),
		("town.usda#proxies/1/1/0", [22.5, -7.5, 2.5], [37.5, 7.5, 17.5]),
	] {
		let proxy = mesh(&resources, id).await;
		assert_eq!(triangles(&proxy), 24, "{id}");
		let bounds = proxy.bounding_box().expect("the proxy has primitives");
		for (actual, expected) in [(bounds.min(), low), (bounds.max(), high)] {
			assert!(
				actual.to_array().iter().zip(expected).all(|(a, e)| (a - e).abs() < 0.1),
				"{id}: {bounds:?}"
			);
		}
	}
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
		segment("town.level", "0/-1/0", [[-2.5, -0.5, 1.5], [-1.5, 0.5, 2.5]], 40.0)
	);
	assert_eq!(
		town[5],
		segment("town.level", "0/0/0", [[1.5, -0.5, 1.5], [2.5, 0.5, 2.5]], 40.0)
	);
}

#[r#async::test]
async fn cells_and_proxies_bake_when_requested_before_their_level() {
	let source = stage([([1.0, 0.0, 1.0], 1.0), ([3.0, 0.0, 1.0], 1.0)]);
	let files = [("town.usda", source.as_str()), ("town.usda.bead", "{ cells: { size: 10 } }")];

	let resources = bake(&files, &["town.usda#cells/0/0/-1"]).await;
	assert_eq!(entities(&resources, "town.usda#cells/0/0/-1").await.len(), 2);

	let resources = bake(&files, &["town.usda#proxies/0/0/-1"]).await;
	let proxy = mesh(&resources, "town.usda#proxies/0/0/-1").await;
	// Both cubes are far larger than the default error of 4 cm, so the proxy is their twelve triangles each.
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
async fn a_proxys_material_variants_are_inputs_of_its_bake() {
	let source = stage([([1.0, 0.0, 1.0], 1.0), ([3.0, 0.0, 1.0], 1.0)]);
	let settings = r#"{ cells: { size: 10, proxy: { surface: "source" } } }"#;
	let manager = asset_manager_without_baker(&[("town.usda", &source), ("town.usda.bead", settings)]);
	let id = "town.usda#proxies/0/0/-1";
	manager.bake(id).await.expect("the proxy should bake");

	let storage = manager.into_storage().1;
	let provenance = storage
		.read_provenance(crate::ResourceId::new(id))
		.expect("the store reads")
		.expect("the proxy's bake left a record");
	let inputs: Vec<String> = provenance
		.inputs()
		.expect("the proxy was asked for, so its bake recorded inputs")
		.iter()
		.map(BakeInput::key)
		.collect();

	// The proxy stores only its variants' IDs, so reading a variant for its alpha mode is what makes the proxy bake
	// again when the variant changes.
	let proxy = mesh(&ResourceManager::from_boxed(storage), id).await;
	assert_eq!(proxy.materials.len(), 1);
	let variant = format!("resource:{}", proxy.materials[0].id().as_ref());
	assert!(inputs.contains(&variant), "{variant} should be among {inputs:#?}");
}

/// Returns the stored variant `id`.
async fn variant(resources: &ResourceManager, id: &str) -> Variant {
	resources
		.request::<Variant>(id)
		.await
		.unwrap_or_else(|_| panic!("variant '{id}' should be stored"))
		.into_resource()
}

#[r#async::test]
async fn a_baked_proxy_draws_with_one_material_and_textures_of_its_own() {
	let source = stage([([1.0, 0.0, 1.0], 1.0), ([3.0, 0.0, 1.0], 1.0)]);
	let files = [("town.usda", source.as_str()), ("town.usda.bead", "{ cells: { size: 10 } }")];
	let id = "town.usda#proxies/0/0/-1";
	let resources = bake(&files, &[id]).await;

	let proxy = mesh(&resources, id).await;
	assert_eq!(triangles(&proxy), 24);
	let materials: Vec<String> = proxy.materials.iter().map(|material| material.id().to_string()).collect();
	assert_eq!(materials, [proxy_material_id(id)]);
	for primitive in &proxy.primitives {
		assert!(primitive.stream(Streams::Vertices(VertexSemantics::UV), 0).is_some());
		assert!(primitive.stream(Streams::Vertices(VertexSemantics::Normal), 0).is_some());
		assert!(primitive.stream(Streams::Vertices(VertexSemantics::Color), 0).is_none());
	}

	let material = variant(&resources, &proxy_material_id(id)).await;
	assert_eq!(material.alpha_mode, AlphaMode::Opaque);
	for layer in ProxyLayer::ALL {
		let texture = proxy_layer_id(id, layer);
		let image = resources.request::<Image>(&texture).await;
		// The boxes' 12 m² at the default error of 0.04 m ask for 87 texels a side, and the next power of two is 128.
		assert_eq!(image.expect("the layer should be stored").resource().extent, [128, 128, 0], "{texture}");
	}
}

#[r#async::test]
async fn a_baked_proxy_with_clear_texels_is_masked() {
	let source = stage([([1.0, 0.0, 1.0], 1.0)]);
	let mut manager = asset_manager_without_baker(&[("town.usda", &source), ("town.usda.bead", "{ cells: { size: 10 } }")]);
	manager.set_proxy_surface_baker(PaintingBaker { coverage: 0 });
	let id = "town.usda#proxies/0/0/-1";
	manager.bake(id).await.expect("the proxy should bake");
	let resources = ResourceManager::from_boxed(manager.into_storage().1);
	assert_eq!(variant(&resources, &proxy_material_id(id)).await.alpha_mode, AlphaMode::Mask(0.5));
}

#[r#async::test]
async fn a_baked_surface_is_stored_by_its_proxys_bake() {
	let source = stage([([1.0, 0.0, 1.0], 1.0)]);
	let files = [("town.usda", source.as_str()), ("town.usda.bead", "{ cells: { size: 10 } }")];
	// Asking for a texture before anything else bakes the proxy that stores it.
	let texture = proxy_layer_id("town.usda#proxies/0/0/-1", ProxyLayer::Albedo);
	let resources = bake(&files, &[&texture]).await;
	mesh(&resources, "town.usda#proxies/0/0/-1").await;
}

#[r#async::test]
async fn a_baked_proxy_needs_a_surface_baker() {
	let source = stage([([1.0, 0.0, 1.0], 1.0)]);
	let id = "town.usda#proxies/0/0/-1";
	let baked = asset_manager_without_baker(&[("town.usda", &source), ("town.usda.bead", "{ cells: { size: 10 } }")]);
	assert!(baked.bake(id).await.is_err());

	let settings = r#"{ cells: { size: 10, proxy: { surface: "source" } } }"#;
	let kept = asset_manager_without_baker(&[("town.usda", &source), ("town.usda.bead", settings)]);
	kept.bake(id).await.expect("a proxy that keeps its materials needs no baker");
}

#[r#async::test]
async fn a_cell_without_placements_fails_to_bake() {
	let source = stage([([1.0, 0.0, 1.0], 1.0)]);
	let cut = asset_manager(&[("town.usda", &source), ("town.usda.bead", "{ cells: { size: 10 } }")]);
	for id in [
		"town.usda#cells/0/4/4",
		"town.usda#proxies/0/4/4",
		"town.usda#cells/1/0/-1",
		"town.usda#proxies/0/00/-1",
		"town.usda#cells/0/0",
		"town.usda#cells/0/0/-1/0",
		"town.usda#cells/-1/0/-1",
	] {
		assert!(cut.bake(id).await.is_err(), "{id}");
	}
	let whole = asset_manager(&[("town.usda", &source)]);
	for id in ["town.usda#cells/0/0/-1", "town.usda#proxies/0/0/-1"] {
		assert!(whole.bake(id).await.is_err(), "{id}");
	}
}

#[r#async::test]
async fn a_proxy_leaves_out_small_placements_and_raises_its_error_until_it_fits() {
	// A large box among 400 boxes of 0.5 m: 4,812 triangles in all, over a budget of 1,000.
	let small = (0..400).map(|index| ([f64::from(index % 20), 0.0, -f64::from(index / 20)], 0.5));
	let source = stage(small.chain([([10.0, 5.0, -10.0], 8.0)]));
	let settings = "{ cells: { size: 64, proxy: { error: 0.1, triangles: 1000 } } }";
	let files = [("town.usda", source.as_str()), ("town.usda.bead", settings)];
	let resources = bake(&files, &["town.usda#proxies/0/0/0"]).await;

	// The small boxes are 0.87 m across, so they're gone at an error of 3.5 m, where the large one still stands.
	let proxy = mesh(&resources, "town.usda#proxies/0/0/0").await;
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
	let resources = bake(&files, &["town.usda#proxies/0/0/0"]).await;

	let proxy = mesh(&resources, "town.usda#proxies/0/0/0").await;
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
	let resources = bake(&files, &["town.usda#proxies/0/0/-1"]).await;
	let proxy = mesh(&resources, "town.usda#proxies/0/0/-1").await;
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
		"{ cells: { size: 10, proxy: { surface: \"painted\" } } }",
		"{ cells: { size: 10, proxy: { resolution: 32 } } }",
		"{ cells: { size: 10, proxy: { resolution: 100 } } }",
		"{ cells: { size: 10, proxy: { resolution: 8192 } } }",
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
			distance: 512.0,
			error: 0.512,
			triangles: 50_000,
			surface: ProxySurfaceSource::Baked,
			resolution: 512,
			precision: MeshPrecision::default(),
		}
	);
	assert_eq!(CellSettings::read(Some(&json!({ "lods": {} }))), Ok(None));
	assert_eq!(CellSettings::read(None), Ok(None));
}
