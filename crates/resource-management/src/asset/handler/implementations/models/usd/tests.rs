//! Bakes small stages written in the tests and checks the levels and meshes they produce against the
//! [USD reference](/docs/reference/assets/usd).

use super::UsdAssetHandler;
use crate::{
	asset::{
		self, handler::implementations::shaders::bema::tests::MinimalTestShaderGenerator, manager::AssetManager,
	},
	r#async, resource,
	resource::{reader::read_target::ReadTargetsMut, resource_manager::ResourceManager},
	resources::geometry::{
		level::{Level, Token},
		mesh::Mesh,
	},
};

/// A stage that uses every composition arc the bake reads, in Z-up inches, with prims that must place nothing.
const ROOT: &str = r#"#usda 1.0
(
    subLayers = [@./ground.usda@]
    upAxis = "Z"
    metersPerUnit = 0.0254
)

def Xform "world"
{
    def "left" (references = @./props/crate.usda@</crate>)
    {
        double3 xformOp:translate = (100, 0, 0)
        uniform token[] xformOpOrder = ["xformOp:translate"]
    }

    def "up" (references = @./props/crate.usda@</crate>)
    {
        double3 xformOp:translate = (0, 0, 100)
        uniform token[] xformOpOrder = ["xformOp:translate"]
    }

    def "loaded" (payload = @./props/rock.usda@</rock>)
    {
    }

    def Xform "lodded" (
        variants = { string lod = "proxy" }
        prepend variantSets = "lod"
    )
    {
        variantSet "lod" = {
            "full" {
                def Mesh "full" { point3f[] points = [(0, 0, 0), (1, 0, 0), (0, 1, 0)] int[] faceVertexCounts = [3] int[] faceVertexIndices = [0, 1, 2] }
            }
            "proxy" {
                def Mesh "proxy" { point3f[] points = [(0, 0, 0), (1, 0, 0), (0, 1, 0)] int[] faceVertexCounts = [3] int[] faceVertexIndices = [0, 1, 2] }
            }
        }
    }

    def Mesh "guide" { uniform token purpose = "guide" point3f[] points = [(0, 0, 0), (1, 0, 0), (0, 1, 0)] int[] faceVertexCounts = [3] int[] faceVertexIndices = [0, 1, 2] }

    def Xform "hidden" (
    )
    {
        token visibility = "invisible"
        def Mesh "inside" { point3f[] points = [(0, 0, 0), (1, 0, 0), (0, 1, 0)] int[] faceVertexCounts = [3] int[] faceVertexIndices = [0, 1, 2] }
    }

    def Mesh "inactive" (active = false) { point3f[] points = [(0, 0, 0), (1, 0, 0), (0, 1, 0)] int[] faceVertexCounts = [3] int[] faceVertexIndices = [0, 1, 2] }
}
"#;

const GROUND: &str = r#"#usda 1.0
(
    upAxis = "Z"
    metersPerUnit = 0.0254
)

over "world"
{
    def Mesh "ground" { point3f[] points = [(0, 0, 0), (1, 0, 0), (1, 1, 0), (0, 1, 0)] int[] faceVertexCounts = [4] int[] faceVertexIndices = [0, 1, 2, 3] }
}
"#;

/// A 100-inch cube, six quads, with a display color.
const CRATE: &str = r#"#usda 1.0
(
    upAxis = "Z"
    metersPerUnit = 0.0254
)

def Mesh "crate"
{
    point3f[] points = [(0, 0, 0), (100, 0, 0), (100, 100, 0), (0, 100, 0), (0, 0, 100), (100, 0, 100), (100, 100, 100), (0, 100, 100)]
    int[] faceVertexCounts = [4, 4, 4, 4, 4, 4]
    int[] faceVertexIndices = [0, 3, 2, 1, 4, 5, 6, 7, 0, 1, 5, 4, 1, 2, 6, 5, 2, 3, 7, 6, 3, 0, 4, 7]
    color3f[] primvars:displayColor = [(1, 0, 0)]
}
"#;

const ROCK: &str = r#"#usda 1.0
(
    upAxis = "Z"
    metersPerUnit = 0.0254
)

def Mesh "rock" { point3f[] points = [(0, 0, 0), (1, 0, 0), (0, 1, 0)] int[] faceVertexCounts = [3] int[] faceVertexIndices = [0, 1, 2] }
"#;

/// Returns an asset manager holding the test stage's layers, with the USD handler and a minimal material generator.
fn asset_manager() -> AssetManager {
	let assets = asset::storage_backend::tests::TestStorageBackend::new();
	assets.add_file("stage.usda", ROOT.as_bytes());
	assets.add_file("ground.usda", GROUND.as_bytes());
	assets.add_file("props/crate.usda", CRATE.as_bytes());
	assets.add_file("props/rock.usda", ROCK.as_bytes());
	let mut manager = AssetManager::new(assets, resource::storage_backend::MemoryStorageBackend::new());
	manager.set_program_generator("World", MinimalTestShaderGenerator);
	manager.add_asset_handler(UsdAssetHandler);
	manager
}

/// The `Placed` struct is one entity of a baked stage: the mesh it draws and its transform.
#[derive(Debug)]
struct Placed {
	mesh: String,
	position: [f64; 3],
	scale: [f64; 3],
}

/// Bakes `stage.usda` and returns its placements in entity order.
async fn bake_stage() -> Vec<Placed> {
	let manager = asset_manager();
	manager.bake("stage.usda").await.expect("the stage should bake");
	let resources = ResourceManager::from_boxed(manager.into_storage().1);
	let mut level = resources.request::<Level>("stage.usda").await.expect("the level should be stored");
	let payload = level
		.load(ReadTargetsMut::backing_storage())
		.await
		.expect("the level's payload should load")
		.buffer()
		.expect("a level payload is one buffer")
		.to_vec();
	let level = level.into_resource();

	// Every test stage fits one run, whose tokens end with the kind's last payload.
	let tokens = |name: &str| {
		let kind = level.kinds.iter().find(|kind| kind.name == name).expect("the level holds the kind");
		let strings = kind.strings(&payload).expect("the kind's strings should read");
		let tokens = kind
			.run(&payload, &strings, 0)
			.expect("the run should read")
			.collect::<Result<Vec<_>, _>>()
			.expect("the tokens should read");
		tokens.into_iter().map(|token| format!("{token:?}")).collect::<Vec<_>>()
	};
	let meshes: Vec<String> = tokens("mesh")
		.into_iter()
		.filter_map(|token| token.strip_prefix("Resource(\"").map(|id| id.trim_end_matches("\")").to_string()))
		.collect();
	let floats: Vec<f64> = tokens("transform")
		.into_iter()
		.filter_map(|token| token.strip_prefix("Float(").map(|value| value.trim_end_matches(')').parse().unwrap()))
		.collect();
	// Each transform holds a position, an orientation, and a scale: ten floats.
	assert_eq!(floats.len(), meshes.len() * 10);
	meshes
		.into_iter()
		.zip(floats.as_chunks::<10>().0)
		.map(|(mesh, floats)| Placed {
			mesh,
			position: [floats[0], floats[1], floats[2]],
			scale: [floats[7], floats[8], floats[9]],
		})
		.collect()
}

fn assert_close(actual: [f64; 3], expected: [f64; 3]) {
	assert!(
		actual.iter().zip(expected).all(|(a, e)| (a - e).abs() < 1e-5),
		"{actual:?} should be {expected:?}"
	);
}

#[r#async::test]
async fn a_stage_places_each_rendered_mesh_through_every_composition_arc() {
	let placed = bake_stage().await;
	let meshes: Vec<&str> = placed.iter().map(|placed| placed.mesh.as_str()).collect();

	// The guide, the invisible subtree, the inactive mesh, and the unselected variant place nothing. Children come in
	// namespace order, where the sublayer's own children precede those the stronger layer adds.
	assert_eq!(
		meshes,
		[
			"ground.usda#mesh/world/ground",
			"props/crate.usda#mesh/crate",
			"props/crate.usda#mesh/crate",
			"props/rock.usda#mesh/rock",
			"stage.usda#mesh/world/lodded{lod=proxy}proxy",
		]
	);
}

#[r#async::test]
async fn placements_convert_z_up_inches_to_y_up_meters() {
	let placed = bake_stage().await;

	// Stage +X stays engine +X and stage +Z becomes engine +Y, both scaled from inches to meters.
	let [left, up] = [1, 2].map(|index| &placed[index]);
	assert_close(left.position, [2.54, 0.0, 0.0]);
	assert_close(up.position, [0.0, 2.54, 0.0]);
	// The mesh layer's units match the stage's, so the vertices carry the conversion and the placement doesn't scale.
	assert_close(left.scale, [1.0, 1.0, 1.0]);
}

#[r#async::test]
async fn a_referenced_mesh_bakes_once_with_flat_faces_in_engine_units() {
	let manager = asset_manager();
	manager
		.bake("props/crate.usda#mesh/crate")
		.await
		.expect("the referenced mesh should bake");
	let resources = ResourceManager::from_boxed(manager.into_storage().1);
	let mesh = resources
		.request::<Mesh>("props/crate.usda#mesh/crate")
		.await
		.expect("the mesh should be stored")
		.into_resource();

	assert_eq!(mesh.primitives.len(), 1);
	let primitive = &mesh.primitives[0];
	// Six quads, each with four vertices of its own normal.
	assert_eq!(primitive.vertex_count, 24);
	// The 100-inch cube spans 2.54 m on every axis.
	let extent = primitive.bounding_box.max() - primitive.bounding_box.min();
	assert!([extent.x(), extent.y(), extent.z()].iter().all(|axis| (axis - 2.54).abs() < 1e-4));
	assert_eq!(mesh.materials.len(), 1);
	assert_eq!(mesh.materials[0].id().as_str(), "props/crate.usda#materials/display_color_ff0000.variant");
}

#[r#async::test]
async fn a_layer_the_stage_names_but_storage_lacks_fails_the_bake() {
	let assets = asset::storage_backend::tests::TestStorageBackend::new();
	assets.add_file("stage.usda", ROOT.as_bytes());
	let mut manager = AssetManager::new(assets, resource::storage_backend::MemoryStorageBackend::new());
	manager.add_asset_handler(UsdAssetHandler);

	assert!(manager.bake("stage.usda").await.is_err());
}
