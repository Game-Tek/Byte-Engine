//! Bakes small stages written in the tests and checks the levels and meshes they produce against the
//! [USD reference](/docs/reference/assets/usd).

use super::UsdAssetHandler;
use crate::{
	asset::{self, handler::implementations::shaders::bema::tests::MinimalTestShaderGenerator, manager::AssetManager},
	r#async, resource,
	resource::{
		reader::read_target::ReadTargetsMut, resource_manager::ResourceManager, storage_backend::ReadStorageBackend as _,
	},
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

/// The test stage's layers.
const LAYERS: [(&str, &str); 4] = [
	("stage.usda", ROOT),
	("ground.usda", GROUND),
	("props/crate.usda", CRATE),
	("props/rock.usda", ROCK),
];

/// Returns an asset manager holding `layers`, with the USD handler and a minimal material generator.
fn asset_manager(layers: &[(&'static str, &str)]) -> AssetManager {
	let assets = asset::storage_backend::tests::TestStorageBackend::new();
	for (name, layer) in layers {
		assets.add_file(name, layer.as_bytes());
	}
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

/// Bakes the `stage.usda` of `layers` and returns its placements in entity order.
async fn bake_stage(layers: &[(&'static str, &str)]) -> Vec<Placed> {
	let manager = asset_manager(layers);
	manager.bake("stage.usda").await.expect("the stage should bake");
	let resources = ResourceManager::from_boxed(manager.into_storage().1);
	let mut level = resources
		.request::<Level>("stage.usda")
		.await
		.expect("the level should be stored");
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
		let kind = level
			.kinds
			.iter()
			.find(|kind| kind.name == name)
			.expect("the level holds the kind");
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
		.filter_map(|token| {
			token
				.strip_prefix("Resource(\"")
				.map(|id| id.trim_end_matches("\")").to_string())
		})
		.collect();
	let floats: Vec<f64> = tokens("transform")
		.into_iter()
		.filter_map(|token| {
			token
				.strip_prefix("Float(")
				.map(|value| value.trim_end_matches(')').parse().unwrap())
		})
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
	let placed = bake_stage(&LAYERS).await;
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
	let placed = bake_stage(&LAYERS).await;

	// Stage +X stays engine +X and stage +Z becomes engine +Y, both scaled from inches to meters.
	let [left, up] = [1, 2].map(|index| &placed[index]);
	assert_close(left.position, [2.54, 0.0, 0.0]);
	assert_close(up.position, [0.0, 2.54, 0.0]);
	// The mesh layer's units match the stage's, so the vertices carry the conversion and the placement doesn't scale.
	assert_close(left.scale, [1.0, 1.0, 1.0]);
}

#[r#async::test]
async fn a_referenced_mesh_bakes_once_in_engine_units_and_its_faces_share_vertices() {
	let manager = asset_manager(&LAYERS);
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
	// The layer has no normals, so the six quads share the cube's corners.
	assert_eq!(primitive.vertex_count, 8);
	// The 100-inch cube spans 2.54 m on every axis.
	let extent = primitive.bounding_box.max() - primitive.bounding_box.min();
	assert!(
		[extent.x(), extent.y(), extent.z()]
			.iter()
			.all(|axis| (axis - 2.54).abs() < 1e-4)
	);
	assert_eq!(mesh.materials.len(), 1);
	assert_eq!(mesh.materials[0].id().as_str(), "ff0000.display_color#material.variant");
}

/// A layer with two good meshes and one whose face names a vertex it doesn't have.
const MIXED: &str = r#"#usda 1.0
( upAxis = "Y" metersPerUnit = 1 )
def Mesh "first" { point3f[] points = [(0, 0, 0), (1, 0, 0), (0, 1, 0)] int[] faceVertexCounts = [3] int[] faceVertexIndices = [0, 1, 2] }
def Mesh "broken" { point3f[] points = [(0, 0, 0), (1, 0, 0), (0, 1, 0)] int[] faceVertexCounts = [3] int[] faceVertexIndices = [0, 1, 9] }
def Mesh "second" { point3f[] points = [(0, 0, 0), (1, 0, 0), (0, 1, 0)] int[] faceVertexCounts = [3] int[] faceVertexIndices = [0, 1, 2] }
"#;

#[r#async::test]
async fn requesting_one_mesh_of_a_layer_stores_every_mesh_in_it_that_bakes() {
	let manager = asset_manager(&[("mixed.usda", MIXED)]);
	manager
		.bake("mixed.usda#mesh/first")
		.await
		.expect("a broken mesh beside it shouldn't fail the requested one");

	let stored = async |id| manager.memory_storage().read(crate::ResourceId::new(id)).await.is_some();
	assert!(stored("mixed.usda#mesh/first").await);
	assert!(stored("mixed.usda#mesh/second").await);
	assert!(!stored("mixed.usda#mesh/broken").await);
}

#[r#async::test]
async fn requesting_a_mesh_that_does_not_bake_fails() {
	let manager = asset_manager(&[("mixed.usda", MIXED)]);
	assert!(manager.bake("mixed.usda#mesh/broken").await.is_err());
	assert!(manager.bake("mixed.usda#mesh/absent").await.is_err());
	assert!(manager.bake("mixed.usda#mesh/second").await.is_ok());
}

#[r#async::test]
async fn a_layer_the_stage_names_but_storage_lacks_fails_the_bake() {
	let assets = asset::storage_backend::tests::TestStorageBackend::new();
	assets.add_file("stage.usda", ROOT.as_bytes());
	let mut manager = AssetManager::new(assets, resource::storage_backend::MemoryStorageBackend::new());
	manager.add_asset_handler(UsdAssetHandler);

	assert!(manager.bake("stage.usda").await.is_err());
}

/// Returns a stage in engine units and axes, except that Z points the other way, whose `world` holds `prims` beside a
/// triangle to scatter in an invisible group.
fn scattered(prims: &str) -> String {
	let triangle =
		"point3f[] points = [(0, 0, 0), (1, 0, 0), (0, 1, 0)] int[] faceVertexCounts = [3] int[] faceVertexIndices = [0, 1, 2]";
	format!(
		r#"#usda 1.0
( upAxis = "Y" metersPerUnit = 1 )
def Xform "world"
{{
    def Scope "hidden"
    {{
        token visibility = "invisible"
        double3 xformOp:translate = (1000, 0, 0)
        uniform token[] xformOpOrder = ["xformOp:translate"]
        def Xform "plant"
        {{
            double3 xformOp:translate = (0, 1, 0)
            uniform token[] xformOpOrder = ["xformOp:translate"]
            def Mesh "leaf" {{ {triangle} }}
            def Mesh "stem"
            {{
                {triangle}
                double3 xformOp:translate = (1, 0, 0)
                uniform token[] xformOpOrder = ["xformOp:translate"]
            }}
            def Mesh "clip" {{ uniform token purpose = "guide" {triangle} }}
            def Mesh "unseen" {{ token visibility = "invisible" {triangle} }}
        }}
        over "pebble" {{ def Mesh "stone" {{ {triangle} }} }}
    }}
    {prims}
}}
"#
	)
}

/// Bakes a [`scattered`] stage and returns the name and position of each mesh it places.
async fn bake_scattered(prims: &str) -> Vec<(String, [f64; 3])> {
	bake_stage(&[("stage.usda", &scattered(prims))])
		.await
		.into_iter()
		.map(|placed| {
			let name = placed.mesh.rsplit('/').next().unwrap().to_string();
			// Rounded, so that a rotation's error doesn't show.
			(name, placed.position.map(|value| (value * 1e3).round() / 1e3 + 0.0))
		})
		.collect()
}

#[r#async::test]
async fn an_instancer_places_the_meshes_of_a_prototype_at_each_copy() {
	let prims = r#"def PointInstancer "scatter"
    {
        double3 xformOp:translate = (0, 0, -100)
        uniform token[] xformOpOrder = ["xformOp:translate"]
        rel prototypes = [</world/hidden/plant>, </world/hidden/pebble>]
        int[] protoIndices = [0, 1, 0, 1]
        point3f[] positions = [(10, 0, 0), (20, 0, 0), (30, 0, 0), (40, 0, 0)]
        quath[] orientations = [(1, 0, 0, 0), (1, 0, 0, 0), (0.70710678, 0, 0.70710678, 0), (1, 0, 0, 0)]
        float3[] scales = [(1, 1, 1), (1, 1, 1), (2, 2, 2), (1, 1, 1)]
        int64[] invisibleIds = [3]
    }
    def PointInstancer "scatter_hidden"
    {
        token visibility = "invisible"
        rel prototypes = </world/hidden/pebble>
        int[] protoIndices = [0]
        point3f[] positions = [(0, 0, 0)]
    }"#;
	let placed = bake_scattered(prims).await;

	// The group's own place and visibility don't count, but those of the prims inside a prototype do. The third copy is
	// twice as large and turned a quarter about Y, which takes the stem's +X to stage -Z, and so to engine +Z.
	assert_eq!(
		placed,
		[
			("leaf".to_string(), [10.0, 1.0, 100.0]),
			("stem".to_string(), [11.0, 1.0, 100.0]),
			("stone".to_string(), [20.0, 0.0, 100.0]),
			("leaf".to_string(), [30.0, 2.0, 100.0]),
			("stem".to_string(), [30.0, 2.0, 102.0]),
		]
	);
}

#[r#async::test]
async fn prototypes_under_an_instancer_show_only_as_copies_and_nest() {
	let prims = r#"def PointInstancer "rows"
    {
        rel prototypes = </world/rows/row>
        int[] protoIndices = [0, 0]
        point3f[] positions = [(0, 0, 0), (0, 0, -10)]
        def PointInstancer "row"
        {
            rel prototypes = </world/hidden/pebble>
            int[] protoIndices = [0, 0]
            point3f[] positions = [(1, 0, 0), (2, 0, 0)]
        }
    }"#;
	let placed = bake_scattered(prims).await;
	let positions: Vec<_> = placed.iter().map(|(_, position)| *position).collect();
	assert_eq!(
		positions,
		[[1.0, 0.0, 0.0], [2.0, 0.0, 0.0], [1.0, 0.0, 10.0], [2.0, 0.0, 10.0]]
	);
}

#[r#async::test]
async fn instances_that_compose_in_different_parts_of_the_stage_each_place_their_meshes() {
	// More prims than a stage composes at once in tests, so the bake goes on inside of the instances.
	let instances: String = (1..=4)
		.map(|x| {
			format!(
				r#"def Xform "tree_{x}" (instanceable = true references = </world/hidden/plant>)
    {{
        double3 xformOp:translate = ({x}, 0, 0)
        uniform token[] xformOpOrder = ["xformOp:translate"]
    }}
    "#
			)
		})
		.collect();
	let expected: Vec<_> = (1..=4)
		.flat_map(|x| [("leaf", f64::from(x)), ("stem", f64::from(x + 1))])
		.map(|(name, x)| (name.to_string(), [x, 0.0, 0.0]))
		.collect();
	assert_eq!(bake_scattered(&instances).await, expected);
}

#[r#async::test]
async fn copies_stay_where_they_start_whatever_their_velocities() {
	let prims = r#"def PointInstancer "drifting"
    {
        rel prototypes = </world/hidden/pebble>
        int[] protoIndices = [0]
        point3f[] positions.timeSamples = { 1: [(3, 0, 0)], 2: [(4, 0, 0)] }
        vector3f[] velocities.timeSamples = { 1: [(24, 0, 0)], 2: [(24, 0, 0)] }
    }"#;
	assert_eq!(bake_scattered(prims).await, [("stone".to_string(), [3.0, 0.0, 0.0])]);
}

#[r#async::test]
async fn copies_an_instancer_cannot_place_are_left_out() {
	let prims = r#"def PointInstancer "some"
    {
        rel prototypes = [</world/hidden/pebble>, </world/nowhere>]
        int[] protoIndices = [0, 1, 7, -1]
        point3f[] positions = [(1, 0, 0), (2, 0, 0), (3, 0, 0), (4, 0, 0)]
    }
    def PointInstancer "short"
    {
        rel prototypes = </world/hidden/pebble>
        int[] protoIndices = [0, 0]
        point3f[] positions = [(5, 0, 0)]
    }
    def PointInstancer "empty" { rel prototypes = </world/hidden/pebble> }
    def Xform "loop"
    {
        def PointInstancer "inner"
        {
            rel prototypes = [</world/loop>, </world/hidden/pebble>]
            int[] protoIndices = [0, 1]
            point3f[] positions = [(6, 0, 0), (7, 0, 0)]
        }
    }"#;
	assert_eq!(
		bake_scattered(prims).await,
		[("stone".to_string(), [1.0, 0.0, 0.0]), ("stone".to_string(), [7.0, 0.0, 0.0])]
	);
}
