//! Terrain asset baking: a `.terrain.bead` file and its height map become a [`Terrain`] and one mesh per node.

use std::{
	alloc::Global,
	fmt,
	sync::atomic::{AtomicBool, AtomicU64, AtomicUsize, Ordering},
	time::Instant,
};

use super::super::{
	ResourceId,
	handler::{AssetHandler, BakeContext, LoadErrors, STORE_GROUP_RESOURCES},
};
use crate::{
	Link, ProcessedAsset,
	processing::processors::terrain::{
		HeightField, HeightMap, TerrainLayout, TerrainNodeContext, TerrainNodeScratch, TerrainPlan, TerrainPrecision,
		TerrainSpace, decode_height_map_in, decode_raw_height_map_scaled_in, plan_terrain_parallel,
	},
	resource::{ResourceCompressionPolicy, storage_backend::PreparedOwnedPayload},
	resources::{
		geometry::terrain::{TERRAIN_NODES_FRAGMENT_PREFIX, Terrain, TerrainNode, TerrainNodeKey, terrain_node_mesh_id},
		shading::material::VariantModel,
	},
};

/// The `TerrainAssetHandler` struct lets an asset manager bake standalone `.terrain.bead` assets into terrains whose
/// nodes load one at a time.
///
/// Register it with [`AssetManager::add_asset_handler`](crate::asset::manager::AssetManager::add_asset_handler), then
/// request the terrain by its file's ID, or one node's mesh by
/// [`terrain_node_mesh_id`].
#[derive(Default)]
pub struct TerrainAssetHandler;

impl AssetHandler for TerrainAssetHandler {
	fn can_handle(&self, r#type: &str) -> bool {
		r#type.eq_ignore_ascii_case("terrain.bead")
	}

	/// Reads the terrain asset and its height map, measures the whole node tree, and stores either every node's mesh and
	/// the terrain, or the one node's mesh a fragment names.
	async fn bake<'a>(&'a self, context: BakeContext<'a>, url: ResourceId<'a>) -> Result<(), LoadErrors> {
		let terrain_id = url.get_base();
		let request = match url.get_fragment() {
			None => None,
			Some(fragment) => Some(parse_node_fragment(fragment.as_ref()).ok_or_else(|| {
				context.error(format_args!(
					"Terrain resource '{}' doesn't exist. The most likely cause is a fragment other than `nodes/<level>/<column>/<row>`. Request the terrain by its file's ID, or a node by the mesh ID its `Terrain` lists. See {}.",
					url.as_ref(),
					crate::online_docs_url(RESOURCES_DOCS_PATH)
				));
				LoadErrors::AssetCouldNotBeLoaded
			})?),
		};

		let manifest = context.resolve(ResourceId::new(terrain_id.as_ref())).await?;
		let manifest = parse_manifest(&manifest).map_err(|cause| {
			context.error(format_args!(
				"Terrain asset '{}' is invalid. The most likely cause is {cause}. Fix the field as the terrain asset fields describe. See {}.",
				terrain_id.as_ref(),
				crate::online_docs_url(ASSET_DOCS_PATH)
			));
			LoadErrors::FailedToProcess
		})?;

		let material = context.bake_dependency::<VariantModel>(&manifest.material).await?;
		let encoded = context.resolve(ResourceId::new(&manifest.height_map)).await.inspect_err(|error| {
			if error.blames_source() {
				context.error(format_args!(
					"Height map '{}' of terrain '{}' couldn't be read. The most likely cause is a `height_map` ID that doesn't name a file below the assets directory. Set `height_map` to the image's path relative to that directory. See {}.",
					manifest.height_map,
					terrain_id.as_ref(),
					crate::online_docs_url(ASSET_DOCS_PATH)
				));
			}
		})?;

		let t_decode = Instant::now();
		let threads = context.worker_count();
		// Decode into an owned global-allocator height map so it can move into the coordinator thread for overlapped
		// compute/storage and free as soon as node building ends (the source bytes above already charged the bake
		// memory arena). `samples` marks a headerless raw map, which decodes and scales in one parallel pass.
		let (height_map, scaled) = match manifest.samples {
			Some(extent) => (
				decode_raw_height_map_scaled_in(encoded.as_slice(), extent, manifest.heights, threads, Global),
				true,
			),
			None => (decode_height_map_in(encoded.as_slice(), Global), false),
		};
		let mut height_map = height_map.map_err(|error| {
			context.error(format_args!(
				"Height map '{}' of terrain '{}' can't be used. {error} See {}.",
				manifest.height_map,
				terrain_id.as_ref(),
				crate::online_docs_url(HEIGHT_MAP_DOCS_PATH)
			));
			LoadErrors::FailedToProcess
		})?;
		drop(encoded);

		if !scaled {
			let _ = HeightField::from_height_map(&mut height_map, manifest.heights);
		}
		let decode_ms = t_decode.elapsed().as_millis();
		let t_plan = Instant::now();
		let extent = height_map.extent();
		let layout = TerrainLayout::new(extent, manifest.tile_size);
		let plan = {
			let field = HeightField::from_height_map(&mut height_map, [0.0, 1.0]);
			plan_terrain_parallel(&field, &layout, manifest.spacing, threads)
		};
		let plan_ms = t_plan.elapsed().as_millis();
		let space = TerrainSpace::new(extent, manifest.spacing);
		let root = plan.nodes[layout.node_count() - 1];
		let deepest_skirt = plan.skirt_depths.iter().copied().fold(0.0f32, f32::max);
		let position_step =
			manifest
				.precision
				.position_step_for_terrain(space, root.lowest - deepest_skirt, root.highest);

		if let Some(key) = request {
			if layout.index(key).is_none() {
				context.error(format_args!(
					"Terrain node '{}' doesn't exist. The most likely cause is a level, column, or row outside the terrain's node tree, which changes when its height map or `tile_size` changes. Request the mesh IDs the baked `Terrain` lists. See {}.",
					url.as_ref(),
					crate::online_docs_url(NODE_TREE_DOCS_PATH)
				));
				return Err(LoadErrors::AssetCouldNotBeLoaded);
			}
			let field = HeightField::from_height_map(&mut height_map, [0.0, 1.0]);
			let nodes = NodeMeshes {
				terrain_id: terrain_id.as_ref(),
				plan: &plan,
				context: TerrainNodeContext {
					field: &field,
					layout: &layout,
					space,
					precision: manifest.precision,
					position_step,
					material: &material,
				},
			};
			let mut scratch = TerrainNodeScratch::new();
			let mut compress_scratch = Vec::new();
			let (_, resource, payload) = nodes.build_and_compress(&mut scratch, &mut compress_scratch, key, None);
			return context.store_group_prepared(vec![(resource, payload)]).await;
		}

		let node_count = layout.node_count();
		let levels = layout.levels().to_vec();
		let t_pipeline = Instant::now();
		let (terrain_nodes, timings, store_ms) = pipeline_nodes(
			context,
			PipelineInputs {
				terrain_id: terrain_id.as_ref().to_string(),
				height_map,
				layout,
				plan,
				space,
				precision: manifest.precision,
				position_step,
				material,
				threads,
			},
		)
		.await?;
		let pipeline_ms = t_pipeline.elapsed().as_millis();

		let terrain = Terrain {
			samples: extent,
			spacing: manifest.spacing,
			heights: manifest.heights,
			tile_size: manifest.tile_size,
			levels,
			nodes: terrain_nodes,
		};
		let result = context.store(ProcessedAsset::new(url, terrain), &[]).await.map(drop);
		context.debug(format_args!(
			"Baked terrain '{}' ({} nodes, {} threads): decode={}ms plan={}ms pipeline={}ms (build_cpu={}ms compress_cpu={}ms store_wait={}ms)",
			terrain_id.as_ref(),
			node_count,
			threads,
			decode_ms,
			plan_ms,
			pipeline_ms,
			timings.build_ms,
			timings.compress_ms,
			store_ms,
		));
		result
	}
}

/// Owned inputs transferred to the terrain coordinator thread so node building and compression overlap with async
/// storage without `Arc`.
struct PipelineInputs {
	terrain_id: String,
	height_map: HeightMap<Global>,
	layout: TerrainLayout,
	plan: TerrainPlan,
	space: TerrainSpace,
	precision: TerrainPrecision,
	position_step: f32,
	material: Link<VariantModel>,
	threads: usize,
}

/// Cumulative CPU milliseconds reported back by the coordinator thread once all workers finish.
struct PipelineTimings {
	build_ms: u64,
	compress_ms: u64,
}

/// Runs one coordinator thread (with one persistent scoped worker pool inside it) to build and compress every terrain
/// node while this async task drains completed nodes into `STORE_GROUP_RESOURCES`-sized `store_group_prepared` commits.
async fn pipeline_nodes(
	context: BakeContext<'_>,
	inputs: PipelineInputs,
) -> Result<(Vec<TerrainNode>, PipelineTimings, u128), LoadErrors> {
	let node_count = inputs.layout.node_count();
	// Capacity for two full store groups keeps in-flight compressed payloads bounded while preventing stalls between
	// workers and disk commits.
	let (tx, rx) = flume::bounded::<(usize, (TerrainNode, ProcessedAsset, PreparedOwnedPayload))>(STORE_GROUP_RESOURCES * 2);

	// TODO: upgrade to a shared compute worker pool instead of spawning a coordinator and scoped workers; see todo.md.
	let coordinator = std::thread::Builder::new()
		.name("terrain-bake".into())
		.spawn(move || run_node_workers(inputs, tx))
		.map_err(|error| {
			context.error(format_args!(
				"Terrain bake couldn't start its worker coordinator thread. The most likely cause is that the system ran out of threads: {error}"
			));
			LoadErrors::FailedToProcess
		})?;

	let mut terrain_nodes: Vec<Option<TerrainNode>> = vec![None; node_count];
	let mut group = Vec::with_capacity(STORE_GROUP_RESOURCES);
	let mut store_ms = 0u128;

	let store_result: Result<(), LoadErrors> = async {
		while let Ok((index, (node, resource, payload))) = rx.recv_async().await {
			terrain_nodes[index] = Some(node);
			group.push((resource, payload));
			if group.len() == STORE_GROUP_RESOURCES {
				let t_store = Instant::now();
				context.store_group_prepared(std::mem::take(&mut group)).await?;
				store_ms += t_store.elapsed().as_millis();
				group.reserve(STORE_GROUP_RESOURCES);
			}
		}
		if !group.is_empty() {
			let t_store = Instant::now();
			context.store_group_prepared(group).await?;
			store_ms += t_store.elapsed().as_millis();
		}
		Ok(())
	}
	.await;

	// Drop `rx` before joining so any early storage error unblocks and stops the coordinator's workers immediately.
	drop(rx);
	let timings = coordinator
		.join()
		.unwrap_or_else(|panic| std::panic::resume_unwind(panic));
	store_result?;

	let nodes = terrain_nodes
		.into_iter()
		.map(|node| node.expect("every terrain node must be produced before the channel closes"))
		.collect();
	Ok((nodes, timings, store_ms))
}

/// Runs all node-building and compression workers inside one `std::thread::scope`, pulling keys dynamically so
/// heterogeneous cores and flat vs. detailed tiles stay balanced with zero per-batch barriers.
fn run_node_workers(
	mut inputs: PipelineInputs,
	tx: flume::Sender<(usize, (TerrainNode, ProcessedAsset, PreparedOwnedPayload))>,
) -> PipelineTimings {
	let keys = inputs.layout.keys().collect::<Vec<_>>();
	let field = HeightField::from_height_map(&mut inputs.height_map, [0.0, 1.0]);
	let nodes = NodeMeshes {
		terrain_id: &inputs.terrain_id,
		plan: &inputs.plan,
		context: TerrainNodeContext {
			field: &field,
			layout: &inputs.layout,
			space: inputs.space,
			precision: inputs.precision,
			position_step: inputs.position_step,
			material: &inputs.material,
		},
	};
	let timings = BatchTimings::default();
	let workers = inputs.threads.max(1).min(keys.len().max(1));

	if workers == 1 {
		let mut scratch = TerrainNodeScratch::new();
		let mut compress_scratch = Vec::new();
		for (index, &key) in keys.iter().enumerate() {
			let item = nodes.build_and_compress(&mut scratch, &mut compress_scratch, key, Some(&timings));
			if tx.send((index, item)).is_err() {
				break;
			}
		}
	} else {
		let next = AtomicUsize::new(0);
		let cancelled = AtomicBool::new(false);
		// TODO: upgrade to a shared compute worker pool instead of spawning scoped threads; see todo.md.
		std::thread::scope(|scope| {
			for _ in 0..workers {
				let (keys, nodes, next, cancelled, timings, tx) =
					(&keys, &nodes, &next, &cancelled, &timings, tx.clone());
				scope.spawn(move || {
					let mut scratch = TerrainNodeScratch::new();
					let mut compress_scratch = Vec::new();
					while !cancelled.load(Ordering::Relaxed) {
						let index = next.fetch_add(1, Ordering::Relaxed);
						if index >= keys.len() {
							break;
						}
						let item = nodes.build_and_compress(&mut scratch, &mut compress_scratch, keys[index], Some(timings));
						if tx.send((index, item)).is_err() {
							cancelled.store(true, Ordering::Relaxed);
							break;
						}
					}
				});
			}
			// Drop the coordinator's sender so the channel closes as soon as all workers exit.
			drop(tx);
		});
	}

	PipelineTimings {
		build_ms: timings.build_us.load(Ordering::Relaxed) / 1000,
		compress_ms: timings.compress_us.load(Ordering::Relaxed) / 1000,
	}
}

/// Cumulative CPU microseconds spent building vs. compressing terrain nodes across worker threads.
#[derive(Default)]
struct BatchTimings {
	build_us: AtomicU64,
	compress_us: AtomicU64,
}

/// The `NodeMeshes` struct holds what every node's mesh shares, so worker threads take only keys and their scratch.
struct NodeMeshes<'a> {
	terrain_id: &'a str,
	plan: &'a TerrainPlan,
	context: TerrainNodeContext<'a>,
}

impl NodeMeshes<'_> {
	/// Builds `key`'s mesh directly into `scratch` and compresses its payload into `compress_scratch`.
	fn build_and_compress(
		&self,
		scratch: &mut TerrainNodeScratch,
		compress_scratch: &mut Vec<u8>,
		key: TerrainNodeKey,
		timings: Option<&BatchTimings>,
	) -> (TerrainNode, ProcessedAsset, PreparedOwnedPayload) {
		let id = terrain_node_mesh_id(self.terrain_id, key);
		let node_index = self.context.layout.index(key).expect("the key belongs to the layout");
		let measure = self.plan.nodes[node_index];
		let skirt_depth = self.plan.skirt_depths[key.level as usize];
		let t_build = Instant::now();
		let built = scratch.build_node(&self.context, key, measure, skirt_depth);
		let build_us = t_build.elapsed().as_micros() as u64;
		let t_compress = Instant::now();
		let payload = PreparedOwnedPayload::prepare_in(
			scratch.payload(),
			Some(&built.stream_descriptions),
			ResourceCompressionPolicy::Enabled,
			compress_scratch,
		);
		let compress_us = t_compress.elapsed().as_micros() as u64;
		if let Some(timings) = timings {
			timings.build_us.fetch_add(build_us, Ordering::Relaxed);
			timings.compress_us.fetch_add(compress_us, Ordering::Relaxed);
		}
		let resource = ProcessedAsset::new(ResourceId::new(&id), built.mesh).with_streams(built.stream_descriptions);
		let (min, max) = self.context.layout.bounds(self.context.space, key, self.plan);
		let node = TerrainNode {
			// The terrain's bake stores the mesh itself, so nothing else has to start its bake.
			mesh: Link::new(id),
			min,
			max,
			error: measure.error,
		};
		(node, resource, payload)
	}
}

/// Reads `nodes/<level>/<column>/<row>`, or returns `None` for any other fragment.
fn parse_node_fragment(fragment: &str) -> Option<TerrainNodeKey> {
	let mut parts = fragment.strip_prefix(TERRAIN_NODES_FRAGMENT_PREFIX)?.split('/');
	let mut next = || parts.next()?.parse::<u32>().ok();
	let key = TerrainNodeKey {
		level: next()?,
		column: next()?,
		row: next()?,
	};
	parts.next().is_none().then_some(key)
}

/// The `TerrainManifest` struct is the authored form of a terrain asset, with its defaults filled in.
#[derive(serde::Deserialize)]
#[serde(deny_unknown_fields)]
struct TerrainManifest {
	#[serde(rename = "$schema")]
	_schema: Option<String>,
	height_map: String,
	material: String,
	#[serde(default = "default_spacing")]
	spacing: f32,
	#[serde(default = "default_heights")]
	heights: [f32; 2],
	#[serde(default = "default_tile_size")]
	tile_size: u32,
	/// The width and height of a raw 32-bit float height map. Absent for PNG and EXR, which carry their own.
	#[serde(default)]
	samples: Option<[u32; 2]>,
	/// How finely node meshes store positions, normals, and UVs.
	#[serde(default)]
	precision: TerrainPrecision,
}

fn default_spacing() -> f32 {
	1.0
}

fn default_heights() -> [f32; 2] {
	[0.0, 100.0]
}

fn default_tile_size() -> u32 {
	64
}

/// The `ManifestError` enum names the field of a terrain asset that is wrong, to complete a bake error's cause.
#[derive(Debug, PartialEq)]
enum ManifestError {
	Syntax(String),
	Spacing,
	Heights,
	TileSize,
	PositionStep,
}

impl fmt::Display for ManifestError {
	fn fmt(&self, formatter: &mut fmt::Formatter<'_>) -> fmt::Result {
		match self {
			Self::Syntax(error) => write!(formatter, "a missing, unknown, or mistyped field: {error}"),
			Self::Spacing => formatter.write_str("a `spacing` that isn't a finite number greater than zero"),
			Self::Heights => formatter.write_str("`heights` that aren't two finite numbers, the first lower than the second"),
			Self::TileSize => formatter.write_str("a `tile_size` that isn't a power of two from 4 through 128"),
			Self::PositionStep => {
				formatter.write_str("a `precision.position_step` that isn't a finite number greater than zero")
			}
		}
	}
}

/// Reads a terrain asset and checks every value against its range.
fn parse_manifest(manifest: &[u8]) -> Result<TerrainManifest, ManifestError> {
	let text = std::str::from_utf8(manifest).map_err(|error| ManifestError::Syntax(error.to_string()))?;
	let manifest: TerrainManifest = json5::from_str(text).map_err(|error| ManifestError::Syntax(error.to_string()))?;
	if !(manifest.spacing.is_finite() && manifest.spacing > 0.0) {
		return Err(ManifestError::Spacing);
	}
	let [low, high] = manifest.heights;
	if !(low.is_finite() && high.is_finite() && low < high) {
		return Err(ManifestError::Heights);
	}
	if !(manifest.tile_size.is_power_of_two() && (MIN_TILE_SIZE..=MAX_TILE_SIZE).contains(&manifest.tile_size)) {
		return Err(ManifestError::TileSize);
	}
	if !(manifest.precision.position_step.is_finite() && manifest.precision.position_step > 0.0) {
		return Err(ManifestError::PositionStep);
	}
	Ok(manifest)
}

/// The fewest quads along a node's side.
const MIN_TILE_SIZE: u32 = 4;

/// The most quads along a node's side: 129 by 129 vertices is the largest square grid within a primitive's 65,536.
const MAX_TILE_SIZE: u32 = 128;

#[cfg(test)]
mod tests {
	use super::TerrainAssetHandler;
	use crate::{
		asset::{
			ResourceId,
			handler::implementations::shaders::bema::{BEMAAssetHandler, tests::MinimalTestShaderGenerator},
			manager::AssetManager,
			storage_backend::tests::TestStorageBackend,
		},
		r#async,
		processing::processors::terrain::height_map::tests::grayscale_png,
		resource::storage_backend::MemoryStorageBackend,
		resources::{
			geometry::mesh::MeshModel,
			geometry::terrain::{Terrain, TerrainNodeKey},
		},
		types::VertexSemantics,
	};

	/// Returns asset storage that holds a 9 by 5 terrain with 4-quad nodes, a material, and the terrain asset `bead`.
	fn sources(bead: &str) -> TestStorageBackend {
		let storage = TestStorageBackend::new();
		let samples = (0..45).map(|sample| (sample * 1_000) as u16).collect::<Vec<_>>();
		storage.add_file("hills.png", &grayscale_png(9, 5, png::BitDepth::Sixteen, &samples));
		storage.add_file(
			"ground_material.bema",
			br#"{ "domain": "World", "graph": "ground.bemx", "variables": [] }"#,
		);
		storage.add_file("ground.bemx", br#"{ nodes: [{ name: "surface", node: "surface" }] }"#);
		storage.add_file("ground.bema", br#"{ "parent": "ground_material.bema", "variables": [] }"#);
		storage.add_file("hills.terrain.bead", bead.as_bytes());
		storage
	}

	const TERRAIN: &str = r#"{
		"$schema": "byte_engine/schemas/terrain.bead.schema.json",
		height_map: "hills.png",
		material: "ground.bema",
		spacing: 2,
		heights: [-10, 50],
		tile_size: 4,
	}"#;

	fn asset_manager(sources: TestStorageBackend, resources: MemoryStorageBackend) -> AssetManager {
		let mut asset_manager = AssetManager::new(sources, resources);
		asset_manager.set_program_generator("World", MinimalTestShaderGenerator);
		asset_manager.add_asset_handler(BEMAAssetHandler);
		asset_manager.add_asset_handler(TerrainAssetHandler);
		asset_manager
	}

	/// Returns the IDs of every stored node mesh, sorted.
	fn stored_meshes(resources: &MemoryStorageBackend) -> Vec<String> {
		let mut meshes = resources
			.get_resources()
			.into_iter()
			.map(|resource| resource.id().to_string())
			.filter(|id| id.contains("#nodes/"))
			.collect::<Vec<_>>();
		meshes.sort();
		meshes
	}

	#[r#async::test]
	async fn a_terrain_bakes_its_node_tree_and_every_node_mesh() {
		let resources = MemoryStorageBackend::new();
		let asset_manager = asset_manager(sources(TERRAIN), resources);

		asset_manager.bake("hills.terrain.bead").await.expect("the terrain must bake");

		let stored = asset_manager
			.memory_storage()
			.get_resource(ResourceId::new("hills.terrain.bead"))
			.unwrap();
		let terrain: Terrain = crate::from_slice(&stored.resource).unwrap();
		assert_eq!(stored.class, "Terrain");
		assert_eq!(terrain.samples, [9, 5]);
		assert_eq!(terrain.heights, [-10.0, 50.0]);
		assert_eq!(terrain.levels.len(), 2);
		let meshes = terrain.nodes.iter().map(|node| node.mesh.as_str()).collect::<Vec<_>>();
		assert_eq!(
			meshes,
			[
				"hills.terrain.bead#nodes/0/0/0",
				"hills.terrain.bead#nodes/0/1/0",
				"hills.terrain.bead#nodes/1/0/0",
			]
		);
		// The root spans the whole map: 16 by 8 meters around the center, from the lowest sample down its skirt.
		let root = terrain.node(terrain.root()).unwrap();
		assert_eq!([root.min[0], root.min[2], root.max[0], root.max[2]], [-8.0, -4.0, 8.0, 4.0]);
		assert_eq!(root.max[1], -10.0 + 44_000.0 / 65_535.0 * 60.0);
		assert!(root.min[1] <= -12.0);

		assert_eq!(stored_meshes(asset_manager.memory_storage()), meshes);
		for mesh in meshes {
			let mesh: MeshModel = crate::from_slice(
				&asset_manager
					.memory_storage()
					.get_resource(ResourceId::new(mesh))
					.unwrap()
					.resource,
			)
			.unwrap();
			assert_eq!(mesh.primitives.len(), 2);
			assert_eq!(mesh.materials[0].id().as_ref(), "ground.bema");
			assert_eq!(
				mesh.vertex_components
					.iter()
					.find(|c| c.semantic == VertexSemantics::UV)
					.unwrap()
					.format,
				"vec2f16"
			);
		}
	}

	#[r#async::test]
	async fn manifest_precision_overrides_uv_and_normal_formats() {
		let bead = r#"{
			height_map: "hills.png",
			material: "ground.bema",
			tile_size: 4,
			precision: { position_step: 0.004, normals: "compact", uvs: "full" },
		}"#;
		let resources = MemoryStorageBackend::new();
		let asset_manager = asset_manager(sources(bead), resources);

		asset_manager.bake("hills.terrain.bead").await.expect("the terrain must bake");

		let mesh: MeshModel = crate::from_slice(
			&asset_manager
				.memory_storage()
				.get_resource(ResourceId::new("hills.terrain.bead#nodes/0/0/0"))
				.unwrap()
				.resource,
		)
		.unwrap();
		assert_eq!(
			mesh.vertex_components
				.iter()
				.find(|c| c.semantic == VertexSemantics::UV)
				.unwrap()
				.format,
			"vec2f"
		);
		assert_eq!(
			mesh.vertex_components
				.iter()
				.find(|c| c.semantic == VertexSemantics::Normal)
				.unwrap()
				.format,
			"vec2u16"
		);
	}

	#[r#async::test]
	async fn a_node_request_bakes_only_that_node() {
		let resources = MemoryStorageBackend::new();
		let asset_manager = asset_manager(sources(TERRAIN), resources);

		asset_manager
			.bake("hills.terrain.bead#nodes/0/1/0")
			.await
			.expect("the node must bake");

		assert_eq!(
			stored_meshes(asset_manager.memory_storage()),
			["hills.terrain.bead#nodes/0/1/0"]
		);
		assert!(
			asset_manager
				.memory_storage()
				.get_resource(ResourceId::new("hills.terrain.bead"))
				.is_none()
		);
	}

	#[r#async::test]
	async fn fragments_that_name_no_node_fail() {
		for fragment in ["nodes/0/2/0", "nodes/2/0/0", "nodes/0/0", "nodes/0/0/0/0", "image"] {
			let resources = MemoryStorageBackend::new();
			let asset_manager = asset_manager(sources(TERRAIN), resources);

			let result = asset_manager.bake(&format!("hills.terrain.bead#{fragment}")).await;

			assert!(result.is_err(), "`{fragment}` must fail");
			assert!(stored_meshes(asset_manager.memory_storage()).is_empty());
		}
	}

	#[r#async::test]
	async fn fields_outside_their_range_fail_the_bake() {
		let fields = [
			"spacing: 0",
			"heights: [5, 5]",
			"tile_size: 48",
			"tile_size: 256",
			"tile_size: 2",
			"levels: 3",
			"precision: { position_step: 0 }",
		];
		for field in fields {
			let bead = format!(r#"{{ height_map: "hills.png", material: "ground.bema", {field} }}"#);
			let asset_manager = asset_manager(sources(&bead), MemoryStorageBackend::new());

			assert!(asset_manager.bake("hills.terrain.bead").await.is_err(), "`{field}` must fail");
		}
	}

	#[test]
	fn node_fragments_name_a_level_column_and_row() {
		assert_eq!(
			super::parse_node_fragment("nodes/3/14/15"),
			Some(TerrainNodeKey {
				level: 3,
				column: 14,
				row: 15
			})
		);
		assert_eq!(super::parse_node_fragment("nodes/3/14/-1"), None);
	}
}

const ASSET_DOCS_PATH: &str = "reference/assets/terrain#terrain-assets";
const HEIGHT_MAP_DOCS_PATH: &str = "reference/assets/terrain#height-maps";
const NODE_TREE_DOCS_PATH: &str = "reference/assets/terrain#node-tree";
const RESOURCES_DOCS_PATH: &str = "reference/assets/terrain#resources";
