//! Visibility GPU geometry storage: parallel vertex/meshlet/LOD/skinning streams and optional flat RT triangles.
//! [`PreparedMesh`] prepares off-thread, [`GeometryBuffers::append_mesh`] allocates [`MeshRanges`], and [`RetiredRanges`] recycles them after in-flight frames finish.

#![expect(
	clippy::disallowed_types,
	reason = "Not given one owner yet; see \"Give the remaining shared state one owner\" in todo.md"
)]

pub(super) mod frustum;
pub(super) mod lod;
pub(super) mod mesh_dispatch;
pub(super) mod mesh_uses;
mod prepare;
/// The impostor bake lays out its work header as the renderer does.
pub(crate) use mesh_dispatch::{CHUNK_BITS, MAX_WORK_ITEMS_PER_INSTANCE, WORK_RANGES};
pub(crate) mod acceleration_structures;
pub(super) mod displacement;
pub(super) mod instance_rebuild;
pub(super) mod renderables;
pub(super) mod residency;
pub(super) mod skinning;
pub(super) mod terrain;

use std::{
	ops::Range,
	sync::{Arc, Mutex},
};

use ghi::context::ContextCreate as _;
use lod::ResidentLods;
use resource_management::resources::geometry::skeleton::SkinBinding;
use smallvec::SmallVec;
use utils::RangeAllocator;

pub(crate) use self::prepare::{GENERATED_MESH_MATERIAL, PreparedLevels, PreparedMesh, PreparedSurface};
use super::layout::{
	MAX_ADDRESSABLE_LEVELS, MAX_INSTANCE_MESHLETS, NO_COARSER_LEVEL, RuntimeVertexLightmapUv, RuntimeVertexNormal,
	RuntimeVertexUv, ShaderMeshletData, ShaderMeshletVertex, ShaderPrimitiveLod, VERTEX_LIGHTMAP_UV_BUFFER_STRIDE,
	VERTEX_NORMAL_BUFFER_STRIDE, VERTEX_UV_BUFFER_STRIDE,
};
use crate::rendering::resources::loading::{BufferRegion, Loader};

/// Byte strides of the compact bind-pose streams consumed by GPU skinning.
pub(crate) const SKINNING_POSITION_STRIDE: usize = std::mem::size_of::<[u32; 2]>();
pub(crate) const SKINNING_NORMAL_STRIDE: usize = std::mem::size_of::<RuntimeVertexNormal>();
pub(crate) const SKINNING_JOINTS_STRIDE: usize = std::mem::size_of::<[u16; 4]>();
pub(crate) const SKINNING_WEIGHTS_STRIDE: usize = std::mem::size_of::<u32>();

/// Scene-wide element capacities for shared geometry buffers (`super::GEOMETRY_CAPACITY_PARAMETER_PREFIX`).
/// Base coarsest LODs reject on overflow; finer LODs stream in and evict as needed.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct GeometryCapacity {
	/// Vertices across every resident mesh. Each vertex stores a position, a normal, and a UV.
	pub vertices: u32,
	/// Deformed vertex prefix `[0..deformed_vertices)` paired with `previous_vertex_deltas` (may be 0 if no skinning/displacement).
	pub deformed_vertices: u32,
	/// Meshlet-local vertex indices across every mesh. Each meshlet stores one per vertex it references.
	pub vertex_indices: u32,
	pub triangles: u32,
	pub meshlets: u32,
	/// Resident detail levels across every mesh: one per level of a primitive whose geometry is in the buffers.
	pub levels: u32,
	/// Bind-pose vertices of meshes that use GPU skinning.
	pub skinning_vertices: u32,
	/// Enables 12-byte meshlet-local packed vertices for contiguous shading/mesh reads (deformed/RT paths still use indexed streams).
	pub meshlet_vertices: bool,
}

impl Default for GeometryCapacity {
	fn default() -> Self {
		Self {
			vertices: 65536 * 4,
			deformed_vertices: 65536 * 4,
			// Twice the vertices, so a scene's detail levels fit beside the full detail that fills the vertex budget.
			vertex_indices: 65536 * 8,
			triangles: 65536 * 8,
			meshlets: 1024 * 8,
			// Half the meshlets, since most levels hold several.
			levels: 1024 * 4,
			skinning_vertices: 65536 * 4,
			meshlet_vertices: true,
		}
	}
}

impl GeometryCapacity {
	/// Checks that every stream can be allocated and that the visibility buffer can address every meshlet.
	pub(crate) fn validate(&self) -> Result<(), String> {
		let streams = [
			("vertex", self.vertices),
			("vertex index", self.vertex_indices),
			("triangle", self.triangles),
			("meshlet", self.meshlets),
			("level", self.levels),
			("skinning vertex", self.skinning_vertices),
		];
		if let Some((stream, _)) = streams.iter().find(|(_, capacity)| *capacity == 0) {
			return Err(format!(
				"Geometry capacity was not set. The most likely cause is that the {stream} capacity is zero; every geometry buffer needs at least one element."
			));
		}
		if self.vertices.checked_add(self.deformed_vertices).is_none() {
			return Err(format!(
				"Geometry capacity was not set. The most likely cause is that {} vertices plus {} deformed vertices exceed u32::MAX.",
				self.vertices, self.deformed_vertices
			));
		}
		if self.levels as usize > MAX_ADDRESSABLE_LEVELS {
			return Err(format!(
				"Geometry capacity was not set. The most likely cause is that {} levels exceed the {MAX_ADDRESSABLE_LEVELS} an instance record can address.",
				self.levels
			));
		}
		Ok(())
	}
}

/// Per-stream element counts for a mesh so the loader can reserve space before placement.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub(crate) struct GeometryCounts {
	pub(crate) vertices: u32,
	pub(crate) vertex_indices: u32,
	pub(crate) meshlet_triangles: u32,
	pub(crate) meshlets: u32,
	pub(crate) levels: u32,
	pub(crate) skinning_vertices: u32,
	/// Full-detail triangles of the primitives rays can hit; see [`GeometryHandles::flat_triangle_indices`].
	pub(crate) flat_triangles: u32,
}

/// Owned stream ranges for a resident mesh; returned by [`GeometryRanges::take`] and freed via [`RetiredRanges::retire`].
#[derive(Clone, Debug, Default, PartialEq, Eq)]
pub(crate) struct MeshRanges {
	pub(crate) vertices: Range<u32>,
	/// Meshlet-local vertex indices.
	pub(crate) vertex_indices: Range<u32>,
	pub(crate) meshlet_triangles: Range<u32>,
	pub(crate) meshlets: Range<u32>,
	/// Detail level records.
	pub(crate) levels: Range<u32>,
	/// Bind-pose vertices in the compact skinning buffers.
	pub(crate) skinning_vertices: Range<u32>,
	/// Full-detail triangles in [`GeometryHandles::flat_triangle_indices`].
	pub(crate) flat_triangles: Range<u32>,
}

/// Free-range allocators for every geometry stream, shared via [`GeometryHandles::ranges`] between loader and render thread.
pub(crate) struct GeometryRanges {
	/// Offset where static mesh vertices begin, right after the deformed vertex prefix `[0..deformed_vertex_capacity)`.
	deformed_vertex_capacity: u32,
	deformed_vertices: RangeAllocator,
	vertices: RangeAllocator,
	vertex_indices: RangeAllocator,
	meshlet_triangles: RangeAllocator,
	meshlets: RangeAllocator,
	levels: RangeAllocator,
	skinning_vertices: RangeAllocator,
	flat_triangles: RangeAllocator,
}

impl GeometryRanges {
	/// Reserves `length` contiguous deformed vertices from `[0..deformed_vertex_capacity)`, or `None` if full.
	pub(crate) fn take_deformed_vertices(&mut self, length: u32) -> Option<Range<u32>> {
		self.deformed_vertices
			.take(length as usize, 1)
			.map(|range| range.start as u32..range.end as u32)
	}

	/// Starts with every stream of `capacity` free.
	pub(crate) fn new(capacity: GeometryCapacity) -> Self {
		let stream = |length: u32| RangeAllocator::new(length as usize, 1);
		Self {
			deformed_vertex_capacity: capacity.deformed_vertices,
			deformed_vertices: stream(capacity.deformed_vertices),
			vertices: stream(capacity.vertices),
			vertex_indices: stream(capacity.vertex_indices),
			meshlet_triangles: stream(capacity.triangles),
			meshlets: stream(capacity.meshlets),
			levels: stream(capacity.levels),
			skinning_vertices: stream(capacity.skinning_vertices),
			// A primitive's full detail is one of its levels, so the triangle capacity bounds the flat lists too.
			flat_triangles: stream(capacity.triangles),
		}
	}

	/// Atomically reserves all streams for `counts`, or returns the first full stream name without allocating.
	pub(crate) fn take(&mut self, counts: &GeometryCounts) -> Result<MeshRanges, &'static str> {
		let streams = [
			(&self.vertices, counts.vertices, "vertex"),
			(&self.vertex_indices, counts.vertex_indices, "vertex index"),
			(&self.meshlet_triangles, counts.meshlet_triangles, "triangle"),
			(&self.meshlets, counts.meshlets, "meshlet"),
			(&self.levels, counts.levels, "level"),
			(&self.skinning_vertices, counts.skinning_vertices, "skinning vertex"),
			(&self.flat_triangles, counts.flat_triangles, "flat triangle"),
		];
		// An empty request always succeeds, even in a full stream.
		if let Some((_, _, element)) = streams
			.iter()
			.find(|(allocator, length, _)| *length > 0 && !allocator.fits(*length as usize, 1))
		{
			return Err(element);
		}
		let take = |allocator: &mut RangeAllocator, length: u32| {
			let range = allocator
				.take(length as usize, 1)
				.expect("A checked geometry range could not be taken. The most likely cause is a bug in RangeAllocator::fits; make it agree with RangeAllocator::take.");
			range.start as u32..range.end as u32
		};
		let base = self.deformed_vertex_capacity;
		let static_vertices = take(&mut self.vertices, counts.vertices);
		let vertices = if static_vertices.is_empty() {
			0..0
		} else {
			static_vertices.start + base..static_vertices.end + base
		};
		Ok(MeshRanges {
			vertices,
			vertex_indices: take(&mut self.vertex_indices, counts.vertex_indices),
			meshlet_triangles: take(&mut self.meshlet_triangles, counts.meshlet_triangles),
			meshlets: take(&mut self.meshlets, counts.meshlets),
			levels: take(&mut self.levels, counts.levels),
			skinning_vertices: take(&mut self.skinning_vertices, counts.skinning_vertices),
			flat_triangles: take(&mut self.flat_triangles, counts.flat_triangles),
		})
	}

	/// Frees every stream range of a mesh no frame reads any more. [`RetiredRanges`] calls it after the frame fence.
	pub(crate) fn give_back(&mut self, ranges: MeshRanges) {
		let give_back = |allocator: &mut RangeAllocator, range: Range<u32>| {
			allocator.give_back(range.start as usize..range.end as usize);
		};
		if !ranges.vertices.is_empty() {
			let base = self.deformed_vertex_capacity;
			give_back(&mut self.vertices, ranges.vertices.start - base..ranges.vertices.end - base);
		}
		give_back(&mut self.vertex_indices, ranges.vertex_indices);
		give_back(&mut self.meshlet_triangles, ranges.meshlet_triangles);
		give_back(&mut self.meshlets, ranges.meshlets);
		give_back(&mut self.levels, ranges.levels);
		give_back(&mut self.skinning_vertices, ranges.skinning_vertices);
		give_back(&mut self.flat_triangles, ranges.flat_triangles);
	}

	/// Frees the deformed vertex range of an instance that left the scene.
	pub(crate) fn give_back_deformed_vertices(&mut self, range: Range<u32>) {
		self.deformed_vertices.give_back(range.start as usize..range.end as usize);
	}
}

/// Allocates `length` deformed vertices from `ranges`, logging a capacity error for `element` if full.
pub(crate) fn allocate_deformed_vertices(ranges: &Mutex<GeometryRanges>, length: u32, element: &str) -> Option<Range<u32>> {
	let range = ranges
		.lock()
		.unwrap_or_else(|error| error.into_inner())
		.take_deformed_vertices(length);
	if range.is_none() {
		log::error!(
			"Visibility deformed vertex buffer capacity exceeded. The most likely cause is that the active skinned and displaced instances need more vertices than the deformed vertex capacity holds, with {length} more for {element}; raise it with render.geometry.deformed-vertex-capacity."
		);
	}
	range
}

/// Defers returning released [`MeshRanges`] until in-flight frames complete so uploads never overwrite live draws.
#[derive(Default)]
pub(crate) struct RetiredRanges {
	/// Each mesh's ranges with the first frame that no longer reads them, in retirement order.
	retired: Vec<(u64, MeshRanges)>,
}

impl RetiredRanges {
	/// Holds `ranges` until every frame before `first_unread_frame` finished on the GPU.
	pub(crate) fn retire(&mut self, ranges: MeshRanges, first_unread_frame: u64) {
		self.retired.push((first_unread_frame, ranges));
	}

	/// Returns ranges retired at least `ghi::MAX_FRAMES_IN_FLIGHT` frames before `frame_index`.
	pub(crate) fn give_back_completed(&mut self, frame_index: u64, ranges: &Mutex<GeometryRanges>) {
		if self.retired.is_empty() {
			return;
		}
		let mut ranges = ranges.lock().unwrap_or_else(|error| error.into_inner());
		self.retired.retain(|(first_unread_frame, retired)| {
			let completed = first_unread_frame + ghi::MAX_FRAMES_IN_FLIGHT as u64 <= frame_index;
			if completed {
				ranges.give_back(retired.clone());
			}
			!completed
		});
	}
}

/// The `MeshData` struct locates one resident mesh in the visibility geometry buffers.
#[derive(Debug, Clone)]
pub(crate) struct MeshData {
	pub(crate) primitives: Vec<ResidentPrimitive>,
	/// Number of global pose matrices expected from a renderable using this mesh.
	pub(crate) skeleton_node_count: u32,
	/// Mesh-owned skin bindings indexed by primitives; instances read them through the resident mesh.
	pub(crate) skins: Box<[SkinBinding]>,
	/// The elements of every stream the mesh owns. Primitive offsets are relative to each range's start.
	pub(crate) ranges: MeshRanges,
}

/// Independently allocated finer-LOD block for one primitive; overlay [`Self::lods`] on base levels and retire [`Self::ranges`] when unused.
#[derive(Debug, Clone)]
pub(crate) struct PrimitiveBlock {
	pub(crate) ranges: MeshRanges,
	/// The primitive's level table, with the levels this block holds resident and naming buffer elements.
	pub(crate) lods: ResidentLods,
}

/// One primitive's finer-LOD load request and output [`Self::block`], reused round-trip to avoid extra allocations.
#[derive(Debug, Clone)]
pub(crate) struct LodLoad {
	/// The primitive's index in its mesh.
	pub(crate) primitive: u32,
	/// The finest level to load. The load holds the primitive's levels from it down to, but not including, its coarsest.
	pub(crate) finest: u8,
	/// Base-block coarsest [`ShaderPrimitiveLod`] record that the coarsest loaded level chains to.
	pub(crate) coarsest: u32,
	/// Where the levels landed: `None` until the load places them, and after it when the geometry buffers had no room.
	pub(crate) block: Option<PrimitiveBlock>,
}

/// The `ResidentPrimitive` struct locates one primitive's geometry, material slot, and optional skin inside its mesh.
#[derive(Debug, Clone, Default)]
pub(crate) struct ResidentPrimitive {
	pub(crate) material_index: u32,
	/// Resident LOD table (buffer-relative once placed).
	pub(crate) lods: ResidentLods,
	/// Object-space full-detail bounding sphere `[cx, cy, cz, r]` used for LOD distance selection.
	pub(crate) bounding_sphere: [f32; 4],
	/// Object-space AABB minimum and maximum enclosing the primitive's resident geometry.
	pub(crate) bounds_min: [f32; 3],
	pub(crate) bounds_max: [f32; 3],
	/// The primitive's first vertex, relative to the owning mesh's.
	pub(crate) vertex_offset: u32,
	/// The primitive's vertices this mesh holds: a prefix of its baked vertices, enough for its resident levels.
	pub(crate) vertex_count: u32,
	/// Mesh-relative flat triangle range in [`GeometryHandles::flat_triangle_indices`] (0 if unflattened or skinned).
	pub(crate) flat_triangle_offset: u32,
	pub(crate) flat_triangle_count: u32,
	/// First vertex in the compact bind-pose skinning buffers, once resident.
	pub(crate) skinning_source_vertex_offset: Option<u32>,
	pub(crate) skinning_vertex_count: u32,
	/// Bind-pose object-space AABB minimum and extent for decoding quantized skinning rest positions.
	pub(crate) skinning_bounds_min: [f32; 3],
	pub(crate) skinning_bounds_extent: [f32; 3],
	/// The primitive's skin binding, as an index into its mesh's [`MeshData::skins`].
	pub(crate) skin: Option<u32>,
}

/// Stable GPU buffer handles for visibility geometry streams, cloned on the render thread and shared with the loader via [`Self::ranges`].
#[derive(Clone)]
pub(crate) struct GeometryHandles {
	/// The element count of every stream below.
	pub(crate) capacity: GeometryCapacity,
	pub(crate) vertex_positions: ghi::BufferHandle<[[f32; 3]]>,
	/// GPU-written `previous - current` object-space delta (`vec3f16`) for deformed vertices `[0..deformed_vertices)`, used for motion vectors.
	pub(crate) previous_vertex_deltas: ghi::BufferHandle<[ghi::pod::Vec3f16]>,
	/// Octahedrally encoded normals, two UNORM16 components each.
	pub(crate) vertex_normals: ghi::BufferHandle<[RuntimeVertexNormal]>,
	pub(crate) vertex_uvs: ghi::BufferHandle<[RuntimeVertexUv]>,
	/// UNORM16 lightmap UVs, zero for vertices of primitives without them.
	pub(crate) vertex_lightmap_uvs: ghi::BufferHandle<[RuntimeVertexLightmapUv]>,
	/// Meshlet-local indices into the vertex buffers.
	pub(crate) vertex_indices: ghi::BufferHandle<[u16]>,
	/// Packed meshlet-local vertices aligned with `vertex_indices` (1-element dummy if [`GeometryCapacity::meshlet_vertices`] is off).
	pub(crate) meshlet_vertices: ghi::BufferHandle<[ShaderMeshletVertex]>,
	/// Triangles as indices into `vertex_indices`.
	pub(crate) meshlet_triangles: ghi::BufferHandle<[[u8; 3]]>,
	pub(crate) meshlets: ghi::BufferHandle<[ShaderMeshletData]>,
	/// One record per resident detail level, which instances name.
	pub(crate) primitive_lods: ghi::BufferHandle<[ShaderPrimitiveLod]>,
	/// Primitive-relative flat triangles for RT acceleration structures and hit shaders (present only when tracing rays).
	pub(crate) flat_triangle_indices: Option<ghi::BufferHandle<[[u16; 3]]>>,
	/// Bind-pose attributes packed only for primitives that participate in GPU skinning.
	pub(crate) skinning_rest_positions: ghi::BufferHandle<[[u32; 2]]>,
	pub(crate) skinning_rest_normals: ghi::BufferHandle<[RuntimeVertexNormal]>,
	pub(crate) skinning_joints: ghi::BufferHandle<[[u16; 4]]>,
	pub(crate) skinning_weights: ghi::BufferHandle<[u32]>,
	/// Shared free-range allocator for mesh uploads and render-thread deformed vertex allocations.
	pub(crate) ranges: Arc<Mutex<GeometryRanges>>,
}

/// Loader-side wrapper over imported [`GeometryHandles`] for placing resident meshes into free stream ranges.
#[derive(Clone)]
pub(crate) struct GeometryBuffers {
	handles: GeometryHandles,
}

impl GeometryHandles {
	/// Allocates all geometry buffers for validated `capacity` (plus flat triangles when `ray_tracing` is enabled).
	pub(crate) fn new(context: &mut ghi::implementation::Context, capacity: GeometryCapacity, ray_tracing: bool) -> Self {
		debug_assert!(capacity.validate().is_ok());
		let geometry = ghi::Uses::Vertex | ghi::Uses::AccelerationStructureBuild | ghi::Uses::Storage;
		let indices = ghi::Uses::Index | ghi::Uses::AccelerationStructureBuild | ghi::Uses::Storage;
		let storage = ghi::Uses::Storage;
		let build = |name, uses, length: u32| {
			ghi::resources::buffer::Builder::new(uses)
				.name(name)
				.length(length as usize)
				.host_access(ghi::HostAccess::Write)
		};
		let GeometryCapacity {
			vertices,
			deformed_vertices,
			vertex_indices,
			triangles,
			meshlets,
			levels,
			skinning_vertices: skinning,
			meshlet_vertices,
		} = capacity;
		let total_vertices = vertices + deformed_vertices;
		Self {
			capacity,
			vertex_positions: context.build_buffer(build("Visibility Vertex Positions Buffer", geometry, total_vertices)),
			previous_vertex_deltas: context.build_buffer(
				ghi::resources::buffer::Builder::new(storage)
					.name("Visibility Previous Vertex Deltas Buffer")
					.length(deformed_vertices.max(1) as usize),
			),
			vertex_normals: context.build_buffer(build("Visibility Vertex Normals Buffer", geometry, total_vertices)),
			// Skinned and displaced meshes copy their rest UVs to their deformed ranges within this buffer.
			vertex_uvs: context.build_buffer(build(
				"Visibility Vertex UV Buffer",
				geometry | ghi::Uses::TransferSource,
				total_vertices,
			)),
			vertex_lightmap_uvs: context.build_buffer(build("Visibility Vertex Lightmap UV Buffer", geometry, total_vertices)),
			vertex_indices: context.build_buffer(build("Visibility Index Buffer", indices, vertex_indices)),
			meshlet_vertices: context.build_buffer(build(
				"Visibility Meshlet Vertices Buffer",
				storage,
				if meshlet_vertices { vertex_indices } else { 1 },
			)),
			meshlet_triangles: context.build_buffer(build("Visibility Meshlet Triangles Buffer", indices, triangles)),
			meshlets: context.build_buffer(build("Visibility Meshlets Data", storage, meshlets)),
			primitive_lods: context.build_buffer(build("Visibility Mesh Levels", storage, levels)),
			flat_triangle_indices: ray_tracing
				.then(|| context.build_buffer(build("Visibility Flat Triangle Indices", indices, triangles))),
			skinning_rest_positions: context.build_buffer(build("Visibility Skinning Rest Positions", storage, skinning)),
			skinning_rest_normals: context.build_buffer(build("Visibility Skinning Rest Normals", storage, skinning)),
			skinning_joints: context.build_buffer(build("Visibility Skinning Joints", storage, skinning)),
			skinning_weights: context.build_buffer(build("Visibility Skinning Weights", storage, skinning)),
			ranges: Arc::new(Mutex::new(GeometryRanges::new(capacity))),
		}
	}
}

impl GeometryBuffers {
	/// Imports every stream `handles` names from the render context into the loader.
	pub(crate) fn import(handles: &GeometryHandles, render: &mut ghi::implementation::Context, loader: &mut Loader) -> Self {
		fn import<T: ?Sized>(
			render: &mut ghi::implementation::Context,
			loader: &mut Loader,
			buffer: ghi::BufferHandle<T>,
		) -> ghi::BufferHandle<T> {
			loader.import_buffer(render.share_buffer(buffer))
		}
		Self {
			handles: GeometryHandles {
				capacity: handles.capacity,
				vertex_positions: import(render, loader, handles.vertex_positions),
				previous_vertex_deltas: import(render, loader, handles.previous_vertex_deltas),
				vertex_normals: import(render, loader, handles.vertex_normals),
				vertex_uvs: import(render, loader, handles.vertex_uvs),
				vertex_lightmap_uvs: import(render, loader, handles.vertex_lightmap_uvs),
				vertex_indices: import(render, loader, handles.vertex_indices),
				meshlet_vertices: import(render, loader, handles.meshlet_vertices),
				meshlet_triangles: import(render, loader, handles.meshlet_triangles),
				meshlets: import(render, loader, handles.meshlets),
				primitive_lods: import(render, loader, handles.primitive_lods),
				flat_triangle_indices: handles.flat_triangle_indices.map(|buffer| import(render, loader, buffer)),
				skinning_rest_positions: import(render, loader, handles.skinning_rest_positions),
				skinning_rest_normals: import(render, loader, handles.skinning_rest_normals),
				skinning_joints: import(render, loader, handles.skinning_joints),
				skinning_weights: import(render, loader, handles.skinning_weights),
				ranges: handles.ranges.clone(),
			},
		}
	}

	/// Atomically places a prepared mesh into free ranges, returning [`MeshData`] and upload copies (or `Err(Some(stream))` if full, `Err(None)` if unaddressable).
	pub(crate) fn append_mesh(
		&mut self,
		prepared: &mut PreparedMesh,
		material_indices: &[u32],
	) -> Result<(MeshData, SmallVec<[BufferRegion; 16]>), Option<&'static str>> {
		// Task shaders index meshlets relative to a level's first meshlet, so the cap applies per level.
		let levels = prepared
			.primitives
			.iter()
			.flat_map(|prepared| prepared.primitive.lods.levels());
		if let Some(level) = levels
			.into_iter()
			.find(|level| level.meshlet_count as usize > MAX_INSTANCE_MESHLETS)
		{
			log::error!(
				"Visibility mesh upload was rejected. The most likely cause is that a primitive has {} meshlets, more than the {MAX_INSTANCE_MESHLETS} one instance can address; split the primitive.",
				level.meshlet_count
			);
			return Err(None);
		}
		let ranges = self
			.handles
			.ranges
			.lock()
			.unwrap_or_else(|error| error.into_inner())
			.take(&prepared.counts)
			.map_err(Some)?;
		let counts = &prepared.counts;
		let elements = MeshRanges {
			vertices: 0..counts.vertices,
			vertex_indices: 0..counts.vertex_indices,
			meshlet_triangles: 0..counts.meshlet_triangles,
			meshlets: 0..counts.meshlets,
			levels: 0..counts.levels,
			..MeshRanges::default()
		};
		// A whole mesh holds one level of each primitive, which links to nothing.
		prepared.place_records(&elements, &ranges, NO_COARSER_LEVEL);
		let base_vertex = ranges.vertices.start;
		let streams = &prepared.streams;
		let copy =
			|source: &std::ops::Range<usize>, destination: ghi::BaseBufferHandle, destination_offset: usize| BufferRegion {
				offset: source.start,
				destination,
				destination_offset,
				size: source.len(),
			};
		let mut copies = SmallVec::<[BufferRegion; 16]>::from_iter([
			copy(
				&streams.positions,
				self.handles.vertex_positions.into(),
				base_vertex as usize * 12,
			),
			copy(
				&streams.normals,
				self.handles.vertex_normals.into(),
				base_vertex as usize * VERTEX_NORMAL_BUFFER_STRIDE as usize,
			),
			copy(
				&streams.uvs,
				self.handles.vertex_uvs.into(),
				base_vertex as usize * VERTEX_UV_BUFFER_STRIDE as usize,
			),
			copy(
				&streams.lightmap_uvs,
				self.handles.vertex_lightmap_uvs.into(),
				base_vertex as usize * VERTEX_LIGHTMAP_UV_BUFFER_STRIDE as usize,
			),
			copy(
				&streams.vertex_indices,
				self.handles.vertex_indices.into(),
				ranges.vertex_indices.start as usize * 2,
			),
			copy(
				&streams.meshlet_vertices,
				self.handles.meshlet_vertices.into(),
				ranges.vertex_indices.start as usize * std::mem::size_of::<ShaderMeshletVertex>(),
			),
			copy(
				&streams.meshlet_triangles,
				self.handles.meshlet_triangles.into(),
				ranges.meshlet_triangles.start as usize * 3,
			),
			copy(
				&streams.meshlets,
				self.handles.meshlets.into(),
				ranges.meshlets.start as usize * std::mem::size_of::<ShaderMeshletData>(),
			),
			copy(
				&streams.levels,
				self.handles.primitive_lods.into(),
				ranges.levels.start as usize * std::mem::size_of::<ShaderPrimitiveLod>(),
			),
		]);
		if let (Some(source), Some(destination)) = (&streams.flat_triangles, self.handles.flat_triangle_indices) {
			copies.push(copy(
				source,
				destination.into(),
				ranges.flat_triangles.start as usize * std::mem::size_of::<[u16; 3]>(),
			));
		}

		let primitives = prepared
			.primitives
			.iter()
			.zip(material_indices)
			.map(|(prepared, material_index)| {
				let mut primitive = prepared.primitive.clone();
				primitive.material_index = *material_index;
				// The prepared levels count from the start of the prepared records; the mesh starts at its ranges.
				for level in primitive.lods.resident_levels_mut() {
					level.level += ranges.levels.start;
					level.vertex_base += ranges.vertices.start;
				}
				if let (Some(skinning), Some(relative_offset)) =
					(&prepared.skinning, primitive.skinning_source_vertex_offset.as_mut())
				{
					let destination_vertex = (ranges.skinning_vertices.start + *relative_offset) as usize;
					*relative_offset += ranges.skinning_vertices.start;
					copies.extend([
						copy(
							&skinning.positions,
							self.handles.skinning_rest_positions.into(),
							destination_vertex * SKINNING_POSITION_STRIDE,
						),
						copy(
							&skinning.normals,
							self.handles.skinning_rest_normals.into(),
							destination_vertex * SKINNING_NORMAL_STRIDE,
						),
						copy(
							&skinning.joints,
							self.handles.skinning_joints.into(),
							destination_vertex * SKINNING_JOINTS_STRIDE,
						),
						copy(
							&skinning.weights,
							self.handles.skinning_weights.into(),
							destination_vertex * SKINNING_WEIGHTS_STRIDE,
						),
					]);
				}
				primitive
			})
			.collect();

		let mesh = MeshData {
			primitives,
			skeleton_node_count: prepared.skeleton_node_count,
			skins: std::mem::take(&mut prepared.skins),
			ranges,
		};
		Ok((mesh, copies))
	}

	/// Places each primitive's finer LODs in independent ranges (skipping ones that don't fit) and returns upload copies.
	pub(crate) fn append_primitives(
		&mut self,
		prepared: &mut PreparedMesh,
		primitives: &mut [LodLoad],
	) -> Result<SmallVec<[BufferRegion; 16]>, u32> {
		let unaddressable = prepared
			.primitives
			.iter()
			.flat_map(|prepared| prepared.primitive.lods.resident_levels())
			.find(|level| level.meshlet_count as usize > MAX_INSTANCE_MESHLETS);
		if let Some(level) = unaddressable {
			return Err(level.meshlet_count);
		}
		let handles = &self.handles;
		// Eight stream copies per primitive, reserved at once.
		let mut copies = SmallVec::with_capacity(primitives.len() * 8);
		let mut ranges = handles.ranges.lock().unwrap_or_else(|error| error.into_inner());
		for levels in primitives.iter_mut() {
			let elements = prepared.primitives[levels.primitive as usize].elements.clone();
			if elements.meshlets.is_empty() {
				continue;
			}
			let length = |range: &Range<u32>| range.end - range.start;
			let counts = GeometryCounts {
				vertices: length(&elements.vertices),
				vertex_indices: length(&elements.vertex_indices),
				meshlet_triangles: length(&elements.meshlet_triangles),
				meshlets: length(&elements.meshlets),
				levels: length(&elements.levels),
				..GeometryCounts::default()
			};
			let block = match ranges.take(&counts) {
				Ok(block) => block,
				// The levels stay unplaced, so the renderer frees other primitives' levels and asks again.
				Err(_) => continue,
			};
			prepared.place_records(&elements, &block, levels.coarsest);
			let (streams, elements) = (&prepared.streams, &elements);
			// Copies this primitive's `elements` of a prepared stream, of `stride` bytes each, to `destination`.
			let copy = |source: &Range<usize>,
			            elements: &Range<u32>,
			            stride: usize,
			            destination: ghi::BaseBufferHandle,
			            first: u32| {
				BufferRegion {
					offset: source.start + elements.start as usize * stride,
					destination,
					destination_offset: first as usize * stride,
					size: (elements.end - elements.start) as usize * stride,
				}
			};
			copies.extend([
				copy(
					&streams.positions,
					&elements.vertices,
					12,
					handles.vertex_positions.into(),
					block.vertices.start,
				),
				copy(
					&streams.normals,
					&elements.vertices,
					VERTEX_NORMAL_BUFFER_STRIDE as usize,
					handles.vertex_normals.into(),
					block.vertices.start,
				),
				copy(
					&streams.uvs,
					&elements.vertices,
					VERTEX_UV_BUFFER_STRIDE as usize,
					handles.vertex_uvs.into(),
					block.vertices.start,
				),
				copy(
					&streams.lightmap_uvs,
					&elements.vertices,
					VERTEX_LIGHTMAP_UV_BUFFER_STRIDE as usize,
					handles.vertex_lightmap_uvs.into(),
					block.vertices.start,
				),
				copy(
					&streams.vertex_indices,
					&elements.vertex_indices,
					2,
					handles.vertex_indices.into(),
					block.vertex_indices.start,
				),
				copy(
					&streams.meshlet_vertices,
					&elements.vertex_indices,
					// An empty stream copies nothing, whatever the primitive's elements.
					if streams.meshlet_vertices.is_empty() {
						0
					} else {
						std::mem::size_of::<ShaderMeshletVertex>()
					},
					handles.meshlet_vertices.into(),
					block.vertex_indices.start,
				),
				copy(
					&streams.meshlet_triangles,
					&elements.meshlet_triangles,
					3,
					handles.meshlet_triangles.into(),
					block.meshlet_triangles.start,
				),
				copy(
					&streams.meshlets,
					&elements.meshlets,
					std::mem::size_of::<ShaderMeshletData>(),
					handles.meshlets.into(),
					block.meshlets.start,
				),
				copy(
					&streams.levels,
					&elements.levels,
					std::mem::size_of::<ShaderPrimitiveLod>(),
					handles.primitive_lods.into(),
					block.levels.start,
				),
			]);
			// The prepared levels count from the start of the prepared records; the block starts at its ranges.
			let mut lods = prepared.primitives[levels.primitive as usize].primitive.lods;
			for level in lods.resident_levels_mut() {
				level.level = block.levels.start + level.level - elements.levels.start;
				level.vertex_base = block.vertices.start + level.vertex_base - elements.vertices.start;
			}
			levels.block = Some(PrimitiveBlock { ranges: block, lods });
		}
		Ok(copies)
	}
}
