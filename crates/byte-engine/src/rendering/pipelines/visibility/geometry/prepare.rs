//! Worker-side conversion of mesh sources into the exact bytes the visibility geometry buffers store.
//!
//! Preparation loads or generates a mesh into one leased region of the upload arena and converts attributes into
//! the runtime formats (octahedral normals, half-float UVs, [`ShaderMeshletData`] and [`ShaderPrimitiveLod`] records). It
//! never assigns renderer slots or buffer offsets; that happens in [`GeometryBuffers::append_mesh`], which moves the
//! records to their place with [`PreparedMesh::place_records`].

#![expect(
	clippy::disallowed_types,
	reason = "Not given one owner yet; see \"Give the remaining shared state one owner\" in todo.md"
)]

use std::ops::Range;
use std::sync::Arc;

use resource_management::Reference;
use resource_management::resource::stream::StreamMut;
use resource_management::resources::ModelSpace;
use resource_management::resources::geometry::mesh::{MAX_PRIMITIVE_LODS, Mesh, Primitive};
use resource_management::resources::geometry::skeleton::SkinBinding;
use resource_management::resources::geometry::streams::{
	IndexDistances, MESHLET_RECORD_SIZE, MeshletRecord, OCTAHEDRAL_NORMAL_SIZE, POSITION_SIZE, decode_position,
	encode_octahedral_normal, visit_triangles,
};
use resource_management::types::{IndexStreamTypes, Stream, Streams, VertexSemantics};

use super::{
	GeometryCounts, LodLoad, MeshRanges, ResidentPrimitive, SKINNING_JOINTS_STRIDE, SKINNING_POSITION_STRIDE,
	SKINNING_WEIGHTS_STRIDE,
};
use crate::rendering::mesh::generator::{MeshGenerator, validate_triangle_indices};
use crate::rendering::pipelines::visibility::geometry::lod::{ResidentLod, ResidentLods};
use crate::rendering::pipelines::visibility::layout::{
	NO_COARSER_LEVEL, ShaderMeshletData, ShaderMeshletVertex, ShaderPrimitiveLod, TRIANGLE_COUNT, VERTEX_COUNT,
	VERTEX_LIGHTMAP_UV_BUFFER_STRIDE, VERTEX_NORMAL_BUFFER_STRIDE, VERTEX_UV_BUFFER_STRIDE, level_sphere_radius,
};
use crate::rendering::resources::loading::{StagingLease, UploadStagingArena};

const VERTEX_INDEX_STRIDE: usize = 2;
const F32_VEC3_STRIDE: usize = 12;
const F32_VEC4_STRIDE: usize = 16;
const F32_UV_STRIDE: usize = 8;
const F16_UV_STRIDE: usize = 4;
/// Upload arena alignment that satisfies every backend's buffer-copy requirement.
const STAGING_ALIGNMENT: usize = 256;
/// Material used by generated meshes that do not name their own.
pub(crate) const GENERATED_MESH_MATERIAL: &str = "white_solid.bema";

/// The `PreparedMesh` struct retains a mesh's converted geometry in its staging lease until the loader copied it.
pub(crate) struct PreparedMesh {
	pub(crate) staging: StagingLease,
	pub(super) streams: PreparedStreams,
	pub(crate) primitives: Vec<PreparedPrimitive>,
	pub(crate) counts: GeometryCounts,
	pub(crate) skeleton_node_count: u32,
	/// The mesh's skin bindings, which [`ResidentPrimitive::skin`] indexes. Empty unless a held primitive is skinned.
	pub(crate) skins: Box<[SkinBinding]>,
}

/// The `PreparedStreams` struct locates each runtime stream inside the staging lease.
pub(super) struct PreparedStreams {
	pub(super) positions: Range<usize>,
	pub(super) normals: Range<usize>,
	pub(super) uvs: Range<usize>,
	/// Zero for every vertex of a primitive without lightmap UVs.
	pub(super) lightmap_uvs: Range<usize>,
	pub(super) vertex_indices: Range<usize>,
	/// One [`ShaderMeshletVertex`] for each vertex index, or empty when the pipeline keeps no meshlet vertices.
	pub(super) meshlet_vertices: Range<usize>,
	pub(super) meshlet_triangles: Range<usize>,
	pub(super) meshlets: Range<usize>,
	/// One [`ShaderPrimitiveLod`] per held level of every primitive.
	pub(super) levels: Range<usize>,
	/// Present when the pipeline keeps flat triangle lists for ray tracing.
	pub(super) flat_triangles: Option<Range<usize>>,
	/// Packed bind-pose skinning positions (21/21/22-bit) and UNORM8x4 weights for skinned primitives.
	pub(super) skinning_positions: Range<usize>,
	pub(super) skinning_weights: Range<usize>,
}

/// The `PreparedPrimitive` struct is one primitive's record and where its elements lie in the prepared streams.
pub(crate) struct PreparedPrimitive {
	/// `material_index` and `skinning_source_vertex_offset` are finalized by [`GeometryBuffers::append_mesh`].
	pub(crate) primitive: ResidentPrimitive,
	/// The primitive's elements of each prepared stream, so it can be placed apart from the rest of the mesh. Its
	/// level bases count from the start of the prepared streams, like these ranges.
	pub(crate) elements: MeshRanges,
	pub(super) skinning: Option<SkinningCopy>,
}

/// The `SkinningCopy` struct locates one skinned primitive's bind-pose streams inside the staging lease.
pub(super) struct SkinningCopy {
	pub(super) positions: Range<usize>,
	pub(super) normals: Range<usize>,
	pub(super) joints: Range<usize>,
	pub(super) weights: Range<usize>,
}

/// Reserves one 4-byte aligned range in a staging layout.
fn take_range(cursor: &mut usize, size: usize) -> Range<usize> {
	let start = cursor.next_multiple_of(4);
	*cursor = start + size;
	start..*cursor
}

impl PreparedMesh {
	/// Builds transfer-ready geometry from a generated mesh, with its flat triangle list when `flat_triangles` is set.
	pub(crate) async fn generated(
		generator: &dyn MeshGenerator,
		upload_staging: Arc<UploadStagingArena>,
		flat_triangles: bool,
		meshlet_vertices: bool,
	) -> Option<Self> {
		let positions = generator.positions();
		let normals = generator.normals();
		let uvs = generator.uvs();
		if positions.len() != normals.len() || positions.len() != uvs.len() {
			log::error!(
				"Generated mesh attributes are inconsistent. The most likely cause is that the mesh generator returned mismatched vertex attribute counts."
			);
			return None;
		}
		let indices = generator.indices();
		if let Err(error) = validate_triangle_indices(&indices, positions.len()) {
			log::error!("{error}");
			return None;
		}
		// Validation proved every index fits in 16 bits.
		let indices = indices.iter().map(|&index| index as u16).collect::<Vec<_>>();
		let (vertex_indices, meshlet_triangles, meshlets, level) = build_generated_meshlets(&indices, &positions);

		let mut cursor = 0;
		let streams = PreparedStreams {
			positions: take_range(&mut cursor, positions.len() * 12),
			normals: take_range(&mut cursor, normals.len() * VERTEX_NORMAL_BUFFER_STRIDE as usize),
			uvs: take_range(&mut cursor, uvs.len() * VERTEX_UV_BUFFER_STRIDE as usize),
			lightmap_uvs: take_range(&mut cursor, uvs.len() * VERTEX_LIGHTMAP_UV_BUFFER_STRIDE as usize),
			vertex_indices: take_range(&mut cursor, vertex_indices.len() * VERTEX_INDEX_STRIDE),
			meshlet_vertices: take_meshlet_vertices(&mut cursor, vertex_indices.len(), meshlet_vertices),
			meshlet_triangles: take_range(&mut cursor, meshlet_triangles.len() * 3),
			meshlets: take_range(&mut cursor, meshlets.len() * std::mem::size_of::<ShaderMeshletData>()),
			levels: take_range(&mut cursor, std::mem::size_of::<ShaderPrimitiveLod>()),
			// A generated mesh is one primitive whose triangle list is already flat.
			flat_triangles: flat_triangles.then(|| take_range(&mut cursor, indices.len() * VERTEX_INDEX_STRIDE)),
			skinning_positions: cursor..cursor,
			skinning_weights: cursor..cursor,
		};
		let mut staging = allocate_staging(&upload_staging, cursor).await?;
		let backing = staging.bytes_mut();
		for (destination, &(x, y, z)) in backing[streams.positions.clone()]
			.as_chunks_mut::<12>()
			.0
			.iter_mut()
			.zip(positions.iter())
		{
			*destination = bytemuck::cast([x, y, z]);
		}
		for (destination, normal) in backing[streams.normals.clone()]
			.as_chunks_mut::<4>()
			.0
			.iter_mut()
			.zip(normals.iter())
		{
			write_unit_vector(destination, (*normal).into());
		}
		for (destination, (u, v)) in backing[streams.uvs.clone()].as_chunks_mut::<4>().0.iter_mut().zip(uvs.iter()) {
			write_f16_pair(destination, *u, *v);
		}
		let lightmap_uvs = generator
			.lightmap_uvs()
			.filter(|lightmap_uvs| lightmap_uvs.len() == uvs.len());
		let lightmap_destination = backing[streams.lightmap_uvs.clone()].as_chunks_mut::<4>().0;
		match lightmap_uvs {
			Some(lightmap_uvs) => {
				for (destination, &(u, v)) in lightmap_destination.iter_mut().zip(lightmap_uvs.iter()) {
					write_unorm16_pair(destination, u, v);
				}
			}
			None => lightmap_destination.as_flattened_mut().fill(0),
		}
		backing[streams.vertex_indices.clone()].copy_from_slice(bytemuck::cast_slice(&vertex_indices));
		backing[streams.meshlet_triangles.clone()].copy_from_slice(bytemuck::cast_slice(&meshlet_triangles));
		backing[streams.meshlets.clone()].copy_from_slice(bytemuck::cast_slice(&meshlets));
		backing[streams.levels.clone()].copy_from_slice(bytemuck::bytes_of(&level));
		if let Some(range) = &streams.flat_triangles {
			backing[range.clone()].copy_from_slice(bytemuck::cast_slice(&indices));
		}
		write_meshlet_vertices(backing, &streams);
		let flat_triangle_count = streams.flat_triangles.as_ref().map_or(0, |_| (indices.len() / 3) as u32);

		Some(Self {
			staging,
			streams,
			primitives: vec![PreparedPrimitive {
				primitive: ResidentPrimitive {
					lods: ResidentLods::single(meshlets.len() as u32, positions.len() as u32),
					bounding_sphere: level.bounding_sphere(),
					vertex_count: positions.len() as u32,
					flat_triangle_count,
					..ResidentPrimitive::default()
				},
				elements: MeshRanges {
					vertices: 0..positions.len() as u32,
					vertex_indices: 0..vertex_indices.len() as u32,
					meshlet_triangles: 0..meshlet_triangles.len() as u32,
					meshlets: 0..meshlets.len() as u32,
					levels: 0..1,
					..MeshRanges::default()
				},
				skinning: None,
			}],
			counts: GeometryCounts {
				vertices: positions.len() as u32,
				vertex_indices: vertex_indices.len() as u32,
				meshlet_triangles: meshlet_triangles.len() as u32,
				meshlets: meshlets.len() as u32,
				levels: 1,
				skinning_vertices: 0,
				flat_triangles: flat_triangle_count,
			},
			skeleton_node_count: 0,
			skins: Box::default(),
		})
	}

	/// Measures the geometry [`Self::resource`] would prepare from `mesh` with the same settings, from the mesh's
	/// metadata alone, so a caller can size the geometry buffers before any mesh loads. Returns `None` for a mesh
	/// [`Self::resource`] would reject.
	pub(crate) fn resource_counts(
		mesh: &Mesh,
		levels: PreparedLevels<'_>,
		flat_triangles: bool,
		meshlet_vertices: bool,
	) -> Option<GeometryCounts> {
		ResourcePlan::new(mesh, levels, flat_triangles, meshlet_vertices).map(|plan| plan.counts)
	}

	/// Loads the detail `levels` of a baked mesh resource and converts them into the runtime geometry formats, with
	/// flat triangle lists of each primitive's traced level when `flat_triangles` is set: its coarsest for
	/// [`PreparedLevels::Coarsest`] and its full detail for [`PreparedLevels::Finest`].
	///
	/// The prepared mesh holds each primitive's meshlets of the levels `levels` names, and every vertex they index: the
	/// primitive's vertices from its coarsest level down to the finest level held. Its primitives' level tables mark
	/// those levels as resident. Each needed level stream loads into the front of the staging lease, and every runtime
	/// stream is gathered behind them, primitive by primitive.
	pub(crate) async fn resource(
		mut resource: Reference<Mesh>,
		upload_staging: Arc<UploadStagingArena>,
		flat_triangles: bool,
		meshlet_vertices: bool,
		levels: PreparedLevels<'_>,
	) -> Option<Self> {
		let mesh = resource.resource();
		let plan = ResourcePlan::new(mesh, levels, flat_triangles, meshlet_vertices)?;
		let skeleton_node_count = mesh
			.skeleton
			.as_ref()
			.map_or(0, |skeleton| skeleton.resource().nodes.len() as u32);
		// The bindings move out of the resource, which this function drops: nothing below reads its skins. Only a
		// preparation that holds a skinned primitive needs them.
		let skins = match plan.skinning {
			Some(_) => std::mem::take(&mut resource.resource_mut().skins).into_boxed_slice(),
			None => Box::default(),
		};
		let mut staging = allocate_staging(&upload_staging, plan.backing_size).await?;
		let (source_bytes, _) = staging.bytes_mut().split_at_mut(plan.source_size);
		resource.load(plan.read_targets(source_bytes).into()).await.ok().or_else(|| {
			log::error!(
				"Mesh resource streams could not be loaded. The most likely cause is that the baked mesh payload is missing or unreadable."
			);
			None
		})?;
		Self::from_loaded(plan, resource.resource(), levels, staging, skins, skeleton_node_count)
	}

	/// Converts the level streams `plan` loaded into the front of `staging` into the runtime geometry formats behind
	/// them. [`Self::resource`] calls it once the streams are loaded.
	fn from_loaded(
		plan: ResourcePlan,
		mesh: &Mesh,
		levels: PreparedLevels<'_>,
		mut staging: StagingLease,
		skins: Box<[SkinBinding]>,
		skeleton_node_count: u32,
	) -> Option<Self> {
		let (source_bytes, output) = staging.bytes_mut().split_at_mut(plan.source_size);
		let (primitives, flat_triangle_count) = plan.convert(mesh, levels, source_bytes, output)?;
		let mut streams = plan.streams;
		let mut counts = plan.counts;
		if let Some(range) = streams.flat_triangles.as_mut() {
			range.end = range.start + flat_triangle_count as usize * 6;
			counts.flat_triangles = flat_triangle_count;
		}
		write_meshlet_vertices(staging.bytes_mut(), &streams);

		Some(Self {
			staging,
			streams,
			primitives,
			counts,
			skeleton_node_count,
			skins,
		})
	}
}

/// The `PreparedSurface` struct is one prepared primitive's full-detail triangles, read back from the staging lease
/// before it uploads: what the lightmap bake rasterizes into texels.
///
/// [`PreparedMesh::surface`] returns it. Its streams are in the runtime formats; decode normals with
/// [`decode_octahedral_normal`](resource_management::resources::geometry::streams::decode_octahedral_normal)
/// and lightmap UVs by dividing by 65,535.
pub(crate) struct PreparedSurface<'a> {
	/// Object-space positions of the primitive's vertices.
	pub(crate) positions: &'a [[f32; 3]],
	/// Octahedrally encoded object-space normals, or `None` for a primitive whose mesh has none.
	pub(crate) normals: Option<&'a [[u16; 2]]>,
	/// UNORM16 lightmap UVs, all zero for a primitive without them.
	pub(crate) lightmap_uvs: &'a [[u16; 2]],
	/// The full-detail triangles, as indices of the vertices above.
	pub(crate) triangles: &'a [[u16; 3]],
}

impl PreparedMesh {
	/// Returns the full-detail triangles of primitive `index`, or `None` when the mesh holds no flat triangle list for
	/// it: it was prepared without one, or the primitive is skinned.
	///
	/// Only a mesh prepared with [`PreparedLevels::Finest`] or generated holds every triangle of its primitives here.
	pub(crate) fn surface(&self, index: usize) -> Option<PreparedSurface<'_>> {
		let flat = self.streams.flat_triangles.as_ref()?;
		let prepared = self.primitives.get(index)?;
		let primitive = &prepared.primitive;
		if primitive.flat_triangle_count == 0 {
			return None;
		}
		let bytes = self.staging.bytes();
		let vertices = prepared.elements.vertices.start as usize..prepared.elements.vertices.end as usize;
		let stream =
			|range: &Range<usize>, stride: usize| &bytes[range.start + vertices.start * stride..][..vertices.len() * stride];
		let triangles =
			primitive.flat_triangle_offset as usize..(primitive.flat_triangle_offset + primitive.flat_triangle_count) as usize;
		let level: ShaderPrimitiveLod = {
			let stride = std::mem::size_of::<ShaderPrimitiveLod>();
			let start = self.streams.levels.start + prepared.elements.levels.start as usize * stride;
			bytemuck::pod_read_unaligned(&bytes[start..][..stride])
		};
		Some(PreparedSurface {
			positions: bytemuck::cast_slice(stream(&self.streams.positions, 12)),
			normals: (level.face_normals == 0)
				.then(|| bytemuck::cast_slice(stream(&self.streams.normals, VERTEX_NORMAL_BUFFER_STRIDE as usize))),
			lightmap_uvs: bytemuck::cast_slice(stream(&self.streams.lightmap_uvs, VERTEX_LIGHTMAP_UV_BUFFER_STRIDE as usize)),
			triangles: bytemuck::cast_slice(&bytes[flat.start + triangles.start * 6..][..triangles.len() * 6]),
		})
	}
}

impl PreparedMesh {
	/// Rewrites the meshlet and level records of the prepared `elements` for the buffer elements `placed`, where the
	/// geometry buffers put those elements, so the records name buffer elements instead of prepared ones.
	///
	/// `coarsest` is the record the coarsest level of the elements links to as its next coarser level: for one
	/// primitive's block of finer levels, the record of the primitive's coarsest level in its base block, and
	/// [`NO_COARSER_LEVEL`] otherwise.
	///
	/// [`super::GeometryBuffers`] calls it once per placement, before it copies the records, for the whole mesh or for
	/// one primitive's block. Each record moves exactly once, so never pass a record's elements twice.
	pub(crate) fn place_records(&mut self, elements: &MeshRanges, placed: &MeshRanges, coarsest: u32) {
		let shift = |from: &Range<u32>, to: &Range<u32>| to.start.wrapping_sub(from.start);
		let (vertex_indices, triangles) = (
			shift(&elements.vertex_indices, &placed.vertex_indices),
			shift(&elements.meshlet_triangles, &placed.meshlet_triangles),
		);
		let (meshlets, vertices, levels) = (
			shift(&elements.meshlets, &placed.meshlets),
			shift(&elements.vertices, &placed.vertices),
			shift(&elements.levels, &placed.levels),
		);
		let bytes = self.staging.bytes_mut();

		const LEVEL_STRIDE: usize = std::mem::size_of::<ShaderPrimitiveLod>();
		let records = &mut bytes[self.streams.levels.clone()][elements.levels.start as usize * LEVEL_STRIDE..]
			[..elements.levels.len() * LEVEL_STRIDE];
		for record in records.as_chunks_mut::<LEVEL_STRIDE>().0 {
			let mut level: ShaderPrimitiveLod = bytemuck::pod_read_unaligned(record);
			level.first_meshlet = level.first_meshlet.wrapping_add(meshlets);
			level.first_vertex_index = level.first_vertex_index.wrapping_add(vertex_indices);
			level.first_triangle = level.first_triangle.wrapping_add(triangles);
			level.vertex_base = level.vertex_base.wrapping_add(vertices);
			// A link inside the elements moves with them, and the one that leaves them names `coarsest`.
			level.coarser = match level.coarser {
				NO_COARSER_LEVEL => coarsest,
				coarser => coarser.wrapping_add(levels),
			};
			record.copy_from_slice(bytemuck::bytes_of(&level));
		}
	}
}

async fn allocate_staging(upload_staging: &Arc<UploadStagingArena>, byte_count: usize) -> Option<StagingLease> {
	upload_staging.allocate(byte_count, STAGING_ALIGNMENT).await.or_else(|| {
		log::error!(
			"A mesh upload of {} MiB doesn't fit the staging arena, so the detail it carries doesn't load. The most likely cause is a single mesh with millions of vertices. Split the mesh into smaller ones.",
			byte_count.div_ceil(1024 * 1024)
		);
		None
	})
}

/* Resource meshes */

/// The `PreparedLevels` enum chooses which detail levels of each primitive a prepared mesh holds.
///
/// Primitives have different level counts, so each one's coarsest level is its own last level, not a level number the
/// mesh shares. That keeps a primitive with few levels from pulling the other primitives' finer levels in with it.
#[derive(Clone, Copy, Debug)]
pub(crate) enum PreparedLevels<'a> {
	/// Each primitive's coarsest level, which every instance of the mesh can draw.
	Coarsest,
	/// Each primitive's full-detail level, with every vertex. The lightmap bake traces and rasterizes it.
	Finest,
	/// For each listed primitive, in ascending primitive order, its levels from [`LodLoad::finest`] down to,
	/// but not including, its coarsest. Nothing of an unlisted primitive.
	Finer(&'a [LodLoad]),
}

impl PreparedLevels<'_> {
	/// Returns the levels of primitive `primitive`, which has `level_count` levels, that this preparation holds.
	fn of(self, primitive: usize, level_count: usize) -> Range<usize> {
		let coarsest = level_count - 1;
		match self {
			Self::Coarsest => coarsest..level_count,
			Self::Finest => 0..1,
			Self::Finer(primitives) => match primitives.binary_search_by_key(&(primitive as u32), |levels| levels.primitive) {
				Ok(index) => (primitives[index].finest as usize).min(coarsest)..coarsest,
				Err(_) => coarsest..coarsest,
			},
		}
	}

	/// Returns whether level `level` of a primitive with `level_count` levels is the one whose triangles this
	/// preparation flattens for rays: the coarsest for [`Self::Coarsest`], full detail for [`Self::Finest`], and none
	/// for finer levels.
	fn traced(self, level: usize, level_count: usize) -> bool {
		match self {
			Self::Coarsest => level + 1 == level_count,
			Self::Finest => level == 0,
			Self::Finer(_) => false,
		}
	}
}

/// Vertex attribute streams the visibility format reads, in the order each level loads them.
///
/// Only positions are required. [`ResourcePlan::convert`] fills in what a primitive has none of: zeros for UVs and
/// lightmap UVs, and for normals ones computed from its triangles.
const VERTEX_SEMANTICS: [VertexSemantics; 4] = [
	VertexSemantics::Position,
	VertexSemantics::Normal,
	VertexSemantics::UV,
	VertexSemantics::LightmapUV,
];
/// Meshlet streams the visibility format reads, in the order each level loads them.
const MESHLET_STREAMS: [Streams; 3] = [
	Streams::Indices(IndexStreamTypes::VertexIndices),
	Streams::Indices(IndexStreamTypes::MeshletTriangles),
	Streams::Meshlets,
];

/// Spells out each level's stream names at compile time, so reads name their streams without formatting any.
macro_rules! level_stream_names {
	($($level:literal),*) => {
		[$([
			concat!("level[", $level, "].Vertex.Position"),
			concat!("level[", $level, "].Vertex.Normal"),
			concat!("level[", $level, "].Vertex.UV"),
			concat!("level[", $level, "].Vertex.LightmapUV"),
			concat!("level[", $level, "].VertexIndices"),
			concat!("level[", $level, "].MeshletTriangles"),
			concat!("level[", $level, "].Meshlets"),
			concat!("level[", $level, "].LevelPositions"),
		]),*]
	};
}
/// Each level's position, normal, UV, lightmap UV, meshlet vertex-index, triangle-index, record, and level position
/// stream names, in the order a [`ResourcePlan`] lays them out.
const LEVEL_STREAM_NAMES: [[&str; 8]; MAX_PRIMITIVE_LODS] = level_stream_names!(0, 1, 2, 3, 4, 5, 6, 7);

/// The `ResourcePlan` struct lays out one preparation of a baked mesh: which level streams load where in the front of
/// the staging lease, and where each runtime stream lands behind them.
///
/// It reads only the mesh's metadata, so every size is known before the payload loads.
struct ResourcePlan {
	/// Where each level's position, normal, UV, and lightmap UV streams load, indexed by level; empty where none loads.
	vertex_sources: [[Range<usize>; 4]; MAX_PRIMITIVE_LODS],
	/// Where each level's meshlet vertex-index, triangle-index, and record streams load, indexed by level.
	meshlet_sources: [[Range<usize>; 3]; MAX_PRIMITIVE_LODS],
	/// Where each level's own positions load, for primitives whose coarser levels preserve area, indexed by level.
	level_position_sources: [Range<usize>; MAX_PRIMITIVE_LODS],
	/// How many of the source ranges above are not empty, each one read target.
	source_count: usize,
	/// Where the level 0 joint and weight streams load, when a skinned primitive's full detail is held.
	skinning: Option<(Range<usize>, Range<usize>)>,
	uvs_are_f32: bool,
	/// Whether normals load as three floats, as a mesh baked to keep their full precision stores them.
	normals_are_f32: bool,
	source_size: usize,
	backing_size: usize,
	/// The runtime streams, as ranges of the whole staging lease.
	streams: PreparedStreams,
	counts: GeometryCounts,
}

impl ResourcePlan {
	/// Validates the streams of `mesh` that `levels` needs and lays out the preparation, with room for each primitive's
	/// coarsest triangles when `flat_triangles` is set, and for the meshlet vertex stream when `meshlet_vertices` is.
	fn new(mesh: &Mesh, levels: PreparedLevels<'_>, flat_triangles: bool, meshlet_vertices: bool) -> Option<Self> {
		let format = |semantic| {
			let mut components = mesh.vertex_components.iter();
			let component = components.find(|component| component.semantic == semantic && component.channel == 0)?;
			Some(component.format.as_str())
		};
		let normals_are_f32 = format(VertexSemantics::Normal) == Some("vec3f");
		let normal_stride = if normals_are_f32 {
			F32_VEC3_STRIDE
		} else {
			OCTAHEDRAL_NORMAL_SIZE
		};
		let uvs_are_f32 = match format(VertexSemantics::UV) {
			Some("vec2f16") => false,
			Some("vec2f") | None => true,
			Some(format) => {
				log::error!(
					"Unsupported mesh UV format '{format}'. The most likely cause is that the asset uses a vertex format other than vec2f16 or vec2f."
				);
				return None;
			}
		};
		let uv_stride = if uvs_are_f32 { F32_UV_STRIDE } else { F16_UV_STRIDE };
		// Solving the mesh checked that no primitive has more than `MAX_PRIMITIVE_LODS` levels.
		let level_count = mesh.level_count() as usize;
		// Which levels' streams some primitive reads.
		let mut vertex_levels = [false; MAX_PRIMITIVE_LODS];
		let mut meshlet_levels = [false; MAX_PRIMITIVE_LODS];
		let mut counts = GeometryCounts::default();
		let mut skinned = false;
		let mut flat_triangle_bound = 0;
		for (index, primitive) in mesh.primitives.iter().enumerate() {
			let held = levels.of(index, primitive.lods.len());
			if held.is_empty() {
				continue;
			}
			// A primitive's vertices for a level are its vertices of that level and every coarser one.
			for level in held.start..primitive.lods.len() {
				vertex_levels[level] = true;
			}
			counts.vertices += primitive.lods[held.start].vertex_count;
			counts.levels += held.len() as u32;
			for level in held.clone() {
				meshlet_levels[level] = true;
				if draws_own_run(primitive, &held, level) {
					counts.vertices += primitive.lods[level].vertex_count;
				}
				let count = |stream_type, name, stride| {
					primitive
						.stream(stream_type, level as u8)
						.map_or(Some(0), |stream| stream_count(stream, name, stride))
				};
				counts.vertex_indices += count(MESHLET_STREAMS[0], "meshlet vertex-index", VERTEX_INDEX_STRIDE)? as u32;
				let triangle_indices = count(MESHLET_STREAMS[1], "meshlet triangle-index", 1)?;
				if !triangle_indices.is_multiple_of(3) {
					log::error!(
						"Mesh primitive {index} detail level {level} does not contain complete triangles. The most likely cause is truncated baked meshlet index data."
					);
					return None;
				}
				counts.meshlet_triangles += (triangle_indices / 3) as u32;
				counts.meshlets += count(MESHLET_STREAMS[2], "meshlet", MESHLET_RECORD_SIZE)? as u32;
				if levels.traced(level, primitive.lods.len()) && primitive.skin.is_none() {
					flat_triangle_bound += triangle_indices / 3;
				}
			}
			if primitive.skin.is_some() {
				skinned = true;
				counts.skinning_vertices += primitive.vertex_count;
			}
		}

		// Every needed stream loads into its own 4-byte aligned range at the front of the lease.
		let mut cursor = 0;
		let mut source_count = 0;
		let mut source = |stream: Option<&Stream>, name: &str, stride: usize| -> Option<Range<usize>> {
			let Some(stream) = stream else {
				return Some(cursor..cursor);
			};
			stream_count(stream, name, stride)?;
			source_count += 1;
			Some(take_range(&mut cursor, stream.size))
		};
		let mut vertex_sources: [[Range<usize>; 4]; MAX_PRIMITIVE_LODS] = Default::default();
		let mut meshlet_sources: [[Range<usize>; 3]; MAX_PRIMITIVE_LODS] = Default::default();
		let mut level_position_sources: [Range<usize>; MAX_PRIMITIVE_LODS] = Default::default();
		for level in 0..level_count {
			let vertex_stream = |index: usize| {
				vertex_levels[level]
					.then(|| mesh.stream(Streams::Vertices(VERTEX_SEMANTICS[index]), level as u8))
					.flatten()
			};
			vertex_sources[level] = [
				source(vertex_stream(0), "position", POSITION_SIZE)?,
				source(vertex_stream(1), "normal", normal_stride)?,
				source(vertex_stream(2), "UV", uv_stride)?,
				source(vertex_stream(3), "lightmap UV", F32_UV_STRIDE)?,
			];
			let meshlet_stream = |index: usize| {
				meshlet_levels[level]
					.then(|| mesh.stream(MESHLET_STREAMS[index], level as u8))
					.flatten()
			};
			meshlet_sources[level] = [
				source(meshlet_stream(0), "meshlet vertex-index", VERTEX_INDEX_STRIDE)?,
				source(meshlet_stream(1), "meshlet triangle-index", 1)?,
				source(meshlet_stream(2), "meshlet", MESHLET_RECORD_SIZE)?,
			];
			level_position_sources[level] = source(
				meshlet_levels[level]
					.then(|| mesh.stream(Streams::LevelPositions, level as u8))
					.flatten(),
				"level position",
				POSITION_SIZE,
			)?;
		}
		let skinning = if skinned {
			let require = |semantic, name| {
				mesh.stream(Streams::Vertices(semantic), 0).or_else(|| {
					log::error!(
						"Mesh resource does not contain a full-detail {name} stream. The most likely cause is that the mesh was baked without the skin data its skinned primitives need."
					);
					None
				})
			};
			let joints = require(VertexSemantics::Joints, "joint-index")?;
			let weights = require(VertexSemantics::Weights, "vertex-weight")?;
			Some((
				source(Some(joints), "joint-index", SKINNING_JOINTS_STRIDE)?,
				source(Some(weights), "vertex-weight", F32_VEC4_STRIDE)?,
			))
		} else {
			None
		};
		let source_size = cursor;

		let vertices = counts.vertices as usize;
		let streams = PreparedStreams {
			positions: take_range(&mut cursor, vertices * F32_VEC3_STRIDE),
			normals: take_range(&mut cursor, vertices * VERTEX_NORMAL_BUFFER_STRIDE as usize),
			uvs: take_range(&mut cursor, vertices * VERTEX_UV_BUFFER_STRIDE as usize),
			lightmap_uvs: take_range(&mut cursor, vertices * VERTEX_LIGHTMAP_UV_BUFFER_STRIDE as usize),
			vertex_indices: take_range(&mut cursor, counts.vertex_indices as usize * VERTEX_INDEX_STRIDE),
			meshlet_vertices: take_meshlet_vertices(&mut cursor, counts.vertex_indices as usize, meshlet_vertices),
			meshlet_triangles: take_range(&mut cursor, counts.meshlet_triangles as usize * 3),
			meshlets: take_range(
				&mut cursor,
				counts.meshlets as usize * std::mem::size_of::<ShaderMeshletData>(),
			),
			levels: take_range(
				&mut cursor,
				counts.levels as usize * std::mem::size_of::<ShaderPrimitiveLod>(),
			),
			flat_triangles: (flat_triangles && !matches!(levels, PreparedLevels::Finer(_)))
				.then(|| take_range(&mut cursor, flat_triangle_bound * 6)),
			skinning_positions: take_range(&mut cursor, counts.skinning_vertices as usize * SKINNING_POSITION_STRIDE),
			skinning_weights: take_range(&mut cursor, counts.skinning_vertices as usize * SKINNING_WEIGHTS_STRIDE),
		};
		Some(Self {
			vertex_sources,
			meshlet_sources,
			level_position_sources,
			source_count,
			skinning,
			uvs_are_f32,
			normals_are_f32,
			source_size,
			backing_size: cursor,
			streams,
			counts,
		})
	}

	/// Splits `source`, the front of the staging lease, into one named read target per stream the plan loads.
	///
	/// The plan lays its sources out level by level, then the skinning streams, so walking them in that order meets
	/// their ranges in ascending order, which splitting needs.
	fn read_targets<'b>(&self, source: &'b mut [u8]) -> Vec<StreamMut<'b>> {
		let levels = self
			.vertex_sources
			.iter()
			.zip(&self.meshlet_sources)
			.zip(&self.level_position_sources)
			.zip(LEVEL_STREAM_NAMES);
		let level_sources = levels.flat_map(|(((vertices, meshlets), level_positions), names)| {
			names
				.into_iter()
				.zip(vertices.iter().chain(meshlets).chain(std::iter::once(level_positions)))
		});
		let skinning_sources = self
			.skinning
			.iter()
			.flat_map(|(joints, weights)| [("level[0].Vertex.Joints", joints), ("level[0].Vertex.Weights", weights)]);
		let mut targets = Vec::with_capacity(self.source_count);
		let mut allocator = utils::BufferAllocator::new(source);
		let mut cursor = 0;
		for (name, range) in level_sources.chain(skinning_sources).filter(|(_, range)| !range.is_empty()) {
			allocator.take(range.start - cursor);
			cursor = range.end;
			targets.push(StreamMut::new(name, allocator.take(range.len())));
		}
		targets
	}

	/// Gathers and converts every held level of every primitive from the loaded `source` into `output`, the lease
	/// after the source region, and returns the prepared primitives with the number of flat triangles written.
	///
	/// Each primitive's vertices follow one another, coarsest level first, the order its meshlets index them in. A held
	/// level with its own positions draws a copy of that run's first vertices with its positions, after the run, or the
	/// run itself when [`draws_own_run`] says nothing else needs it. Meshlet and level records count from the start of
	/// the prepared streams, and each held level names its record, so [`PreparedMesh::place_records`] can move any
	/// primitive on its own.
	fn convert(
		&self,
		mesh: &Mesh,
		levels: PreparedLevels<'_>,
		source: &[u8],
		output: &mut [u8],
	) -> Option<(Vec<PreparedPrimitive>, u32)> {
		let rebase = |range: &Range<usize>| range.start - self.source_size..range.end - self.source_size;
		// Decodes a primitive's stored positions over the prepared ones that start at vertex `first`.
		let write_positions = |output: &mut [u8], first: usize, stored: &Range<usize>| {
			let destination = &mut output[rebase(&self.streams.positions)].as_chunks_mut::<F32_VEC3_STRIDE>().0[first..];
			for (destination, stored) in destination.iter_mut().zip(source[stored.clone()].as_chunks().0) {
				*destination = bytemuck::cast(decode_position(stored, mesh.position_step));
			}
		};
		let streams = &self.streams;
		let mut vertex = 0usize;
		let mut vertex_index = 0usize;
		let mut triangle = 0usize;
		let mut meshlet = 0usize;
		let mut level_record = 0usize;
		let mut flat = 0usize;
		let mut skinning_vertex = 0;
		// The sum of the normals of the triangles around each vertex, for a primitive without normals of its own.
		let mut normal_sums: Vec<math::Vector<ModelSpace>> = Vec::new();
		let mut primitives = Vec::with_capacity(mesh.primitives.len());
		for (index, primitive) in mesh.primitives.iter().enumerate() {
			let held = levels.of(index, primitive.lods.len());
			let vertex_base = vertex as u32;
			let flat_start = flat as u32;
			let has_normals = (0..primitive.lods.len() as u8)
				.any(|level| primitive.stream(Streams::Vertices(VertexSemantics::Normal), level).is_some());
			let (primitive_vertex_index, primitive_triangle, primitive_meshlet, primitive_level) =
				(vertex_index, triangle, meshlet, level_record);
			let mut lods = [ResidentLod::default(); MAX_PRIMITIVE_LODS];
			for (level, lod) in primitive.lods.iter().enumerate() {
				lods[level] = ResidentLod {
					meshlet_count: lod.meshlet_count,
					vertex_count: lod.vertex_count,
					error: lod.error,
					..ResidentLod::default()
				};
			}
			let slice = |stream_type, level: usize, base: &Range<usize>| -> Option<Range<usize>> {
				let stream = primitive.stream(stream_type, level as u8)?;
				let start = base.start + stream.offset;
				let range = start..start + stream.size;
				(range.end <= base.end).then_some(range).or_else(|| {
					log::error!(
						"Mesh primitive {index} {stream_type:?} range at detail level {level} is out of bounds. The most likely cause is that its baked range does not refer to the level's stream."
					);
					None
				})
			};

			// Vertices, coarsest level first.
			if !held.is_empty() {
				for level in (held.start..primitive.lods.len()).rev() {
					let sources = &self.vertex_sources[level];
					let Some(positions) = slice(Streams::Vertices(VertexSemantics::Position), level, &sources[0]) else {
						// A level that adds no vertices has no slices.
						continue;
					};
					let count = positions.len() / POSITION_SIZE;
					write_positions(output, vertex, &positions);
					let destination = &mut output[rebase(&streams.normals)].as_chunks_mut::<4>().0[vertex..][..count];
					match slice(Streams::Vertices(VertexSemantics::Normal), level, &sources[1]) {
						Some(normals) if self.normals_are_f32 => {
							for (destination, normal) in destination.iter_mut().zip(source[normals].as_chunks::<12>().0) {
								write_unit_vector(destination, [0, 4, 8].map(|offset| read_f32(normal, offset)));
							}
						}
						// Baked octahedral normals are the ones the shaders read.
						Some(normals) => destination.as_flattened_mut().copy_from_slice(&source[normals]),
						// They are written once the triangles are read.
						None => {}
					}
					let destination = &mut output[rebase(&streams.uvs)].as_chunks_mut::<F16_UV_STRIDE>().0[vertex..][..count];
					// Half floats keep sampler coordinates outside [0, 1] instead of clamping them.
					match slice(Streams::Vertices(VertexSemantics::UV), level, &sources[2]) {
						Some(uvs) if self.uvs_are_f32 => {
							for (destination, uv) in destination.iter_mut().zip(source[uvs].as_chunks::<F32_UV_STRIDE>().0) {
								write_f16_pair(destination, read_f32(uv, 0), read_f32(uv, 4));
							}
						}
						Some(uvs) => destination.as_flattened_mut().copy_from_slice(&source[uvs]),
						// The lease is reused, so a primitive without UVs clears its share.
						None => destination.as_flattened_mut().fill(0),
					}
					let destination = &mut output[rebase(&streams.lightmap_uvs)]
						.as_chunks_mut::<{ VERTEX_LIGHTMAP_UV_BUFFER_STRIDE as usize }>()
						.0[vertex..][..count];
					match slice(Streams::Vertices(VertexSemantics::LightmapUV), level, &sources[3]) {
						Some(lightmap_uvs) => {
							for (destination, uv) in destination
								.iter_mut()
								.zip(source[lightmap_uvs].as_chunks::<F32_UV_STRIDE>().0)
							{
								write_unorm16_pair(destination, read_f32(uv, 0), read_f32(uv, 4));
							}
						}
						None => destination.as_flattened_mut().fill(0),
					}
					vertex += count;
				}
				let expected = primitive.lods[held.start].vertex_count as usize;
				if vertex - vertex_base as usize != expected {
					log::error!(
						"Mesh primitive {index} holds {} vertices for detail level {}, not the {expected} its metadata names. The most likely cause is inconsistent baked vertex streams.",
						vertex - vertex_base as usize,
						held.start
					);
					return None;
				}
			}

			// Levels with their own positions, which preserve their pieces' area.
			let mut level_bases = [vertex_base; MAX_PRIMITIVE_LODS];
			for level in held.clone() {
				let Some(level_positions) = slice(Streams::LevelPositions, level, &self.level_position_sources[level]) else {
					continue;
				};
				let count = primitive.lods[level].vertex_count as usize;
				if level_positions.len() != count * POSITION_SIZE {
					log::error!(
						"Mesh primitive {index} holds {} level positions for detail level {level}, not the {count} its metadata names. The most likely cause is inconsistent baked level position streams.",
						level_positions.len() / POSITION_SIZE
					);
					return None;
				}
				let run = if draws_own_run(primitive, &held, level) {
					// Every attribute but the position is the same in each level, so the copy starts from the shared run.
					let run = vertex;
					copy_vertex_run(output, streams, &rebase, vertex_base as usize, run, count);
					vertex += count;
					run
				} else {
					vertex_base as usize
				};
				write_positions(output, run, &level_positions);
				level_bases[level] = run as u32;
			}

			normal_sums.clear();
			if !has_normals && !held.is_empty() {
				normal_sums.resize(
					primitive.lods[held.start].vertex_count as usize,
					math::Vector::new(0.0, 0.0, 0.0),
				);
			}

			// Meshlets of every held level.
			for level in held.clone() {
				let sources = &self.meshlet_sources[level];
				let empty = |base: &Range<usize>| base.start..base.start;
				let vertex_indices = slice(MESHLET_STREAMS[0], level, &sources[0]).unwrap_or_else(|| empty(&sources[0]));
				let triangles = slice(MESHLET_STREAMS[1], level, &sources[1]).unwrap_or_else(|| empty(&sources[1]));
				let records = slice(MESHLET_STREAMS[2], level, &sources[2]).unwrap_or_else(|| empty(&sources[2]));
				let first_meshlet = meshlet;
				let vertex_index_start = vertex_index;
				let triangle_start = triangle;
				const RUNTIME_MESHLET_STRIDE: usize = std::mem::size_of::<ShaderMeshletData>();
				const LEVEL_STRIDE: usize = std::mem::size_of::<ShaderPrimitiveLod>();
				let resource_records = source[records.clone()].as_chunks::<MESHLET_RECORD_SIZE>().0;
				let vertex_base = level_bases[level];
				let level_vertex_count = primitive.lods[level].vertex_count as usize;
				let level_pos_chunks = &output[rebase(&streams.positions)].as_chunks::<F32_VEC3_STRIDE>().0
					[vertex_base as usize..][..level_vertex_count];
				// Records hold their spheres as shares of the box around the positions the level draws.
				let (low, high) = corners_around(level_pos_chunks.iter().map(|bytes| bytemuck::pod_read_unaligned(bytes)));
				let (aabb_min, aabb_extent, radius) = level_bounds(
					(low, high),
					resource_records
						.iter()
						.map(|bytes| MeshletRecord::from_bytes(bytes).sphere(low, high)),
				);
				for bytes in resource_records {
					let baked = MeshletRecord::from_bytes(bytes);
					let (cone_axis, cone_cutoff) = baked.cone();
					let record = ShaderMeshletData::new(
						(vertex_index - vertex_index_start) as u32,
						(triangle - triangle_start) as u32,
						[baked.vertex_count, baked.triangle_count],
						baked.sphere(low, high),
						aabb_min,
						aabb_extent,
						radius,
						cone_axis,
						cone_cutoff,
					);
					vertex_index += record.vertex_count() as usize;
					triangle += record.triangle_count() as usize;
					output[rebase(&streams.meshlets)][meshlet * RUNTIME_MESHLET_STRIDE..][..RUNTIME_MESHLET_STRIDE]
						.copy_from_slice(bytemuck::bytes_of(&record));
					meshlet += 1;
				}
				if (vertex_index - vertex_index_start) * VERTEX_INDEX_STRIDE != vertex_indices.len()
					|| (triangle - triangle_start) * 3 != triangles.len()
					|| meshlet - first_meshlet != primitive.lods[level].meshlet_count as usize
				{
					log::error!(
						"Mesh primitive {index} detail level {level} meshlets do not cover its index streams. The most likely cause is inconsistent baked meshlet data."
					);
					return None;
				}
				let coarser_vertices = primitive.coarser_vertex_count(level);
				let mut distances = IndexDistances::new(coarser_vertices);
				let destination = &mut output[rebase(&streams.vertex_indices)]
					.as_chunks_mut::<VERTEX_INDEX_STRIDE>()
					.0[vertex_index_start..];
				for (destination, distance) in destination.iter_mut().zip(source[vertex_indices.clone()].as_chunks().0) {
					*destination = distances.decode(u16::from_le_bytes(*distance)).to_ne_bytes();
				}
				output[rebase(&streams.meshlet_triangles)][triangle_start * 3..][..triangles.len()]
					.copy_from_slice(&source[triangles.clone()]);
				let record = ShaderPrimitiveLod {
					bounds_min_radius: [aabb_min[0], aabb_min[1], aabb_min[2], radius],
					// A cluster mesh's sphere spans its copies, so cascades measure it by its largest copy instead.
					bounds_extent_caster: [
						aabb_extent[0],
						aabb_extent[1],
						aabb_extent[2],
						primitive.caster_radius.unwrap_or(radius),
					],
					first_meshlet: first_meshlet as u32,
					meshlet_count: (meshlet - first_meshlet) as u32,
					first_vertex_index: vertex_index_start as u32,
					first_triangle: triangle_start as u32,
					vertex_base,
					error: primitive.lods[level].error,
					// Held levels follow one another from fine to coarse, so the next record is the next coarser
					// level. The coarsest held one gets its link when the records are placed.
					coarser: if level + 1 < held.end {
						level_record as u32 + 1
					} else {
						NO_COARSER_LEVEL
					},
					face_normals: u32::from(!has_normals),
				};
				output[rebase(&streams.levels)][level_record * LEVEL_STRIDE..][..LEVEL_STRIDE]
					.copy_from_slice(bytemuck::bytes_of(&record));
				lods[level] = ResidentLod {
					level: level_record as u32,
					vertex_base,
					resident: true,
					..lods[level]
				};
				level_record += 1;
				let corrupt = || {
					log::error!(
						"Mesh primitive {index} detail level {level} has triangles that name no vertex of their meshlet. The most likely cause is corrupt baked meshlet data. Bake the mesh again."
					);
				};
				if !has_normals {
					let positions = &output[rebase(&streams.positions)].as_chunks::<F32_VEC3_STRIDE>().0
						[vertex_base as usize..][..level_vertex_count];
					let (records, vertex_indices) = (&source[records.clone()], &source[vertex_indices.clone()]);
					visit_triangles(
						records,
						vertex_indices,
						&source[triangles.clone()],
						coarser_vertices,
						|triangle| {
							add_face_normal(&mut normal_sums, positions, triangle);
						},
					)
					.or_else(|| {
						corrupt();
						None
					})?;
				}
				// Rays hit each unskinned primitive's coarsest level, and the lightmap bake's rays its full detail.
				if let Some(range) = &streams.flat_triangles
					&& levels.traced(level, primitive.lods.len())
					&& primitive.skin.is_none()
				{
					// Acceleration structures and hit shaders read triangles as three indices of the primitive's vertices.
					let mut destination = output[rebase(range)].as_chunks_mut::<6>().0[flat..].iter_mut();
					let (records, vertex_indices) = (&source[records], &source[vertex_indices]);
					visit_triangles(records, vertex_indices, &source[triangles], coarser_vertices, |triangle| {
						if let Some(destination) = destination.next() {
							*destination = bytemuck::cast(triangle);
							flat += 1;
						}
					})
					.or_else(|| {
						corrupt();
						None
					})?;
				}
			}

			if !has_normals {
				// Every run of the primitive starts with its coarsest vertices, so the same sums fit each of them.
				let runs = held
					.clone()
					.map(|level| (level_bases[level], primitive.lods[level].vertex_count));
				for (first, count) in runs {
					let destination = &mut output[rebase(&streams.normals)].as_chunks_mut::<4>().0[first as usize..];
					for (destination, sum) in destination.iter_mut().zip(&normal_sums[..count as usize]) {
						write_unit_vector(destination, sum.to_array());
					}
				}
			}

			let mut skinning_bounds_min = [0.0f32; 3];
			let mut skinning_bounds_extent = [0.0f32; 3];
			let skinning = match (primitive.skin, &self.skinning) {
				(Some(_), Some((joints, weights))) if !held.is_empty() => {
					let sources = &self.vertex_sources[0];
					let raw_positions = slice(Streams::Vertices(VertexSemantics::Position), 0, &sources[0])?;
					let raw_joints = slice(Streams::Vertices(VertexSemantics::Joints), 0, joints)?;
					let raw_weights = slice(Streams::Vertices(VertexSemantics::Weights), 0, weights)?;
					let count = primitive.vertex_count as usize;
					let positions = source[raw_positions].as_chunks().0.iter();
					let positions = positions.map(|stored| decode_position(stored, mesh.position_step));
					let (min, extent) = corner_and_extent(corners_around(positions.clone()));
					skinning_bounds_min = min;
					skinning_bounds_extent = extent;
					let skin_offset = skinning_vertex as usize;
					let pos_dst = &mut output[rebase(&streams.skinning_positions)]
						.as_chunks_mut::<SKINNING_POSITION_STRIDE>()
						.0[skin_offset..][..count];
					for (dst, position) in pos_dst.iter_mut().zip(positions) {
						*dst = bytemuck::cast(encode_position_21_21_22(position, min, extent));
					}
					let weight_dst = &mut output[rebase(&streams.skinning_weights)]
						.as_chunks_mut::<SKINNING_WEIGHTS_STRIDE>()
						.0[skin_offset..][..count];
					for (dst, src) in weight_dst
						.iter_mut()
						.zip(source[raw_weights].as_chunks::<F32_VEC4_STRIDE>().0)
					{
						let w = [read_f32(src, 0), read_f32(src, 4), read_f32(src, 8), read_f32(src, 12)];
						*dst = encode_skinning_weights(w).to_le_bytes();
					}
					let pos_start = streams.skinning_positions.start + skin_offset * SKINNING_POSITION_STRIDE;
					let weight_start = streams.skinning_weights.start + skin_offset * SKINNING_WEIGHTS_STRIDE;
					let normal_stride = VERTEX_NORMAL_BUFFER_STRIDE as usize;
					let normal_start = streams.normals.start + vertex_base as usize * normal_stride;
					Some(SkinningCopy {
						positions: pos_start..pos_start + count * SKINNING_POSITION_STRIDE,
						normals: normal_start..normal_start + count * normal_stride,
						joints: raw_joints,
						weights: weight_start..weight_start + count * SKINNING_WEIGHTS_STRIDE,
					})
				}
				_ => None,
			};
			let skinned = skinning.is_some();
			primitives.push(PreparedPrimitive {
				primitive: ResidentPrimitive {
					material_index: 0,
					lods: ResidentLods::new(&lods[..primitive.lods.len()]).replaced_at(primitive.replaced_at),
					bounding_sphere: primitive.bounding_sphere,
					vertex_offset: vertex_base,
					vertex_count: vertex as u32 - vertex_base,
					flat_triangle_offset: flat_start,
					flat_triangle_count: flat as u32 - flat_start,
					skinning_source_vertex_offset: skinning.as_ref().map(|_| skinning_vertex),
					skinning_vertex_count: skinning.as_ref().map_or(0, |_| primitive.vertex_count),
					skinning_bounds_min,
					skinning_bounds_extent,
					skin: primitive.skin,
				},
				elements: MeshRanges {
					vertices: vertex_base..vertex as u32,
					vertex_indices: primitive_vertex_index as u32..vertex_index as u32,
					meshlet_triangles: primitive_triangle as u32..triangle as u32,
					meshlets: primitive_meshlet as u32..meshlet as u32,
					levels: primitive_level as u32..level_record as u32,
					..MeshRanges::default()
				},
				skinning,
			});
			if skinned {
				skinning_vertex += primitive.vertex_count;
			}
		}
		Some((primitives, flat as u32))
	}
}

/// Returns whether `level` of `primitive` draws its own positions from a copy of its vertices, when the levels in `held`
/// are prepared together.
///
/// Only a level with positions of its own can, and the finest held one writes them over the shared vertices instead,
/// unless a coarser held level draws those as they are.
fn draws_own_run(primitive: &Primitive, held: &Range<usize>, level: usize) -> bool {
	let has_own = |level| primitive.stream(Streams::LevelPositions, level as u8).is_some();
	has_own(level) && (level > held.start || !held.clone().all(has_own))
}

/// Adds the normal of `triangle`'s front face, as long as twice its area, to the sum of each of its vertices in `sums`,
/// so larger triangles weigh more where several meet. `positions` holds each vertex's position as three floats.
fn add_face_normal(sums: &mut [math::Vector<ModelSpace>], positions: &[[u8; F32_VEC3_STRIDE]], triangle: [u16; 3]) {
	let corners = triangle.map(usize::from);
	if corners.iter().any(|&corner| corner >= positions.len()) {
		return;
	}
	let [a, b, c] = corners.map(|corner| {
		let [x, y, z]: [f32; 3] = bytemuck::pod_read_unaligned(&positions[corner]);
		math::Vector::new(x, y, z)
	});
	let normal = (b - a).cross(c - a);
	for corner in corners {
		sums[corner] += normal;
	}
}

/// Copies the normals, UVs, and lightmap UVs of `count` vertices from vertex `from` to vertex `to` of the prepared
/// `streams` in `output`, whose ranges `rebase` maps into it.
fn copy_vertex_run(
	output: &mut [u8],
	streams: &PreparedStreams,
	rebase: &impl Fn(&Range<usize>) -> Range<usize>,
	from: usize,
	to: usize,
	count: usize,
) {
	for (range, stride) in [
		(&streams.normals, VERTEX_NORMAL_BUFFER_STRIDE as usize),
		(&streams.uvs, VERTEX_UV_BUFFER_STRIDE as usize),
		(&streams.lightmap_uvs, VERTEX_LIGHTMAP_UV_BUFFER_STRIDE as usize),
	] {
		output[rebase(range)].copy_within(from * stride..(from + count) * stride, to * stride);
	}
}

/// Reserves the meshlet vertex stream of a mesh with `vertex_indices` meshlet vertices, or nothing when the pipeline
/// keeps none.
fn take_meshlet_vertices(cursor: &mut usize, vertex_indices: usize, kept: bool) -> Range<usize> {
	take_range(
		cursor,
		if kept {
			vertex_indices * std::mem::size_of::<ShaderMeshletVertex>()
		} else {
			0
		},
	)
}

/// Fills the meshlet vertex stream of a prepared mesh from its other streams, and marks every meshlet that has its
/// vertices there. Does nothing when the stream is empty.
///
/// Each meshlet vertex takes the position and UV of the vertex its index names, with the position stored within its
/// level's sphere. The records count from the start of the prepared streams, as they do until the mesh is placed.
fn write_meshlet_vertices(backing: &mut [u8], streams: &PreparedStreams) {
	const LEVEL_STRIDE: usize = std::mem::size_of::<ShaderPrimitiveLod>();
	const MESHLET_STRIDE: usize = std::mem::size_of::<ShaderMeshletData>();
	const VERTEX_STRIDE: usize = std::mem::size_of::<ShaderMeshletVertex>();
	if streams.meshlet_vertices.is_empty() {
		return;
	}
	for level in 0..streams.levels.len() / LEVEL_STRIDE {
		let level: ShaderPrimitiveLod =
			bytemuck::pod_read_unaligned(&backing[streams.levels.start + level * LEVEL_STRIDE..][..LEVEL_STRIDE]);
		let aabb_min = level.aabb_min();
		let aabb_extent = level.aabb_extent();
		for meshlet in level.first_meshlet..level.first_meshlet + level.meshlet_count {
			let record = streams.meshlets.start + meshlet as usize * MESHLET_STRIDE;
			let meshlet: ShaderMeshletData = bytemuck::pod_read_unaligned(&backing[record..][..MESHLET_STRIDE]);
			let first = level.first_vertex_index + meshlet.vertex_index_offset();
			for entry in first..first + meshlet.vertex_count() {
				let entry = entry as usize;
				let index: [u8; VERTEX_INDEX_STRIDE] = bytemuck::pod_read_unaligned(
					&backing[streams.vertex_indices.start + entry * VERTEX_INDEX_STRIDE..][..VERTEX_INDEX_STRIDE],
				);
				let vertex = level.vertex_base as usize + usize::from(u16::from_le_bytes(index));
				let position: [f32; 3] = bytemuck::pod_read_unaligned(&backing[streams.positions.start + vertex * 12..][..12]);
				let uv: [u8; 4] = bytemuck::pod_read_unaligned(
					&backing[streams.uvs.start + vertex * VERTEX_UV_BUFFER_STRIDE as usize..][..4],
				);
				let normal: [u16; 2] = bytemuck::pod_read_unaligned(
					&backing[streams.normals.start + vertex * VERTEX_NORMAL_BUFFER_STRIDE as usize..][..4],
				);
				let local = ShaderMeshletVertex::new(position, aabb_min, aabb_extent, uv, normal);
				backing[streams.meshlet_vertices.start + entry * VERTEX_STRIDE..][..VERTEX_STRIDE]
					.copy_from_slice(bytemuck::bytes_of(&local));
			}
			let meshlet = meshlet.with_local_vertices();
			backing[record..][..MESHLET_STRIDE].copy_from_slice(bytemuck::bytes_of(&meshlet));
		}
	}
}

/// Returns the element count of a stream after validating its stride.
fn stream_count(stream: &Stream, name: &str, expected_stride: usize) -> Option<usize> {
	if stream.stride != expected_stride || !stream.size.is_multiple_of(expected_stride) {
		log::error!(
			"Mesh {name} stream has an invalid layout. The most likely cause is incompatible baked stream metadata; expected stride {expected_stride}, found stride {} and size {}.",
			stream.stride,
			stream.size
		);
		return None;
	}
	Some(stream.size / expected_stride)
}

fn read_f32(bytes: &[u8], offset: usize) -> f32 {
	f32::from_le_bytes(bytes[offset..offset + 4].try_into().expect("four-byte float"))
}

/* Generated meshes */

/// Greedily packs a generated triangle list into meshlets that respect the shader's vertex and triangle limits, and
/// returns them with the record of the one level they make.
fn build_generated_meshlets(
	indices: &[u16],
	positions: &[(f32, f32, f32)],
) -> (Vec<u16>, Vec<[u8; 3]>, Vec<ShaderMeshletData>, ShaderPrimitiveLod) {
	debug_assert!(
		indices.len().is_multiple_of(3),
		"Generated mesh indices are not a triangle list. The most likely cause is that validate_triangle_indices was skipped."
	);
	let mut vertex_indices = Vec::new();
	let mut triangles = Vec::new();
	// Each meshlet's offsets, counts, and object-space sphere, encoded once the level's sphere is known.
	let mut meshlets = Vec::<([u32; 2], [u8; 2], [f32; 4])>::new();
	let mut meshlet_vertices = Vec::<u16>::new();
	let mut meshlet_triangles = Vec::<[u8; 3]>::new();
	let mut flush = |meshlet_vertices: &mut Vec<u16>, meshlet_triangles: &mut Vec<[u8; 3]>| {
		if meshlet_triangles.is_empty() {
			return;
		}
		meshlets.push((
			[vertex_indices.len() as u32, triangles.len() as u32],
			[meshlet_vertices.len() as u8, meshlet_triangles.len() as u8],
			// A conservative object-space bounding sphere around the meshlet's vertices.
			sphere_around(meshlet_vertices.iter().map(|&index| {
				let (x, y, z) = positions[index as usize];
				[x, y, z, 0.0]
			})),
		));
		vertex_indices.append(meshlet_vertices);
		triangles.append(meshlet_triangles);
	};

	for triangle in indices.as_chunks::<3>().0 {
		let new_vertices = triangle.iter().filter(|index| !meshlet_vertices.contains(index)).count();
		if meshlet_vertices.len() + new_vertices > VERTEX_COUNT as usize || meshlet_triangles.len() >= TRIANGLE_COUNT as usize {
			flush(&mut meshlet_vertices, &mut meshlet_triangles);
		}
		let mut local_triangle = [0u8; 3];
		for (slot, index) in triangle.iter().enumerate() {
			let local_index = meshlet_vertices.iter().position(|value| value == index).unwrap_or_else(|| {
				meshlet_vertices.push(*index);
				meshlet_vertices.len() - 1
			});
			local_triangle[slot] = local_index as u8;
		}
		meshlet_triangles.push(local_triangle);
	}
	flush(&mut meshlet_vertices, &mut meshlet_triangles);

	let (aabb_min, aabb_extent, radius) = level_bounds(
		corners_around(positions.iter().map(|&(x, y, z)| [x, y, z])),
		meshlets.iter().map(|(_, _, sphere)| *sphere),
	);
	let level = ShaderPrimitiveLod {
		bounds_min_radius: [aabb_min[0], aabb_min[1], aabb_min[2], radius],
		bounds_extent_caster: [aabb_extent[0], aabb_extent[1], aabb_extent[2], radius],
		meshlet_count: meshlets.len() as u32,
		..ShaderPrimitiveLod::default()
	};
	// Generated meshes compute no normal cones, so a cutoff past one keeps every meshlet.
	let meshlets = meshlets
		.into_iter()
		.map(|([vertex_index_offset, triangle_offset], counts, sphere)| {
			ShaderMeshletData::new(
				vertex_index_offset,
				triangle_offset,
				counts,
				sphere,
				aabb_min,
				aabb_extent,
				radius,
				[0.0, 0.0, 1.0],
				2.0,
			)
		})
		.collect();
	(vertex_indices, triangles, meshlets, level)
}

/// Returns the lowest and highest corner of the box around `points`, which lie at infinity without any.
fn corners_around(points: impl Iterator<Item = [f32; 3]>) -> ([f32; 3], [f32; 3]) {
	extend_corners(([f32::INFINITY; 3], [f32::NEG_INFINITY; 3]), points)
}

/// Returns the corners of the box around `points` and the box with the corners `low` and `high`.
fn extend_corners((mut low, mut high): ([f32; 3], [f32; 3]), points: impl Iterator<Item = [f32; 3]>) -> ([f32; 3], [f32; 3]) {
	for point in points {
		for axis in 0..3 {
			low[axis] = low[axis].min(point[axis]);
			high[axis] = high[axis].max(point[axis]);
		}
	}
	(low, high)
}

/// Returns the lowest corner and the extent of the box with the corners `low` and `high`, or zeros when it holds nothing.
fn corner_and_extent((low, high): ([f32; 3], [f32; 3])) -> ([f32; 3], [f32; 3]) {
	if low[0] > high[0] {
		return ([0.0; 3], [0.0; 3]);
	}
	(low, std::array::from_fn(|axis| high[axis] - low[axis]))
}

/// Computes `(aabb_min, aabb_extent, sphere_radius)` enclosing the box with the given corners and every meshlet sphere's
/// center in `spheres`. The sphere is centered at `aabb_min + aabb_extent * 0.5` and its radius is grown with
/// [`level_sphere_radius`] so quantized meshlet spheres round conservatively within it.
fn level_bounds(corners: ([f32; 3], [f32; 3]), spheres: impl Iterator<Item = [f32; 4]> + Clone) -> ([f32; 3], [f32; 3], f32) {
	let corners = extend_corners(corners, spheres.clone().map(|[cx, cy, cz, _]| [cx, cy, cz]));
	let (min, extent) = corner_and_extent(corners);
	let center = [min[0] + extent[0] * 0.5, min[1] + extent[1] * 0.5, min[2] + extent[2] * 0.5];
	let radius = spheres
		.map(|[cx, cy, cz, r]| {
			let d = ((cx - center[0]).powi(2) + (cy - center[1]).powi(2) + (cz - center[2]).powi(2)).sqrt();
			d + r
		})
		.fold(0.0f32, f32::max);
	(min, extent, level_sphere_radius(radius))
}

/// Returns a sphere, as xyz center and w radius, that contains every sphere in `spheres`. Points are spheres of radius
/// zero.
///
/// It centers on the box around the spheres, which keeps it close to the smallest one for the elongated shapes meshes
/// usually have. No spheres give a zero sphere.
fn sphere_around(spheres: impl Iterator<Item = [f32; 4]> + Clone) -> [f32; 4] {
	use maths_rs::{Vec3f, dist, max, min};

	let (mut low, mut high) = (Vec3f::from(f32::INFINITY), Vec3f::from(f32::NEG_INFINITY));
	for [x, y, z, radius] in spheres.clone() {
		low = min(low, Vec3f::new(x, y, z) - radius);
		high = max(high, Vec3f::new(x, y, z) + radius);
	}
	if low.x > high.x {
		return [0.0; 4];
	}
	let center = (low + high) * 0.5;
	let radius = spheres
		.map(|[x, y, z, radius]| dist(Vec3f::new(x, y, z), center) + radius)
		.fold(0.0f32, f32::max);
	[center.x, center.y, center.z, radius]
}

/* Attribute packing */

fn write_unit_vector(destination: &mut [u8; 4], vector: [f32; 3]) {
	*destination = bytemuck::cast(encode_octahedral_normal(vector));
}

fn write_f16_pair(destination: &mut [u8; 4], u: f32, v: f32) {
	*destination = bytemuck::cast([half::f16::from_f32(u).to_bits(), half::f16::from_f32(v).to_bits()]);
}

/// Writes a lightmap UV pair as UNORM16, which shaders decode by dividing by 65,535.
fn write_unorm16_pair(destination: &mut [u8; 4], u: f32, v: f32) {
	let unorm16 = |value: f32| (value.clamp(0.0, 1.0) * u16::MAX as f32).round() as u16;
	*destination = bytemuck::cast([unorm16(u), unorm16(v)]);
}

/// Packs an object-space position within `[bounds_min, bounds_min + bounds_extent]` into 21/21/22-bit UNORM.
pub(crate) fn encode_position_21_21_22(position: [f32; 3], bounds_min: [f32; 3], bounds_extent: [f32; 3]) -> [u32; 2] {
	let quantize = |value: f32, min: f32, extent: f32, max_code: f64| -> u32 {
		if extent > 0.0 {
			let unit = ((value as f64 - min as f64) / extent as f64).clamp(0.0, 1.0);
			(unit * max_code).round() as u32
		} else {
			0
		}
	};
	let qx = quantize(position[0], bounds_min[0], bounds_extent[0], 2_097_151.0);
	let qy = quantize(position[1], bounds_min[1], bounds_extent[1], 2_097_151.0);
	let qz = quantize(position[2], bounds_min[2], bounds_extent[2], 4_194_303.0);
	[qx | (qy << 21), (qy >> 11) | (qz << 10)]
}

/// Packs four non-negative joint weights into four normalized UNORM8 lanes in one `u32`.
pub(crate) fn encode_skinning_weights(weights: [f32; 4]) -> u32 {
	let clamped = weights.map(|w| if w.is_finite() && w > 0.0 { w } else { 0.0 });
	let sum: f32 = clamped.iter().sum();
	let scale = if sum > 0.0 { 255.0 / sum } else { 0.0 };
	let bytes = clamped.map(|w| (w * scale).round().clamp(0.0, 255.0) as u8);
	u32::from_le_bytes(bytes)
}

#[cfg(test)]
mod tests {
	use std::convert::Infallible;

	use math::{Point, Vector};
	use resource_management::ReferenceModel;
	use resource_management::processing::processors::mesh::{
		MeshLodSettings, MeshPrecision, MeshPrimitiveSource, MeshProcessorSession, MeshSettings, NormalPrecision,
	};
	use resource_management::resources::shading::material::VariantModel;
	use resource_management::types::VertexComponent;

	use super::*;
	use crate::rendering::pipelines::visibility::layout::MESHLET_LOCAL_VERTICES;

	/// A rippled square of quads, one unit wide, facing +Z, with this many quads to a side. The ripples leave coarser
	/// levels an error.
	struct Ripples(u32);

	/// The rippled square with positions alone.
	struct BareRipples(Ripples);

	impl MeshPrimitiveSource for BareRipples {
		type Error = Infallible;

		fn material_slot(&self) -> usize {
			self.0.material_slot()
		}

		fn indices(&self) -> Result<impl ExactSizeIterator<Item = Result<u32, Infallible>> + '_, Infallible> {
			self.0.indices()
		}

		fn positions(&self) -> Result<impl ExactSizeIterator<Item = Result<Point<ModelSpace>, Infallible>> + '_, Infallible> {
			self.0.positions()
		}
	}

	impl Ripples {
		fn vertices(&self) -> impl ExactSizeIterator<Item = [f32; 2]> {
			let side = self.0;
			(0..(side + 1) * (side + 1))
				.map(move |vertex| [vertex % (side + 1), vertex / (side + 1)].map(|v| v as f32 / side as f32))
		}
	}

	impl MeshPrimitiveSource for Ripples {
		type Error = Infallible;

		fn material_slot(&self) -> usize {
			0
		}

		fn indices(&self) -> Result<impl ExactSizeIterator<Item = Result<u32, Infallible>> + '_, Infallible> {
			let side = self.0;
			let quads = (0..side * side).flat_map(move |quad| {
				let corner = quad / side * (side + 1) + quad % side;
				let (right, above) = (corner + 1, corner + side + 1);
				[corner, above, right, right, above, above + 1]
			});
			Ok(quads.collect::<Vec<_>>().into_iter().map(Ok))
		}

		fn positions(
			&self,
		) -> Result<
			impl ExactSizeIterator<Item = Result<Point<resource_management::resources::ModelSpace>, Infallible>> + '_,
			Infallible,
		> {
			Ok(self
				.vertices()
				.map(|[x, y]| Ok(Point::new(x, y, 0.02 * (x * 20.0).sin() * (y * 20.0).cos()))))
		}

		fn normals(
			&self,
		) -> Result<
			Option<impl ExactSizeIterator<Item = Result<Vector<resource_management::resources::ModelSpace>, Infallible>> + '_>,
			Infallible,
		> {
			Ok(Some(self.vertices().map(|_| Ok(Vector::new(0.0, 0.0, 1.0)))))
		}

		fn uvs(&self) -> Result<Option<impl ExactSizeIterator<Item = Result<[f32; 2], Infallible>> + '_>, Infallible> {
			Ok(Some(self.vertices().map(Ok)))
		}
	}

	/// Bakes a rippled square with `side` quads to a side with `settings`, and returns the mesh, its payload, and
	/// its stream descriptions.
	fn bake(side: u32, settings: MeshSettings) -> (Mesh, Box<[u8]>, Vec<resource_management::StreamDescription>) {
		bake_source(&Ripples(side), settings)
	}

	/// Bakes `source` as [`bake`] does.
	fn bake_source(
		source: &impl MeshPrimitiveSource<Error = Infallible>,
		settings: MeshSettings,
	) -> (Mesh, Box<[u8]>, Vec<resource_management::StreamDescription>) {
		let layout = [VertexSemantics::Position, VertexSemantics::Normal, VertexSemantics::UV]
			.map(VertexComponent::canonical)
			.to_vec();
		let mut session = MeshProcessorSession::new(layout, None, Vec::new(), settings);
		session.push_primitive(source).unwrap();
		// Only the variant's ID is read here, so its model stays empty.
		let material = ReferenceModel::<VariantModel>::new_serialized("grass.variant", 0, 0, Vec::new(), None);
		let baked = session.finish(&[material]);
		let mesh = Mesh {
			skeleton: None,
			skins: baked.mesh.skins,
			vertex_components: baked.mesh.vertex_components,
			position_step: baked.mesh.position_step,
			streams: baked.mesh.streams,
			materials: baked.mesh.materials,
			primitives: baked.mesh.primitives,
		};
		(mesh, baked.buffer, baked.stream_descriptions)
	}

	/// Returns the settings that make every coarser level of a bake store its own positions.
	fn preserving_area() -> MeshSettings {
		MeshSettings {
			lods: MeshLodSettings {
				preserve_area: Some(true),
				..MeshLodSettings::default()
			},
			..MeshSettings::default()
		}
	}

	/// Verifies a level's sphere contains every meshlet's sphere, so culling the instance never hides a meshlet.
	#[test]
	fn sphere_around_contains_every_sphere() {
		let spheres = [[0.0, 0.0, 0.0, 1.0], [10.0, 0.0, 0.0, 0.5], [3.0, -4.0, 2.0, 2.0]];

		let [x, y, z, radius] = sphere_around(spheres.iter().copied());

		for [mx, my, mz, meshlet_radius] in spheres {
			let distance = ((mx - x).powi(2) + (my - y).powi(2) + (mz - z).powi(2)).sqrt();
			assert!(
				distance + meshlet_radius <= radius + 1e-5,
				"Sphere {:?} leaves the enclosing sphere {:?}.",
				[mx, my, mz, meshlet_radius],
				[x, y, z, radius]
			);
		}
		assert_eq!(sphere_around(std::iter::empty()), [0.0; 4]);
	}

	/// Prepares `levels` of the rippled square baked with every coarser level storing its own positions, and checks the
	/// result with the mesh and payload it came from.
	fn prepared_preserving_area(levels: PreparedLevels<'_>, check: impl FnOnce(&Mesh, &[u8], &mut PreparedMesh)) {
		prepared(bake(32, preserving_area()), levels, check);
	}

	/// Prepares `levels` of a baked square, filling the plan's read targets straight from the payload, and checks the
	/// result with the mesh and payload it came from.
	fn prepared(
		(mesh, payload, descriptions): (Mesh, Box<[u8]>, Vec<resource_management::StreamDescription>),
		levels: PreparedLevels<'_>,
		check: impl FnOnce(&Mesh, &[u8], &mut PreparedMesh),
	) {
		// The arena is reused between loads, so it starts with the bytes of another one.
		let mut bytes = vec![0xA5u8; 1 << 22];
		let executor = resource_management::r#async::Executor::new().expect("preparation test executor");
		executor.block_on(async {
			let (staging, worker) = UploadStagingArena::new_for_test(&mut bytes);
			resource_management::r#async::spawn(worker.run()).detach();
			let plan = ResourcePlan::new(&mesh, levels, true, false).expect("the baked square should plan");
			let mut lease = allocate_staging(&staging, plan.backing_size)
				.await
				.expect("the lease should fit");
			let (source, _) = lease.bytes_mut().split_at_mut(plan.source_size);
			for mut target in plan.read_targets(source) {
				let description = descriptions
					.iter()
					.find(|description| description.name() == target.name())
					.expect("every planned stream is baked");
				target
					.buffer_mut()
					.copy_from_slice(&payload[description.offset()..][..description.size()]);
			}
			let mut prepared =
				PreparedMesh::from_loaded(plan, &mesh, levels, lease, Box::default(), 0).expect("the square should prepare");
			check(&mesh, &payload, &mut prepared);
		});
	}

	/// Returns the positions `level` of the only primitive of `mesh` draws instead of the shared ones.
	fn level_positions(mesh: &Mesh, payload: &[u8], level: usize) -> Vec<[f32; 3]> {
		let stored = mesh
			.stream_bytes(&mesh.primitives[0], payload, Streams::LevelPositions, level as u8)
			.expect("the level holds its own positions");
		let stored = stored.as_chunks().0.iter();
		stored.map(|stored| decode_position(stored, mesh.position_step)).collect()
	}

	/// Every level of the square's only primitive but its coarsest.
	const FINER: [LodLoad; 1] = [LodLoad {
		primitive: 0,
		finest: 0,
		coarsest: NO_COARSER_LEVEL,
		block: None,
	}];

	/// Reads the level records of `prepared` as they are in its staging lease.
	fn level_records(prepared: &PreparedMesh) -> Vec<ShaderPrimitiveLod> {
		bytemuck::pod_collect_to_vec(&prepared.staging.bytes()[prepared.streams.levels.clone()])
	}

	/// Verifies a placed block's records carry their levels' errors and link each level to the next coarser one where
	/// it landed, and the block's coarsest to the record it was placed with.
	#[test]
	fn a_placed_blocks_levels_link_from_fine_to_coarse_and_end_at_the_base_record() {
		prepared_preserving_area(PreparedLevels::Finer(&FINER), |mesh, _, prepared| {
			let lods = &mesh.primitives[0].lods;
			let elements = prepared.primitives[0].elements.clone();
			// The block lands 100 records into the level stream, and the primitive's coarsest level is record 7.
			let placed = MeshRanges {
				levels: 100..100 + elements.levels.len() as u32,
				..elements.clone()
			};
			prepared.place_records(&elements, &placed, 7);

			let records = level_records(prepared);
			assert_eq!(records.len(), lods.len() - 1);
			for (level, record) in records.iter().enumerate() {
				assert_eq!(record.error, lods[level].error, "level {level} carries its error");
				let coarser = if level + 1 < records.len() {
					100 + level as u32 + 1
				} else {
					7
				};
				assert_eq!(record.coarser, coarser, "level {level} links to the next coarser level");
			}
		});
	}

	#[test]
	fn levels_with_their_own_positions_draw_them_over_the_shared_attributes() {
		prepared_preserving_area(PreparedLevels::Finer(&FINER), |mesh, payload, prepared| {
			let (bytes, streams) = (prepared.staging.bytes(), &prepared.streams);
			let lods = &mesh.primitives[0].lods;
			assert!(lods.len() >= 3, "the square should hold finer levels besides its coarsest");
			let positions: Vec<[f32; 3]> = bytemuck::pod_collect_to_vec(&bytes[streams.positions.clone()]);
			let normals: Vec<[u16; 2]> = bytemuck::pod_collect_to_vec(&bytes[streams.normals.clone()]);
			let uvs: Vec<[u8; 4]> = bytemuck::pod_collect_to_vec(&bytes[streams.uvs.clone()]);
			let records: Vec<ShaderPrimitiveLod> = bytemuck::pod_collect_to_vec(&bytes[streams.levels.clone()]);
			// Finer holds every level but the coarsest, finest first.
			assert_eq!(records.len(), lods.len() - 1);

			// Full detail draws the shared run.
			assert_eq!(records[0].vertex_base, 0);
			let mut bases = vec![records[0].vertex_base];
			for (level, record) in records.iter().enumerate().skip(1) {
				let count = lods[level].vertex_count as usize;
				let base = record.vertex_base as usize;
				let own = level_positions(mesh, payload, level);
				assert_eq!(
					&positions[base..][..count],
					own.as_slice(),
					"level {level} draws its own positions"
				);
				assert_eq!(
					&normals[base..][..count],
					&normals[..count],
					"level {level} keeps the shared normals"
				);
				assert_eq!(&uvs[base..][..count], &uvs[..count], "level {level} keeps the shared UVs");
				bases.push(record.vertex_base);
			}
			bases.sort_unstable();
			bases.dedup();
			assert_eq!(bases.len(), records.len(), "each level draws a run of its own");
		});
	}

	/// Verifies the finest held level leaves the shared positions alone while a coarser held level draws them, as one a
	/// model authors does.
	#[test]
	fn a_level_with_its_own_positions_leaves_a_coarser_level_the_shared_ones() {
		let (mut mesh, payload, descriptions) = bake(64, preserving_area());
		let shared_level = 2u8;
		assert!(
			mesh.primitives[0].lods.len() > 3,
			"the square should have two levels between its first and last"
		);
		mesh.primitives[0]
			.streams
			.retain(|stream| (stream.stream_type, stream.level) != (Streams::LevelPositions, shared_level));
		let held = [LodLoad {
			primitive: 0,
			finest: 1,
			coarsest: NO_COARSER_LEVEL,
			block: None,
		}];

		prepared(
			(mesh, payload, descriptions),
			PreparedLevels::Finer(&held),
			|mesh, payload, prepared| {
				let positions: Vec<[f32; 3]> =
					bytemuck::pod_collect_to_vec(&prepared.staging.bytes()[prepared.streams.positions.clone()]);
				let records = level_records(prepared);
				let drawn = |level: usize| {
					let count = mesh.primitives[0].lods[level].vertex_count as usize;
					&positions[records[level - 1].vertex_base as usize..][..count]
				};

				assert_eq!(drawn(1), level_positions(mesh, payload, 1));
				let levels = (shared_level..mesh.primitives[0].lods.len() as u8).rev();
				let shared = levels.filter_map(|level| mesh.positions(&mesh.primitives[0], payload, level));
				assert_eq!(drawn(shared_level as usize), shared.flatten().collect::<Vec<_>>());
			},
		);
	}

	/// Verifies a mesh baked to keep its normals' full precision prepares the octahedral ones the shaders read.
	#[test]
	fn full_precision_normals_prepare_as_the_octahedral_ones() {
		let normals = |normals| {
			let settings = MeshSettings {
				precision: MeshPrecision {
					normals,
					..MeshPrecision::default()
				},
				..MeshSettings::default()
			};
			let mut read = Vec::new();
			prepared(bake(8, settings), PreparedLevels::Finest, |_, _, prepared| {
				read = prepared.staging.bytes()[prepared.streams.normals.clone()].to_vec();
			});
			read
		};

		let octahedral = normals(NormalPrecision::Octahedral);
		assert!(!octahedral.is_empty());
		assert_eq!(octahedral, normals(NormalPrecision::Full));
	}

	/// Verifies a base block's coarsest level alone draws its own positions in the shared run, and once placed carries
	/// its error and links to no coarser level.
	#[test]
	fn a_mesh_with_positions_alone_gets_smooth_normals_and_zero_uvs_and_shades_by_face() {
		for settings in [MeshSettings::default(), preserving_area()] {
			prepared(
				bake_source(&BareRipples(Ripples(32)), settings),
				PreparedLevels::Finer(&FINER),
				|_, _, prepared| {
					assert!(level_records(prepared).iter().all(|level| level.face_normals == 1));
					let bytes = prepared.staging.bytes();
					let streams = &prepared.streams;
					let vertices = prepared.counts.vertices as usize;
					assert!(bytes[streams.uvs.clone()][..vertices * 4].iter().all(|&byte| byte == 0));
					let positions: Vec<[f32; 3]> = bytemuck::pod_collect_to_vec(&bytes[streams.positions.clone()]);
					let normals: Vec<[u16; 2]> = bytemuck::pod_collect_to_vec(&bytes[streams.normals.clone()]);
					let inside = |v: f32| (0.05..0.95).contains(&v);
					for (&[x, y, _], &normal) in positions.iter().zip(&normals[..vertices]) {
						let normal = resource_management::resources::geometry::streams::decode_octahedral_normal(normal);
						// The surface is z = 0.02 sin(20x) cos(20y), seen from +Z.
						let slope = [
							0.4 * (x * 20.0).cos() * (y * 20.0).cos(),
							-0.4 * (x * 20.0).sin() * (y * 20.0).sin(),
						];
						let expected = Vector::<ModelSpace>::new(-slope[0], -slope[1], 1.0)
							.normalized()
							.unwrap()
							.into_vector();
						let cosine = expected.dot(Vector::from_array(normal));
						if inside(x) && inside(y) {
							assert!(cosine > 0.97, "{normal:?} at {x}, {y} should be near {expected:?}");
						}
					}
				},
			);
		}
		prepared(
			bake(32, MeshSettings::default()),
			PreparedLevels::Finer(&FINER),
			|_, _, prepared| {
				assert!(level_records(prepared).iter().all(|level| level.face_normals == 0));
			},
		);
	}

	#[test]
	fn the_coarsest_level_alone_draws_its_own_positions_in_the_shared_run() {
		prepared_preserving_area(PreparedLevels::Coarsest, |mesh, payload, prepared| {
			let (bytes, streams) = (prepared.staging.bytes(), &prepared.streams);
			let coarsest = mesh.primitives[0].lods.len() - 1;
			let positions: Vec<[f32; 3]> = bytemuck::pod_collect_to_vec(&bytes[streams.positions.clone()]);
			let own = level_positions(mesh, payload, coarsest);
			let records = level_records(prepared);

			assert_eq!(records.len(), 1);
			assert_eq!(records[0].vertex_base, 0);
			// The coarsest level's flat triangles index this run, so rays hit the positions it draws.
			assert_eq!(positions, own);

			let elements = prepared.primitives[0].elements.clone();
			let placed = MeshRanges {
				levels: 100..101,
				..elements.clone()
			};
			prepared.place_records(&elements, &placed, NO_COARSER_LEVEL);
			let records = level_records(prepared);
			let error = mesh.primitives[0].lods[coarsest].error;
			assert_eq!((records[0].error, records[0].coarser), (error, NO_COARSER_LEVEL));
		});
	}

	/// Prepares a generated sphere with or without the meshlet vertex stream, on a staging arena of its own.
	fn prepared_sphere(meshlet_vertices: bool, check: impl FnOnce(&PreparedMesh)) {
		use crate::rendering::mesh::generator::SphereMeshGenerator;

		let mut bytes = vec![0u8; 1 << 20];
		let executor = resource_management::r#async::Executor::new().expect("preparation test executor");
		executor.block_on(async {
			let (staging, worker) = UploadStagingArena::new_for_test(&mut bytes);
			resource_management::r#async::spawn(worker.run()).detach();
			let prepared = PreparedMesh::generated(&SphereMeshGenerator::from_radius(2.0), staging, false, meshlet_vertices)
				.await
				.expect("a generated sphere should prepare");
			check(&prepared);
		});
	}

	#[test]
	fn meshlet_vertices_repeat_each_meshlets_vertices_in_its_own_order() {
		prepared_sphere(true, |prepared| {
			let (bytes, streams) = (prepared.staging.bytes(), &prepared.streams);
			let level: ShaderPrimitiveLod = bytemuck::pod_read_unaligned(&bytes[streams.levels.clone()]);
			let aabb_min = level.aabb_min();
			let aabb_extent = level.aabb_extent();
			let meshlets: Vec<ShaderMeshletData> = bytemuck::pod_collect_to_vec(&bytes[streams.meshlets.clone()]);
			let indices: Vec<u16> = bytemuck::pod_collect_to_vec(&bytes[streams.vertex_indices.clone()]);
			let positions: Vec<[f32; 3]> = bytemuck::pod_collect_to_vec(&bytes[streams.positions.clone()]);
			let normals: Vec<[u16; 2]> = bytemuck::pod_collect_to_vec(&bytes[streams.normals.clone()]);
			let uvs: Vec<[u8; 4]> = bytemuck::pod_collect_to_vec(&bytes[streams.uvs.clone()]);
			let local: Vec<ShaderMeshletVertex> = bytemuck::pod_collect_to_vec(&bytes[streams.meshlet_vertices.clone()]);

			assert_eq!(local.len(), indices.len());
			assert!(meshlets.len() > 1, "the sphere should need several meshlets");
			for meshlet in &meshlets {
				assert_ne!(meshlet.vertex_info & MESHLET_LOCAL_VERTICES, 0);
				let first = level.first_vertex_index + meshlet.vertex_index_offset();
				for entry in first..first + meshlet.vertex_count() {
					let (vertex, source) = (local[entry as usize], indices[entry as usize] as usize);
					let raw = [
						vertex.packed[0] & 0x3FFF,
						(vertex.packed[0] >> 14) & 0x3FFF,
						(vertex.packed[0] >> 28) | ((vertex.packed[1] & 0x3FF) << 4),
					];
					for axis in 0..3 {
						let decoded = aabb_min[axis] + (raw[axis] as f32 / 16383.0) * aabb_extent[axis];
						let tolerance = aabb_extent[axis] / 16383.0 * 0.51;
						assert!(
							(decoded - positions[source][axis]).abs() <= tolerance,
							"{decoded} is not {}",
							positions[source][axis]
						);
					}
					assert_eq!(vertex.uv, uvs[source]);
					let nx = (vertex.packed[1] >> 10) & 2047;
					let ny = vertex.packed[1] >> 21;
					let decoded_normal = [((nx << 5) | (nx >> 6)) as u16, ((ny << 5) | (ny >> 6)) as u16];
					for axis in 0..2 {
						assert!(
							decoded_normal[axis].abs_diff(normals[source][axis]) <= 32,
							"{:?} vs {:?}",
							decoded_normal,
							normals[source]
						);
					}
				}
			}
		});
	}

	#[test]
	fn a_mesh_prepared_without_meshlet_vertices_marks_no_meshlet() {
		prepared_sphere(false, |prepared| {
			let (bytes, streams) = (prepared.staging.bytes(), &prepared.streams);
			let meshlets: Vec<ShaderMeshletData> = bytemuck::pod_collect_to_vec(&bytes[streams.meshlets.clone()]);

			assert!(streams.meshlet_vertices.is_empty());
			assert!(
				meshlets
					.iter()
					.all(|meshlet| meshlet.vertex_info & MESHLET_LOCAL_VERTICES == 0)
			);
		});
	}
}
