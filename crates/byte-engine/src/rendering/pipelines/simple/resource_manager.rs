//! Loader-thread mesh residency and shared scene storage for the Simple pipeline.
//!
//! Use this module as the smallest concrete guide for implementing
//! [`crate::rendering::resources::loading`] in another renderer. Simple supports
//! generated meshes and baked static meshes. It consumes only positions and
//! full-detail triangles, converts triangles to one mesh-local `u32` index
//! stream, and has no texture path. These are renderer capabilities, not restrictions of
//! the shared loader.
//!
//! # From scene request to residency
//!
//! [`super::PipelineManager::request_mesh`] derives a renderer-independent
//! [`MeshKey`], coalesces it through [`SimpleLoader`], and retains each scene
//! instance as pending. A loader lane resolves the owned [`MeshSource`], writes
//! Simple's streams into a [`StagingLease`], reserves renderer-owned buffer
//! offsets, and waits for the loader to copy them before reporting
//! [`ResidentSimpleMesh`]. The manager then creates every pending instance for
//! that key.
//!
//! # Adapt this example
//!
//! Replace [`MeshSource`] and the private prepared value with the inputs and
//! transfer layout your renderer needs. Keep GPU placement inside the loader
//! integration and publish only values whose transfers have completed. Wire the
//! resulting manager during application startup as shown by
//! `crate::application::graphics::GraphicsApplication::setup_simple_render_pipeline`.

#![expect(
	clippy::disallowed_types,
	reason = "Not given one owner yet; see \"Give the remaining shared state one owner\" in todo.md"
)]

use std::{
	ops::Range,
	sync::{Arc, Mutex},
};

use ghi::context::ContextCreate as _;
use resource_management::{
	Reference,
	resource::ReadTargets,
	resources::geometry::{
		mesh::Mesh as ResourceMesh,
		streams::{MESHLET_RECORD_SIZE, POSITION_SIZE, decode_position, visit_triangles},
	},
	types::{IndexStreamTypes, Streams, VertexSemantics},
};
use smallvec::smallvec;

use crate::{
	core::EntityHandle,
	rendering::{
		mesh::generator::{GeneratedIndexError, MeshGenerator, validate_triangle_indices},
		resources::loading::{BufferRegion, LoadError, LoadPipeline, Loader, LoaderClient, LoaderLane},
		resources::loading::{StagingLease, UploadStagingArena},
		scene::renderable::mesh::{MeshKey, MeshSource},
	},
};

pub(super) const SIMPLE_VERTEX_CAPACITY: usize = 1024 * 1024;
pub(super) const SIMPLE_INDEX_CAPACITY: usize = 1024 * 1024;
const POSITION_STRIDE: usize = std::mem::size_of::<(f32, f32, f32)>();
/// The bytes of one drawn index, which is local to the whole mesh, so a mesh may hold more vertices than 16 bits reach.
const INDEX_STRIDE: usize = std::mem::size_of::<u32>();
const SIMPLE_LOADER_LANE_COUNT: usize = 1;
/// A single lane is a general lane, which takes needed requests first.
const SIMPLE_LOADER_BACKGROUND_LANE_COUNT: usize = 1;
const SIMPLE_LOADER_RESULT_CAPACITY: usize = 64;

/// The `PreparedSimpleMesh` struct keeps Simple-formatted transfer bytes alive until its lane finishes the copies.
///
/// The staging ranges are relative to the lease. The loader retains this value
/// until the GPU stops reading it, then returns its [`StagingLease`]
/// automatically.
struct PreparedSimpleMesh {
	staging: StagingLease,
	positions: Range<usize>,
	indices: Range<usize>,
	vertex_count: usize,
	index_count: usize,
}

/// The `ResidentSimpleMesh` struct locates geometry whose loader transfer has completed, so scene instances can draw it.
///
/// Distinct meshes never share a range, so equal values name the same mesh.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub(crate) struct ResidentSimpleMesh {
	pub(super) index_count: usize,
	pub(super) base_vertex: usize,
	pub(super) base_index: usize,
}

/// The `SimpleLoader` struct owns all resource loading and GPU placement for the Simple pipeline.
pub(crate) struct SimpleLoader {
	resources: EntityHandle<resource_management::ResourceManager>,
	store: SharedSimpleResourceStore,
	/// The store's position buffer, as the loader context imported it.
	vertex_positions: ghi::BaseBufferHandle,
	/// The store's index buffer, as the loader context imported it.
	indices: ghi::BaseBufferHandle,
}

pub(crate) type SimpleLoaderClient = LoaderClient<SimpleLoader>;
pub(crate) type SimpleLoaderLane = LoaderLane<SimpleLoader>;
pub(crate) type SharedSimpleResourceStore = Arc<Mutex<SimpleResourceStore>>;

impl SimpleLoader {
	/// Creates the Simple pipeline's loader client and lane.
	///
	/// `render` is the context that created `store`'s buffers. The loader imports them so its copies append to
	/// them. Run the returned lane on the loading thread.
	pub(crate) fn spawn(
		loader: &mut Loader,
		render: &mut ghi::implementation::Context,
		resources: EntityHandle<resource_management::ResourceManager>,
		store: SharedSimpleResourceStore,
	) -> (SimpleLoaderClient, Vec<SimpleLoaderLane>) {
		let (vertex_positions, indices) = {
			let store = store.lock().unwrap_or_else(|error| error.into_inner());
			(store.vertex_positions_buffer, store.indices_buffer)
		};
		let vertex_positions = loader.import_buffer(render.share_buffer(vertex_positions)).into();
		let indices = loader.import_buffer(render.share_buffer(indices)).into();
		loader.spawn(
			Self {
				resources,
				store,
				vertex_positions,
				indices,
			},
			SIMPLE_LOADER_LANE_COUNT,
			SIMPLE_LOADER_BACKGROUND_LANE_COUNT,
			SIMPLE_LOADER_RESULT_CAPACITY,
		)
	}
}

impl LoadPipeline for SimpleLoader {
	type Key = MeshKey;
	type Request = MeshSource;
	type Resident = ResidentSimpleMesh;

	fn key(request: &Self::Request) -> Self::Key {
		request.key()
	}

	/// Resolves, converts, places, and uploads one mesh before publishing it.
	async fn load(&self, request: MeshSource, lane: &mut LoaderLane<Self>) -> Result<ResidentSimpleMesh, LoadError> {
		let staging = lane.staging().clone();
		let prepared = match request {
			MeshSource::Generated(generator) => prepare_generated_mesh(generator.as_ref(), staging).await,
			MeshSource::Resource(id) => {
				let resource = self
					.resources
					.request::<ResourceMesh>(&id)
					.await
					.map_err(|source| LoadError(SimpleMeshError::ResourceRequest { id, source }.to_string()))?;
				prepare_resource_mesh(resource, staging).await
			}
		}
		.map_err(|error| LoadError(error.to_string()))?;

		let mesh = self
			.store
			.lock()
			.unwrap_or_else(|error| error.into_inner())
			.reserve_mesh(prepared.vertex_count, prepared.index_count)
			.map_err(|error| LoadError(error.to_string()))?;
		let regions = smallvec![
			BufferRegion {
				offset: prepared.positions.start,
				destination: self.vertex_positions,
				destination_offset: mesh.base_vertex * POSITION_STRIDE,
				size: prepared.positions.len(),
			},
			BufferRegion {
				offset: prepared.indices.start,
				destination: self.indices,
				destination_offset: mesh.base_index * INDEX_STRIDE,
				size: prepared.indices.len(),
			},
		];
		lane.upload(prepared.staging, [], regions).await?;
		Ok(mesh)
	}
}

/// The `SimpleResourceStore` struct centralizes Simple's GPU placement policy for the loader lanes.
///
/// Simple chooses fixed, append-only parallel position and index buffers. Loader
/// lanes reserve mesh ranges here; scene instances belong to the pipeline manager.
pub(crate) struct SimpleResourceStore {
	pub(super) vertex_positions_buffer: ghi::BufferHandle<[[f32; 3]; SIMPLE_VERTEX_CAPACITY]>,
	pub(super) indices_buffer: ghi::BufferHandle<[u32; SIMPLE_INDEX_CAPACITY]>,
	/// The first free vertex of the position buffer.
	vertex_cursor: usize,
	/// The first free index of the index buffer.
	index_cursor: usize,
}

impl SimpleResourceStore {
	/// Creates fixed renderer-owned geometry buffers and empty allocation state.
	///
	/// Share this store between the loader and pipeline manager.
	pub(crate) fn new(context: &mut ghi::implementation::Context) -> Self {
		let vertex_positions_buffer = context.build_buffer(
			ghi::resources::buffer::Builder::new(ghi::Uses::Vertex | ghi::Uses::TransferDestination).name("Vertex Positions"),
		);
		let indices_buffer = context.build_buffer(
			ghi::resources::buffer::Builder::new(ghi::Uses::Index | ghi::Uses::TransferDestination).name("Indices"),
		);

		Self {
			vertex_positions_buffer,
			indices_buffer,
			vertex_cursor: 0,
			index_cursor: 0,
		}
	}

	/// Reserves room for one mesh in Simple's parallel position and index streams.
	///
	/// Both capacities are checked before either cursor moves. The loader publishes the mesh only after its
	/// copies into the returned ranges completed.
	fn reserve_mesh(&mut self, vertex_count: usize, index_count: usize) -> Result<ResidentSimpleMesh, SimpleMeshError> {
		let vertex_end = self
			.vertex_cursor
			.checked_add(vertex_count)
			.filter(|end| *end <= SIMPLE_VERTEX_CAPACITY)
			.ok_or(SimpleMeshError::VertexCapacity)?;
		let index_end = self
			.index_cursor
			.checked_add(index_count)
			.filter(|end| *end <= SIMPLE_INDEX_CAPACITY)
			.ok_or(SimpleMeshError::IndexCapacity)?;
		let mesh = ResidentSimpleMesh {
			index_count,
			base_vertex: self.vertex_cursor,
			base_index: self.index_cursor,
		};
		self.vertex_cursor = vertex_end;
		self.index_cursor = index_end;
		Ok(mesh)
	}
}

// Define each static failure and its recovery hint once while retaining a typed error API.
macro_rules! simple_mesh_errors {
	($($variant:ident => $message:literal),+ $(,)?) => {
		/// Errors produced while preparing or storing one simple-pipeline mesh.
		#[derive(Debug)]
		pub(crate) enum SimpleMeshError {
			ResourceRequest { id: Arc<str>, source: resource_management::RequestError },
			$($variant),+
		}

		impl std::fmt::Display for SimpleMeshError {
			fn fmt(&self, formatter: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
				match self {
					Self::ResourceRequest { id, source } => write!(formatter, "Could not load simple mesh '{id}'. {source}"),
					$(Self::$variant => formatter.write_str($message)),+
				}
			}
		}
	};
}

simple_mesh_errors! {
	MissingPositionStream => "Simple mesh has no position stream. The most likely cause is that the resource was baked without vertex positions.",
	MissingIndexStream => "Simple mesh has no triangle-index stream. The most likely cause is that the resource was baked without triangle indices.",
	InvalidPositionStream => "Simple mesh position data is invalid. The most likely cause is malformed position stream metadata.",
	InvalidIndexStream => "Simple mesh index data is invalid. The most likely cause is malformed triangle-index stream metadata.",
	InvalidPrimitiveLayout => "Simple mesh primitive layout is invalid. The most likely cause is overlapping or incomplete baked primitive ranges.",
	UnsupportedMeshFeatures => "Simple mesh uses unsupported geometry features. The most likely cause is a transformed, skinned, or quantized baked primitive.",
	IndexOutOfRange => "Simple mesh index is outside its primitive. The most likely cause is corrupt generated or baked triangle data.",
	IndexLimit => "Simple mesh exceeds the u32 index limit. The most likely cause is generated geometry with an index past what 32 bits hold. Split the geometry into several meshes.",
	StagingCapacity => "Simple mesh exceeds upload staging capacity. The most likely cause is geometry larger than the configured asynchronous upload arena.",
	ResourceLoad => "Simple mesh bytes could not be loaded. The most likely cause is missing, compressed, or corrupt resource payload data.",
	VertexCapacity => "Simple vertex storage is full. The most likely cause is resident geometry exceeding the fixed vertex capacity.",
	IndexCapacity => "Simple index storage is full. The most likely cause is resident geometry exceeding the fixed index capacity."
}

impl std::error::Error for SimpleMeshError {}

struct ResourcePrimitiveLayout {
	vertex_offset: usize,
	vertex_count: usize,
	/// How many of the vertices the levels coarser than full detail use.
	coarser_vertex_count: u32,
	/// The primitive's bytes of each stream in [`TRIANGLE_STREAMS`].
	triangle_slices: [Range<usize>; 3],
	/// The primitive's position bytes in each level's stream, coarsest level first, which is its vertex order.
	position_slices: Vec<(u8, Range<usize>)>,
}

struct ResourceMeshLayout {
	position_step: f32,
	/// The size of each detail level's position stream, finest first; zero for a level without one.
	level_position_sizes: Vec<usize>,
	position_size: usize,
	/// The size of each stream in [`TRIANGLE_STREAMS`].
	triangle_stream_sizes: [usize; 3],
	primitives: Vec<ResourcePrimitiveLayout>,
}

impl ResourceMeshLayout {
	/// Returns how many indices the mesh draws with: one for each triangle corner, which is a byte.
	fn index_count(&self) -> usize {
		self.triangle_stream_sizes[2]
	}
}

/// The full-detail streams that hold a mesh's triangles, each with its name and the size of its elements.
const TRIANGLE_STREAMS: [(Streams, &str, usize); 3] = [
	(Streams::Meshlets, "level[0].Meshlets", MESHLET_RECORD_SIZE),
	(
		Streams::Indices(IndexStreamTypes::VertexIndices),
		"level[0].VertexIndices",
		std::mem::size_of::<u16>(),
	),
	(
		Streams::Indices(IndexStreamTypes::MeshletTriangles),
		"level[0].MeshletTriangles",
		std::mem::size_of::<u8>(),
	),
];

/// Validates the baked ranges needed to collapse every resource primitive into one Simple draw.
fn resource_mesh_layout(mesh: &ResourceMesh) -> Result<ResourceMeshLayout, SimpleMeshError> {
	let mut position_components = mesh
		.vertex_components
		.iter()
		.filter(|component| component.semantic == VertexSemantics::Position);
	let position_component = position_components.next().ok_or(SimpleMeshError::InvalidPositionStream)?;
	if position_component.channel != 0 || position_component.format != "vec3i" || position_components.next().is_some() {
		return Err(SimpleMeshError::InvalidPositionStream);
	}
	if mesh.skeleton.is_some()
		|| !mesh.skins.is_empty()
		|| mesh
			.primitives
			.iter()
			.any(|primitive| primitive.transform_node.is_some() || primitive.skin.is_some())
	{
		return Err(SimpleMeshError::UnsupportedMeshFeatures);
	}
	// Simple draws full detail, which needs every level's vertices: each level stores the vertices it adds.
	let position_type = Streams::Vertices(VertexSemantics::Position);
	let level_positions = (0..mesh.level_count())
		.map(|level| mesh.stream(position_type, level))
		.collect::<Vec<_>>();
	if level_positions.iter().all(Option::is_none) {
		return Err(SimpleMeshError::MissingPositionStream);
	}
	if level_positions
		.iter()
		.flatten()
		.any(|positions| positions.stride != POSITION_SIZE || positions.size % POSITION_SIZE != 0)
	{
		return Err(SimpleMeshError::InvalidPositionStream);
	}
	let mut triangle_stream_sizes = [0; 3];
	for (size, (stream_type, _, stride)) in triangle_stream_sizes.iter_mut().zip(TRIANGLE_STREAMS) {
		let stream = mesh.stream(stream_type, 0).ok_or(SimpleMeshError::MissingIndexStream)?;
		if stream.stride != stride || stream.size % stride != 0 {
			return Err(SimpleMeshError::InvalidIndexStream);
		}
		*size = stream.size;
	}
	let level_position_sizes = level_positions
		.iter()
		.map(|positions| positions.map_or(0, |positions| positions.size))
		.collect::<Vec<_>>();
	let position_size = level_position_sizes.iter().sum::<usize>();

	// Each level's streams list the primitives in order, so every primitive's slice must start where the previous
	// primitive's slice of that level ended.
	let mut expected_level_offsets = vec![0usize; level_positions.len()];
	let mut expected_vertex_offset = 0usize;
	let mut expected_triangle_offsets = [0usize; 3];
	let mut primitives = Vec::with_capacity(mesh.primitives.len());
	for primitive in &mesh.primitives {
		let mut triangle_slices: [Range<usize>; 3] = Default::default();
		for ((slice, expected_offset), (stream_type, ..)) in triangle_slices
			.iter_mut()
			.zip(&mut expected_triangle_offsets)
			.zip(TRIANGLE_STREAMS)
		{
			let stream = primitive
				.stream(stream_type, 0)
				.filter(|stream| stream.offset == *expected_offset)
				.ok_or(SimpleMeshError::InvalidPrimitiveLayout)?;
			*slice = stream.offset..stream.offset + stream.size;
			*expected_offset = slice.end;
		}
		let mut position_slices = Vec::with_capacity(primitive.lods.len());
		let mut primitive_vertex_size = 0usize;
		for level in (0..primitive.lods.len() as u8).rev() {
			let Some(slice) = primitive.stream(position_type, level) else {
				continue;
			};
			let expected_offset = expected_level_offsets
				.get_mut(level as usize)
				.ok_or(SimpleMeshError::InvalidPrimitiveLayout)?;
			if slice.offset != *expected_offset || slice.stride != POSITION_SIZE || slice.size % POSITION_SIZE != 0 {
				return Err(SimpleMeshError::InvalidPrimitiveLayout);
			}
			*expected_offset += slice.size;
			primitive_vertex_size += slice.size;
			position_slices.push((level, slice.offset..slice.offset + slice.size));
		}
		if primitive_vertex_size != primitive.vertex_count as usize * POSITION_SIZE {
			return Err(SimpleMeshError::InvalidPrimitiveLayout);
		}
		primitives.push(ResourcePrimitiveLayout {
			vertex_offset: expected_vertex_offset / POSITION_SIZE,
			vertex_count: primitive.vertex_count as usize,
			coarser_vertex_count: primitive.coarser_vertex_count(0),
			triangle_slices,
			position_slices,
		});
		expected_vertex_offset += primitive_vertex_size;
	}
	if expected_level_offsets != level_position_sizes || expected_triangle_offsets != triangle_stream_sizes {
		return Err(SimpleMeshError::InvalidPrimitiveLayout);
	}

	Ok(ResourceMeshLayout {
		position_step: mesh.position_step,
		level_position_sizes,
		position_size,
		triangle_stream_sizes,
		primitives,
	})
}

/// Builds the exact Simple staging layout from generated geometry.
async fn prepare_generated_mesh(
	generator: &dyn MeshGenerator,
	staging: Arc<UploadStagingArena>,
) -> Result<PreparedSimpleMesh, SimpleMeshError> {
	let positions = generator.positions();
	let source_indices = generator.indices();
	validate_triangle_indices(&source_indices, positions.len()).map_err(|error| match error {
		GeneratedIndexError::NotTriangles => SimpleMeshError::InvalidIndexStream,
		GeneratedIndexError::OutOfRange { .. } => SimpleMeshError::IndexOutOfRange,
		GeneratedIndexError::IndexLimit { .. } => SimpleMeshError::IndexLimit,
	})?;
	let position_size = positions
		.len()
		.checked_mul(POSITION_STRIDE)
		.ok_or(SimpleMeshError::StagingCapacity)?;
	let index_size = source_indices
		.len()
		.checked_mul(INDEX_STRIDE)
		.ok_or(SimpleMeshError::StagingCapacity)?;
	let index_start = position_size.next_multiple_of(4);
	let byte_count = index_start.checked_add(index_size).ok_or(SimpleMeshError::StagingCapacity)?;
	let mut staging = staging
		.allocate(byte_count, 256)
		.await
		.ok_or(SimpleMeshError::StagingCapacity)?;
	let bytes = staging.bytes_mut();
	for (destination, &(x, y, z)) in bytes[..position_size]
		.as_chunks_mut::<POSITION_STRIDE>()
		.0
		.iter_mut()
		.zip(positions.iter())
	{
		*destination = bytemuck::cast([x, y, z]);
	}
	for (destination, &index) in bytes[index_start..][..index_size]
		.as_chunks_mut::<INDEX_STRIDE>()
		.0
		.iter_mut()
		.zip(source_indices.iter())
	{
		destination.copy_from_slice(&index.to_ne_bytes());
	}

	Ok(PreparedSimpleMesh {
		staging,
		positions: 0..position_size,
		indices: index_start..index_start + index_size,
		vertex_count: positions.len(),
		index_count: source_indices.len(),
	})
}

/// Loads and converts only the baked streams consumed by the Simple renderer.
///
/// Every level's position stream and full detail's triangle streams load into the front of the staging lease. Each
/// primitive's positions are then gathered behind them in its vertex order, so the copied positions list every
/// primitive's vertices one after another, and its triangles after those.
async fn prepare_resource_mesh(
	mut resource: Reference<ResourceMesh>,
	staging: Arc<UploadStagingArena>,
) -> Result<PreparedSimpleMesh, SimpleMeshError> {
	let layout = resource_mesh_layout(resource.resource())?;
	let mut cursor = 0usize;
	let mut source = |&size: &usize| {
		let start = cursor.next_multiple_of(4);
		cursor = start + size;
		start..cursor
	};
	let level_sources = layout.level_position_sizes.iter().map(&mut source).collect::<Vec<_>>();
	let triangle_sources = layout.triangle_stream_sizes.each_ref().map(source);
	let position_start = cursor.next_multiple_of(4);
	let index_start = (position_start + layout.position_size).next_multiple_of(4);
	let index_count = layout.index_count();
	let drawn_index_size = index_count * INDEX_STRIDE;
	let byte_count = index_start
		.checked_add(drawn_index_size)
		.ok_or(SimpleMeshError::StagingCapacity)?;
	let mut staging = staging
		.allocate(byte_count, 256)
		.await
		.ok_or(SimpleMeshError::StagingCapacity)?;

	let stream_names = (0..level_sources.len())
		.map(|level| format!("level[{level}].Vertex.Position"))
		.collect::<Vec<_>>();
	let loaded = {
		let bytes = staging.bytes_mut();
		let (sources, _) = bytes.split_at_mut(position_start);
		let mut targets = Vec::with_capacity(level_sources.len() + triangle_sources.len());
		// The allocator walks the same 4-byte aligned ranges the sources reserved.
		let mut allocator = utils::BufferAllocator::new(sources);
		let names = stream_names
			.iter()
			.map(String::as_str)
			.chain(TRIANGLE_STREAMS.map(|(_, name, _)| name));
		for (name, range) in names.zip(level_sources.iter().chain(&triangle_sources)) {
			let (offset, target) = allocator.take_with_offset_aligned(range.len(), 4);
			debug_assert_eq!(offset, range.start);
			if !target.is_empty() {
				targets.push(resource_management::resource::stream::StreamMut::new(name, target));
			}
		}
		resource
			.load(targets.into())
			.await
			.map_err(|_| SimpleMeshError::ResourceLoad)?
	};
	if !matches!(loaded, ReadTargets::Streams(_)) {
		return Err(SimpleMeshError::ResourceLoad);
	}

	let (sources, drawn) = staging.bytes_mut().split_at_mut(position_start);
	let (positions, indices) = drawn.split_at_mut(index_start - position_start);
	let mut positions = positions.as_chunks_mut::<POSITION_STRIDE>().0.iter_mut();
	for primitive in &layout.primitives {
		for (level, slice) in &primitive.position_slices {
			let stored = sources[level_sources[*level as usize].clone()][slice.clone()].as_chunks().0;
			for (destination, stored) in positions.by_ref().zip(stored) {
				*destination = bytemuck::cast(decode_position(stored, layout.position_step));
			}
		}
	}
	write_draw_indices(
		&layout.primitives,
		triangle_sources.map(|range| &sources[range]),
		&mut indices[..drawn_index_size],
	)?;

	Ok(PreparedSimpleMesh {
		staging,
		positions: position_start..position_start + layout.position_size,
		indices: index_start..index_start + drawn_index_size,
		vertex_count: layout.position_size / POSITION_STRIDE,
		index_count,
	})
}

/// Writes the triangles of every primitive to `indices`, as mesh-local indices, so one draw covers the mesh.
///
/// `streams` holds the loaded bytes of each stream in [`TRIANGLE_STREAMS`].
fn write_draw_indices(
	primitives: &[ResourcePrimitiveLayout],
	streams: [&[u8]; 3],
	indices: &mut [u8],
) -> Result<(), SimpleMeshError> {
	let mut indices = indices.as_chunks_mut::<INDEX_STRIDE>().0.iter_mut();
	for primitive in primitives {
		let (Ok(first), Ok(count)) = (u32::try_from(primitive.vertex_offset), u32::try_from(primitive.vertex_count)) else {
			return Err(SimpleMeshError::IndexLimit);
		};
		if first.checked_add(count).is_none() {
			return Err(SimpleMeshError::IndexLimit);
		}
		let [records, vertex_indices, corners] =
			std::array::from_fn(|stream| &streams[stream][primitive.triangle_slices[stream].clone()]);
		let mut in_range = true;
		let mut unwritten = corners.len();
		visit_triangles(records, vertex_indices, corners, primitive.coarser_vertex_count, |triangle| {
			for (vertex, destination) in triangle.map(u32::from).into_iter().zip(&mut indices) {
				in_range &= vertex < count;
				*destination = (first + vertex).to_ne_bytes();
				unwritten -= 1;
			}
		})
		.ok_or(SimpleMeshError::InvalidIndexStream)?;
		if !in_range {
			return Err(SimpleMeshError::IndexOutOfRange);
		}
		// The meshlets draw every triangle of the stream, so no index keeps what the lease held before.
		if unwritten != 0 {
			return Err(SimpleMeshError::InvalidIndexStream);
		}
	}
	Ok(())
}

#[cfg(test)]
mod tests {
	use super::*;
	use crate::rendering::mesh::generator::BoxMeshGenerator;

	#[test]
	fn generated_mesh_preparation_writes_simple_positions_and_u32_indices() {
		let mut bytes = vec![0u8; 4096];
		let executor = resource_management::r#async::Executor::new().expect("Simple preparation test executor");
		executor.block_on(async {
			let (staging, worker) = UploadStagingArena::new_for_test(&mut bytes);
			resource_management::r#async::spawn(worker.run()).detach();
			let generator = BoxMeshGenerator::new();
			let mut prepared = prepare_generated_mesh(&generator, staging)
				.await
				.expect("generated Simple mesh");
			let expected_positions = generator.positions();
			let expected_indices = generator.indices();
			let position_range = prepared.positions.clone();
			let index_range = prepared.indices.clone();
			let prepared_bytes = prepared.staging.bytes_mut();

			let actual_positions = prepared_bytes[position_range]
				.as_chunks::<POSITION_STRIDE>()
				.0
				.iter()
				.map(|bytes| {
					let [x, y, z] = bytemuck::pod_read_unaligned::<[f32; 3]>(bytes);
					(x, y, z)
				})
				.collect::<Vec<_>>();
			assert_eq!(actual_positions, expected_positions.as_ref());
			let actual_indices = prepared_bytes[index_range]
				.as_chunks::<INDEX_STRIDE>()
				.0
				.iter()
				.map(|bytes| u32::from_ne_bytes(*bytes))
				.collect::<Vec<_>>();
			assert_eq!(actual_indices, expected_indices.as_ref());
		});
	}

	#[test]
	fn two_primitives_triangles_become_indices_of_one_simple_draw() {
		// Two primitives of one meshlet with one triangle over three new vertices. The second starts past what 16 bits
		// reach, as in a mesh like Sponza.
		let mut record = [0u8; MESHLET_RECORD_SIZE];
		(record[0], record[1]) = (3, 1);
		let records = [record, record];
		let corners = [0, 1, 2, 2, 0, 1];
		// A stored distance of zero names the next new vertex.
		let vertex_indices = [0u8; 12];
		let primitive = |index: usize, vertex_offset, vertex_count| ResourcePrimitiveLayout {
			vertex_offset,
			vertex_count,
			coarser_vertex_count: 0,
			triangle_slices: [MESHLET_RECORD_SIZE, 6, 3].map(|size| index * size..(index + 1) * size),
			position_slices: Vec::new(),
		};
		let streams = [records.as_flattened(), &vertex_indices, &corners];
		let mut indices = [0u8; 6 * INDEX_STRIDE];

		write_draw_indices(&[primitive(0, 0, 3), primitive(1, 70_000, 3)], streams, &mut indices)
			.expect("the streams agree with each other");

		let actual = indices
			.as_chunks::<INDEX_STRIDE>()
			.0
			.iter()
			.map(|bytes| u32::from_ne_bytes(*bytes));
		assert_eq!(actual.collect::<Vec<_>>(), [0, 1, 2, 70_002, 70_000, 70_001]);
		assert!(matches!(
			write_draw_indices(&[primitive(0, 0, 2)], streams, &mut indices),
			Err(SimpleMeshError::IndexOutOfRange)
		));
	}
}
