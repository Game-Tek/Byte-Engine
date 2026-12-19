//! Holds a DX12 context's acceleration structures, and the scratch memory their builds use.
//!
//! The context creates, destroys, builds, and compacts structures in `context/acceleration_structures.rs`. The design
//! follows the Vulkan backend's, which the ray tracing design note (`docs/develop/ghi/ray-tracing.mdx`)
//! describes: bottom-level structures are built once and compacted once their build completes, and each top-level
//! structure has one copy for each frame in flight, which the frame's sequence rebuilds from instances the CPU writes.

use smallvec::SmallVec;
use windows::Win32::Graphics::Direct3D12 as d3d12;
use windows::Win32::Graphics::Direct3D12::ID3D12Resource;

pub(crate) use crate::resources::rt::BuildState;
use crate::MAX_FRAMES_IN_FLIGHT;

/// The alignment of acceleration structure storage and of build scratch memory.
pub(crate) const STRUCTURE_ALIGNMENT: u64 = d3d12::D3D12_RAYTRACING_ACCELERATION_STRUCTURE_BYTE_ALIGNMENT as u64;

/// The size of one instance record that a top-level build reads.
pub(crate) const INSTANCE_SIZE: u64 = size_of::<d3d12::D3D12_RAYTRACING_INSTANCE_DESC>() as u64;

/// A bottom-level structure: one committed buffer the size its build needs, and the geometry it is built from.
pub(crate) struct BottomLevel {
	pub(crate) resource: ID3D12Resource,
	pub(crate) address: u64,
	pub(crate) size: u64,
	pub(crate) geometries: Box<[crate::resources::rt::TriangleGeometry]>,
	pub(crate) build_scratch_size: u64,
	pub(crate) build_state: BuildState,
}

/// A top-level structure, with one copy for each frame in flight.
pub(crate) struct TopLevel {
	pub(crate) copies: SmallVec<[TopLevelCopy; MAX_FRAMES_IN_FLIGHT]>,
	pub(crate) max_instance_count: u32,
	pub(crate) build_scratch_size: u64,
}

/// One frame sequence's copy of a top-level structure, and the instance records its builds read.
pub(crate) struct TopLevelCopy {
	pub(crate) resource: ID3D12Resource,
	pub(crate) address: u64,
	/// An upload buffer of the structure's maximum instance count, mapped for its whole life.
	pub(crate) instances: ID3D12Resource,
	pub(crate) instance_records: *mut d3d12::D3D12_RAYTRACING_INSTANCE_DESC,
	/// The index of the frame that last recorded a build of this copy, so a frame can't build it twice.
	pub(crate) recorded_frame: Option<u64>,
	/// The [`AccelerationStructures::epoch`] of the copy's last executed build, which bottom-level storage the build
	/// names by address must outlive.
	pub(crate) built_epoch: Option<u64>,
}

// SAFETY: `instance_records` points into the mapping of `instances`, which this value owns and keeps mapped. No other
// value writes through it, so moving the copy to another thread with its context is sound.
unsafe impl Send for TopLevelCopy {}

/// Where a submission's fence reaches once the submission completes: a synchronizer and the value it signals.
pub(crate) type Completion = (crate::resources::synchronizer::SynchronizerHandle, u64);

/// The `SizeQuery` struct is where the builds of one call write the size each structure compacts to, which the
/// context reads once they complete.
pub(crate) struct SizeQuery {
	/// CPU-readable memory that shaders may write, with one 64-bit size per structure. It's held only to keep `sizes`
	/// mapped.
	#[expect(dead_code, reason = "Owning the resource keeps the memory `sizes` points into alive.")]
	pub(crate) resource: ID3D12Resource,
	pub(crate) sizes: *const u64,
	/// The handle bits of each structure, in the order of their sizes.
	pub(crate) structures: SmallVec<[u64; 8]>,
}

// SAFETY: `sizes` points into the mapping of `resource`, which this value owns and keeps mapped, and only this value
// reads through it, so moving the query to another thread with its context is sound.
unsafe impl Send for SizeQuery {}

/// The `PendingCompaction` type is a size query whose builds were submitted, waiting for them to complete.
pub(crate) type PendingCompaction = crate::resources::rt::PendingCompaction<SizeQuery, Completion>;

/// The `CompactionCopy` struct is the smaller storage a bottom-level structure is copied into, until the recording that
/// copies it executes.
pub(crate) struct CompactionCopy {
	/// The bits of the structure's handle.
	pub(crate) handle: u64,
	pub(crate) resource: ID3D12Resource,
	pub(crate) address: u64,
	pub(crate) size: u64,
}

/// The `RecordedBuilds` struct is what one recording did to acceleration structures, which the context settles when
/// the recording executes or undoes when it is dropped.
#[derive(Default)]
pub(crate) struct RecordedBuilds {
	/// The bits of each bottom-level structure the recording builds.
	pub(crate) bottom_levels: SmallVec<[u64; 8]>,
	pub(crate) size_queries: SmallVec<[SizeQuery; 1]>,
	/// The bits, copy, and epoch at record time of each top-level copy the recording builds.
	pub(crate) top_levels: SmallVec<[(u64, u8, u64); 2]>,
	pub(crate) compactions: SmallVec<[CompactionCopy; 4]>,
}

/// The `ScratchArena` type hands out the scratch ranges of one frame sequence's builds from one buffer.
pub(crate) type ScratchArena = crate::resources::rt::ScratchArena<ID3D12Resource>;

type Store = crate::resources::rt::AccelerationStructureStore<
	BottomLevel,
	TopLevel,
	ID3D12Resource,
	PendingCompaction,
	CompactionCopy,
>;

/// The `AccelerationStructures` struct holds every acceleration structure of a context and the scratch memory of each
/// frame sequence.
#[derive(Default)]
pub(crate) struct AccelerationStructures {
	pub(crate) store: Store,
	pub(crate) scratch: [ScratchArena; MAX_FRAMES_IN_FLIGHT],
}

impl std::ops::Deref for AccelerationStructures {
	type Target = Store;

	fn deref(&self) -> &Self::Target {
		&self.store
	}
}

impl std::ops::DerefMut for AccelerationStructures {
	fn deref_mut(&mut self) -> &mut Self::Target {
		&mut self.store
	}
}

impl AccelerationStructures {
	/// Moves the structure `copy` compacts into its compacted storage, keeping the storage it replaces until every
	/// top-level copy built before now was built again. Returns `copy` when its structure was destroyed meanwhile.
	pub(crate) fn replace_bottom_level(&mut self, copy: CompactionCopy) -> Option<CompactionCopy> {
		let Some(bottom_level) = self.store.bottom_levels.get_mut(copy.handle) else {
			return Some(copy);
		};
		let resource = std::mem::replace(&mut bottom_level.resource, copy.resource);
		bottom_level.address = copy.address;
		bottom_level.size = copy.size;
		self.store.record_compaction_source(resource);
		None
	}

	/// Takes the replaced storage that no top-level copy names anymore: every copy that was ever built was built
	/// again since the replacement.
	pub(crate) fn take_released_compaction_sources(&mut self) -> impl Iterator<Item = ID3D12Resource> + '_ {
		self.store
			.take_released_compaction_sources(|top_level| top_level.copies.iter().filter_map(|copy| copy.built_epoch).min())
	}
}

/// Describes `geometry` for a build that reads its positions at `vertices` and its indices at `indices`.
///
/// Every geometry is opaque, so no build or trace runs an any-hit shader.
pub(crate) fn triangle_geometry(
	geometry: &crate::resources::rt::TriangleGeometry,
	vertices: u64,
	indices: u64,
) -> d3d12::D3D12_RAYTRACING_GEOMETRY_DESC {
	let vertex_count = geometry.positions.size / geometry.positions.stride;
	d3d12::D3D12_RAYTRACING_GEOMETRY_DESC {
		Type: d3d12::D3D12_RAYTRACING_GEOMETRY_TYPE_TRIANGLES,
		Flags: d3d12::D3D12_RAYTRACING_GEOMETRY_FLAG_OPAQUE,
		Anonymous: d3d12::D3D12_RAYTRACING_GEOMETRY_DESC_0 {
			Triangles: d3d12::D3D12_RAYTRACING_GEOMETRY_TRIANGLES_DESC {
				Transform3x4: 0,
				IndexFormat: match geometry.index_format {
					crate::DataTypes::U16 => windows::Win32::Graphics::Dxgi::Common::DXGI_FORMAT_R16_UINT,
					_ => windows::Win32::Graphics::Dxgi::Common::DXGI_FORMAT_R32_UINT,
				},
				VertexFormat: windows::Win32::Graphics::Dxgi::Common::DXGI_FORMAT_R32G32B32_FLOAT,
				IndexCount: geometry.triangle_count * 3,
				VertexCount: vertex_count as u32,
				IndexBuffer: indices,
				VertexBuffer: d3d12::D3D12_GPU_VIRTUAL_ADDRESS_AND_STRIDE {
					StartAddress: vertices,
					StrideInBytes: geometry.positions.stride as u64,
				},
			},
		},
	}
}

/// Describes the bottom-level build of `geometries`, or, with `geometries` empty, the top-level build of
/// `instance_count` instance records at `instances`.
pub(crate) fn build_inputs(
	geometries: &[d3d12::D3D12_RAYTRACING_GEOMETRY_DESC],
	instances: u64,
	instance_count: u32,
) -> d3d12::D3D12_BUILD_RAYTRACING_ACCELERATION_STRUCTURE_INPUTS {
	let fast_trace = d3d12::D3D12_RAYTRACING_ACCELERATION_STRUCTURE_BUILD_FLAG_PREFER_FAST_TRACE;
	if geometries.is_empty() {
		return d3d12::D3D12_BUILD_RAYTRACING_ACCELERATION_STRUCTURE_INPUTS {
			Type: d3d12::D3D12_RAYTRACING_ACCELERATION_STRUCTURE_TYPE_TOP_LEVEL,
			Flags: fast_trace,
			NumDescs: instance_count,
			DescsLayout: d3d12::D3D12_ELEMENTS_LAYOUT_ARRAY,
			Anonymous: d3d12::D3D12_BUILD_RAYTRACING_ACCELERATION_STRUCTURE_INPUTS_0 {
				InstanceDescs: instances,
			},
		};
	}
	d3d12::D3D12_BUILD_RAYTRACING_ACCELERATION_STRUCTURE_INPUTS {
		Type: d3d12::D3D12_RAYTRACING_ACCELERATION_STRUCTURE_TYPE_BOTTOM_LEVEL,
		Flags: fast_trace | d3d12::D3D12_RAYTRACING_ACCELERATION_STRUCTURE_BUILD_FLAG_ALLOW_COMPACTION,
		NumDescs: geometries.len() as u32,
		DescsLayout: d3d12::D3D12_ELEMENTS_LAYOUT_ARRAY,
		Anonymous: d3d12::D3D12_BUILD_RAYTRACING_ACCELERATION_STRUCTURE_INPUTS_0 {
			pGeometryDescs: geometries.as_ptr(),
		},
	}
}

/// Returns the record a top-level build reads for `instance`, which places the bottom-level structure at `address`.
pub(crate) fn instance_record(instance: &crate::resources::rt::Instance, address: u64) -> d3d12::D3D12_RAYTRACING_INSTANCE_DESC {
	// Both D3D12 and the instance store the transform as three rows of four floats.
	let transform = std::array::from_fn(|index| instance.transform[index / 4][index % 4]);
	d3d12::D3D12_RAYTRACING_INSTANCE_DESC {
		Transform: transform,
		// InstanceID in the low 24 bits, InstanceMask in the high 8.
		_bitfield1: instance.custom_index | (u32::from(instance.mask) << 24),
		// InstanceContributionToHitGroupIndex in the low 24 bits, no flags in the high 8.
		_bitfield2: instance.hit_group_offset,
		AccelerationStructure: address,
	}
}

#[cfg(test)]
mod tests {
	use super::*;

	#[test]
	fn instance_records_keep_every_field() {
		let instance = crate::resources::rt::Instance {
			transform: [[1.0, 2.0, 3.0, 4.0], [5.0, 6.0, 7.0, 8.0], [9.0, 10.0, 11.0, 12.0]],
			custom_index: crate::resources::rt::INSTANCE_INDEX_LIMIT - 1,
			mask: 0x81,
			hit_group_offset: 70_000,
			bottom_level: crate::BottomLevelAccelerationStructureHandle::from_bits(1),
		};
		let record = instance_record(&instance, 0xABC0);
		assert_eq!(record.Transform[3], 4.0);
		assert_eq!(record.Transform[11], 12.0);
		assert_eq!(record._bitfield1 & 0xFF_FFFF, crate::resources::rt::INSTANCE_INDEX_LIMIT - 1);
		assert_eq!(record._bitfield1 >> 24, 0x81);
		assert_eq!(record._bitfield2 & 0xFF_FFFF, 70_000);
		assert_eq!(record._bitfield2 >> 24, 0);
		assert_eq!(record.AccelerationStructure, 0xABC0);
		assert_eq!(INSTANCE_SIZE, 64);
	}
}
