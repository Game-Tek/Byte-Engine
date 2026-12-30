//! Acceleration structure storage, builds, and compaction for DX12.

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
pub(crate) type TopLevel = crate::resources::rt::TopLevel<TopLevelCopy>;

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
			.take_released_compaction_sources(|top_level| top_level.min_built_epoch(|copy| copy.built_epoch))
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

use super::*;

/// The syncs that read a bottom-level structure after its build: top-level builds, and the copies and size queries of
/// compaction.
const BOTTOM_LEVEL_READERS: d3d12::D3D12_BARRIER_SYNC = d3d12::D3D12_BARRIER_SYNC(
	d3d12::D3D12_BARRIER_SYNC_BUILD_RAYTRACING_ACCELERATION_STRUCTURE.0
		| d3d12::D3D12_BARRIER_SYNC_COPY_RAYTRACING_ACCELERATION_STRUCTURE.0
		| d3d12::D3D12_BARRIER_SYNC_EMIT_RAYTRACING_ACCELERATION_STRUCTURE_POSTBUILD_INFO.0,
);

/// The syncs that read a top-level structure after its build: every shader that runs a ray query or a trace.
const TOP_LEVEL_READERS: d3d12::D3D12_BARRIER_SYNC =
	d3d12::D3D12_BARRIER_SYNC(d3d12::D3D12_BARRIER_SYNC_ALL_SHADING.0 | d3d12::D3D12_BARRIER_SYNC_RAYTRACING.0);

impl Context {
	/// Creates a committed buffer of `size` bytes in `heap` memory with `flags`, named `name` for graphics debuggers.
	///
	/// A `D3D12_HEAP_TYPE_CUSTOM` heap is CPU-cached system memory, which the CPU reads and shaders and builds may
	/// write.
	pub(crate) fn create_ray_tracing_buffer(
		&self,
		name: Option<&str>,
		size: u64,
		heap: d3d12::D3D12_HEAP_TYPE,
		flags: D3D12_RESOURCE_FLAGS,
	) -> ID3D12Resource {
		let heap_properties = if heap == d3d12::D3D12_HEAP_TYPE_CUSTOM {
			D3D12_HEAP_PROPERTIES {
				Type: heap,
				CPUPageProperty: d3d12::D3D12_CPU_PAGE_PROPERTY_WRITE_BACK,
				MemoryPoolPreference: d3d12::D3D12_MEMORY_POOL_L0,
				CreationNodeMask: 1,
				VisibleNodeMask: 1,
			}
		} else {
			D3D12_HEAP_PROPERTIES {
				Type: heap,
				CPUPageProperty: D3D12_CPU_PAGE_PROPERTY_UNKNOWN,
				MemoryPoolPreference: D3D12_MEMORY_POOL_UNKNOWN,
				CreationNodeMask: 1,
				VisibleNodeMask: 1,
			}
		};
		let desc = D3D12_RESOURCE_DESC1 {
			Dimension: D3D12_RESOURCE_DIMENSION_BUFFER,
			Alignment: 0,
			Width: size.max(1),
			Height: 1,
			DepthOrArraySize: 1,
			MipLevels: 1,
			Format: DXGI_FORMAT_UNKNOWN,
			SampleDesc: DXGI_SAMPLE_DESC { Count: 1, Quality: 0 },
			Layout: D3D12_TEXTURE_LAYOUT_ROW_MAJOR,
			Flags: flags,
			SamplerFeedbackMipRegion: Default::default(),
		};
		let mut resource: Option<ID3D12Resource> = None;
		// SAFETY: The descriptions are complete, and enhanced-barrier buffers start UNDEFINED whatever their heap.
		let result = unsafe {
			self.device.CreateCommittedResource3(
				&heap_properties,
				D3D12_HEAP_FLAG_NONE,
				&desc,
				D3D12_BARRIER_LAYOUT_UNDEFINED,
				None,
				None::<&ID3D12ProtectedResourceSession>,
				None,
				&mut resource,
			)
		};
		let resource = result.ok().and(resource).unwrap_or_else(|| {
			self.drain_debug_messages();
			panic!(
				"DX12 ray tracing buffer creation failed. The most likely cause is that the device is out of memory. Build fewer or smaller acceleration structures. size={size}, name={name:?}"
			)
		});
		self.name_object(&resource, name);
		resource
	}

	/// Creates `size` bytes of acceleration structure storage and returns it with its address.
	pub(crate) fn create_structure_storage(&self, name: Option<&str>, size: u64) -> (ID3D12Resource, u64) {
		let resource = self.create_ray_tracing_buffer(
			name,
			size.next_multiple_of(STRUCTURE_ALIGNMENT),
			D3D12_HEAP_TYPE_DEFAULT,
			D3D12_RESOURCE_FLAG_ALLOW_UNORDERED_ACCESS | d3d12::D3D12_RESOURCE_FLAG_RAYTRACING_ACCELERATION_STRUCTURE,
		);
		// SAFETY: The resource is a live buffer.
		let address = unsafe { resource.GetGPUVirtualAddress() };
		(resource, address)
	}

	/// Returns the storage and scratch sizes the build `inputs` describes needs.
	pub(crate) fn prebuild_info(
		&self,
		inputs: &d3d12::D3D12_BUILD_RAYTRACING_ACCELERATION_STRUCTURE_INPUTS,
	) -> d3d12::D3D12_RAYTRACING_ACCELERATION_STRUCTURE_PREBUILD_INFO {
		let mut info = d3d12::D3D12_RAYTRACING_ACCELERATION_STRUCTURE_PREBUILD_INFO::default();
		// SAFETY: Sizing reads only the counts, formats, and flags of the inputs, which describe the builds the
		// structure gets.
		unsafe { self.device.GetRaytracingAccelerationStructurePrebuildInfo(inputs, &mut info) };
		info
	}

	/// Checks that `size` bytes from `buffer` lie in a buffer that geometry may be built from, at a multiple of
	/// `alignment`.
	pub(crate) fn check_geometry_range(&self, buffer: &BufferDescriptor, size: usize, alignment: usize) {
		let resource = self.buffers.get(buffer.buffer.index() as usize);
		rt::check_geometry_range(
			"DX12",
			buffer,
			size,
			alignment,
			resource.map(|resource| (resource.uses, resource.size)),
		);
	}

	/// Releases `resource` once every frame recorded before this call has completed.
	pub(crate) fn retire_after_recorded_frames(&mut self, resource: ID3D12Resource) {
		self.retire_resource(&resource);
	}

	/// Makes the scratch of `sequence_index` available again. Call it as the sequence's frame starts, once its previous
	/// frame completed.
	pub(crate) fn reset_acceleration_structure_scratch(&mut self, sequence_index: u8) {
		self.acceleration_structures.scratch[sequence_index as usize].reset();
	}

	/// Returns the scratch addresses of builds that need `sizes` bytes each, all in one buffer so they can run at once.
	///
	/// A frame takes them from its sequence's arena, which grows when they don't fit. A recording outside frames gets
	/// a buffer of its own. Either way the recording keeps the buffer alive until it completes, so a buffer the arena
	/// replaces lives on for the recordings that used it.
	fn scratch_addresses(
		&mut self,
		command_buffer_handle: CommandBufferHandle,
		frame_sequence: Option<u8>,
		sizes: &[u64],
	) -> SmallVec<[u64; 8]> {
		// Each range may skip up to an alignment of bytes, so this many bytes always hold all of them.
		let needed = sizes.iter().map(|size| size.max(&1) + STRUCTURE_ALIGNMENT).sum::<u64>();
		let mut own_arena = ScratchArena::default();
		let grown_size = match frame_sequence {
			Some(sequence) => {
				let arena = &self.acceleration_structures.scratch[sequence as usize];
				(arena.remaining() < needed).then(|| arena.grown_size(needed, STRUCTURE_ALIGNMENT))
			}
			None => Some(needed),
		};
		if let Some(size) = grown_size {
			let resource = self.create_ray_tracing_buffer(
				Some("Acceleration Structure Scratch"),
				size,
				D3D12_HEAP_TYPE_DEFAULT,
				D3D12_RESOURCE_FLAG_ALLOW_UNORDERED_ACCESS,
			);
			// SAFETY: The resource is a live buffer.
			let address = unsafe { resource.GetGPUVirtualAddress() };
			let arena = match frame_sequence {
				Some(sequence) => &mut self.acceleration_structures.scratch[sequence as usize],
				None => &mut own_arena,
			};
			arena.replace(Some(resource), address, size);
		}
		let arena = match frame_sequence {
			Some(sequence) => &mut self.acceleration_structures.scratch[sequence as usize],
			None => &mut own_arena,
		};
		let addresses = sizes
			.iter()
			.map(|&size| {
				arena.allocate(size, STRUCTURE_ALIGNMENT).expect(
					"DX12 acceleration structure scratch has no room for builds it was sized for. The most likely cause is a fault in the scratch arena.",
				)
			})
			.collect();
		if let Some(resource) = arena.buffer.clone() {
			self.retain_command_buffer_resource(command_buffer_handle, &resource);
		}
		addresses
	}

	/// Returns the address of `buffer` in sequence `sequence_index`, after moving the buffer to the state builds read
	/// geometry in.
	fn build_input_address(
		&mut self,
		command_list: &ID3D12GraphicsCommandList7,
		buffer: &BufferDescriptor,
		sequence_index: u8,
	) -> u64 {
		let resource = self.buffer_resource_for_sequence(buffer.buffer, sequence_index).expect(
			"DX12 triangle geometry reads a buffer without a native resource. The most likely cause is that the buffer is empty or its allocation failed. Build geometry from filled buffers.",
		);
		self.transition_tracked_buffer(command_list, &resource, BufferBarrierState::ACCELERATION_STRUCTURE_INPUT);
		// SAFETY: The resource is a live buffer.
		unsafe { resource.GetGPUVirtualAddress() + buffer.offset as u64 }
	}

	/// Records the builds of `handles`, which run at the same time, then the barrier that makes them readable.
	///
	/// `frame_sequence` is the sequence of the recording's frame, or `None` outside frames, and `sequence_index` the
	/// sequence whose buffer copies the geometry is read from.
	pub(crate) fn record_bottom_level_builds(
		&mut self,
		command_buffer_handle: CommandBufferHandle,
		frame_sequence: Option<u8>,
		sequence_index: u8,
		handles: &[BottomLevelAccelerationStructureHandle],
	) {
		if handles.is_empty() {
			return;
		}
		self.require_ray_tracing("build an acceleration structure");
		let command_list = self.command_list(command_buffer_handle);
		let mut geometries = SmallVec::<[rt::TriangleGeometry; 16]>::new();
		let mut scratch_sizes = SmallVec::<[u64; 8]>::new();
		for &handle in handles {
			let bottom_level = self.acceleration_structures.bottom_level_mut(handle);
			rt::check_unbuilt("DX12", bottom_level.build_state == BuildState::Unbuilt);
			bottom_level.build_state = BuildState::Recorded;
			geometries.extend(bottom_level.geometries.iter().copied());
			scratch_sizes.push(bottom_level.build_scratch_size);
		}
		let descriptions = geometries
			.iter()
			.map(|geometry| {
				let vertices = self.build_input_address(&command_list, &geometry.positions.buffer_offset, sequence_index);
				let indices = self.build_input_address(&command_list, &geometry.indices, sequence_index);
				triangle_geometry(geometry, vertices, indices)
			})
			.collect::<SmallVec<[_; 16]>>();
		let scratch = self.scratch_addresses(command_buffer_handle, frame_sequence, &scratch_sizes);
		// Each build writes the size its structure compacts to, which the context reads once the build completes.
		let query = self.create_ray_tracing_buffer(
			Some("Acceleration Structure Sizes"),
			(handles.len() * size_of::<u64>()) as u64,
			d3d12::D3D12_HEAP_TYPE_CUSTOM,
			D3D12_RESOURCE_FLAG_ALLOW_UNORDERED_ACCESS,
		);
		let mut sizes = std::ptr::null_mut();
		// SAFETY: Custom write-back heaps map, and the CPU reads the whole buffer once the builds complete.
		unsafe { query.Map(0, None, Some(&mut sizes)) }.expect(
			"DX12 acceleration structure size query mapping failed. The most likely cause is that the device was removed. Check the device removed reason.",
		);
		// SAFETY: The resource is a live buffer.
		let query_address = unsafe { query.GetGPUVirtualAddress() };
		self.retain_command_buffer_resource(command_buffer_handle, &query);

		let mut first_geometry = 0;
		for (index, (&handle, &scratch)) in handles.iter().zip(&scratch).enumerate() {
			let bottom_level = self.acceleration_structures.bottom_level(handle);
			let geometry_range = first_geometry..first_geometry + bottom_level.geometries.len();
			first_geometry = geometry_range.end;
			let desc = d3d12::D3D12_BUILD_RAYTRACING_ACCELERATION_STRUCTURE_DESC {
				DestAccelerationStructureData: bottom_level.address,
				Inputs: build_inputs(&descriptions[geometry_range], 0, 0),
				SourceAccelerationStructureData: 0,
				ScratchAccelerationStructureData: scratch,
			};
			let resource = bottom_level.resource.clone();
			let size_query = d3d12::D3D12_RAYTRACING_ACCELERATION_STRUCTURE_POSTBUILD_INFO_DESC {
				DestBuffer: query_address + (index * size_of::<u64>()) as u64,
				InfoType: d3d12::D3D12_RAYTRACING_ACCELERATION_STRUCTURE_POSTBUILD_INFO_COMPACTED_SIZE,
			};
			// SAFETY: The structure was sized for its geometry at creation, the scratch range covers the size DX12
			// reported for its build, the ranges don't overlap, the geometry is in the build input state, and the size
			// lands in a range of the query of its own.
			unsafe { command_list.BuildRaytracingAccelerationStructure(&desc, Some(&[size_query])) };
			self.retain_command_buffer_resource(command_buffer_handle, &resource);
		}
		// Each build writes only its own structure, so all of them run without a barrier between them, and one barrier
		// makes all of them readable.
		Self::global_barrier(
			&command_list,
			d3d12::D3D12_BARRIER_SYNC_BUILD_RAYTRACING_ACCELERATION_STRUCTURE,
			d3d12::D3D12_BARRIER_ACCESS_RAYTRACING_ACCELERATION_STRUCTURE_WRITE,
			BOTTOM_LEVEL_READERS,
			d3d12::D3D12_BARRIER_ACCESS_RAYTRACING_ACCELERATION_STRUCTURE_READ,
		);
		let builds = &mut self.command_buffers[command_buffer_handle.index() as usize].recorded_builds;
		builds.bottom_levels.extend(handles.iter().map(|handle| handle.bits()));
		builds.size_queries.push(SizeQuery {
			resource: query,
			sizes: sizes.cast::<u64>().cast_const(),
			structures: handles.iter().map(|handle| handle.bits()).collect(),
		});
		self.mark_command_buffer_work(command_buffer_handle);
	}

	/// Records the build of `frame_key`'s copy of `structure` from `instances`, writing their records into the copy's
	/// instance memory first, then the barrier that makes the copy readable to shaders.
	pub(crate) fn record_top_level_build(
		&mut self,
		command_buffer_handle: CommandBufferHandle,
		frame_key: crate::FrameKey,
		structure: TopLevelAccelerationStructureHandle,
		instances: &[rt::Instance],
	) {
		self.require_ray_tracing("build an acceleration structure");
		let command_list = self.command_list(command_buffer_handle);
		// The mutable step claims the frame's copy; everything after it only reads the structures.
		let copy_index = frame_key.sequence_index;
		let top_level = self.acceleration_structures.top_level_mut(structure);
		rt::check_instance_count("DX12", instances.len(), top_level.max_instance_count);
		let copy = top_level
			.copies
			.get_mut(copy_index as usize)
			.unwrap_or_else(|| rt::missing_frame_copy("DX12"));
		rt::check_first_build_this_frame(
			"DX12",
			copy.recorded_frame.replace(frame_key.frame_index) != Some(frame_key.frame_index),
		);

		let structures = &self.acceleration_structures;
		let top_level = structures.top_level(structure);
		let copy = &top_level.copies[copy_index as usize];
		// SAFETY: The copy's records hold its maximum instance count, which bounds `instances`, they are mapped for
		// the copy's life, and the build that read them last belonged to this sequence's previous frame, which
		// completed.
		let records = unsafe { std::slice::from_raw_parts_mut(copy.instance_records, instances.len()) };
		for (record, instance) in records.iter_mut().zip(instances) {
			let bottom_level = structures.bottom_level(instance.bottom_level);
			rt::check_instance("DX12", instance, bottom_level.build_state != BuildState::Unbuilt);
			*record = instance_record(instance, bottom_level.address);
		}
		// SAFETY: The instance buffer is a live buffer.
		let instance_address = unsafe { copy.instances.GetGPUVirtualAddress() };
		let (destination, resources, build_scratch_size, epoch) = (
			copy.address,
			[copy.resource.clone(), copy.instances.clone()],
			top_level.build_scratch_size,
			structures.epoch,
		);
		let scratch = self.scratch_addresses(command_buffer_handle, Some(frame_key.sequence_index), &[build_scratch_size])[0];
		let desc = d3d12::D3D12_BUILD_RAYTRACING_ACCELERATION_STRUCTURE_DESC {
			DestAccelerationStructureData: destination,
			Inputs: build_inputs(&[], instance_address, instances.len() as u32),
			SourceAccelerationStructureData: 0,
			ScratchAccelerationStructureData: scratch,
		};
		// SAFETY: The copy was sized for the structure's maximum instance count, which bounds this build; the scratch
		// range covers the size DX12 reported for it; the records name built bottom-level structures, whose builds the
		// barrier after them ordered before this one; and the copy's last readers belong to frames that completed.
		unsafe { command_list.BuildRaytracingAccelerationStructure(&desc, None) };
		for resource in &resources {
			self.retain_command_buffer_resource(command_buffer_handle, resource);
		}
		Self::global_barrier(
			&command_list,
			d3d12::D3D12_BARRIER_SYNC_BUILD_RAYTRACING_ACCELERATION_STRUCTURE,
			d3d12::D3D12_BARRIER_ACCESS_RAYTRACING_ACCELERATION_STRUCTURE_WRITE,
			TOP_LEVEL_READERS,
			d3d12::D3D12_BARRIER_ACCESS_RAYTRACING_ACCELERATION_STRUCTURE_READ,
		);
		self.command_buffers[command_buffer_handle.index() as usize]
			.recorded_builds
			.top_levels
			.push((structure.bits(), copy_index, epoch));
		self.mark_command_buffer_work(command_buffer_handle);
	}

	/// Records one global barrier, which acceleration structures need because they never change layout.
	fn global_barrier(
		command_list: &ID3D12GraphicsCommandList7,
		sync_before: d3d12::D3D12_BARRIER_SYNC,
		access_before: d3d12::D3D12_BARRIER_ACCESS,
		sync_after: d3d12::D3D12_BARRIER_SYNC,
		access_after: d3d12::D3D12_BARRIER_ACCESS,
	) {
		let mut barriers = EnhancedBarrierBatch::default();
		barriers.global.push(D3D12_GLOBAL_BARRIER {
			SyncBefore: sync_before,
			SyncAfter: sync_after,
			AccessBefore: access_before,
			AccessAfter: access_after,
		});
		barriers.submit(command_list);
	}

	/// Records the copies that compact bottom-level structures into the smaller storage the context made for them, at
	/// the start of a recording.
	///
	/// Each structure keeps its storage until this recording executes, and the copies return to the context if it is
	/// dropped instead.
	pub(crate) fn record_ready_compactions(&mut self, command_buffer_handle: CommandBufferHandle) {
		if self.acceleration_structures.ready_compactions.is_empty() {
			return;
		}
		let command_list = self.command_list(command_buffer_handle);
		let copies = std::mem::take(&mut self.acceleration_structures.ready_compactions);
		for copy in copies {
			let Some(source) = self.acceleration_structures.bottom_levels.get(copy.handle) else {
				// A structure destroyed since its compaction was queued needs none; its compacted storage goes with it.
				continue;
			};
			let source = (source.address, source.resource.clone());
			// SAFETY: The source's build completed before the context queued the copy, and the destination was sized for
			// the compacted size DX12 reported for it.
			unsafe {
				command_list.CopyRaytracingAccelerationStructure(
					copy.address,
					source.0,
					d3d12::D3D12_RAYTRACING_ACCELERATION_STRUCTURE_COPY_MODE_COMPACT,
				)
			};
			self.retain_command_buffer_resource(command_buffer_handle, &source.1);
			self.retain_command_buffer_resource(command_buffer_handle, &copy.resource);
			self.command_buffers[command_buffer_handle.index() as usize]
				.recorded_builds
				.compactions
				.push(copy);
		}
		// Top-level builds later in the recording, and size queries of compacted structures, read the copies.
		Self::global_barrier(
			&command_list,
			d3d12::D3D12_BARRIER_SYNC_COPY_RAYTRACING_ACCELERATION_STRUCTURE,
			d3d12::D3D12_BARRIER_ACCESS_RAYTRACING_ACCELERATION_STRUCTURE_WRITE,
			BOTTOM_LEVEL_READERS,
			d3d12::D3D12_BARRIER_ACCESS_RAYTRACING_ACCELERATION_STRUCTURE_READ,
		);
		self.mark_command_buffer_work(command_buffer_handle);
	}

	/// Settles what a recording did to acceleration structures once it was submitted, to complete at `completion`:
	/// its size queries wait for the builds, its top-level copies record the epoch they were built at, and its
	/// compactions replace the storage of the structures they compact.
	pub(crate) fn submit_recorded_builds(&mut self, command_buffer_handle: CommandBufferHandle, completion: Completion) {
		let builds = std::mem::take(&mut self.command_buffers[command_buffer_handle.index() as usize].recorded_builds);
		let structures = &mut self.acceleration_structures;
		structures.pending_compactions.extend(
			builds
				.size_queries
				.into_iter()
				.map(|query| PendingCompaction { query, completion }),
		);
		for (bits, copy, epoch) in builds.top_levels {
			if let Some(top_level) = structures.top_levels.get_mut(bits) {
				top_level.copies[copy as usize].built_epoch = Some(epoch);
			}
		}
		// A structure destroyed since the copy was recorded drops its compacted storage, which the recording keeps
		// alive until it completes.
		for copy in builds.compactions {
			let _ = structures.replace_bottom_level(copy);
		}
	}

	/// Undoes what a recording that never executes did to acceleration structures: its bottom-level structures become
	/// unbuilt, so a later recording can build them, its top-level copies can be built again in the frame, and its
	/// compactions wait for the next recording.
	///
	/// Top-level copies keep what their last executed build wrote, so they need nothing else.
	pub(crate) fn abandon_recorded_builds(&mut self, command_buffer_handle: CommandBufferHandle) {
		let command_buffer = &mut self.command_buffers[command_buffer_handle.index() as usize];
		let builds = std::mem::take(&mut command_buffer.recorded_builds);
		let structures = &mut self.acceleration_structures;
		for bits in builds.bottom_levels {
			// A structure destroyed since its build was recorded needs nothing.
			if let Some(bottom_level) = structures.bottom_levels.get_mut(bits) {
				bottom_level.build_state = BuildState::Unbuilt;
			}
		}
		for (bits, copy, _) in builds.top_levels {
			if let Some(top_level) = structures.top_levels.get_mut(bits) {
				top_level.copies[copy as usize].recorded_frame = None;
			}
		}
		structures.ready_compactions.extend(builds.compactions);
	}

	/// Makes compacted storage for the structures whose builds completed, and releases the storage compaction replaced
	/// once no top-level copy names it.
	///
	/// Polls without waiting. A frame calls it as it starts.
	pub(crate) fn advance_acceleration_structures(&mut self) {
		let mut pending = std::mem::take(&mut self.acceleration_structures.pending_compactions);
		let completed = pending
			.extract_if(.., |pending| self.completion_reached(pending.completion))
			.collect::<SmallVec<[_; 4]>>();
		self.acceleration_structures.pending_compactions = pending;
		for pending in completed {
			self.queue_compactions(pending.query);
		}
		let released = self
			.acceleration_structures
			.take_released_compaction_sources()
			.collect::<SmallVec<[_; 4]>>();
		for source in released {
			self.retire_after_recorded_frames(source);
		}
	}

	/// Reports whether the GPU finished the submission that signals `completion`.
	fn completion_reached(&self, (synchronizer, value): Completion) -> bool {
		self.synchronizers
			.get(synchronizer.index() as usize)
			.is_some_and(|synchronizer| Self::fence_reached(&self.device, &synchronizer.fence, value))
	}

	/// Reads the compacted sizes a completed size query holds, and makes smaller storage for each structure that would
	/// shrink. The next recording copies the structures into it.
	fn queue_compactions(&mut self, query: SizeQuery) {
		for (index, &bits) in query.structures.iter().enumerate() {
			// SAFETY: The builds that wrote the sizes completed, and the mapping holds one size per structure.
			let size = unsafe { query.sizes.add(index).read() };
			let Some(bottom_level) = self.acceleration_structures.bottom_levels.get(bits) else {
				continue;
			};
			// A size of zero would mean the build wrote nothing, and a size that is not smaller saves nothing.
			if size == 0 || size >= bottom_level.size {
				continue;
			}
			let (resource, address) = self.create_structure_storage(None, size);
			self.acceleration_structures.ready_compactions.push(CompactionCopy {
				handle: bits,
				resource,
				address,
				size,
			});
		}
	}

	/// Writes the view of the copy of `handle` that sequence `sequence_index` builds into resource heap slot `slot`.
	pub(crate) fn write_native_acceleration_structure_descriptor(
		&self,
		handle: TopLevelAccelerationStructureHandle,
		sequence_index: u8,
		slot: u32,
	) {
		let top_level = self.acceleration_structures.top_level(handle);
		let copy = &top_level.copies[sequence_index as usize % top_level.copies.len()];
		let desc = D3D12_SHADER_RESOURCE_VIEW_DESC {
			Anonymous: D3D12_SHADER_RESOURCE_VIEW_DESC_0 {
				RaytracingAccelerationStructure: D3D12_RAYTRACING_ACCELERATION_STRUCTURE_SRV { Location: copy.address },
			},
			..Self::null_acceleration_structure_srv_desc()
		};
		let cpu_handle = self.shader_visible_cpu_handle(false, slot);
		// SAFETY: The view names the copy by address, which lives as long as the structure, and the handle is a slot of
		// the shader-visible heap.
		unsafe {
			self.device
				.CreateShaderResourceView(None::<&ID3D12Resource>, Some(&desc), cpu_handle)
		};
	}

	/// Returns the storage of the copy of `handle` that sequence `sequence_index` builds, which recordings that read
	/// it keep alive.
	pub(crate) fn top_level_copy_resource(
		&self,
		handle: TopLevelAccelerationStructureHandle,
		sequence_index: u8,
	) -> Option<ID3D12Resource> {
		let top_level = self.acceleration_structures.top_levels.get(handle.bits())?;
		Some(
			top_level.copies[sequence_index as usize % top_level.copies.len()]
				.resource
				.clone(),
		)
	}
}
