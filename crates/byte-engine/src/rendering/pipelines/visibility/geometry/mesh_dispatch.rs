//! The work items that let one mesh dispatch cover every instance of a phase, which the GPU builds each frame.
//!
//! A task workgroup culls 32 meshlets, one on each lane. An instance that draws more than
//! [`SHARED_INSTANCE_MESHLETS`] meshlets gets workgroups of its own: one [`MeshDispatchWorkItem`] for each chunk of
//! 32 of its meshlets. The meshlets of smaller instances share workgroups instead, one item to a lane, so a scene of
//! many small meshes runs a workgroup for every 32 meshlets where it would run one for every instance. The task stage
//! then draws the small meshlets it keeps together, several to a mesh grid.
//!
//! How many meshlets an instance draws follows the camera, so the CPU doesn't write the items. [`MeshWork`] keeps
//! only the list of instances each raster phase draws, which changes when the scene does, and records three compute
//! passes that turn it into work items, ranges, and dispatch counts from the frame's instance records. The meshlet
//! passes then dispatch as many workgroups as the GPU counted.
//!
//! The same work ranges are reused by every view that renders that instance set (camera, cascades, cone layers, and
//! point cube faces), so only the view index changes between draws.

use ghi::context::{Context as _, ContextCreate as _};
use ghi::submission::frame::Frame as _;

use super::super::layout::shader_data::ShaderMeshInstance;
use super::super::layout::{
	MAX_ADDRESSABLE_INSTANCES, MAX_INSTANCE_MESHLETS, MESHLET_CULLING_TASK_GROUP_SIZE, ShaderPrimitiveLod,
};
use super::super::scene::{DrawnMeshInstance, RenderInfo};
use super::instance_rebuild::IMPOSTOR_PHASE;
use crate::rendering::shaders::set_layout::SetLayouts;
use crate::rendering::{PipelineManagerClient, PipelineRef};

pub(crate) const MAX_WORK_ITEMS_PER_INSTANCE: usize = MAX_INSTANCE_MESHLETS.div_ceil(MESHLET_CULLING_TASK_GROUP_SIZE as usize);
pub(crate) const CHUNK_BITS: u32 = MAX_WORK_ITEMS_PER_INSTANCE.ilog2();
const CHUNK_MASK: u32 = (1 << CHUNK_BITS) - 1;
const _: () = assert!(
	CHUNK_BITS == 7 && MAX_ADDRESSABLE_INSTANCES.ilog2() + CHUNK_BITS == u32::BITS,
	"Update the compact work decoding in the task shader when visibility limits change."
);

/// The most meshlets an instance may draw for them to share task workgroups with other instances' meshlets.
///
/// Such an instance takes one work item for each meshlet where a larger one takes one for every 32, so the limit
/// trades work items for fuller workgroups.
pub(crate) const SHARED_INSTANCE_MESHLETS: u32 = 16;
const _: () = assert!(
	SHARED_INSTANCE_MESHLETS <= CHUNK_MASK,
	"A shared work item names its meshlet in the bits a chunk index takes."
);

/// The `MeshDispatchWorkItem` struct identifies the meshlets one task workgroup or one of its lanes culls: a chunk of
/// 32 meshlets of a large instance, or one meshlet of a small one.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, bytemuck::Pod, bytemuck::Zeroable)]
#[repr(transparent)]
pub(crate) struct MeshDispatchWorkItem {
	pub(in super::super) packed: u32,
}

impl MeshDispatchWorkItem {
	/// The item of a lane that has no meshlet, which pads the last workgroup that small instances share.
	pub(in super::super) const EMPTY: Self = Self { packed: u32::MAX };

	/// Names chunk `chunk_index` of a large instance's meshlets, or meshlet `chunk_index` of a small one. The GPU
	/// packs the frame's items, so only the shader tests pack one here.
	#[cfg(test)]
	pub(in super::super) fn new(instance_index: u32, chunk_index: u32) -> Self {
		debug_assert!(
			(instance_index as usize) < MAX_ADDRESSABLE_INSTANCES && chunk_index <= CHUNK_MASK,
			"Visibility mesh dispatch coordinate exceeds its packed range. The most likely cause is a pipeline limit changing without updating the shared work format."
		);
		Self {
			packed: chunk_index | (instance_index << CHUNK_BITS),
		}
	}
}

/// The work ranges a frame has: for each of the [`PHASES`], the items of its large instances, then the items its
/// small instances share. `scene_records.besl` spells it `WORK_RANGES`.
pub(crate) const WORK_RANGES: usize = 18;

/// The `MeshDispatch` struct identifies the work of one raster phase: the instances one pipeline draws.
///
/// Get the frame's from [`MeshWork::dispatches`] and draw each with
/// [`super::super::render_pass::record_meshlet_dispatches`].
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) struct MeshDispatch {
	/// The phase, which names its two work ranges: the large instances' at twice it, and the shared one after.
	pub(crate) phase: u32,
	/// Base range index into `mesh_dispatch_work` (`0` for camera ranges; `shadow_header / 2` for shadow ranges).
	pub(crate) work_range_base: u32,
	/// How many instances the phase lists. Some may draw nothing from where the camera is.
	pub(crate) listed: u32,
	/// The workgroup counts of every work range, which the GPU writes each frame.
	pub(crate) records: ghi::BufferHandle<[[u32; 3]; WORK_RANGES]>,
}

/// The `PassMeshDispatch` struct holds a [`MeshDispatch`] whose indirect count buffer was declared on an open render pass.
#[derive(Clone, Copy, Debug)]
pub(crate) struct PassMeshDispatch<'p> {
	pub(crate) phase: u32,
	pub(crate) work_range_base: u32,
	pub(crate) listed: u32,
	pub(crate) records: ghi::PassIndirectBuffer<'p, [u32; 3], WORK_RANGES>,
}

impl MeshDispatch {
	pub(crate) fn is_empty(self) -> bool {
		self.listed == 0
	}

	/// Declares this dispatch's indirect buffer on `pass` so it is ready before rendering opens.
	pub(crate) fn use_in<'p, C: ghi::submission::command_buffer::CommandBufferRecording>(
		self,
		pass: &mut ghi::RenderPassBuilder<'p, C>,
	) -> PassMeshDispatch<'p> {
		PassMeshDispatch {
			phase: self.phase,
			work_range_base: self.work_range_base,
			listed: self.listed,
			records: pass.use_indirect(self.records),
		}
	}
}

impl PassMeshDispatch<'_> {
	pub(crate) fn is_empty(self) -> bool {
		self.listed == 0
	}
}

/// The `PhaseDispatches` struct groups the frame's work by the raster phase that consumes it.
#[derive(Clone, Copy, Debug)]
pub(crate) struct PhaseDispatches {
	/// The opaque layer's work in the order [`super::super::render_pass::Pipelines::phases`] requests their pipelines:
	/// solid, masked, double-sided, and double-sided masked.
	pub(crate) opaque_layer: [MeshDispatch; 4],
	pub(crate) transparent: MeshDispatch,
	/// The impostor layer's work, which the visibility and shadow passes draw with the impostor raster shaders.
	pub(crate) impostor: MeshDispatch,
	/// The marked instances' work, which [`super::super::render_pass::MarkedPass`] draws into the mask: solid, masked,
	/// and impostor. Shadow passes have none.
	pub(crate) marked: [MeshDispatch; MARKED_PHASES],
}

/// The words at the start of the work buffer that hold each range's first item and workgroup count, which the task
/// stage finds its items through. `scene_records.besl` spells it `WORK_HEADER`.
const WORK_HEADER: usize = WORK_RANGES * 2;
/// The words at the start of the shadow work region that hold each shadow range's first item and workgroup count.
/// `shadow_work_build.besl` spells it `SHADOW_WORK_HEADER`.
pub(in super::super) const SHADOW_WORK_HEADER: usize = 20;
/// Number of shadow work ranges (chunks + shared for each of the 5 shadow-casting phases).
#[cfg(test)]
pub(in super::super) const SHADOW_WORK_RANGES: usize = SHADOW_WORK_HEADER / 2;
/// The entries of the instance list each workgroup of the count and scatter passes takes. Every phase's entries start
/// at a multiple of it. `work_build.besl` spells it `WORK_GROUP_ENTRIES`.
const GROUP_ENTRIES: usize = 128;

/// Logarithmic camera-distance buckets per phase. `work_build.besl` spells it `WORK_BUCKETS`.
pub(in super::super) const WORK_BUCKETS: usize = 16;

/// Push constant passed to `work-count.besl`: total instance entries and primary camera world-space position.
#[repr(C)]
#[derive(Clone, Copy, bytemuck::Pod, bytemuck::Zeroable)]
struct WorkCountPushConstant {
	entry_count: u32,
	camera_eye: [f32; 3],
}

/// Push constant passed to `shadow-work-count.besl`: instance entries, skipped transparent group span, and view run parameters.
#[repr(C)]
#[derive(Clone, Copy, bytemuck::Pod, bytemuck::Zeroable)]
struct ShadowWorkCountPushConstant {
	entry_count: u32,
	transparent_start: u32,
	transparent_end: u32,
	view_base: u32,
	view_count: u32,
	minimum_caster_extent: f32,
	view_texels: f32,
}

/// Push constant passed to `virtual-shadow-work-count.besl`: instance entries, transparent span, dirty-bit mask, and caster cull parameters.
#[repr(C)]
#[derive(Clone, Copy, bytemuck::Pod, bytemuck::Zeroable)]
struct VirtualShadowWorkCountPushConstant {
	entry_count: u32,
	transparent_start: u32,
	transparent_end: u32,
	dirty_mask: u32,
	minimum_caster_extent: f32,
	view_texels: f32,
}

/// One workgroup scans every phase. Matches the workgroup in `work-ranges.besl.bead`.
pub(in super::super) const RANGE_LANES: u32 = 64;
/// The phases, each a run of the instance list: the scene's raster phases, then the marked ones.
const PHASES: usize = WORK_RANGES / 2;
/// The phases that draw marked instances again: solid, masked, and impostor.
const MARKED_PHASES: usize = 3;
/// The raster phases that draw the scene, which shadow views take their casters from.
const SCENE_PHASES: usize = PHASES - MARKED_PHASES;

/// Returns the marked phase that draws an instance of raster phase `phase` again. Marked instances draw without
/// back-face culling, and blended ones as solid, since the mask needs only their silhouette.
fn marked_phase(phase: usize) -> usize {
	match phase {
		IMPOSTOR_PHASE => 2,
		1 | 3 => 1,
		_ => 0,
	}
}

/// The `ShadowWorkDispatch` struct holds the GPU handles and counts needed to cull casters for one shadow run on the GPU
/// right before its raster render pass and supply the culled [`PhaseDispatches`].
#[derive(Clone, Copy)]
pub(crate) struct ShadowWorkDispatch {
	descriptor_set: ghi::DescriptorSetHandle,
	pipelines: [ghi::PipelineHandle; 3],
	phase_ends: [u32; SCENE_PHASES],
	shadow_header: u32,
	total_capacity: u32,
	pub(crate) dispatches: PhaseDispatches,
}

impl ShadowWorkDispatch {
	/// Records the compute passes that cull shadow-casting instances against `view_base..view_base + view_count`
	/// (frustum, `minimum_caster_extent`, and shadow-view LODs at `view_texels`) and write compact work items and
	/// indirect dispatch records for the following shadow render pass.
	pub(crate) fn record(
		self,
		c: &mut ghi::implementation::CommandBufferRecording,
		view_base: u32,
		view_count: u32,
		minimum_caster_extent: f32,
		view_texels: f32,
	) {
		use ghi::submission::command_buffer::{
			BoundComputePipelineMode as _, BoundPipelineLayoutMode as _, CommonCommandBufferMode as _,
		};

		let [count, _, _] = self.pipelines;
		let (entries, transparent_start, transparent_end) = self.work_layout();
		c.start_region(|label| label.write_str("Shadow Work"));
		let bound = c.bind_compute_pipeline(count);
		bound.bind_descriptor_sets(&[self.descriptor_set]);
		bound.write_push_constant(
			0,
			ShadowWorkCountPushConstant {
				entry_count: entries,
				transparent_start,
				transparent_end,
				view_base,
				view_count,
				minimum_caster_extent,
				view_texels,
			},
		);
		bound.dispatch(Self::work_groups(entries));
		self.record_ranges_and_scatter(c, entries, transparent_start, transparent_end);
		c.end_region();
	}

	/// Records the compute passes that cull shadow casters against virtual shadow map dirty pages (`dirty_mask`: `1`
	/// for static casters into static-dirty pages, `2` for dynamic casters into dynamic-dirty pages) and write compact
	/// shadow work items and indirect dispatch counts for the following page draw.
	pub(crate) fn record_virtual_shadow(
		self,
		c: &mut ghi::implementation::CommandBufferRecording,
		count_pipeline: ghi::PipelineHandle,
		occlusion_set: ghi::DescriptorSetHandle,
		dirty_mask: u32,
		minimum_caster_extent: f32,
		view_texels: f32,
	) {
		use ghi::submission::command_buffer::{
			BoundComputePipelineMode as _, BoundPipelineLayoutMode as _, CommonCommandBufferMode as _,
		};

		let (entries, transparent_start, transparent_end) = self.work_layout();
		c.start_region(|label| label.write_str("Virtual Shadow Work"));
		let bound = c.bind_compute_pipeline(count_pipeline);
		bound.bind_descriptor_sets(&[self.descriptor_set, occlusion_set]);
		bound.write_push_constant(
			0,
			VirtualShadowWorkCountPushConstant {
				entry_count: entries,
				transparent_start,
				transparent_end,
				dirty_mask,
				minimum_caster_extent,
				view_texels,
			},
		);
		bound.dispatch(Self::work_groups(entries));
		self.record_ranges_and_scatter(c, entries, transparent_start, transparent_end);
		c.end_region();
	}

	fn work_layout(self) -> (u32, u32, u32) {
		let entries = self.phase_ends[SCENE_PHASES - 1] * GROUP_ENTRIES as u32;
		(entries, self.phase_ends[3], self.phase_ends[4])
	}

	fn work_groups(entries: u32) -> ghi::DispatchExtent {
		ghi::DispatchExtent::new(
			utils::Extent::line(entries.max(1)),
			utils::Extent::line(GROUP_ENTRIES as u32),
		)
	}

	fn record_ranges_and_scatter(
		self,
		c: &mut ghi::implementation::CommandBufferRecording,
		entries: u32,
		transparent_start: u32,
		transparent_end: u32,
	) {
		use ghi::submission::command_buffer::{
			BoundComputePipelineMode as _, BoundPipelineLayoutMode as _, CommonCommandBufferMode as _,
		};

		let [_, ranges, scatter] = self.pipelines;
		let bound = c.bind_compute_pipeline(ranges);
		bound.bind_descriptor_sets(&[self.descriptor_set]);
		let [opaque, masked, double_sided, double_sided_masked, transparent, impostor] = self.phase_ends;
		bound.write_push_constant(
			0,
			[
				opaque,
				masked,
				double_sided,
				double_sided_masked,
				transparent,
				impostor,
				self.shadow_header,
				self.total_capacity,
			],
		);
		let range_workgroup = utils::Extent::line(RANGE_LANES);
		bound.dispatch(ghi::DispatchExtent::new(range_workgroup, range_workgroup));
		let bound = c.bind_compute_pipeline(scatter);
		bound.bind_descriptor_sets(&[self.descriptor_set]);
		bound.write_push_constant(0, [entries, transparent_start, transparent_end, self.total_capacity]);
		bound.dispatch(Self::work_groups(entries));
	}
}

/// The `MeshWork` struct owns the instance list and the passes that build the frame's work items from it.
///
/// Create it with [`Self::new`]. Call [`Self::write_lists`] on a frame whose copy of the list is out of date, hand
/// [`Self::dispatches`] to the passes that draw meshlets, and [`Self::record`] the build before any of them.
pub(crate) struct MeshWork {
	descriptor_set: ghi::DescriptorSetHandle,
	shadow_descriptor_set: ghi::DescriptorSetHandle,
	pipelines: [PipelineRef; 3],
	shadow_pipelines: [PipelineRef; 3],
	/// Each listed instance's slot, phase by phase, each phase padded to whole groups with empty entries.
	instance_list: ghi::BufferHandle<[u32]>,
	records: ghi::BufferHandle<[[u32; 3]; WORK_RANGES]>,
	shadow_records: ghi::BufferHandle<[[u32; 3]; WORK_RANGES]>,
	/// The words the camera work region holds: the ranges, then the work items.
	capacity: u32,
	/// Word offset in `work_items` where the shadow work header begins (guaranteed even so `work_range * 2` indexes it).
	shadow_header: u32,
	/// Total word length of `work_items`, including the shadow work tail.
	total_capacity: u32,
	/// One past the last group of each phase in the instance list.
	phase_ends: [u32; PHASES],
	/// How many instances each phase lists.
	listed: [u32; PHASES],
	/// Whether a frame already reported that its work doesn't fit, so the warning appears once.
	reported_overflow: bool,
}

impl MeshWork {
	/// Creates the work buffers for `instances` listed instances and `meshlet_groups` work items, binds the work items
	/// and ranges in `scene`, the binder of the pipeline's scene descriptor set, for the meshlet passes to read, and requests the
	/// build pipelines. `meshes` and `primitive_lods` are the instance and detail level records the build reads.
	#[allow(clippy::too_many_arguments)]
	pub(crate) fn new(
		context: &mut ghi::implementation::Context,
		layouts: &SetLayouts,
		pipeline_manager: &PipelineManagerClient,
		scene: crate::rendering::SetBinder<'_>,
		mesh_instances: ghi::BufferHandle<[ShaderMeshInstance]>,
		primitive_lods: ghi::BufferHandle<[ShaderPrimitiveLod]>,
		views: ghi::BaseBufferHandle,
		frame: ghi::BaseBufferHandle,
		instances: u32,
		meshlet_groups: u32,
	) -> Self {
		let fixed = |name, uses| ghi::resources::buffer::Builder::new(uses).name(name);
		let device = |name, uses, length: usize| fixed(name, uses).length(length);
		// Room for every instance twice, since a marked one draws again, with each phase padded to whole groups.
		let entries = 2 * (instances as usize).next_multiple_of(GROUP_ENTRIES) + PHASES * GROUP_ENTRIES;
		let camera_capacity = (meshlet_groups as usize).next_multiple_of(2);
		let shadow_header = WORK_HEADER + camera_capacity;
		let total_words = shadow_header + SHADOW_WORK_HEADER + camera_capacity;
		let instance_list = context
			.build_buffer(super::super::layout::builders::frame_buffer("Visibility Mesh Work Instances").length(entries));
		let entry_items =
			context.build_buffer::<[u32]>(device("Visibility Mesh Work Entry Items", ghi::Uses::Storage, entries));
		let group_items = context.build_buffer::<[[u32; 2]]>(device(
			"Visibility Mesh Work Group Items",
			ghi::Uses::Storage,
			(entries / GROUP_ENTRIES) * WORK_BUCKETS,
		));
		let work_items = context.build_buffer::<[MeshDispatchWorkItem]>(device(
			"Visibility Mesh Dispatch Work",
			ghi::Uses::Storage,
			total_words,
		));
		let records = context.build_buffer::<[[u32; 3]; WORK_RANGES]>(fixed(
			"Visibility Mesh Work Dispatches",
			ghi::Uses::Storage | ghi::Uses::Indirect,
		));
		let shadow_records = context.build_buffer::<[[u32; 3]; WORK_RANGES]>(fixed(
			"Visibility Shadow Work Dispatches",
			ghi::Uses::Storage | ghi::Uses::Indirect,
		));
		let descriptor_set = layouts.create_set(
			context,
			super::super::layout::set_layouts::WORK_BUILD,
			"Visibility Mesh Work Set",
			|set| {
				[
					set.buffer("mesh_instances", mesh_instances),
					set.buffer("primitive_lods", primitive_lods),
					set.buffer("instance_list", instance_list),
					set.buffer("entry_items", entry_items),
					set.buffer("group_items", group_items),
					set.buffer("work_items", work_items),
					set.buffer("work_dispatches", records),
				]
			},
		);
		let shadow_descriptor_set = layouts.create_set(
			context,
			super::super::layout::set_layouts::SHADOW_WORK_BUILD,
			"Visibility Shadow Work Set",
			|set| {
				[
					set.buffer("mesh_instances", mesh_instances),
					set.buffer("primitive_lods", primitive_lods),
					set.buffer("instance_list", instance_list),
					set.buffer("views", views),
					set.buffer("frame", frame),
					set.buffer("entry_items", entry_items),
					set.buffer("group_items", group_items),
					set.buffer("work_items", work_items),
					set.buffer("shadow_dispatches", shadow_records),
				]
			},
		);
		context.write(&[scene.buffer("mesh_dispatch_work", work_items)]);
		Self {
			descriptor_set,
			shadow_descriptor_set,
			pipelines: ["work-count", "work-ranges", "work-scatter"]
				.map(|name| pipeline_manager.request_pipeline(&format!("byte_engine/rendering/visibility/{name}.pipeline"))),
			shadow_pipelines: ["shadow-work-count", "shadow-work-ranges", "shadow-work-scatter"]
				.map(|name| pipeline_manager.request_pipeline(&format!("byte_engine/rendering/visibility/{name}.pipeline"))),
			instance_list,
			records,
			shadow_records,
			capacity: shadow_header as u32,
			shadow_header: shadow_header as u32,
			total_capacity: total_words as u32,
			phase_ends: [0; PHASES],
			listed: [0; PHASES],
			reported_overflow: false,
		}
	}

	/// Writes the frame's copy of the instance list from the opaque, masked, both double-sided, transparent, and
	/// impostor instance lists, each phase padded to whole groups.
	///
	/// Call it on the first frame of each frame sequence after the lists changed. A list whose work doesn't fit the
	/// work buffer, at the detail its instances draw when it's written, logs one warning. The GPU draws the
	/// instances whose work fits and leaves out the ones after them, whenever that happens.
	pub(crate) fn write_lists(&mut self, frame: &mut ghi::implementation::Frame, render_info: &RenderInfo) {
		let entries = frame.map(self.instance_list);
		let lists = [
			&render_info.opaque_instances,
			&render_info.masked_instances,
			&render_info.double_sided_instances,
			&render_info.double_sided_masked_instances,
			&render_info.transparent_instances,
			&render_info.impostor_instances,
		];
		let mut written = 0;
		let mut items = 0;
		for (phase, list) in lists.into_iter().enumerate() {
			let end = (written + list.len()).next_multiple_of(GROUP_ENTRIES);
			for (entry, instance) in entries[written..written + list.len()].iter_mut().zip(list) {
				*entry = instance.mesh_instance_index;
			}
			entries[written + list.len()..end].fill(MeshDispatchWorkItem::EMPTY.packed);
			items += work_items(list);
			written = end;
			self.phase_ends[phase] = (end / GROUP_ENTRIES) as u32;
			self.listed[phase] = list.len() as u32;
		}
		let capacity = self.capacity as usize - WORK_HEADER;
		crate::rendering::warn_once(&mut self.reported_overflow, items > capacity, || {
			format!(
				"Visibility left instances out of a frame. The most likely cause is that the frame's instances need {items} meshlet groups, more than the {capacity} the pipeline holds. Raise `render.instances.meshlet-group-capacity`."
			)
		});
	}

	/// Writes the instances this frame draws again into the mask after the scene's own, each given as its raster phase
	/// and its slot.
	///
	/// Call it every frame, after [`Self::write_lists`]. Marked work comes last in the work buffer, so when the buffer
	/// is full the mask loses instances and the scene doesn't.
	pub(crate) fn write_marked(
		&mut self,
		frame: &mut ghi::implementation::Frame,
		marked: impl Iterator<Item = (usize, u32)> + Clone,
	) {
		let mut end = self.phase_ends[SCENE_PHASES - 1];
		let mut entries = marked.clone().next().is_some().then(|| frame.map(self.instance_list));
		for marked_as in 0..MARKED_PHASES {
			let mut slots = marked
				.clone()
				.filter(|&(phase, _)| marked_phase(phase) == marked_as)
				.map(|(_, slot)| slot)
				.peekable();
			let phase = SCENE_PHASES + marked_as;
			self.listed[phase] = 0;
			if let Some(entries) = &mut entries {
				for group in &mut entries.as_chunks_mut::<GROUP_ENTRIES>().0[end as usize..] {
					if slots.peek().is_none() {
						break;
					}
					for entry in group {
						let slot = slots.next();
						self.listed[phase] += u32::from(slot.is_some());
						*entry = slot.unwrap_or(MeshDispatchWorkItem::EMPTY.packed);
					}
					end += 1;
				}
			}
			self.phase_ends[phase] = end;
		}
	}

	/// Returns the frame's work, by raster phase.
	pub(crate) fn dispatches(&self) -> PhaseDispatches {
		let dispatch = |phase: usize| MeshDispatch {
			phase: phase as u32,
			work_range_base: 0,
			listed: self.listed[phase],
			records: self.records,
		};
		PhaseDispatches {
			opaque_layer: [dispatch(0), dispatch(1), dispatch(2), dispatch(3)],
			transparent: dispatch(4),
			impostor: dispatch(5),
			marked: std::array::from_fn(|marked| dispatch(SCENE_PHASES + marked)),
		}
	}

	/// Returns the GPU shadow-culling dispatch state once its pipelines have compiled.
	pub(crate) fn shadow_work(
		&self,
		pipelines: &crate::rendering::pipelines::pipeline_compilation::ComputePipelines<'_>,
	) -> Option<ShadowWorkDispatch> {
		let [count, ranges, scatter] = self.shadow_pipelines;
		let work_range_base = self.shadow_header / 2;
		let dispatch = |shadow_phase: u32, listed_phase: usize| MeshDispatch {
			phase: shadow_phase,
			work_range_base,
			listed: self.listed[listed_phase],
			records: self.shadow_records,
		};
		let none = MeshDispatch {
			phase: 0,
			work_range_base: 0,
			listed: 0,
			records: self.shadow_records,
		};
		Some(ShadowWorkDispatch {
			descriptor_set: self.shadow_descriptor_set,
			pipelines: [
				pipelines.pipeline(count)?,
				pipelines.pipeline(ranges)?,
				pipelines.pipeline(scatter)?,
			],
			phase_ends: std::array::from_fn(|phase| self.phase_ends[phase]),
			shadow_header: self.shadow_header,
			total_capacity: self.total_capacity,
			dispatches: PhaseDispatches {
				opaque_layer: [dispatch(0, 0), dispatch(1, 1), dispatch(2, 2), dispatch(3, 3)],
				transparent: none,
				impostor: dispatch(4, 5),
				marked: [none; MARKED_PHASES],
			},
		})
	}

	/// Returns the build pipelines once they have compiled. Until then no frame can draw meshlets.
	pub(crate) fn pipelines(
		&self,
		pipelines: &crate::rendering::pipelines::pipeline_compilation::ComputePipelines<'_>,
	) -> Option<[ghi::PipelineHandle; 3]> {
		let [count, ranges, scatter] = self.pipelines;
		Some([
			pipelines.pipeline(count)?,
			pipelines.pipeline(ranges)?,
			pipelines.pipeline(scatter)?,
		])
	}

	/// Records the passes that build and front-to-back bucket the frame's work from its instance records around
	/// `camera_eye`: count each listed instance's items per distance bucket, lay the bucketed ranges out, and scatter
	/// the items. Record it before any pass that draws meshlets, and after anything that writes the frame's instance
	/// records.
	pub(crate) fn record(
		&self,
		c: &mut ghi::implementation::CommandBufferRecording,
		pipelines: [ghi::PipelineHandle; 3],
		camera_eye: [f32; 3],
	) {
		use ghi::submission::command_buffer::{
			BoundComputePipelineMode as _, BoundPipelineLayoutMode as _, CommonCommandBufferMode as _,
		};

		let [count, ranges, scatter] = pipelines;
		let entries = self.phase_ends[PHASES - 1] * GROUP_ENTRIES as u32;
		let groups =
			|| ghi::DispatchExtent::new(utils::Extent::line(entries.max(1)), utils::Extent::line(GROUP_ENTRIES as u32));
		c.start_region(|label| label.write_str("Mesh Work"));
		let bound = c.bind_compute_pipeline(count);
		bound.bind_descriptor_sets(&[self.descriptor_set]);
		bound.write_push_constant(
			0,
			WorkCountPushConstant {
				entry_count: entries,
				camera_eye,
			},
		);
		bound.dispatch(groups());
		let bound = c.bind_compute_pipeline(ranges);
		bound.bind_descriptor_sets(&[self.descriptor_set]);
		// The phases' ends, then the capacity.
		let mut constants = [self.capacity; PHASES + 1];
		constants[..PHASES].copy_from_slice(&self.phase_ends);
		bound.write_push_constant(0, constants);
		let range_workgroup = utils::Extent::line(RANGE_LANES);
		bound.dispatch(ghi::DispatchExtent::new(range_workgroup, range_workgroup));
		let bound = c.bind_compute_pipeline(scatter);
		bound.bind_descriptor_sets(&[self.descriptor_set]);
		bound.write_push_constant(0, [entries, self.capacity]);
		bound.dispatch(groups());
		c.end_region();
	}
}

/// Returns how many work items `instances` take: one for every 32 meshlets of each large instance, and the small
/// ones' meshlets rounded up to whole workgroups.
fn work_items(instances: &[DrawnMeshInstance]) -> usize {
	let lanes = MESHLET_CULLING_TASK_GROUP_SIZE as usize;
	let (mut chunks, mut shared) = (0, 0);
	for instance in instances {
		if instance.meshlet_count > SHARED_INSTANCE_MESHLETS {
			chunks += instance.meshlet_count.div_ceil(MESHLET_CULLING_TASK_GROUP_SIZE) as usize;
		} else {
			shared += instance.meshlet_count as usize;
		}
	}
	chunks + shared.next_multiple_of(lanes)
}

#[cfg(test)]
mod tests {
	use super::*;

	fn instance(mesh_instance_index: u32, meshlet_count: u32) -> DrawnMeshInstance {
		DrawnMeshInstance {
			mesh_instance_index,
			meshlet_count,
		}
	}

	#[test]
	fn large_instances_take_an_item_per_chunk_and_small_ones_share_workgroups() {
		let lanes = MESHLET_CULLING_TASK_GROUP_SIZE as usize;
		// Two chunks, then three meshlets that share one workgroup.
		let instances = [instance(7, 33), instance(11, 0), instance(19, 2), instance(23, 1)];

		assert_eq!(work_items(&instances), 2 + lanes);
		assert_eq!(work_items(&instances[..2]), 2);
		assert_eq!(work_items(&[]), 0);
	}

	#[test]
	fn work_items_address_instances_past_ten_bits() {
		let instance = (MAX_ADDRESSABLE_INSTANCES - 1) as u32;

		let work = MeshDispatchWorkItem::new(instance, CHUNK_MASK);

		assert_eq!((work.packed >> CHUNK_BITS, work.packed & CHUNK_MASK), (instance, CHUNK_MASK));
	}
}
