use ash::vk::{self, Handle as _};
use smallvec::SmallVec;
use utils::{Extent, hash::HashMap};

use super::{
	AccelerationStructureMemory, Buffer, BufferHandle, BufferRange, BufferTransitionState, BufferTransitionStates,
	CommandBufferInternal, Consumption, Context, Handles, Image, ImageHandle, Swapchain, TextureReadbackStorage,
	TransitionState, VulkanConsumption,
	utils::{
		acceleration_structure_access, attachment_image_layout, extent_into_vk_extent, image_aspect_mask,
		texture_format_and_resource_use_to_image_layout, to_access_flags, to_clear_value, to_load_operation,
		to_pipeline_stage_flags, to_store_operation,
	},
};
use crate::{FrameKey, Size, graphics_hardware_interface};

/// Describes a transfer-stage access to `handle` in the transfer layout.
fn transfer_consumption(handle: Handles, access: crate::AccessPolicies) -> Consumption {
	Consumption {
		handle,
		stages: crate::Stages::TRANSFER,
		access,
		layout: crate::Layouts::Transfer,
	}
}

/// The `ComputeCommandBufferRecording` type alias exposes Vulkan compute recordings under the shared cross-backend name.
pub type ComputeCommandBufferRecording<'a> = CommandBufferRecording<'a>;

impl<'a> CommandBufferRecording<'a> {
	/// Borrows this graphics recording as a compute-only recording so compute stages can fold onto the graphics queue
	/// without creating a separate command buffer.
	pub fn as_compute_mut(&mut self) -> &mut ComputeCommandBufferRecording<'a> {
		self
	}
}

/// The `CommandBufferRecording` struct exists to encode Vulkan commands for one GHI command-buffer recording.
pub struct CommandBufferRecording<'a> {
	device: &'a mut Context,
	command_buffer: graphics_hardware_interface::CommandBufferHandle,
	frame_key: Option<FrameKey>,
	sequence_index: u8,
	/// Pre-recording whole-resource state entries, restored in reverse order if the recording is dropped unfinished.
	undo_states: Vec<(Handles, Option<TransitionState>)>,
	/// Pre-recording ranged buffer state entries, restored in reverse order if the recording is dropped unfinished.
	undo_buffer_states: Vec<(Handles, Option<BufferTransitionStates>)>,
	pipeline_bind_point: vk::PipelineBindPoint,

	bound_pipeline: Option<graphics_hardware_interface::PipelineHandle>,
	/// The sets the last `bind_descriptor_sets` bound, which the bound pipeline picks its sets from by layout.
	bound_descriptor_set_handles: SmallVec<[graphics_hardware_interface::DescriptorSetHandle; 8]>,
	/// The bind point of the pipeline bound when those sets were bound. A render pass readies only sets bound for
	/// graphics, since sets a compute pass bound before it are no draw's.
	bound_descriptor_sets_bind_point: vk::PipelineBindPoint,
	/// The bound set the pipeline reads as each of its sets, or `None` for a set none was bound for.
	pipeline_sets: SmallVec<[Option<graphics_hardware_interface::DescriptorSetHandle>; 4]>,
	/// Whether the pipeline or the bound sets changed since the sets' base indices were last pushed.
	descriptor_bindings_dirty: bool,
	descriptor_resources_initialized: bool,
	descriptor_heaps_bound: bool,
	/// The resources consumed so far in the open unordered group, while one is open. Their later consumptions in
	/// the group plan no barrier, because the group's caller promised its commands touch disjoint memory.
	unordered_group: Option<SmallVec<[Handles; 16]>>,
	/// The extent and attachments of the open render pass, from `start_render_pass` to `end_render_pass`. Rendering
	/// begins with them at the pass's first draw, and attachment reads find the images they name in them.
	render_pass: Option<(Extent, SmallVec<[graphics_hardware_interface::AttachmentInformation; 8]>)>,
	/// Whether the open render pass began rendering.
	active_rendering: bool,
	/// Extent of the render pass being recorded; scissors are clamped to it.
	active_render_extent: Extent,
	texture_readbacks: SmallVec<[graphics_hardware_interface::TextureCopyHandle; 4]>,
	readbacks_finalized: bool,
	/// The acceleration structure work the recording holds until it executes or is dropped. The first build or
	/// compaction makes it, so recordings without any stay as small as they were.
	builds: Option<Box<crate::backends::vulkan::acceleration_structures::RecordedBuilds>>,
	/// The descriptor consumptions of the batch being planned, kept between batches so collecting them doesn't
	/// allocate on every draw. It comes from, and returns to, the context's [`PlanningStorage`].
	consumptions: Vec<Consumption>,
	/// The emptied barrier, merge, and state-update buffers of the last applied [`PlannedTransitions`], which the next
	/// batch plans into. Planning borrows the recording immutably, so callers take the struct out before planning, and
	/// applying the planned updates puts it back.
	planned_transitions: PlannedTransitions,
}

impl Drop for CommandBufferRecording<'_> {
	fn drop(&mut self) {
		if !self.readbacks_finalized {
			// Restore pre-recording states in reverse order so repeated mutations to one resource revert to its
			// original entry.
			for (handle, previous) in self.undo_states.drain(..).rev() {
				match previous {
					Some(state) => {
						self.device.states.insert(handle, state);
					}
					None => {
						self.device.states.remove(&handle);
					}
				}
			}
			for (handle, previous) in self.undo_buffer_states.drain(..).rev() {
				match previous {
					Some(states) => {
						self.device.buffer_states.insert(handle, states);
					}
					None => {
						self.device.buffer_states.remove(&handle);
					}
				}
			}
			for handle in std::mem::take(&mut self.texture_readbacks) {
				self.device.cancel_texture_readback(handle);
			}
		}
		// The next recording plans into the buffers this one grew.
		self.device.planning_storage = PlanningStorage {
			consumptions: std::mem::take(&mut self.consumptions),
			planned: std::mem::take(&mut self.planned_transitions),
			undo_states: std::mem::take(&mut self.undo_states),
			undo_buffer_states: std::mem::take(&mut self.undo_buffer_states),
		};
		// A recording that executed handed its builds to the context already, so only a dropped one has any left.
		if let Some(builds) = self.builds.take() {
			self.device.abandon_recorded_builds(builds);
		}
	}
}

mod operations;
mod recording;
mod transitions;

pub(crate) use transitions::{ImplicitWork, PlanningStorage};
use transitions::{PlannedTransitions, buffer_image_height, buffer_row_length};

#[cfg(test)]
mod tests {
	use ash::vk::{AccessFlags2 as A, ImageLayout as L, PipelineStageFlags2 as S};

	use super::*;

	type BufferStates = HashMap<Handles, BufferTransitionStates>;

	fn buf(index: usize) -> Handles {
		Handles::Buffer(BufferHandle::from_index(index))
	}

	fn img(index: usize) -> Handles {
		Handles::Image(ImageHandle::from_index(index))
	}

	fn transition(stage: S, access: A, layout: L) -> TransitionState {
		TransitionState::new(stage, access, layout)
	}

	fn buffer_transition(stage: S, access: A) -> TransitionState {
		transition(stage, access, L::UNDEFINED)
	}

	/// Builds a state that is read after a write it still has to order against.
	fn read_after_write(stage: S, access: A, layout: L, write_stage: S, write_access: A) -> TransitionState {
		let mut state = transition(stage, access, layout);
		state.last_write_stage = write_stage;
		state.last_write_access = write_access;
		state
	}

	fn consumption(handle: Handles, state: TransitionState) -> VulkanConsumption {
		VulkanConsumption {
			handle,
			stages: state.stage,
			access: state.access,
			layout: state.layout,
			range: None,
		}
	}

	fn ranged_consumption(handle: Handles, state: TransitionState, range: BufferRange) -> VulkanConsumption {
		VulkanConsumption {
			range: Some(range),
			..consumption(handle, state)
		}
	}

	fn buffer_states(handle: Handles, ranges: &[(BufferRange, TransitionState)]) -> BufferStates {
		let ranges = ranges.iter().map(|&(range, state)| BufferTransitionState { range, state });
		HashMap::from_iter([(handle, ranges.collect())])
	}

	/// Plans `consumptions` against the given whole-resource and ranged buffer states.
	/// Lookups without a provided result panic, which also checks that the planner does not resolve unrelated handles.
	fn plan<const N: usize>(
		states: &[(Handles, TransitionState)],
		buffer_states: &BufferStates,
		consumptions: [VulkanConsumption; N],
		image: Option<(vk::Image, vk::Format)>,
		buffer: Option<vk::Buffer>,
	) -> PlannedTransitions {
		CommandBufferRecording::plan_vulkan_resource_transitions(
			&states.iter().copied().collect(),
			buffer_states,
			consumptions,
			PlannedTransitions::default(),
			|_| Some(image.expect("Unexpected image lookup.")),
			|_| Some(buffer.expect("Unexpected buffer lookup.")),
		)
	}

	fn plan_buffer(prev: TransitionState, next: TransitionState) -> PlannedTransitions {
		let handle = buf(1);
		plan(
			&[(handle, prev)],
			&BufferStates::default(),
			[consumption(handle, next)],
			None,
			Some(vk::Buffer::from_raw(1)),
		)
	}

	fn plan_image(prev: TransitionState, next: TransitionState) -> PlannedTransitions {
		let handle = img(1);
		plan(
			&[(handle, prev)],
			&BufferStates::default(),
			[consumption(handle, next)],
			Some((vk::Image::from_raw(1), vk::Format::R8G8B8A8_UNORM)),
			None,
		)
	}

	fn plan_buffer_ranges(tracked: &BufferStates, next: VulkanConsumption) -> PlannedTransitions {
		plan(&[], tracked, [next], None, Some(vk::Buffer::from_raw(1)))
	}

	#[test]
	fn planner_barriers_equal_write_states() {
		let write = buffer_transition(S::TRANSFER, A::TRANSFER_WRITE);
		let planned = plan_buffer(write, write);

		assert!(planned.image_barriers.is_empty());
		assert_eq!(planned.buffer_barriers.len(), 1);
		assert_eq!(planned.updates.states.len(), 1);
		let barrier = planned.buffer_barriers[0];
		assert_eq!((barrier.src_stage_mask, barrier.src_access_mask), (write.stage, write.access));
		assert_eq!((barrier.dst_stage_mask, barrier.dst_access_mask), (write.stage, write.access));
	}

	#[test]
	fn planner_merges_read_after_read_buffer_state_without_a_barrier() {
		let fragment_read = buffer_transition(S::FRAGMENT_SHADER, A::SHADER_READ);
		let compute_read = buffer_transition(S::COMPUTE_SHADER, A::SHADER_READ);
		let planned = plan_buffer(fragment_read, compute_read);

		assert!(planned.buffer_barriers.is_empty());
		assert_eq!(planned.updates.states.len(), 1);
		assert!(planned.updates.states[0].1.stage.contains(fragment_read.stage | compute_read.stage));
	}

	#[test]
	fn planner_barriers_read_after_read_for_stages_the_last_write_barrier_missed() {
		let fragment_read = read_after_write(S::FRAGMENT_SHADER, A::SHADER_READ, L::UNDEFINED, S::TRANSFER, A::TRANSFER_WRITE);
		let planned = plan_buffer(fragment_read, buffer_transition(S::VERTEX_SHADER, A::SHADER_READ));

		assert_eq!(planned.buffer_barriers.len(), 1);
		let barrier = planned.buffer_barriers[0];
		assert!(barrier.src_stage_mask.contains(S::TRANSFER));
		assert!(barrier.src_access_mask.contains(A::TRANSFER_WRITE));
		assert_eq!(barrier.dst_stage_mask, S::VERTEX_SHADER);
		assert!(planned.updates.states[0].1.stage.contains(S::FRAGMENT_SHADER | S::VERTEX_SHADER));
	}

	#[test]
	fn planner_skips_read_after_read_already_visible_to_the_new_stage() {
		let sampled = read_after_write(
			S::FRAGMENT_SHADER | S::COMPUTE_SHADER,
			A::SHADER_SAMPLED_READ,
			L::SHADER_READ_ONLY_OPTIMAL,
			S::TRANSFER,
			A::TRANSFER_WRITE,
		);
		let planned = plan_image(sampled, transition(S::COMPUTE_SHADER, A::SHADER_SAMPLED_READ, L::SHADER_READ_ONLY_OPTIMAL));

		assert!(planned.image_barriers.is_empty());
		assert_eq!(planned.updates.states.len(), 1);
	}

	#[test]
	fn planner_barriers_first_reader_after_a_consumed_transfer_write() {
		// consume_last_resources leaves pending uploads as a TRANSFER/NONE state that only remembers the write.
		let consumed_upload = read_after_write(S::TRANSFER, A::NONE, L::GENERAL, S::TRANSFER, A::TRANSFER_WRITE);
		let planned = plan_image(consumed_upload, transition(S::FRAGMENT_SHADER, A::SHADER_READ, L::GENERAL));

		assert_eq!(planned.image_barriers.len(), 1);
		let barrier = planned.image_barriers[0];
		assert_eq!((barrier.old_layout, barrier.new_layout), (L::GENERAL, L::GENERAL));
		assert!(barrier.src_access_mask.contains(A::TRANSFER_WRITE));
		assert_eq!(barrier.dst_stage_mask, S::FRAGMENT_SHADER);
	}

	#[test]
	fn planner_barriers_image_read_after_read_for_uncovered_stages_without_write_history() {
		// The layout transition into this state is itself a write the new stage must be ordered after.
		let fragment_sample = transition(S::FRAGMENT_SHADER, A::SHADER_SAMPLED_READ, L::SHADER_READ_ONLY_OPTIMAL);
		let vertex_sample = transition(S::VERTEX_SHADER, A::SHADER_SAMPLED_READ, L::SHADER_READ_ONLY_OPTIMAL);
		let planned = plan_image(fragment_sample, vertex_sample);

		assert_eq!(planned.image_barriers.len(), 1);
		assert!(planned.image_barriers[0].src_stage_mask.contains(fragment_sample.stage));
	}

	#[test]
	fn planner_keeps_pending_writes_for_untouched_parts_of_a_split_buffer_range() {
		let handle = buf(24);
		let copy_write = buffer_transition(S::COPY, A::TRANSFER_WRITE);
		let compute_read = buffer_transition(S::COMPUTE_SHADER, A::SHADER_READ);
		let mut tracked = buffer_states(handle, &[(BufferRange::new(0, 128), copy_write)]);

		let first = plan_buffer_ranges(&tracked, ranged_consumption(handle, compute_read, BufferRange::new(64, 64)));
		assert_eq!(first.buffer_barriers.len(), 1);
		assert_eq!((first.buffer_barriers[0].offset, first.buffer_barriers[0].size), (64, 64));
		tracked.extend(first.updates.buffer_states);

		let second = plan_buffer_ranges(&tracked, ranged_consumption(handle, compute_read, BufferRange::new(0, 64)));
		assert_eq!(second.buffer_barriers.len(), 1);
		let barrier = second.buffer_barriers[0];
		assert_eq!((barrier.offset, barrier.size), (0, 64));
		assert!(barrier.src_access_mask.contains(A::TRANSFER_WRITE));
	}

	#[test]
	fn planner_clips_buffer_barriers_to_each_tracked_range() {
		let handle = buf(25);
		let write = buffer_transition(S::COPY, A::TRANSFER_WRITE);
		let tracked = buffer_states(
			handle,
			&[(BufferRange::new(0, 64), write), (BufferRange::new(64, vk::WHOLE_SIZE), write)],
		);
		let vertex_read = buffer_transition(S::VERTEX_INPUT, A::VERTEX_ATTRIBUTE_READ);

		let planned = plan_buffer_ranges(&tracked, consumption(handle, vertex_read));
		let ranges: Vec<_> = planned.buffer_barriers.iter().map(|b| (b.offset, b.size)).collect();
		assert_eq!(ranges, vec![(0, 64), (64, vk::WHOLE_SIZE)]);
		let (_, states) = &planned.updates.buffer_states[0];
		assert_eq!(states.len(), 1, "identical adjacent read states should coalesce");
		assert!(states[0].range == BufferRange::new(0, vk::WHOLE_SIZE));
	}

	#[test]
	fn acquired_swapchain_image_barrier_is_sourced_from_its_first_use_stage() {
		let handle = img(26);
		let acquired = vk::Image::from_raw(26);
		let mut planned = plan(
			&[(handle, transition(S::NONE, A::NONE, L::UNDEFINED))],
			&BufferStates::default(),
			[consumption(handle, transition(S::COMPUTE_SHADER, A::SHADER_STORAGE_WRITE, L::GENERAL))],
			Some((acquired, vk::Format::B8G8R8A8_UNORM)),
			None,
		);

		let first_use_stage = CommandBufferRecording::chain_barriers_to_acquire(&mut planned.image_barriers, acquired);
		assert_eq!(first_use_stage, S::COMPUTE_SHADER);
		let barrier = planned.image_barriers[0];
		assert_eq!(barrier.src_stage_mask, S::COMPUTE_SHADER);
		assert_eq!((barrier.old_layout, barrier.new_layout), (L::UNDEFINED, L::GENERAL));
	}

	#[test]
	fn planner_skips_non_overlapping_buffer_ranges() {
		let handle = buf(12);
		let copy_write = buffer_transition(S::COPY, A::TRANSFER_WRITE);
		let tracked = buffer_states(handle, &[(BufferRange::new(0, 64), copy_write)]);
		let planned = plan_buffer_ranges(&tracked, ranged_consumption(handle, copy_write, BufferRange::new(128, 64)));

		assert!(planned.buffer_barriers.is_empty());
		assert_eq!(planned.updates.buffer_states.len(), 1);
	}

	#[test]
	fn planner_includes_last_buffer_write_when_read_state_transitions_to_write() {
		let handle = buf(14);
		let copy_write = buffer_transition(S::COPY, A::TRANSFER_WRITE);
		let read_state = read_after_write(S::COMPUTE_SHADER, A::SHADER_READ, L::UNDEFINED, copy_write.stage, copy_write.access);
		let range = BufferRange::new(64, 64);
		let tracked = buffer_states(handle, &[(range, read_state)]);

		let planned = plan_buffer_ranges(&tracked, ranged_consumption(handle, copy_write, range));
		assert_eq!(planned.buffer_barriers.len(), 1);
		let barrier = planned.buffer_barriers[0];
		assert!(barrier.src_stage_mask.contains(read_state.stage | copy_write.stage));
		assert!(barrier.src_access_mask.contains(read_state.access | copy_write.access));
		assert_eq!((barrier.dst_stage_mask, barrier.dst_access_mask), (copy_write.stage, copy_write.access));
	}

	#[test]
	fn planner_merges_repeated_consumptions_of_one_resource_into_one_barrier() {
		// Uploading several mips of one image consumes it once per mip in the same batch, and a mesh buffer read as
		// vertices and indices needs one barrier, after which later writers wait for both reads.
		let image = img(31);
		let buffer = buf(10);
		let sampled = transition(S::FRAGMENT_SHADER, A::SHADER_READ, L::SHADER_READ_ONLY_OPTIMAL);
		let upload = consumption(image, transition(S::TRANSFER, A::TRANSFER_WRITE, L::TRANSFER_DST_OPTIMAL));
		let source = buffer_transition(S::TRANSFER, A::TRANSFER_WRITE);
		let vertex_read = buffer_transition(S::VERTEX_INPUT, A::VERTEX_ATTRIBUTE_READ);
		let index_read = buffer_transition(S::INDEX_INPUT, A::INDEX_READ);

		let planned = plan(
			&[(image, sampled), (buffer, source)],
			&BufferStates::default(),
			[
				upload.clone(),
				upload.clone(),
				upload,
				consumption(buffer, vertex_read),
				consumption(buffer, index_read),
			],
			Some((vk::Image::from_raw(31), vk::Format::R8G8B8A8_UNORM)),
			Some(vk::Buffer::from_raw(333)),
		);

		assert_eq!(planned.image_barriers.len(), 1);
		assert_eq!(planned.image_barriers[0].old_layout, sampled.layout);
		let (stage, access) = (vertex_read.stage | index_read.stage, vertex_read.access | index_read.access);
		assert_eq!(planned.buffer_barriers.len(), 1);
		let barrier = planned.buffer_barriers[0];
		assert_eq!(
			(
				barrier.src_stage_mask,
				barrier.src_access_mask,
				barrier.dst_stage_mask,
				barrier.dst_access_mask
			),
			(source.stage, source.access, stage, access)
		);
		assert_eq!(planned.updates.states.len(), 2);
		let (_, state) = planned.updates.states[1];
		assert_eq!((state.stage, state.access), (stage, access));
	}

	#[test]
	fn compressed_copy_rows_count_texels() {
		// 64 texels wide is 16 blocks of 16 bytes; 8 block rows are 32 texel rows.
		for format in [
			crate::Formats::BC5,
			crate::Formats::BC5SNORM,
			crate::Formats::BC7,
			crate::Formats::BC7SRGB,
		] {
			assert_eq!(buffer_row_length(format, 256), 64);
			assert_eq!(buffer_image_height(format, 8), 32);
		}
	}

	#[test]
	fn planner_skips_resources_without_native_storage_and_does_not_update_state() {
		let write = buffer_transition(S::TRANSFER, A::TRANSFER_WRITE);
		let planned = plan(
			&[],
			&BufferStates::default(),
			[consumption(img(5), write), consumption(buf(7), write)],
			Some((vk::Image::null(), vk::Format::R8G8B8A8_UNORM)),
			Some(vk::Buffer::null()),
		);

		assert!(planned.image_barriers.is_empty() && planned.buffer_barriers.is_empty());
		assert!(planned.updates.states.is_empty());
	}
}
