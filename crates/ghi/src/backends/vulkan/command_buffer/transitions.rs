use super::*;

/// Width of BC compression blocks in texels.
const BC_BLOCK_EXTENT: usize = 4;

/// Converts a source row pitch into Vulkan's `bufferRowLength`, which counts texels even for block-compressed formats.
pub(super) fn buffer_row_length(format: crate::Formats, source_bytes_per_row: usize) -> u32 {
	match format.bc_bytes_per_block() {
		Some(bytes_per_block) => (source_bytes_per_row / bytes_per_block as usize * BC_BLOCK_EXTENT) as u32,
		None => (source_bytes_per_row / format.size()) as u32,
	}
}

/// Converts a source row count into Vulkan's `bufferImageHeight`, which counts texel rows rather than block rows.
pub(super) fn buffer_image_height(format: crate::Formats, source_row_count: usize) -> u32 {
	match format.bc_bytes_per_block() {
		Some(_) => (source_row_count * BC_BLOCK_EXTENT) as u32,
		None => source_row_count as u32,
	}
}

/// The `ImplicitWork` struct is what a recording records before any command of its own: the zero fills of new buffers
/// in device memory, and the acceleration structure compactions the context queued.
#[derive(Default)]
pub(crate) struct ImplicitWork {
	pub(crate) buffer_clears: Vec<BufferHandle>,
	pub(crate) compactions: Vec<crate::backends::vulkan::acceleration_structures::CompactionCopy>,
}

/// The `PlanningStorage` struct holds the emptied buffers recordings plan their barriers and record undo history in.
/// The context keeps it between recordings, so planning allocates only until some recording has planned a batch as large.
#[derive(Default)]
pub(crate) struct PlanningStorage {
	pub(super) consumptions: Vec<Consumption>,
	pub(super) planned: PlannedTransitions,
	pub(super) undo_states: Vec<(Handles, Option<TransitionState>)>,
	pub(super) undo_buffer_states: Vec<(Handles, Option<BufferTransitionStates>)>,
}

/// The `TransitionStateUpdates` struct carries planner state changes without allocating a boxed callback.
///
/// Every batch of consumptions plans into one inside [`PlannedTransitions`], and applying the batch empties its vectors
/// and returns them to the recording for reuse.
#[derive(Default)]
pub(super) struct TransitionStateUpdates {
	pub(super) states: Vec<(Handles, TransitionState)>,
	pub(super) buffer_states: Vec<(Handles, BufferTransitionStates)>,
	/// Swapchain indices and the stages at which their acquired image is first used.
	pub(super) acquire_waits: SmallVec<[(usize, vk::PipelineStageFlags2); 2]>,
}

impl TransitionStateUpdates {
	pub(super) fn update_buffer_state(
		&mut self,
		handle: Handles,
		range: BufferRange,
		state: TransitionState,
		buffer_states: &HashMap<Handles, BufferTransitionStates>,
	) {
		let updates = &mut self.buffer_states;
		let index = updates.iter().position(|(updated_handle, _)| *updated_handle == handle);
		let existing_states = match index {
			Some(index) => updates[index].1.as_slice(),
			None => buffer_states.get(&handle).map_or(&[][..], SmallVec::as_slice),
		};
		let span = |start, end, state| BufferTransitionState {
			range: BufferRange::from_bounds(start, end),
			state,
		};

		// Tracked ranges are disjoint; split the ones the new range touches so untouched bytes keep their pending state.
		let mut states = BufferTransitionStates::new();
		let mut touched = SmallVec::<[BufferRange; 8]>::new();
		for existing in existing_states {
			if !existing.range.overlaps(range) {
				states.push(*existing);
				continue;
			}

			if existing.range.offset < range.offset {
				states.push(span(existing.range.offset, range.offset, existing.state));
			}
			if existing.range.end() > range.end() {
				states.push(span(range.end(), existing.range.end(), existing.state));
			}

			let overlap = existing.range.intersection(range);
			let overlap_state = if existing.state.reads_only(state) {
				existing.state.merge_reads(state)
			} else {
				state.inherit_last_write_from(existing.state)
			};
			states.push(BufferTransitionState {
				range: overlap,
				state: overlap_state,
			});
			touched.push(overlap);
		}

		touched.sort_unstable_by_key(|range| range.offset);
		let mut cursor = range.offset;
		for touched_range in touched {
			if touched_range.offset > cursor {
				states.push(span(cursor, touched_range.offset, state));
			}
			cursor = cursor.max(touched_range.end());
		}
		if cursor < range.end() {
			states.push(span(cursor, range.end(), state));
		}

		states.sort_unstable_by_key(|state| state.range.offset);
		states.dedup_by(|next, previous| {
			let adjacent = previous.range.end() == next.range.offset && previous.state == next.state;
			if adjacent {
				previous.range = BufferRange::from_bounds(previous.range.offset, next.range.end());
			}
			adjacent
		});

		match index {
			Some(index) => updates[index].1 = states,
			None => updates.push((handle, states)),
		}
	}
}

/// The `PlannedTransitions` struct holds the barriers a batch of consumptions needs, the merge scratch it used to fold
/// repeated consumptions, and the states the batch leaves behind.
#[derive(Default)]
pub(super) struct PlannedTransitions {
	pub(super) image_barriers: Vec<vk::ImageMemoryBarrier2<'static>>,
	pub(super) buffer_barriers: Vec<vk::BufferMemoryBarrier2<'static>>,
	/// The global barrier that orders acceleration structure accesses, which have no buffer range or image of their own
	/// to name. A global barrier covers all memory, so one barrier with the union of every such transition's masks
	/// orders everything the separate ones would.
	pub(super) memory_barrier: Option<vk::MemoryBarrier2<'static>>,
	/// Scratch buffers reused by `merge_repeated_consumptions` across batches and recordings.
	pub(super) merged: Vec<VulkanConsumption>,
	pub(super) merge_index: HashMap<(Handles, vk::ImageLayout), usize>,
	pub(super) updates: TransitionStateUpdates,
}

impl PlannedTransitions {
	/// Empties every batch buffer while keeping its allocated capacity for the next batch.
	pub(super) fn clear(&mut self) {
		self.image_barriers.clear();
		self.buffer_barriers.clear();
		self.memory_barrier = None;
		self.merged.clear();
		self.merge_index.clear();
		self.updates.states.clear();
		self.updates.buffer_states.clear();
		self.updates.acquire_waits.clear();
	}

	/// Applies the planned state updates and swapchain acquire waits to `recording`, then returns the emptied scratch
	/// buffers to `recording` for the next batch.
	pub(super) fn apply(mut self, recording: &mut CommandBufferRecording<'_>) {
		for (handle, state) in self.updates.states.drain(..) {
			recording.set_state(handle, state);
		}
		for (handle, states) in self.updates.buffer_states.drain(..) {
			recording.set_buffer_states(handle, states);
		}
		let sequence_index = recording.sequence_index as usize;
		for (swapchain_index, stage) in self.updates.acquire_waits.drain(..) {
			recording.device.swapchains[swapchain_index].acquire_wait_stages[sequence_index] |= stage;
		}
		self.clear();
		recording.planned_transitions = self;
	}
}
