//! Multi-queue frame scheduling for scene pipelines and the renderer.
//!
//! Scene pipelines declare graphics and asynchronous compute work through [`FrameSchedule`], connecting producer and
//! consumer stages with [`WorkToken`]s. The scheduler coalesces adjacent same-queue stages, drops redundant transitive
//! waits, and folds everything onto the graphics queue when asynchronous compute is disabled.

use ghi::{SubmissionPlan as _, submission::queue::BatchToken};
use smallvec::SmallVec;

use super::{RenderPassFunction, RenderPassReturn, allocate_render_command};

/// A frame-allocated closure that records compute-only and transfer commands onto a compute queue.
pub trait ComputePassFunction = Fn(&mut ghi::implementation::ComputeCommandBufferRecording);

/// A frame-allocated command that records one compute-queue stage.
pub type ComputePassReturn<'a> = &'a (dyn ComputePassFunction + Send + Sync + 'a);

/// Allocates a compute-queue command in `frame_allocator`.
pub fn allocate_compute_command<'a>(
	frame_allocator: &'a bumpalo::Bump,
	command: impl ComputePassFunction + Send + Sync + 'a,
) -> ComputePassReturn<'a> {
	frame_allocator.alloc(command)
}

/// The `WorkToken` struct names one stage scheduled in a [`FrameSchedule`] so later stages can wait on it.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub struct WorkToken(usize);

/// The `QueueLane` enum selects which hardware queue lane a scheduled stage prefers.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum QueueLane {
	/// Rasterization, presentation, and general commands on the graphics queue.
	Graphics,
	/// Compute, transfer, ray tracing, and acceleration structure commands on the async compute queue.
	Compute,
}

/// The `ScheduleWork` enum carries the frame-allocated recording callback for one scheduled stage.
enum ScheduleWork<'a> {
	Graphics(RenderPassReturn<'a>),
	Compute(ComputePassReturn<'a>),
}

/// One scheduled unit of work inside a [`FrameSchedule`].
struct ScheduleEntry<'a> {
	label: &'static str,
	lane: QueueLane,
	waits: SmallVec<[usize; 4]>,
	work: ScheduleWork<'a>,
}

/// The `CompiledBatch` struct is one coalesced command-buffer submission produced by [`compile_plan`].
#[derive(Debug, PartialEq, Eq)]
pub(crate) struct CompiledBatch {
	pub(crate) lane: QueueLane,
	pub(crate) entries: SmallVec<[usize; 8]>,
	/// Cross-queue predecessor batch indices that must finish before this batch starts.
	pub(crate) cross_queue_waits: SmallVec<[usize; 4]>,
}

/// The `FrameSchedule` struct collects graphics and asynchronous compute work for one sink or one frame, ordered by
/// explicit [`WorkToken`] dependencies.
///
/// Build one inside [`crate::rendering::PipelineManager::prepare`] using [`Self::graphics`] and
/// [`Self::async_compute`], or wrap a single graphics callback with [`Self::single_graphics`]. Next, return it to the
/// renderer, which splices every sink's schedule into the frame and submits it through
/// [`ghi::Context::execute_frame`].
pub struct FrameSchedule<'a> {
	allocator: &'a bumpalo::Bump,
	entries: bumpalo::collections::Vec<'a, ScheduleEntry<'a>>,
}

impl<'a> FrameSchedule<'a> {
	/// Starts an empty schedule whose callbacks live in `allocator`.
	#[must_use]
	pub fn new(allocator: &'a bumpalo::Bump) -> Self {
		Self {
			allocator,
			entries: bumpalo::collections::Vec::new_in(allocator),
		}
	}

	/// Wraps a single graphics callback as a one-stage schedule.
	#[must_use]
	pub fn single_graphics(
		allocator: &'a bumpalo::Bump,
		label: &'static str,
		command: impl RenderPassFunction + Send + Sync + 'a,
	) -> Self {
		let mut schedule = Self::new(allocator);
		schedule.graphics(label, &[], command);
		schedule
	}

	/// Wraps an already-allocated graphics callback as a one-stage schedule.
	#[must_use]
	pub fn from_graphics_return(allocator: &'a bumpalo::Bump, label: &'static str, command: RenderPassReturn<'a>) -> Self {
		let mut schedule = Self::new(allocator);
		schedule.graphics_return(label, &[], command);
		schedule
	}

	/// Reports whether no stages have been added to this schedule.
	#[must_use]
	pub fn is_empty(&self) -> bool {
		self.entries.is_empty()
	}

	/// Schedules a graphics-queue stage that waits on `waits` before running.
	pub fn graphics(
		&mut self,
		label: &'static str,
		waits: &[WorkToken],
		command: impl RenderPassFunction + Send + Sync + 'a,
	) -> WorkToken {
		let command = allocate_render_command(self.allocator, command);
		self.graphics_return(label, waits, command)
	}

	/// Schedules a pre-allocated graphics-queue stage that waits on `waits` before running.
	pub fn graphics_return(
		&mut self,
		label: &'static str,
		waits: &[WorkToken],
		command: RenderPassReturn<'a>,
	) -> WorkToken {
		self.push(label, QueueLane::Graphics, waits, ScheduleWork::Graphics(command))
	}

	/// Schedules a compute-queue stage that waits on `waits` before running.
	///
	/// When asynchronous compute is disabled, the scheduler folds this stage onto the graphics queue in dependency
	/// order without creating an extra command buffer.
	pub fn async_compute(
		&mut self,
		label: &'static str,
		waits: &[WorkToken],
		command: impl ComputePassFunction + Send + Sync + 'a,
	) -> WorkToken {
		let command = allocate_compute_command(self.allocator, command);
		self.push(label, QueueLane::Compute, waits, ScheduleWork::Compute(command))
	}

	/// Appends all stages of `sub` into this schedule, making every root stage of `sub` wait on `root_waits`.
	///
	/// Returns the terminal tokens of `sub` (stages that no other stage in `sub` waits on), or `root_waits` when `sub`
	/// is empty.
	pub(crate) fn append_subschedule(&mut self, sub: FrameSchedule<'a>, root_waits: &[WorkToken]) -> SmallVec<[WorkToken; 4]> {
		if sub.entries.is_empty() {
			return root_waits.iter().copied().collect();
		}
		let base = self.entries.len();
		let sub_len = sub.entries.len();
		let mut has_dependent: SmallVec<[bool; 16]> = smallvec::smallvec![false; sub_len];
		for entry in &sub.entries {
			for &wait in &entry.waits {
				has_dependent[wait] = true;
			}
		}
		for entry in sub.entries {
			let waits = if entry.waits.is_empty() {
				root_waits.iter().map(|token| token.0).collect()
			} else {
				entry.waits.into_iter().map(|wait| base + wait).collect()
			};
			self.entries.push(ScheduleEntry {
				label: entry.label,
				lane: entry.lane,
				waits,
				work: entry.work,
			});
		}
		(0..sub_len)
			.filter(|&index| !has_dependent[index])
			.map(|index| WorkToken(base + index))
			.collect()
	}

	/// Compiles this schedule and records it into `plan`, running `on_frame_start` at the start of the first graphics
	/// batch and `on_frame_end` at the end of the final graphics batch (which also receives `present_keys`).
	#[allow(clippy::too_many_arguments)]
	pub(crate) fn execute_frame(
		self,
		plan: &mut ghi::implementation::queue::FramePlan<'_>,
		graphics_queue: ghi::QueueHandle,
		compute_queue: ghi::QueueHandle,
		present_keys: &[ghi::PresentKey],
		has_async_compute: bool,
		on_frame_start: impl FnOnce(&mut ghi::implementation::CommandBufferRecording),
		on_frame_end: impl FnOnce(&mut ghi::implementation::CommandBufferRecording),
	) {
		let descriptors: SmallVec<[(QueueLane, &[usize]); 16]> = self
			.entries
			.iter()
			.map(|entry| (entry.lane, entry.waits.as_slice()))
			.collect();
		let batches = compile_plan(&descriptors, has_async_compute);

		if batches.is_empty() {
			let mut on_frame_start = Some(on_frame_start);
			let mut on_frame_end = Some(on_frame_end);
			plan.graphics(graphics_queue, Some("Render"), &[], present_keys, |recording| {
				if let Some(start) = on_frame_start.take() {
					start(recording);
				}
				if let Some(end) = on_frame_end.take() {
					end(recording);
				}
			});
			return;
		}

		let first_graphics = batches.iter().position(|batch| batch.lane == QueueLane::Graphics);
		let last_graphics = batches.iter().rposition(|batch| batch.lane == QueueLane::Graphics);
		// The final batch receiving `on_frame_end` and `present_keys` must wait for every trailing compute batch too.
		let trailing_compute_waits: SmallVec<[usize; 4]> = match last_graphics {
			Some(last_g) => ((last_g + 1)..batches.len())
				.filter(|&index| batches[index].lane == QueueLane::Compute)
				.collect(),
			None => (0..batches.len()).collect(),
		};
		let needs_trailing_graphics = last_graphics.is_none() || !trailing_compute_waits.is_empty();

		let mut on_frame_start = Some(on_frame_start);
		let mut on_frame_end = Some(on_frame_end);
		let mut batch_tokens: SmallVec<[BatchToken; 16]> = SmallVec::with_capacity(batches.len());

		// When there is no leading graphics batch, run `on_frame_start` up front before any compute batch starts.
		let leading_start_token = if first_graphics.is_none() {
			let start = on_frame_start.take();
			Some(plan.graphics(graphics_queue, Some("Frame Start"), &[], &[], |recording| {
				if let Some(start) = start {
					start(recording);
				}
			}))
		} else {
			None
		};

		for (batch_index, batch) in batches.iter().enumerate() {
			let mut wait_tokens: SmallVec<[BatchToken; 4]> = batch
				.cross_queue_waits
				.iter()
				.map(|&wait_batch| batch_tokens[wait_batch])
				.collect();
			if batch.lane == QueueLane::Compute
				&& let Some(start_token) = leading_start_token
				&& wait_tokens.is_empty()
			{
				wait_tokens.push(start_token);
			}
			let label = batch
				.entries
				.first()
				.map_or("Render", |&entry_index| self.entries[entry_index].label);

			let token = match batch.lane {
				QueueLane::Graphics => {
					let is_first = first_graphics == Some(batch_index);
					let is_final = !needs_trailing_graphics && last_graphics == Some(batch_index);
					let batch_present = if is_final { present_keys } else { &[] };
					let start = is_first.then(|| on_frame_start.take()).flatten();
					let end = is_final.then(|| on_frame_end.take()).flatten();
					plan.graphics(graphics_queue, Some(label), &wait_tokens, batch_present, |recording| {
						if let Some(start) = start {
							start(recording);
						}
						for &entry_index in &batch.entries {
							match self.entries[entry_index].work {
								ScheduleWork::Graphics(command) => command(recording),
								ScheduleWork::Compute(command) => command(recording.as_compute_mut()),
							}
						}
						if let Some(end) = end {
							end(recording);
						}
					})
				}
				QueueLane::Compute => plan.compute(compute_queue, Some(label), &wait_tokens, |recording| {
					for &entry_index in &batch.entries {
						match self.entries[entry_index].work {
							ScheduleWork::Compute(command) => command(recording),
							ScheduleWork::Graphics(_) => {
								unreachable!("Graphics work is never scheduled onto a compute batch.")
							}
						}
					}
				}),
			};
			batch_tokens.push(token);
		}

		if needs_trailing_graphics {
			let wait_tokens: SmallVec<[BatchToken; 4]> = trailing_compute_waits
				.iter()
				.map(|&batch_index| batch_tokens[batch_index])
				.collect();
			let start = on_frame_start.take();
			let end = on_frame_end.take();
			plan.graphics(graphics_queue, Some("Frame End"), &wait_tokens, present_keys, |recording| {
				if let Some(start) = start {
					start(recording);
				}
				if let Some(end) = end {
					end(recording);
				}
			});
		}
	}

	fn push(
		&mut self,
		label: &'static str,
		lane: QueueLane,
		waits: &[WorkToken],
		work: ScheduleWork<'a>,
	) -> WorkToken {
		let index = self.entries.len();
		for token in waits {
			assert!(
				token.0 < index,
				"WorkToken {} does not name an earlier stage in this FrameSchedule (length {index}). The most likely cause is mixing tokens from another schedule.",
				token.0
			);
		}
		self.entries.push(ScheduleEntry {
			label,
			lane,
			waits: waits.iter().map(|token| token.0).collect(),
			work,
		});
		WorkToken(index)
	}
}

/// Coalesces a DAG of scheduled stages into minimal per-queue batches with transitively reduced cross-queue waits.
///
/// When `has_async_compute` is `false` or no stage targets [`QueueLane::Compute`], all stages fold into one graphics
/// batch in topological order.
pub(crate) fn compile_plan(entries: &[(QueueLane, &[usize])], has_async_compute: bool) -> Vec<CompiledBatch> {
	let n = entries.len();
	if n == 0 {
		return Vec::new();
	}
	if !has_async_compute || !entries.iter().any(|(lane, _)| *lane == QueueLane::Compute) {
		return vec![CompiledBatch {
			lane: QueueLane::Graphics,
			entries: (0..n).collect(),
			cross_queue_waits: SmallVec::new(),
		}];
	}

	// An entry starts a new batch on its lane if it waits on the other lane, or if the prior entry in its lane is
	// awaited by a later entry on the other lane.
	let mut cross_in = vec![false; n];
	let mut cross_out = vec![false; n];
	for i in 0..n {
		let lane_i = entries[i].0;
		for &wait in entries[i].1 {
			debug_assert!(wait < i, "Schedule waits must reference earlier stages.");
			if entries[wait].0 != lane_i {
				cross_in[i] = true;
				cross_out[wait] = true;
			}
		}
	}

	let mut batches: Vec<CompiledBatch> = Vec::new();
	let mut entry_to_batch = vec![0usize; n];
	let mut current_batch: [Option<usize>; 2] = [None, None];

	for i in 0..n {
		let lane = entries[i].0;
		let slot = usize::from(lane == QueueLane::Compute);
		let can_merge = current_batch[slot].is_some_and(|batch_index| {
			let prev = *batches[batch_index].entries.last().expect("Batches are non-empty.");
			!cross_out[prev] && !cross_in[i]
		});
		let batch_index = if can_merge {
			let batch_index = current_batch[slot].expect("Checked above.");
			batches[batch_index].entries.push(i);
			batch_index
		} else {
			let batch_index = batches.len();
			let mut batch_entries = SmallVec::new();
			batch_entries.push(i);
			batches.push(CompiledBatch {
				lane,
				entries: batch_entries,
				cross_queue_waits: SmallVec::new(),
			});
			current_batch[slot] = Some(batch_index);
			batch_index
		};
		entry_to_batch[i] = batch_index;
	}

	// Compute transitive batch reachability (including implicit same-queue submission order) to eliminate redundant
	// cross-queue waits.
	let b_count = batches.len();
	let mut reaches = vec![false; b_count * b_count];
	let mut last_on_lane: [Option<usize>; 2] = [None, None];
	for b in 0..b_count {
		let lane = batches[b].lane;
		let slot = usize::from(lane == QueueLane::Compute);
		reaches[b * b_count + b] = true;

		// Same-queue predecessor batch is already ordered before `b`.
		if let Some(prev_same) = last_on_lane[slot] {
			for k in 0..=prev_same {
				if reaches[prev_same * b_count + k] {
					reaches[b * b_count + k] = true;
				}
			}
		}

		// Collect all distinct cross-queue predecessor batches referenced by entries in `b`.
		let mut raw_cross: SmallVec<[usize; 4]> = SmallVec::new();
		for &entry_index in &batches[b].entries {
			for &wait_entry in entries[entry_index].1 {
				let wait_batch = entry_to_batch[wait_entry];
				debug_assert!(wait_batch <= b, "Coalescing must preserve topological order.");
				if wait_batch != b && batches[wait_batch].lane != lane && !raw_cross.contains(&wait_batch) {
					raw_cross.push(wait_batch);
				}
			}
		}
		// Keep only cross-queue waits not already reached via the same-queue predecessor or another wait.
		raw_cross.sort_unstable_by(|a, c| c.cmp(a));
		let mut minimal: SmallVec<[usize; 4]> = SmallVec::new();
		for wait_batch in raw_cross {
			if !reaches[b * b_count + wait_batch] {
				minimal.push(wait_batch);
				for k in 0..=wait_batch {
					if reaches[wait_batch * b_count + k] {
						reaches[b * b_count + k] = true;
					}
				}
			}
		}
		minimal.reverse();
		batches[b].cross_queue_waits = minimal;
		last_on_lane[slot] = Some(b);
	}

	batches
}

#[cfg(test)]
mod tests {
	use super::{CompiledBatch, QueueLane, compile_plan};

	#[test]
	fn folds_all_stages_into_one_graphics_batch_when_async_compute_is_disabled() {
		let entries: &[(QueueLane, &[usize])] = &[
			(QueueLane::Graphics, &[]),
			(QueueLane::Compute, &[0]),
			(QueueLane::Graphics, &[0]),
			(QueueLane::Compute, &[1, 2]),
			(QueueLane::Graphics, &[2, 3]),
		];

		let batches = compile_plan(entries, false);
		assert_eq!(batches.len(), 1);
		assert_eq!(batches[0].lane, QueueLane::Graphics);
		assert_eq!(batches[0].entries.as_slice(), &[0, 1, 2, 3, 4]);
		assert!(batches[0].cross_queue_waits.is_empty());
	}

	#[test]
	fn coalesces_same_queue_stages_and_splits_only_at_cross_queue_boundaries() {
		// Mirrors the visibility pipeline with setup + G0 -> (G1 || C1) -> (G2 || C2) -> G3 + post-scene.
		let entries: &[(QueueLane, &[usize])] = &[
			(QueueLane::Graphics, &[]),       // 0: Setup
			(QueueLane::Graphics, &[0]),      // 1: G0 (awaited by C1)
			(QueueLane::Graphics, &[1]),      // 2: G1 (awaited by C2)
			(QueueLane::Compute, &[1]),       // 3: C1 (runs parallel to G1)
			(QueueLane::Graphics, &[2]),      // 4: G2 (runs parallel to C2)
			(QueueLane::Compute, &[2, 3]),    // 5: C2 (waits on G1 and C1)
			(QueueLane::Graphics, &[4, 3, 5]),// 6: G3 (waits on G2, C1, C2 -> C1 is redundant via C2)
			(QueueLane::Graphics, &[6]),      // 7: PostScene (coalesces into G3)
		];

		let batches = compile_plan(entries, true);
		let summary: Vec<(QueueLane, Vec<usize>, Vec<usize>)> = batches
			.iter()
			.map(|batch: &CompiledBatch| (batch.lane, batch.entries.to_vec(), batch.cross_queue_waits.to_vec()))
			.collect();

		assert_eq!(
			summary,
			vec![
				(QueueLane::Graphics, vec![0, 1], vec![]),
				(QueueLane::Graphics, vec![2], vec![]),
				(QueueLane::Compute, vec![3], vec![0]),
				(QueueLane::Graphics, vec![4], vec![]),
				(QueueLane::Compute, vec![5], vec![1]),
				(QueueLane::Graphics, vec![6, 7], vec![4]),
			]
		);
	}

	#[test]
	fn allows_independent_roots_to_start_concurrently_without_waits() {
		// When G0 has no setup dependency, G1 and C1 both start at t=0 with zero cross-queue waits.
		let entries: &[(QueueLane, &[usize])] = &[
			(QueueLane::Graphics, &[]),    // 0: G1
			(QueueLane::Compute, &[]),     // 1: C1
			(QueueLane::Graphics, &[0]),   // 2: G2
			(QueueLane::Compute, &[0, 1]), // 3: C2
			(QueueLane::Graphics, &[2, 3]),// 4: G3
		];

		let batches = compile_plan(entries, true);
		let summary: Vec<(QueueLane, Vec<usize>, Vec<usize>)> = batches
			.iter()
			.map(|batch| (batch.lane, batch.entries.to_vec(), batch.cross_queue_waits.to_vec()))
			.collect();

		assert_eq!(
			summary,
			vec![
				(QueueLane::Graphics, vec![0], vec![]),
				(QueueLane::Compute, vec![1], vec![]),
				(QueueLane::Graphics, vec![2], vec![]),
				(QueueLane::Compute, vec![3], vec![0]),
				(QueueLane::Graphics, vec![4], vec![3]),
			]
		);
	}

	#[test]
	fn drops_cross_queue_wait_already_satisfied_by_earlier_same_queue_batch() {
		let entries: &[(QueueLane, &[usize])] = &[
			(QueueLane::Compute, &[]),     // 0: C0
			(QueueLane::Graphics, &[0]),   // 1: G0 waits on C0
			(QueueLane::Graphics, &[0, 1]),// 2: G1 also names C0, already satisfied by G0
		];

		let batches = compile_plan(entries, true);
		// G0 and G1 cannot merge because G1 has a cross-queue wait edge in `entries`, wait: G1 waits on C0 (cross_in),
		// so G1 starts a new batch whose cross-queue wait on C0 is transitively satisfied by G0.
		assert_eq!(batches.len(), 3);
		assert_eq!(batches[1].cross_queue_waits.as_slice(), &[0]);
		assert!(batches[2].cross_queue_waits.is_empty());
	}
}
