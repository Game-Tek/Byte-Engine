use crate::{CommandBufferHandle, FrameKey, PresentKey, QueueHandle, SynchronizerHandle};

/// The `BatchToken` struct names one batch recorded inside a [`SubmissionPlan`] so later batches on any queue can
/// wait for it without risking cyclic waits or cross-frame misuse.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct BatchToken {
	frame_index: u64,
	batch_index: u32,
}

impl BatchToken {
	/// Creates a token naming batch `batch_index` of frame `frame_index`.
	pub(crate) const fn new(frame_index: u64, batch_index: u32) -> Self {
		Self { frame_index, batch_index }
	}

	/// Returns the frame index this token belongs to.
	pub(crate) const fn frame_index(self) -> u64 {
		self.frame_index
	}

	/// Returns the batch index within its frame's [`SubmissionPlan`].
	pub(crate) const fn batch_index(self) -> u32 {
		self.batch_index
	}
}

/// The `SubmissionPlan` trait scopes one multi-queue frame's command recording and acyclic inter-queue dependencies.
///
/// Batches can only wait on [`BatchToken`]s returned earlier in the same plan, making cycles impossible. GHI tracks
/// the resources each batch accesses automatically, rejects unordered cross-queue write hazards, inserts native queue
/// barriers/events, and enforces cross-frame ordering on shared resources without exposing backend sync primitives.
pub trait SubmissionPlan<'a> {
	type Frame: crate::submission::frame::Frame<'a>;
	type GraphicsRecording<'record>: crate::submission::command_buffer::CommandBufferRecording
	where
		Self: 'record;
	type ComputeRecording<'record>: crate::submission::command_buffer::ComputeRecording
	where
		Self: 'record;

	/// Returns the frame opened for this multi-queue execution.
	fn frame(&mut self) -> &mut Self::Frame;

	/// Returns the previous frame that completed before this frame began, if any.
	fn completed_frame(&self) -> Option<FrameKey>;

	/// Records a graphics batch on `queue` waiting on `waits` and returns a token later batches may wait on.
	fn graphics<'record>(
		&'record mut self,
		queue: QueueHandle,
		label: Option<&str>,
		waits: &[BatchToken],
		present_keys: &[PresentKey],
		record: impl FnOnce(&mut Self::GraphicsRecording<'record>),
	) -> BatchToken;

	/// Records a compute-only batch on `queue` waiting on `waits` and returns a token later batches may wait on.
	fn compute<'record>(
		&'record mut self,
		queue: QueueHandle,
		label: Option<&str>,
		waits: &[BatchToken],
		record: impl FnOnce(&mut Self::ComputeRecording<'record>),
	) -> BatchToken;
}

/// The `Queue` trait provides the queue-level entry points needed to build and submit graphics work.
pub trait Queue {
	type Frame<'a>: crate::submission::frame::Frame<'a>;
	type Execution<'a>: QueueExecution<'a, Frame = Self::Frame<'a>>;

	/// Creates a command buffer for this queue.
	///
	/// Record per-frame work through [`crate::Frame`]. Use the device recording API
	/// for work that does not belong to a frame.
	fn create_command_buffer(&mut self, name: Option<&str>) -> CommandBufferHandle;

	/// Starts a frame after waiting for its sequence synchronizers.
	///
	/// The returned frame provides safe access to its resources and operations.
	fn start_frame<'a>(
		&'a mut self,
		frame_identity: u64,
		synchronizer_handle: SynchronizerHandle,
	) -> StartedFrame<Self::Frame<'a>>;

	/// Opens the requested frame, lets the closure record submission work, and submits it on this queue.
	fn execute<'a, P>(
		&'a mut self,
		frame: Option<FrameRequest<'a>>,
		wait_for: &[SynchronizerHandle],
		synchronizer: crate::SynchronizerHandle,
		execute: impl FnOnce(&mut Self::Execution<'a>) -> P,
	) where
		P: AsRef<[PresentKey]>;
}

/// The `FrameRequest` struct identifies a frame and the allocator for its temporary host objects.
#[derive(Clone, Copy)]
pub struct FrameRequest<'a> {
	/// The monotonically increasing identity of this submission frame.
	pub index: u64,
	pub synchronizer: SynchronizerHandle,
	#[cfg_attr(not(target_os = "macos"), allow(dead_code, reason = "Only the Metal backend uses it."))]
	pub(crate) allocator: &'a dyn std::alloc::Allocator,
}

impl FrameRequest<'static> {
	/// Creates a frame request that uses the global allocator.
	pub fn new(index: u64, synchronizer: SynchronizerHandle) -> Self {
		Self::new_in(index, synchronizer, &std::alloc::Global)
	}
}

impl<'a> FrameRequest<'a> {
	/// Creates a frame request that uses `allocator` for frame-owned host memory.
	pub fn new_in(index: u64, synchronizer: SynchronizerHandle, allocator: &'a dyn std::alloc::Allocator) -> Self {
		Self {
			index,
			synchronizer,
			allocator,
		}
	}
}

/// The `StartedFrame` struct exists to pair an opened frame with the previous frame that became reusable.
pub struct StartedFrame<F> {
	pub frame: F,
	pub completed_frame: Option<FrameKey>,
}

impl<F> StartedFrame<F> {
	pub fn new(frame: F, completed_frame: Option<FrameKey>) -> Self {
		Self { frame, completed_frame }
	}
}

/// Returns the completed frame after its GPU sequence becomes reusable.
///
/// `None` is returned only during startup, before every sequence has been submitted once.
pub fn completed_frame_key(frame_identity: u64, frames_in_flight: u8) -> Option<FrameKey> {
	frame_identity
		.checked_sub(u64::from(frames_in_flight))
		.map(|frame_identity| FrameKey::new(frame_identity, frames_in_flight))
}

/// The `QueueExecution` trait scopes command-buffer recordings created during one queue submission.
pub trait QueueExecution<'a> {
	type Frame: crate::submission::frame::Frame<'a>;

	/// Returns the frame opened for this queue execution, if one was requested.
	fn frame(&mut self) -> Option<&mut Self::Frame>;

	/// Returns the previous frame that was completed before this execution began, if any.
	fn completed_frame(&self) -> Option<FrameKey>;

	/// Creates a command-buffer recording, passes it to `record`, and schedules it for submission.
	fn record<'record>(
		&'record mut self,
		command_buffer_handle: CommandBufferHandle,
		record: impl FnOnce(&mut <Self::Frame as crate::submission::frame::Frame<'a>>::CBR<'record>),
	) where
		Self::Frame: 'record,
	{
		self.record_with_present_keys(command_buffer_handle, &[], record);
	}

	/// Creates a command-buffer recording that also performs presentation preparation before submission.
	fn record_with_present_keys<'record>(
		&'record mut self,
		command_buffer_handle: CommandBufferHandle,
		present_keys: &[PresentKey],
		record: impl FnOnce(&mut <Self::Frame as crate::submission::frame::Frame<'a>>::CBR<'record>),
	) where
		Self::Frame: 'record;
}

#[cfg(test)]
mod tests {
	use super::completed_frame_key;

	#[test]
	fn completed_frame_is_absent_only_while_sequences_are_first_submitted() {
		assert_eq!(completed_frame_key(0, 2), None);
		assert_eq!(completed_frame_key(1, 2), None);

		let completed_frame = completed_frame_key(2, 2).unwrap();

		assert_eq!(completed_frame.frame_index, 0);
		assert_eq!(completed_frame.sequence_index, 0);
	}

	#[test]
	fn completed_frame_identity_survives_the_former_u32_rollover() {
		let frame_after_u32_max = u64::from(u32::MAX) + 1;
		let completed_frame = completed_frame_key(frame_after_u32_max, 2).unwrap();

		assert_eq!(completed_frame.frame_index, u64::from(u32::MAX) - 1);
		assert_eq!(completed_frame.sequence_index, 0);
	}
}
