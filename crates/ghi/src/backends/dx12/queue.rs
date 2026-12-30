use super::context::Context;
use crate::submission::frame::Frame as _;
use crate::{CommandBufferHandle, PresentKey, QueueHandle, SynchronizerHandle};

/// The `Execution` struct collects frame-scoped DX12 command recordings for one queue submission.
pub struct Execution<'a> {
	pub(crate) frame: Option<super::Frame<'a>>,
	pub(crate) completed_frame: Option<crate::FrameKey>,
	pub(crate) command_buffers: smallvec::SmallVec<[CommandBufferHandle; 4]>,
	pub(crate) prepared_present_keys: smallvec::SmallVec<[PresentKey; 4]>,
	pub(crate) queue_handle: QueueHandle,
}

impl Drop for Execution<'_> {
	fn drop(&mut self) {
		let Some(frame) = self.frame.as_mut() else {
			return;
		};
		// Recordings update state in order, so abandon them in reverse to restore the committed state.
		for &command_buffer in self.command_buffers.iter().rev() {
			frame.device().discard_command_buffer_recording(command_buffer);
		}
	}
}

/// The `FramePlan` struct sequences multi-queue frame batches on DX12 (folding onto the primary queue until
/// cross-queue fence support is added for DX12).
pub struct FramePlan<'a> {
	execution: Execution<'a>,
	primary_queue: QueueHandle,
	batch_count: u32,
}

impl<'a> crate::submission::queue::SubmissionPlan<'a> for FramePlan<'a> {
	type Frame = super::Frame<'a>;
	type GraphicsRecording<'record>
		= super::CommandBufferRecording<'record>
	where
		Self: 'record;
	type ComputeRecording<'record>
		= super::CommandBufferRecording<'record>
	where
		Self: 'record;

	fn frame(&mut self) -> &mut Self::Frame {
		self.execution.frame.as_mut().expect("FramePlan has already finished.")
	}

	fn completed_frame(&self) -> Option<crate::FrameKey> {
		self.execution.completed_frame
	}

	fn graphics<'record>(
		&'record mut self,
		_queue: QueueHandle,
		label: Option<&str>,
		_waits: &[crate::submission::queue::BatchToken],
		present_keys: &[PresentKey],
		record: impl FnOnce(&mut Self::GraphicsRecording<'record>),
	) -> crate::submission::queue::BatchToken {
		use crate::submission::queue::QueueExecution as _;

		let frame = self.execution.frame.as_mut().expect("FramePlan has already finished.");
		let frame_index = frame.key().frame_index;
		let batch_index = self.batch_count;
		// Reuse pooled per-batch command buffers across frames instead of allocating a new allocator and list per frame.
		let handle = frame
			.device()
			.plan_command_buffer(self.primary_queue, batch_index as usize, label);
		self.execution.record_with_present_keys(handle, present_keys, record);
		self.batch_count += 1;
		crate::submission::queue::BatchToken::new(frame_index, batch_index)
	}

	fn compute<'record>(
		&'record mut self,
		queue: QueueHandle,
		label: Option<&str>,
		waits: &[crate::submission::queue::BatchToken],
		record: impl FnOnce(&mut Self::ComputeRecording<'record>),
	) -> crate::submission::queue::BatchToken {
		self.graphics(queue, label, waits, &[], record)
	}
}

impl<'a> FramePlan<'a> {
	pub(crate) fn execute<P: AsRef<[PresentKey]>>(
		context: &'a mut Context,
		request: crate::submission::queue::FrameRequest<'a>,
		primary_queue: QueueHandle,
		run: impl FnOnce(&mut Self) -> P,
	) {
		context.validate_queue_submission_state();
		let frames = context.frames;
		let started_frame = context.start_frame(request.index, request.synchronizer);
		let sequence_index = started_frame.key().sequence_index;
		let mut plan = Self {
			execution: Execution {
				queue_handle: primary_queue,
				frame: Some(started_frame),
				completed_frame: crate::submission::queue::completed_frame_key(request.index, frames),
				command_buffers: smallvec::SmallVec::new(),
				prepared_present_keys: smallvec::SmallVec::new(),
			},
			primary_queue,
			batch_count: 0,
		};
		let present_keys = run(&mut plan);
		plan.execution.finish(request.synchronizer, sequence_index, present_keys.as_ref());
	}
}

/// The `Queue` struct provides borrowed DX12 queue submission through the shared GHI queue API.
pub struct Queue<'a> {
	pub(crate) device: &'a mut Context,
	pub(crate) queue_handle: QueueHandle,
}

impl Execution<'_> {
	/// Completes one queue execution after the recording closure releases its command-buffer borrows.
	fn finish(mut self, synchronizer: SynchronizerHandle, sequence_index: u8, present_keys: &[PresentKey]) {
		let frame = self.frame.as_mut().expect(
			"Frame is required to finish a recorded DX12 execution. The most likely cause is that a frameless execution accepted a command buffer.",
		);
		// Keep the handles until the whole batch enters the native queue so unwinding restores journals in reverse order.
		frame.device().submit_execution(
			self.queue_handle,
			&self.command_buffers,
			&self.prepared_present_keys,
			synchronizer,
			sequence_index,
			present_keys,
		);
		self.command_buffers.clear();
		self.prepared_present_keys.clear();
	}
}

impl<'a> crate::submission::queue::QueueExecution<'a> for Execution<'a> {
	type Frame = super::Frame<'a>;

	fn frame(&mut self) -> Option<&mut Self::Frame> {
		self.frame.as_mut()
	}

	fn completed_frame(&self) -> Option<crate::FrameKey> {
		self.completed_frame
	}

	fn record_with_present_keys<'record>(
		&'record mut self,
		command_buffer_handle: CommandBufferHandle,
		present_keys: &[PresentKey],
		record: impl FnOnce(&mut <Self::Frame as crate::submission::frame::Frame<'a>>::CBR<'record>),
	) where
		Self::Frame: 'record,
	{
		assert!(
			!self.command_buffers.contains(&command_buffer_handle),
			"DX12 command buffer is already scheduled. The most likely cause is that one execution recorded the same handle more than once."
		);
		for &present_key in present_keys {
			assert!(
				!self.prepared_present_keys.contains(&present_key),
				"Duplicate DX12 present key. The most likely cause is that one execution scheduled the same acquired image more than once."
			);
		}
		let frame = self.frame.as_mut().expect(
			"Frame is required to record a DX12 frame command buffer. The most likely cause is that Queue::execute was called without a frame request.",
		);
		let sequence_index = crate::submission::frame::Frame::key(frame).sequence_index;
		frame
			.device()
			.validate_present_keys(self.queue_handle, sequence_index, present_keys);
		frame
			.device()
			.validate_command_buffer_for_execution(command_buffer_handle, self.queue_handle);
		self.prepared_present_keys.extend_from_slice(present_keys);
		let mut command_buffer = frame.create_command_buffer_recording(command_buffer_handle);
		record(&mut command_buffer);
		// Present keys are recorded after user commands so swapchain proxy images written by compute passes
		// are copied to the native backbuffer before the command list is submitted.
		command_buffer.record_present_preparation(present_keys);
		command_buffer.finish_for_submission();
		self.command_buffers.push(command_buffer_handle);
	}
}

impl crate::submission::queue::Queue for Queue<'_> {
	type Frame<'a> = super::Frame<'a>;
	type Execution<'a> = Execution<'a>;

	fn create_command_buffer(&mut self, name: Option<&str>) -> CommandBufferHandle {
		self.device.create_command_buffer(name, self.queue_handle)
	}

	fn start_frame<'a>(
		&'a mut self,
		index: u64,
		synchronizer_handle: SynchronizerHandle,
	) -> crate::submission::queue::StartedFrame<Self::Frame<'a>> {
		let frames = self.device.frames;
		crate::submission::queue::StartedFrame::new(
			self.device.start_frame(index, synchronizer_handle),
			crate::submission::queue::completed_frame_key(index, frames),
		)
	}

	fn execute<'a, P>(
		&'a mut self,
		frame: Option<crate::submission::queue::FrameRequest<'a>>,
		_wait_for: &[SynchronizerHandle],
		_synchronizer: SynchronizerHandle,
		execute: impl FnOnce(&mut Self::Execution<'a>) -> P,
	) where
		P: AsRef<[PresentKey]>,
	{
		self.device.validate_queue_submission_state();
		if let Some(frame) = frame.as_ref() {
			assert_eq!(
				frame.synchronizer, _synchronizer,
				"Invalid DX12 frame synchronizer. The most likely cause is that the execution would signal a different fence than the one used to retire this frame sequence."
			);
		}
		for &wait_synchronizer in _wait_for {
			self.device.queue_wait_for_synchronizer(self.queue_handle, wait_synchronizer);
		}
		match frame {
			Some(frame) => {
				let frames = self.device.frames;
				let sequence_index = (frame.index % u64::from(frames)) as u8;
				let started_frame = crate::submission::queue::StartedFrame::new(
					self.device.start_frame(frame.index, frame.synchronizer),
					crate::submission::queue::completed_frame_key(frame.index, frames),
				);
				let mut execution = Execution {
					frame: Some(started_frame.frame),
					completed_frame: started_frame.completed_frame,
					command_buffers: smallvec::SmallVec::new(),
					prepared_present_keys: smallvec::SmallVec::new(),
					queue_handle: self.queue_handle,
				};
				let present_keys = execute(&mut execution);
				execution.finish(_synchronizer, sequence_index, present_keys.as_ref());
			}
			None => {
				let mut execution = Execution {
					frame: None,
					completed_frame: None,
					command_buffers: smallvec::SmallVec::new(),
					prepared_present_keys: smallvec::SmallVec::new(),
					queue_handle: self.queue_handle,
				};
				let present_keys = execute(&mut execution);
				assert!(
					execution.command_buffers.is_empty(),
					"Frameless DX12 execution recorded a command buffer. The most likely cause is that the recording API bypassed its frame requirement."
				);
				// Dropping a frameless execution does nothing, so it can outlive the submission.
				self.device.submit_execution(
					self.queue_handle,
					&[],
					&execution.prepared_present_keys,
					_synchronizer,
					0,
					present_keys.as_ref(),
				);
			}
		}
	}
}
