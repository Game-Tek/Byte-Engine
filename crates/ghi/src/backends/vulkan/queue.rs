use super::context::Context;
use crate::backends::vulkan::Frame;
use crate::{context::Context as _, submission::frame::Frame as _};

/// The `FramePlan` struct sequences multi-queue frame batches on Vulkan (folding onto the primary queue until
/// cross-queue timeline-semaphore support is added for Vulkan).
pub struct FramePlan<'a> {
	execution: Execution<'a>,
	primary_queue: crate::QueueHandle,
	batch_count: u32,
}

impl<'a> crate::submission::queue::SubmissionPlan<'a> for FramePlan<'a> {
	type Frame = Frame<'a>;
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
		_queue: crate::QueueHandle,
		label: Option<&str>,
		_waits: &[crate::submission::queue::BatchToken],
		present_keys: &[crate::PresentKey],
		record: impl FnOnce(&mut Self::GraphicsRecording<'record>),
	) -> crate::submission::queue::BatchToken {
		let frame = self.execution.frame.as_mut().expect("FramePlan has already finished.");
		let frame_index = frame.key().frame_index;
		let handle = frame.device.create_command_buffer(label, self.primary_queue);
		let mut command_buffer = frame.create_command_buffer_recording(handle);
		record(&mut command_buffer);
		self.execution.command_buffers.push(command_buffer.into_submission(present_keys));
		let batch_index = self.batch_count;
		self.batch_count += 1;
		crate::submission::queue::BatchToken::new(frame_index, batch_index)
	}

	fn compute<'record>(
		&'record mut self,
		queue: crate::QueueHandle,
		label: Option<&str>,
		waits: &[crate::submission::queue::BatchToken],
		record: impl FnOnce(&mut Self::ComputeRecording<'record>),
	) -> crate::submission::queue::BatchToken {
		self.graphics(queue, label, waits, &[], record)
	}
}

impl<'a> FramePlan<'a> {
	pub(crate) fn execute<P: AsRef<[crate::PresentKey]>>(
		device: &'a mut Context,
		request: crate::submission::queue::FrameRequest<'a>,
		primary_queue: crate::QueueHandle,
		run: impl FnOnce(&mut Self) -> P,
	) {
		let started = device.start_frame(request.index, request.synchronizer);
		let mut plan = Self {
			execution: Execution {
				completed_frame: started.completed_frame,
				frame: Some(started.frame),
				command_buffers: Vec::new(),
			},
			primary_queue,
			batch_count: 0,
		};
		let present_keys = run(&mut plan);
		let Some(mut frame) = plan.execution.frame.take() else {
			return;
		};
		let present_keys = present_keys.as_ref();
		let command_buffers = std::mem::take(&mut plan.execution.command_buffers);
		if command_buffers.is_empty() {
			frame.complete_without_submissions(request.synchronizer);
			return;
		}
		let last_index = command_buffers.len() - 1;
		for (index, (command_buffer, texture_readbacks)) in command_buffers.into_iter().enumerate() {
			let last = index == last_index;
			let present_keys = if last { present_keys } else { &[] };
			frame.execute_submission(command_buffer, texture_readbacks, present_keys, last.then_some(request.synchronizer));
		}
	}
}

/// The `Queue` struct provides borrowed Vulkan submission while its context remains borrowed.
pub struct Queue<'a> {
	pub(crate) device: &'a mut Context,
	pub(crate) queue_handle: crate::QueueHandle,
}

/// The `Execution` struct gathers Vulkan command-buffer recordings before queue submission.
///
/// Each finished recording already committed its resource states to the context, so the next recording of the same
/// execution plans its barriers from the states the earlier one left.
pub struct Execution<'a> {
	frame: Option<Frame<'a>>,
	completed_frame: Option<crate::FrameKey>,
	command_buffers: Vec<(crate::CommandBufferHandle, smallvec::SmallVec<[crate::TextureCopyHandle; 4]>)>,
}

impl Drop for Execution<'_> {
	fn drop(&mut self) {
		let Some(frame) = self.frame.as_mut() else {
			return;
		};
		for (_, readbacks) in &self.command_buffers {
			for &handle in readbacks {
				frame.device.cancel_texture_readback(handle);
			}
		}
	}
}

impl<'a> crate::submission::queue::QueueExecution<'a> for Execution<'a> {
	type Frame = Frame<'a>;

	fn frame(&mut self) -> Option<&mut Self::Frame> {
		self.frame.as_mut()
	}

	fn completed_frame(&self) -> Option<crate::FrameKey> {
		self.completed_frame
	}

	fn record_with_present_keys<'record>(
		&'record mut self,
		command_buffer_handle: crate::CommandBufferHandle,
		present_keys: &[crate::PresentKey],
		record: impl FnOnce(&mut <Self::Frame as crate::submission::frame::Frame<'a>>::CBR<'record>),
	) where
		Self::Frame: 'record,
	{
		let frame = self.frame.as_mut().expect(
			"Frame is required to record a frame command buffer. The most likely cause is that Queue::execute was called with None and the closure tried to record frame work.",
		);
		let mut command_buffer = frame.create_command_buffer_recording(command_buffer_handle);
		record(&mut command_buffer);
		self.command_buffers.push(command_buffer.into_submission(present_keys));
	}
}

impl crate::submission::queue::Queue for Queue<'_> {
	type Frame<'a> = Frame<'a>;
	type Execution<'a> = Execution<'a>;

	fn create_command_buffer(&mut self, name: Option<&str>) -> crate::CommandBufferHandle {
		self.device.create_command_buffer(name, self.queue_handle)
	}

	fn start_frame<'a>(
		&'a mut self,
		index: u64,
		synchronizer_handle: crate::SynchronizerHandle,
	) -> crate::submission::queue::StartedFrame<Self::Frame<'a>> {
		self.device.start_frame(index, synchronizer_handle)
	}

	fn execute<'a, P>(
		&'a mut self,
		frame: Option<crate::submission::queue::FrameRequest<'a>>,
		wait_for: &[crate::SynchronizerHandle],
		synchronizer: crate::SynchronizerHandle,
		execute: impl FnOnce(&mut Self::Execution<'a>) -> P,
	) where
		P: AsRef<[crate::PresentKey]>,
	{
		for &wait_synchronizer in wait_for {
			self.device.wait_for_synchronizer(wait_synchronizer);
		}

		let started = frame.map(|frame| self.device.start_frame(frame.index, frame.synchronizer));
		let mut execution = Execution {
			completed_frame: started.as_ref().and_then(|started| started.completed_frame),
			frame: started.map(|started| started.frame),
			command_buffers: Vec::new(),
		};
		let present_keys = execute(&mut execution);

		let Some(mut frame) = execution.frame.take() else {
			return;
		};
		let present_keys = present_keys.as_ref();
		let command_buffers = std::mem::take(&mut execution.command_buffers);
		if command_buffers.is_empty() {
			frame.complete_without_submissions(synchronizer);
			return;
		}
		let last_index = command_buffers.len() - 1;
		for (index, (command_buffer, texture_readbacks)) in command_buffers.into_iter().enumerate() {
			let last = index == last_index;
			let present_keys = if last { present_keys } else { &[] };
			frame.execute_submission(command_buffer, texture_readbacks, present_keys, last.then_some(synchronizer));
		}
	}
}
