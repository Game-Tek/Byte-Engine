#![expect(
	clippy::disallowed_types,
	reason = "Not given one owner yet; see \"Give the remaining shared state one owner\" in todo.md"
)]
/// What Metal reported for a completed batch: nothing, or the error message the batch panics with.
pub(crate) type BatchFeedback = Result<(), String>;

/// The error of a batch whose completion feedback never arrived or could not be read.
const FEEDBACK_FAILED: &str = "Metal 4 commit feedback failed. The most likely cause is that Metal returned invalid feedback data or the feedback handler encountered an unexpected failure.";

/// The serial a native command holds while no recording uses it.
const IDLE: u64 = u64::MAX;

/// How long an allocation stays resident after the last command that used it, at the least; it leaves within twice
/// this time. Frames reuse most of their allocations, so lingering keeps a steady frame from changing the residency
/// set at all, while memory the application stopped using is still given back promptly.
pub(super) const RESIDENCY_LINGER: std::time::Duration = std::time::Duration::from_millis(250);

/// The `NativeCommand` struct owns reusable Metal 4 recording state for one queue submission.
pub(crate) struct NativeCommand {
	allocator: Retained<ProtocolObject<dyn mtl::MTL4CommandAllocator>>,
	command_buffer: Retained<ProtocolObject<dyn mtl::MTL4CommandBuffer>>,
	/// Allocations this recording uses. Submission hands them to the queue's [`QueueResidency`], which keeps them
	/// resident and alive until the GPU finishes with them.
	retained_allocations: Vec<Retained<ProtocolObject<dyn mtl::MTLAllocation>>>,
	/// Addresses of every allocation and object this recording retains, so repeats cost one set probe.
	retained_addresses: ::utils::hash::HashSet<usize>,
	retained_objects: Vec<Retained<ProtocolObject<dyn NSObjectProtocol>>>,
	/// The argument buffers this recording reads. A descriptor set writes over its buffer only while no command
	/// holds it, so holding one here keeps its contents as the recording bound them.
	argument_buffers: Vec<Arc<ArgumentBufferSnapshot>>,
	/// The number of the recording in progress or in flight, or [`IDLE`]. The queue's [`QueueResidency`] shares it
	/// to learn which recordings are still running, including when a recording is dropped without being submitted.
	serial: Arc<AtomicU64>,
	/// The number the queue's resource tracker published this recording's accesses under, which completion hands
	/// back to it. Commands recorded without the tracker, such as an empty frame command, have none.
	tracked_recording: Option<u64>,
}

impl NativeCommand {
	// Creates the native objects that stay paired for the lifetime of this pooled command.
	fn new(queue: &StoredQueue) -> Self {
		let device = queue.queue.device();
		let allocator = device.newCommandAllocator().expect(
			"Metal 4 command allocator creation failed. The most likely cause is that the device ran out of command recording memory.",
		);
		let command_buffer = device.newCommandBuffer().expect(
			"Metal 4 command buffer creation failed. The most likely cause is that the device ran out of command buffer objects.",
		);

		Self {
			allocator,
			command_buffer,
			retained_allocations: Vec::new(),
			retained_addresses: ::utils::hash::HashSet::default(),
			retained_objects: Vec::new(),
			argument_buffers: Vec::new(),
			serial: Arc::new(AtomicU64::new(IDLE)),
			tracked_recording: None,
		}
	}

	/// Returns the number of this recording among its queue's recordings.
	pub(crate) fn serial(&self) -> u64 {
		self.serial.load(Ordering::Relaxed)
	}

	/// Retains a buffer, texture, heap, pipeline state, or acceleration structure until GPU completion and makes it
	/// resident when this command is submitted.
	pub(crate) fn retain_allocation<T: Message + 'static>(&mut self, allocation: &T)
	where
		dyn mtl::MTLAllocation: ImplementedBy<T>,
	{
		let allocation: &ProtocolObject<dyn mtl::MTLAllocation> = ProtocolObject::from_ref(allocation);
		// Commands reach the same buffers and textures once per command; the set keeps repeats to one probe and
		// takes the reference count only once.
		if self
			.retained_addresses
			.insert(std::ptr::from_ref(allocation).cast::<()>() as usize)
		{
			self.retained_allocations.push(allocation.retain());
		}
	}

	/// Retains an object that needs no residency, such as an argument table, until GPU completion.
	pub(crate) fn retain_object<T: Message + 'static>(&mut self, object: &T)
	where
		dyn NSObjectProtocol: ImplementedBy<T>,
	{
		let object: &ProtocolObject<dyn NSObjectProtocol> = ProtocolObject::from_ref(object);
		if self
			.retained_addresses
			.insert(std::ptr::from_ref(object).cast::<()>() as usize)
		{
			self.retained_objects.push(object.retain());
		}
	}

	/// Retains a drawable and its texture until Metal completes the submitted batch.
	pub(crate) fn retain_drawable(&mut self, drawable: &ProtocolObject<dyn CAMetalDrawable>) {
		self.retain_allocation(&*drawable.texture());
		self.retain_object(drawable);
	}

	/// Keeps the argument buffer of a descriptor set as this recording bound it, and makes it resident, until GPU
	/// completion.
	pub(crate) fn retain_argument_buffer(&mut self, snapshot: &Arc<ArgumentBufferSnapshot>) {
		self.retain_allocation(&*snapshot.buffer);
		self.argument_buffers.push(snapshot.clone());
	}

	/// Records the number [`synchronization::MetalResourceTracker::finish_recording`] published this recording under.
	pub(crate) fn set_tracked_recording(&mut self, recording: u64) {
		self.tracked_recording = Some(recording);
	}

	// Resets native recording state after the owning submitted batch completes.
	fn reset(&mut self) {
		self.allocator.reset();
		self.retained_allocations.clear();
		self.retained_addresses.clear();
		self.retained_objects.clear();
		self.argument_buffers.clear();
		self.serial.store(IDLE, Ordering::Relaxed);
		self.tracked_recording = None;
	}
}

/// The `QueueResidency` struct keeps one long-lived residency set per queue, so frames that reuse the same resources
/// neither rebuild nor recommit residency.
///
/// An allocation enters the set when a descriptor set starts to hold it, see [`Self::pin`], or when a submitted
/// command uses it. It leaves once no descriptor set holds it, every recording that could reach it has finished, and
/// no recording used it for [`RESIDENCY_LINGER`]. The queue holds a strong reference to each resident allocation,
/// which keeps it alive while the GPU may still use it and keeps its address unique as a key.
///
/// A resource placed in a heap, as an [`allocator::Allocator`] places them, has no memory of its own. The Metal set
/// holds its heap instead, for as long as the queue keeps any resource of that heap resident. Many resources share
/// a heap, so the set changes only when a heap enters or leaves it.
pub(crate) struct QueueResidency {
	set: Retained<ProtocolObject<dyn mtl::MTLResidencySet>>,
	/// Resident allocations by object address.
	resident: ::utils::hash::HashMap<usize, Resident>,
	/// The serial of every native command of the queue, see [`NativeCommand::serial`].
	commands: Vec<Arc<AtomicU64>>,
	/// The number the next recording takes.
	next_command: u64,
	/// What `next_command` was at the last sweep. An allocation no recording from then on used has lingered.
	swept_command: u64,
	swept_at: std::time::Instant,
	/// Allocations removed from the set but not yet committed as removed. They stay alive until that commit.
	removed: Vec<Retained<ProtocolObject<dyn mtl::MTLAllocation>>>,
	/// Whether the set holds additions or removals it has not committed.
	dirty: bool,
}

/// The `Resident` struct is one allocation the queue keeps resident, with what still needs it.
struct Resident {
	allocation: Retained<ProtocolObject<dyn mtl::MTLAllocation>>,
	/// Recordings numbered below this may use the allocation.
	users_below: u64,
	/// How many descriptor set entries hold the allocation, and for a heap, how many of its resources are resident.
	pins: u32,
	/// The address of the heap that holds the allocation's memory, which this entry pins, or zero for an allocation
	/// with memory of its own.
	heap: usize,
}

/// Returns the heap that holds the memory of `allocation`, or `None` when it has memory of its own.
fn heap_of(allocation: &ProtocolObject<dyn mtl::MTLAllocation>) -> Option<Retained<ProtocolObject<dyn mtl::MTLHeap>>> {
	// Heaps and pipeline states are allocations too, and only resources can live in a heap.
	if !allocation.respondsToSelector(sel!(heap)) {
		return None;
	}
	// SAFETY: The object responds to `heap`, which Metal resources declare as a property that returns a nullable heap.
	unsafe { msg_send![allocation, heap] }
}

impl QueueResidency {
	fn new(device: &ProtocolObject<dyn MTLDevice>) -> Self {
		let descriptor = mtl::MTLResidencySetDescriptor::new();
		let set = device.newResidencySetWithDescriptor_error(&descriptor).expect(
			"Metal residency set creation failed. The most likely cause is that the device ran out of residency tracking resources.",
		);
		Self {
			set,
			resident: ::utils::hash::HashMap::default(),
			commands: Vec::new(),
			next_command: 0,
			swept_command: 0,
			swept_at: std::time::Instant::now(),
			removed: Vec::new(),
			dirty: false,
		}
	}

	/// Makes `allocation` resident for as long as a descriptor set entry holds it, so commands that bind the set
	/// do not have to name its resources. Every call needs one [`Self::unpin`] of the same allocation.
	pub(crate) fn pin(&mut self, allocation: &ProtocolObject<dyn mtl::MTLAllocation>) {
		match self.resident.get_mut(&(std::ptr::from_ref(allocation).cast::<()>() as usize)) {
			Some(resident) => resident.pins += 1,
			None => self.hold(allocation.retain(), 0, 1),
		}
	}

	/// Starts to hold an allocation the queue does not hold yet, and makes its memory resident.
	///
	/// An allocation with memory of its own enters the Metal set. A resource placed in a heap pins that heap instead,
	/// which enters the set with the first of its resources.
	fn hold(&mut self, allocation: Retained<ProtocolObject<dyn mtl::MTLAllocation>>, users_below: u64, pins: u32) {
		let heap = match heap_of(&allocation) {
			Some(heap) => {
				let heap: &ProtocolObject<dyn mtl::MTLAllocation> = ProtocolObject::from_ref(&*heap);
				self.pin(heap);
				std::ptr::from_ref(heap).cast::<()>() as usize
			}
			None => {
				self.set.addAllocation(&allocation);
				self.dirty = true;
				0
			}
		};
		self.resident.insert(
			Retained::as_ptr(&allocation).cast::<()>() as usize,
			Resident {
				allocation,
				users_below,
				pins,
				heap,
			},
		);
	}

	/// Releases one [`Self::pin`] of the allocation at `address`.
	///
	/// Recordings started before the call may still read the descriptor set as it was, so the allocation stays
	/// resident until they have all finished.
	pub(crate) fn unpin(&mut self, address: usize) {
		let resident = self.resident.get_mut(&address).expect(
			"Unpinned Metal allocation is not resident. The most likely cause is that a descriptor set released an allocation it never held.",
		);
		resident.pins -= 1;
		resident.users_below = resident.users_below.max(self.next_command);
	}

	/// Numbers the recording `command` starts.
	fn begin_command(&mut self, command: &NativeCommand) {
		command.serial.store(self.next_command, Ordering::Relaxed);
		self.next_command += 1;
	}

	/// Makes every allocation the batch's commands retained resident and commits the set if it changed.
	///
	/// Call it before committing the commands, since Metal needs the set committed before work that relies on it.
	/// Periodic eviction runs in [`Self::maybe_sweep`] at frame start so a sweep never lands on a post-acquire
	/// presentation submission.
	fn admit(&mut self, commands: &mut [NativeCommand]) {
		for command in commands {
			// A command is numbered when its recording starts, so it always has a serial here.
			let users_below = command.serial().saturating_add(1);
			for allocation in command.retained_allocations.drain(..) {
				match self.resident.get_mut(&(Retained::as_ptr(&allocation).cast::<()>() as usize)) {
					Some(resident) => resident.users_below = resident.users_below.max(users_below),
					None => self.hold(allocation, users_below, 0),
				}
			}
		}
		if std::mem::take(&mut self.dirty) {
			self.set.commit();
			// The commit published the removals, so the GPU no longer references these allocations.
			self.removed.clear();
		}
	}

	/// Evicts allocations that lingered past [`RESIDENCY_LINGER`] and commits any removals immediately.
	///
	/// Call from `start_frame` (before drawable acquisition) or standalone queue execution so periodic residency
	/// maintenance never stalls the post-acquire presentation path.
	pub(crate) fn maybe_sweep(&mut self) {
		if self.swept_at.elapsed() >= RESIDENCY_LINGER {
			self.sweep();
			if std::mem::take(&mut self.dirty) {
				self.set.commit();
				self.removed.clear();
			}
		}
	}

	/// Removes the allocations nothing needs any more: no descriptor set holds them, every recording that could
	/// use them has finished, and no recording used them since the previous sweep.
	///
	/// The removals are committed with the next submission.
	fn sweep(&mut self) {
		// A command that was dropped, as an abandoned recording's is, runs nothing.
		self.commands.retain(|serial| Arc::strong_count(serial) > 1);
		// Recordings finish out of order, so only those before the oldest running one are known to be done.
		let finished_below = self
			.commands
			.iter()
			.map(|serial| serial.load(Ordering::Relaxed))
			.min()
			.map_or(self.next_command, |oldest| oldest.min(self.next_command));
		let unused_below = finished_below.min(self.swept_command);
		let (set, removed) = (&self.set, &mut self.removed);
		let mut released_heaps = SmallVec::<[usize; 8]>::new();
		self.resident.retain(|_, resident| {
			if resident.pins != 0 || resident.users_below > unused_below {
				return true;
			}
			if resident.heap == 0 {
				set.removeAllocation(resident.allocation.as_ref());
				removed.push(resident.allocation.clone());
			} else {
				// The set holds the heap for this resource, which only gives up its pin on it.
				released_heaps.push(resident.heap);
			}
			false
		});
		// A heap that lost its last resource leaves in a later sweep, like any allocation nothing pins.
		for heap in released_heaps {
			self.unpin(heap);
		}
		self.dirty |= !self.removed.is_empty();
		self.swept_command = self.next_command;
		self.swept_at = std::time::Instant::now();
	}
}

impl Deref for NativeCommand {
	type Target = ProtocolObject<dyn mtl::MTL4CommandBuffer>;

	fn deref(&self) -> &Self::Target {
		self.command_buffer.as_ref()
	}
}

/// Completion state values for [`BatchCompletion`].
const BATCH_PENDING: u8 = 0;
const BATCH_OK: u8 = 1;
const BATCH_ERR: u8 = 2;

/// The `BatchCompletion` struct is a reusable completion slot shared between a Metal 4 commit feedback callback and
/// the [`SubmittedBatch`] waiting on it.
///
/// Reusing pooled slots eliminates the per-submission `mpsc::sync_channel` heap allocation and mutex on every
/// `submit_batch` call. In the common non-blocking case, completion is a single atomic store/load with no locks.
struct BatchCompletion {
	state: std::sync::atomic::AtomicU8,
	/// Set only while `wait()` is entering the condvar wait so `complete()` skips locking when nobody is waiting.
	waiters: std::sync::atomic::AtomicBool,
	/// Protects `error` and pairs with the condvar when `wait()` actually blocks.
	gate: (std::sync::Mutex<Option<String>>, std::sync::Condvar),
}

impl BatchCompletion {
	fn new() -> Self {
		Self {
			state: std::sync::atomic::AtomicU8::new(BATCH_PENDING),
			waiters: std::sync::atomic::AtomicBool::new(false),
			gate: (std::sync::Mutex::new(None), std::sync::Condvar::new()),
		}
	}

	/// Resets a slot that has no remaining callback reference before handing it to a new submission.
	fn reset(&self) {
		self.state.store(BATCH_PENDING, Ordering::Relaxed);
		self.waiters.store(false, Ordering::Relaxed);
	}

	/// Publishes Metal's feedback result from the callback thread and wakes a blocked waiter if one is present.
	fn complete(&self, result: BatchFeedback) {
		let next = match result {
			Ok(()) => BATCH_OK,
			Err(error) => {
				if let Ok(mut slot) = self.gate.0.lock() {
					*slot = Some(error);
				}
				BATCH_ERR
			}
		};
		// `SeqCst` pairs with `wait()`'s `waiters.store(true, SeqCst)` + `state.load(SeqCst)` to prevent lost wakeups.
		self.state.store(next, Ordering::SeqCst);
		if self.waiters.load(Ordering::SeqCst) {
			let _guard = self.gate.0.lock();
			self.gate.1.notify_all();
		}
	}

	/// Returns the completed feedback without blocking, or `None` while the GPU batch is still running.
	fn try_take(&self) -> Option<BatchFeedback> {
		match self.state.load(Ordering::Acquire) {
			BATCH_PENDING => None,
			BATCH_OK => Some(Ok(())),
			_ => {
				let error = self
					.gate
					.0
					.lock()
					.ok()
					.and_then(|mut slot| slot.take())
					.unwrap_or_else(|| FEEDBACK_FAILED.to_owned());
				Some(Err(error))
			}
		}
	}

	/// Blocks until Metal invokes the commit feedback callback and returns its result.
	fn wait(&self) -> BatchFeedback {
		if let Some(feedback) = self.try_take() {
			return feedback;
		}
		let mut guard = self.gate.0.lock().unwrap_or_else(|poison| poison.into_inner());
		self.waiters.store(true, Ordering::SeqCst);
		while self.state.load(Ordering::SeqCst) == BATCH_PENDING {
			guard = self.gate.1.wait(guard).unwrap_or_else(|poison| poison.into_inner());
		}
		self.waiters.store(false, Ordering::Relaxed);
		match self.state.load(Ordering::Acquire) {
			BATCH_OK => Ok(()),
			_ => Err(guard.take().unwrap_or_else(|| FEEDBACK_FAILED.to_owned())),
		}
	}
}

/// The `SubmittedBatch` struct owns one queue submission until Metal reports completion.
pub(crate) struct SubmittedBatch {
	queue_handle: graphics_hardware_interface::QueueHandle,
	commands: SmallVec<[NativeCommand; 4]>,
	completion: Arc<BatchCompletion>,
	_commit_options: Retained<mtl::MTL4CommitOptions>,
}

impl SubmittedBatch {
	/// Waits for Metal's completion message, returns the commands to their queue's pool, and reports any GPU error.
	pub(crate) fn wait(self, queues: &mut [StoredQueue]) -> Option<String> {
		let feedback = self.completion.wait();
		self.finish(feedback, queues)
	}

	/// Returns Metal's completion message when it already arrived, without blocking.
	pub(crate) fn try_feedback(&self) -> Option<BatchFeedback> {
		self.completion.try_take()
	}

	/// Returns a completed batch's commands and completion slot to their queue's pools and reports any GPU error.
	pub(crate) fn finish(mut self, feedback: BatchFeedback, queues: &mut [StoredQueue]) -> Option<String> {
		let queue = &mut queues[self.queue_handle.index() as usize];
		for command in &mut self.commands {
			// Completed accesses cannot race later commands, so the queue's hazard history drops them. Frames overlap,
			// so the queue is rarely idle, and without this the history would keep every access ever made.
			if let Some(recording) = command.tracked_recording {
				queue.resource_tracker.complete_recording(recording);
			}
			// Resetting a command also tells the queue's residency that its recording finished.
			command.reset();
		}
		queue.command_pool.extend(self.commands);
		queue.completion_pool.push(self.completion);
		feedback.err()
	}
}

/// The `StoredQueue` struct owns one Metal 4 queue, its cross-queue GPU event timeline, and its native command pool.
pub(crate) struct StoredQueue {
	pub(crate) queue: Retained<ProtocolObject<dyn mtl::MTL4CommandQueue>>,
	pub(crate) workloads: crate::WorkloadTypes,
	/// Monotonic GPU-only event signaled after each submitted multi-queue batch on this queue.
	pub(crate) event: Retained<ProtocolObject<dyn mtl::MTLEvent>>,
	/// Next timeline value to signal on [`Self::event`] (starts at 1; 0 means nothing signaled yet).
	pub(crate) next_signal: u64,
	pub(crate) resource_tracker: synchronization::MetalResourceTracker,
	command_pool: Vec<NativeCommand>,
	/// Reusable completion slots returned by finished batches so steady-state submissions allocate no channels.
	completion_pool: Vec<Arc<BatchCompletion>>,
	/// What the queue keeps resident. Descriptor sets pin the allocations they hold here.
	pub(crate) residency: QueueResidency,
}

impl StoredQueue {
	pub(crate) fn new(
		queue: Retained<ProtocolObject<dyn mtl::MTL4CommandQueue>>,
		workloads: crate::WorkloadTypes,
	) -> Self {
		let device = queue.device();
		let residency = QueueResidency::new(&device);
		let event = device.newEvent().expect(
			"Metal event creation failed. The most likely cause is that the device ran out of synchronization event resources.",
		);
		Self {
			queue,
			workloads,
			event,
			next_signal: 1,
			resource_tracker: synchronization::MetalResourceTracker::default(),
			command_pool: Vec::new(),
			completion_pool: Vec::new(),
			residency,
		}
	}

	/// Acquires an idle pooled [`BatchCompletion`] whose previous callback has already returned, or allocates one.
	fn acquire_completion(&mut self) -> Arc<BatchCompletion> {
		if let Some(index) = self
			.completion_pool
			.iter()
			.rposition(|slot| Arc::strong_count(slot) == 1)
		{
			let slot = self.completion_pool.swap_remove(index);
			slot.reset();
			slot
		} else {
			Arc::new(BatchCompletion::new())
		}
	}

	/// Acquires a reset native command and begins recording with its paired allocator.
	pub(crate) fn acquire_native_command(&mut self, label: Option<&str>, debug_labels: bool) -> NativeCommand {
		let command = match self.command_pool.pop() {
			Some(command) => command,
			None => {
				let command = NativeCommand::new(self);
				self.residency.commands.push(command.serial.clone());
				command
			}
		};
		self.residency.begin_command(&command);
		// Each recording cycle starts on the command's paired allocator and the queue's residency set.
		command
			.command_buffer
			.beginCommandBufferWithAllocator(command.allocator.as_ref());
		command.command_buffer.useResidencySet(&self.residency.set);
		if debug_labels {
			command.command_buffer.setLabel(label.map(NSString::from_str).as_deref());
		}
		command
	}

	/// Submits uniquely owned commands and returns one batch that owns them through completion.
	pub(crate) fn submit_batch(
		&mut self,
		queue_handle: graphics_hardware_interface::QueueHandle,
		mut commands: SmallVec<[NativeCommand; 4]>,
	) -> SubmittedBatch {
		assert!(
			!commands.is_empty(),
			"Metal 4 command batch submission failed. The most likely cause is that an empty command batch reached submission.",
		);
		self.residency.admit(&mut commands);
		let mut command_buffers = SmallVec::<[NonNull<ProtocolObject<dyn mtl::MTL4CommandBuffer>>; 4]>::new();
		for command in &commands {
			command.command_buffer.endCommandBuffer();
			command_buffers.push(NonNull::from(command.command_buffer.as_ref()));
		}

		let completion = self.acquire_completion();
		let callback_completion = completion.clone();
		let feedback_handler = StackBlock::new(move |feedback: NonNull<ProtocolObject<dyn mtl::MTL4CommitFeedback>>| {
			// Metal may invoke this block on any thread, so it publishes into the reusable slot without touching GHI state.
			let result = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
				// SAFETY: Metal owns the feedback object for the full feedback-handler invocation.
				let feedback = unsafe { feedback.as_ref() };
				match feedback.error() {
					Some(error) => Err(format!(
						"Metal 4 GPU execution failed: {}. The most likely cause is that the submitted batch used invalid GPU commands, resources, or state.",
						error.localizedDescription()
					)),
					None => Ok(()),
				}
			}))
			.unwrap_or_else(|_| Err(FEEDBACK_FAILED.to_owned()));
			callback_completion.complete(result);
		});
		let commit_options = mtl::MTL4CommitOptions::new();
		// SAFETY: The copied block is retained below until Metal invokes it for this submission.
		unsafe { commit_options.addFeedbackHandler(NonNull::from(&*feedback_handler).as_ptr()) };
		// SAFETY: The pointer addresses `command_buffers.len()` contiguous retained command-buffer references.
		unsafe {
			self.queue.commit_count_options(
				NonNull::from(command_buffers.as_mut_slice()).cast(),
				command_buffers.len(),
				commit_options.as_ref(),
			)
		};
		SubmittedBatch {
			queue_handle,
			commands,
			completion,
			_commit_options: commit_options,
		}
	}
}

impl Clone for StoredQueue {
	fn clone(&self) -> Self {
		// Every Context gets an independent completion timeline, event, and native command pool.
		Self::new(self.queue.clone(), self.workloads)
	}
}

/// One recorded batch queued inside [`FramePlan`] prior to hazard validation and topological submission.
struct PlannedBatch {
	queue_handle: graphics_hardware_interface::QueueHandle,
	label: SmallVec<[u8; 64]>,
	waits: SmallVec<[u32; 4]>,
	present_keys: SmallVec<[graphics_hardware_interface::PresentKey; 4]>,
	finished: super::FinishedCommandBuffer,
}

impl PlannedBatch {
	/// Returns the batch label as UTF-8 for hazard diagnostics.
	fn label(&self) -> &str {
		std::str::from_utf8(&self.label).unwrap_or("Batch")
	}
}

/// The `FramePlan` struct gathers multi-queue Metal batches for one frame, validates cross-queue hazards against
/// recorded resource accesses, inserts `MTLEvent` waits/signals automatically, and retires all queues together.
pub struct FramePlan<'a> {
	frame: Option<super::Frame<'a>>,
	synchronizer: graphics_hardware_interface::SynchronizerHandle,
	/// Batch tokens stay unique across a split even though the submitted commands have been drained.
	submitted_batches: u32,
	completed_frame: Option<graphics_hardware_interface::FrameKey>,
	batches: SmallVec<[PlannedBatch; 8]>,
}

impl<'a> FramePlan<'a> {
	pub(crate) fn new(
		frame: super::Frame<'a>,
		completed_frame: Option<graphics_hardware_interface::FrameKey>,
		synchronizer: graphics_hardware_interface::SynchronizerHandle,
	) -> Self {
		Self {
			frame: Some(frame),
			completed_frame,
			synchronizer,
			submitted_batches: 0,
			batches: SmallVec::new(),
		}
	}

	fn validate_waits(&self, waits: &[crate::submission::queue::BatchToken]) -> SmallVec<[u32; 4]> {
		let frame_index = self
			.frame
			.as_ref()
			.expect("FramePlan has already finished.")
			.frame_key()
			.frame_index;
		let count = self.batches.len() as u32;
		let mut indices = SmallVec::with_capacity(waits.len());
		for &token in waits {
			assert_eq!(
				token.frame_index(),
				frame_index,
				"Invalid cross-frame BatchToken in SubmissionPlan. The most likely cause is reusing a BatchToken from an earlier frame. Use only tokens returned during the current execute_frame call."
			);
			assert!(
				(self.submitted_batches..self.submitted_batches + count).contains(&token.batch_index()),
				"Out-of-range BatchToken {} in SubmissionPlan with {count} pending batches. The token may already have been submitted. Use tokens from the current group of batches.",
				token.batch_index()
			);
			indices.push(token.batch_index() - self.submitted_batches);
		}
		indices
	}

	/// Submits the scene before the window is ready. The remaining graphics work follows on the
	/// same queue. Previously issued batch tokens must not be reused across this boundary.
	pub fn submit_scene(&mut self) {
		if !self.batches.is_empty() {
			self.submit_batches(&[]);
		}
	}

	pub(crate) fn finish(mut self, present_keys: &[graphics_hardware_interface::PresentKey]) {
		if !self.batches.is_empty() || !present_keys.is_empty() || self.submitted_batches == 0 {
			self.submit_batches(present_keys);
		}
		self.frame.take();
	}

	/// Validate batches and publish their access history before a later submission reads it.
	fn submit_batches(&mut self, present_keys: &[graphics_hardware_interface::PresentKey]) {
		let synchronizer = self.synchronizer;
		let Some(frame) = self.frame.as_mut() else {
			return;
		};
		let batches = std::mem::take(&mut self.batches);
		self.submitted_batches += batches.len() as u32;
		let frame_key = frame.frame_key();
		let sequence_index = frame_key.sequence_index as usize;
		let sync_handle = context::synchronizer_for_sequence(
			&frame.device().synchronizers,
			synchronizer,
			frame_key.sequence_index,
		);

		// 1. Validate that no two unordered batches on different queues race on an overlapping resource write.
		validate_plan_hazards(&batches, frame.device());

		// Partition direct-to-drawable vs proxy-backed swapchains for presentation.
		let mut direct_drawables = SmallVec::<[
			(
				graphics_hardware_interface::PresentKey,
				Retained<ProtocolObject<dyn objc2_quartz_core::CAMetalDrawable>>,
			); 4
		]>::new();
		let mut proxy_keys = SmallVec::<[graphics_hardware_interface::PresentKey; 4]>::new();
		for &present_key in present_keys {
			let swapchain = &mut frame.device().swapchains[present_key.swapchain.index() as usize];
			if swapchain.direct_drawable[sequence_index] {
				if let Some(drawable) = swapchain.drawables[sequence_index].take() {
					direct_drawables.push((present_key, drawable));
				}
			} else {
				proxy_keys.push(present_key);
			}
		}

		// Attach direct-to-drawable presentation to the last graphics batch (preferring one that listed present_keys).
		let direct_present_batch = (!direct_drawables.is_empty()).then_some(()).and_then(|()| {
			batches
				.iter()
				.rposition(|batch| !batch.present_keys.is_empty())
				.or_else(|| {
					batches.iter().rposition(|batch| {
						frame.device().queues[batch.queue_handle.index() as usize]
							.workloads
							.intersects(crate::WorkloadTypes::RASTER)
					})
				})
		});

		let queue_count = frame.device().queues.len();
		// Only signal an event after a batch if another queue waits on it this frame, or if it is the last batch on its
		// queue (which covers cross-frame ordering for every earlier batch on that queue without mid-frame pipeline drains).
		let mut last_batch_on_queue: SmallVec<[Option<usize>; 4]> = SmallVec::from_elem(None, queue_count);
		let mut needs_signal: SmallVec<[bool; 8]> = SmallVec::from_elem(false, batches.len());
		for (index, batch) in batches.iter().enumerate() {
			let q = batch.queue_handle.index() as usize;
			last_batch_on_queue[q] = Some(index);
			for &wait_idx in &batch.waits {
				if batches[wait_idx as usize].queue_handle != batch.queue_handle {
					needs_signal[wait_idx as usize] = true;
				}
			}
		}
		// Signal the last batch on every active queue so later frames on another queue can automatically wait on it
		// without draining intermediate batches mid-frame.
		for index in last_batch_on_queue.iter().flatten() {
			needs_signal[*index] = true;
		}

		// Pre-assign the next signal value each queue will emit at or after each batch so un-signaled intermediate
		// batches still record an exact upper-bound timeline value in `cross_queue_history`.
		let mut next_signal_per_queue: SmallVec<[u64; 4]> = frame
			.device()
			.queues
			.iter()
			.map(|stored| stored.next_signal)
			.collect();
		let mut planned_batch_signal: SmallVec<[u64; 8]> = SmallVec::from_elem(0, batches.len());
		for (index, batch) in batches.iter().enumerate() {
			let q = batch.queue_handle.index() as usize;
			planned_batch_signal[index] = next_signal_per_queue[q];
			if needs_signal[index] {
				next_signal_per_queue[q] += 1;
			}
		}

		// Highest timeline value each queue has already waited for from every other queue within this submission.
		let mut queue_waited: SmallVec<[SmallVec<[u64; 4]>; 4]> =
			(0..queue_count).map(|_| SmallVec::from_elem(0u64, queue_count)).collect();
		let mut batch_signals: SmallVec<[(usize, u64); 8]> = SmallVec::with_capacity(batches.len());
		// Each batch's accesses, which join the history once every batch has read it.
		let mut batch_accesses: SmallVec<[_; 8]> = SmallVec::with_capacity(batches.len());

		let rendered = !batches.is_empty();
		for (batch_idx, batch) in batches.into_iter().enumerate() {
			let q = batch.queue_handle.index() as usize;
			let mut needed_waits: SmallVec<[u64; 4]> = SmallVec::from_elem(0u64, queue_count);

			// Explicit intra-frame waits on batches belonging to other queues.
			for &wait_idx in &batch.waits {
				let (wq, wv) = batch_signals[wait_idx as usize];
				if wq != q && wv > needed_waits[wq] {
					needed_waits[wq] = wv;
				}
			}

			// Automatic cross-frame waits derived from concrete resource accesses against prior queue timelines. The
			// history holds only earlier frames, whose signals are all submitted. This frame's batches order themselves
			// with the explicit waits above, and `validate_plan_hazards` checked those. Waiting for one of this frame's
			// batches here could deadlock: an intermediate batch only signals with a later one, which may itself wait
			// for this batch.
			{
				let history = &frame.device().cross_queue_history;
				for &(key, region, written) in &batch.finished.accesses {
					let Some(entries) = history.get(&key) else {
						continue;
					};
					for entry in entries.iter().filter(|entry| entry.region.overlaps(region)) {
						if let Some((wq, wv)) = entry.last_writer
							&& wq != q
							&& wv > needed_waits[wq]
						{
							needed_waits[wq] = wv;
						}
						if written {
							for &(rq, rv) in &entry.last_readers {
								if rq != q && rv > needed_waits[rq] {
									needed_waits[rq] = rv;
								}
							}
						}
					}
				}
			}

			// Collect cloned event references for queues we must wait on (avoids simultaneous mutable borrows).
			let mut wait_events: SmallVec<[(Retained<ProtocolObject<dyn mtl::MTLEvent>>, u64); 4]> = SmallVec::new();
			for (other_q, &val) in needed_waits.iter().enumerate() {
				if other_q != q && val > queue_waited[q][other_q] {
					wait_events.push((frame.device().queues[other_q].event.clone(), val));
					queue_waited[q][other_q] = val;
				}
			}

			let super::FinishedCommandBuffer {
				queue_handle,
				command_buffer,
				texture_readbacks,
				builds,
				accesses,
			} = batch.finished;

			let attach_direct_present = direct_present_batch == Some(batch_idx);
			let emit_signal = needs_signal[batch_idx];
			let history_signal = planned_batch_signal[batch_idx];
			let submitted = {
				let stored_queue = &mut frame.device().queues[q];
				for (event, val) in &wait_events {
					stored_queue.queue.waitForEvent_value(event.as_ref(), *val);
				}
				if attach_direct_present {
					for (_, drawable) in &direct_drawables {
						stored_queue.queue.waitForDrawable(drawable.as_ref());
					}
				}
				let mut commands = SmallVec::<[NativeCommand; 4]>::new();
				commands.push(command_buffer);
				let submitted = stored_queue.submit_batch(queue_handle, commands);
				if emit_signal {
					let signal = stored_queue.next_signal;
					debug_assert_eq!(signal, history_signal);
					stored_queue.next_signal += 1;
					stored_queue.queue.signalEvent_value(stored_queue.event.as_ref(), signal);
				}
				submitted
			};

			if attach_direct_present {
				for (present_key, drawable) in &direct_drawables {
					let device = frame.device();
					let swapchain = &device.swapchains[present_key.swapchain.index() as usize];
					let stored_queue = &mut device.queues[q];
					presentation::frame::present_drawable(stored_queue, swapchain, frame_key, drawable.as_ref());
					let texture: &ProtocolObject<dyn mtl::MTLTexture> = &drawable.texture();
					let drawable_key = synchronization::MetalResourceKey::SwapchainDrawable(
						std::ptr::from_ref(texture).cast::<()>() as usize,
					);
					device.cross_queue_history.remove(&drawable_key);
				}
				direct_drawables.clear();
			}

			{
				let device = frame.device();
				for handle in &texture_readbacks {
					device.texture_readbacks.mark_submitted(*handle, Some(sync_handle));
				}
				builds.submit(
					&mut device.acceleration_structures,
					sync_handle,
					&mut device.pending_compactions,
				);
				device.synchronizers.resource_mut(sync_handle).signal(submitted);
			}
			batch_signals.push((q, history_signal));
			batch_accesses.push(accesses);
		}

		// Publish the frame's accesses for later frames, each with the signal that covers its batch's completion.
		for (&(queue, signal), accesses) in batch_signals.iter().zip(&batch_accesses) {
			update_cross_queue_history(&mut frame.device().cross_queue_history, queue, signal, accesses);
		}

		// Handle direct drawables when no graphics batch ran this frame.
		if !direct_drawables.is_empty() {
			let primary = frame.primary_queue();
			let pq = primary.index() as usize;
			let debug_labels = frame.device().settings.debug_labels;
			let submitted = {
				let stored_queue = &mut frame.device().queues[pq];
				let mut command = stored_queue.acquire_native_command(Some("Direct Present"), debug_labels);
				for (_, drawable) in &direct_drawables {
					command.retain_drawable(drawable);
					stored_queue.queue.waitForDrawable(drawable.as_ref());
				}
				stored_queue.submit_batch(primary, [command].into_iter().collect())
			};
			for (present_key, drawable) in &direct_drawables {
				let device = frame.device();
				let swapchain = &device.swapchains[present_key.swapchain.index() as usize];
				let stored_queue = &mut device.queues[pq];
				presentation::frame::present_drawable(stored_queue, swapchain, frame_key, drawable.as_ref());
			}
			frame.device().synchronizers.resource_mut(sync_handle).signal(submitted);
			return;
		}

		let submitted = match frame.present(&proxy_keys) {
			Some(submitted) => submitted,
			None if rendered => return,
			None => {
				let primary = frame.primary_queue();
				let debug_labels = frame.device().settings.debug_labels;
				let stored_queue = &mut frame.device().queues[primary.index() as usize];
				let command = stored_queue.acquire_native_command(Some("Empty Frame"), debug_labels);
				stored_queue.submit_batch(primary, [command].into_iter().collect())
			}
		};
		frame.device().synchronizers.resource_mut(sync_handle).signal(submitted);
	}
}

impl Drop for FramePlan<'_> {
	fn drop(&mut self) {
		let Some(frame) = self.frame.as_mut() else {
			return;
		};
		let mut finished: SmallVec<[super::FinishedCommandBuffer; 4]> =
			self.batches.drain(..).map(|batch| batch.finished).collect();
		frame.abandon_unsubmitted(&mut finished);
	}
}

impl<'a> crate::submission::queue::SubmissionPlan<'a> for FramePlan<'a> {
	type Frame = super::Frame<'a>;
	type GraphicsRecording<'record>
		= super::CommandBufferRecording<'record>
	where
		Self: 'record;
	type ComputeRecording<'record>
		= super::ComputeCommandBufferRecording<'record>
	where
		Self: 'record;

	fn frame(&mut self) -> &mut Self::Frame {
		self.frame.as_mut().expect("FramePlan has already finished.")
	}

	fn completed_frame(&self) -> Option<graphics_hardware_interface::FrameKey> {
		self.completed_frame
	}

	fn graphics<'record>(
		&'record mut self,
		queue: graphics_hardware_interface::QueueHandle,
		label: Option<&str>,
		waits: &[crate::submission::queue::BatchToken],
		present_keys: &[graphics_hardware_interface::PresentKey],
		record: impl FnOnce(&mut Self::GraphicsRecording<'record>),
	) -> crate::submission::queue::BatchToken {
		let wait_indices = self.validate_waits(waits);
		let frame = self.frame.as_mut().expect("FramePlan has already finished.");
		let frame_key = frame.frame_key();
		let allocator = frame.allocator();
		assert!(
			frame.device().queues[queue.index() as usize]
				.workloads
				.intersects(crate::WorkloadTypes::RASTER),
			"Metal SubmissionPlan::graphics received a queue without WorkloadTypes::RASTER. The most likely cause is passing the compute or transfer queue to `graphics`. Use `compute` for compute queues or pass the graphics queue."
		);
		let mut recording =
			super::CommandBufferRecording::new(frame.device(), queue, label, Some(frame_key), allocator);
		record(&mut recording);
		let finished = recording.into_finished();
		let batch_index = self.batches.len() as u32;
		self.batches.push(PlannedBatch {
			queue_handle: queue,
			label: SmallVec::from_slice(label.unwrap_or("Graphics").as_bytes()),
			waits: wait_indices,
			present_keys: present_keys.iter().copied().collect(),
			finished,
		});
		crate::submission::queue::BatchToken::new(frame_key.frame_index, self.submitted_batches + batch_index)
	}

	fn compute<'record>(
		&'record mut self,
		queue: graphics_hardware_interface::QueueHandle,
		label: Option<&str>,
		waits: &[crate::submission::queue::BatchToken],
		record: impl FnOnce(&mut Self::ComputeRecording<'record>),
	) -> crate::submission::queue::BatchToken {
		let wait_indices = self.validate_waits(waits);
		let frame = self.frame.as_mut().expect("FramePlan has already finished.");
		let frame_key = frame.frame_key();
		let allocator = frame.allocator();
		assert!(
			frame.device().queues[queue.index() as usize]
				.workloads
				.intersects(crate::WorkloadTypes::COMPUTE | crate::WorkloadTypes::RASTER),
			"Metal SubmissionPlan::compute received a queue without compute support. The most likely cause is passing a transfer-only queue to `compute`. Pass a compute or graphics queue."
		);
		let mut recording = super::ComputeCommandBufferRecording(super::CommandBufferRecording::new(
			frame.device(),
			queue,
			label,
			Some(frame_key),
			allocator,
		));
		record(&mut recording);
		let finished = recording.into_finished();
		let batch_index = self.batches.len() as u32;
		self.batches.push(PlannedBatch {
			queue_handle: queue,
			label: SmallVec::from_slice(label.unwrap_or("Compute").as_bytes()),
			waits: wait_indices,
			present_keys: SmallVec::new(),
			finished,
		});
		crate::submission::queue::BatchToken::new(frame_key.frame_index, self.submitted_batches + batch_index)
	}
}

/// Validates that no two batches on different queues without a transitive wait edge touch an overlapping resource
/// region when at least one of them writes it.
fn validate_plan_hazards(batches: &[PlannedBatch], context: &context::Context) {
	let n = batches.len();
	if n < 2 {
		return;
	}
	// Compute transitive ancestor bitsets (for plans > 64 batches, fall back to a flat boolean matrix).
	let mut reaches = vec![false; n * n];
	for i in 0..n {
		reaches[i * n + i] = true;
		for &w in &batches[i].waits {
			let w = w as usize;
			for k in 0..=w {
				if reaches[w * n + k] {
					reaches[i * n + k] = true;
				}
			}
		}
		// Same-queue batches are inherently ordered in submission order.
		for prev in (0..i).rev() {
			if batches[prev].queue_handle == batches[i].queue_handle {
				for k in 0..=prev {
					if reaches[prev * n + k] {
						reaches[i * n + k] = true;
					}
				}
				break;
			}
		}
	}

	for i in 0..n {
		for j in (i + 1)..n {
			if batches[i].queue_handle == batches[j].queue_handle || reaches[j * n + i] {
				continue;
			}
			for &(key_a, region_a, write_a) in &batches[i].finished.accesses {
				for &(key_b, region_b, write_b) in &batches[j].finished.accesses {
					if key_a == key_b && (write_a || write_b) && region_a.overlaps(region_b) {
						let resource_name = describe_resource_key(context, key_a);
						panic!(
							"Unordered cross-queue resource hazard on '{resource_name}' between batch '{}' (queue {}) and batch '{}' (queue {}). The most likely cause is two concurrent batches on different queues where at least one writes the same resource without a BatchToken wait edge. Pass the earlier batch's BatchToken in `waits` or separate their resource writes.",
							batches[i].label(),
							batches[i].queue_handle.index(),
							batches[j].label(),
							batches[j].queue_handle.index(),
						);
					}
				}
			}
		}
	}
}

/// Returns a human-readable label for a [`synchronization::MetalResourceKey`] in hazard diagnostics.
fn describe_resource_key(context: &context::Context, key: synchronization::MetalResourceKey) -> String {
	match key {
		synchronization::MetalResourceKey::Buffer(handle) => context
			.buffers
			.resource(handle)
			.name
			.clone()
			.unwrap_or_else(|| format!("Buffer({})", handle.index())),
		synchronization::MetalResourceKey::Image(handle) => context
			.images
			.resource(handle)
			.name
			.clone()
			.unwrap_or_else(|| format!("Image({})", handle.index())),
		synchronization::MetalResourceKey::SwapchainDrawable(_) => "Swapchain Drawable".to_owned(),
		synchronization::MetalResourceKey::BottomLevelAccelerationStructures => {
			"Bottom-Level Acceleration Structures".to_owned()
		}
		synchronization::MetalResourceKey::TopLevelAccelerationStructure { handle, copy } => {
			format!("Top-Level Acceleration Structure({handle}, copy {copy})")
		}
		synchronization::MetalResourceKey::GroupHeap(serial) => format!("Image Group Heap({serial})"),
	}
}

/// Updates cross-queue resource timelines after submitting a batch on `queue` signaling `signal`.
fn update_cross_queue_history(
	history: &mut ::utils::hash::HashMap<
		synchronization::MetalResourceKey,
		SmallVec<[synchronization::CrossQueueRegionState; 2]>,
	>,
	queue: usize,
	signal: u64,
	accesses: &[(synchronization::MetalResourceKey, synchronization::MetalResourceRegion, bool)],
) {
	const MAX_REGIONS_PER_RESOURCE: usize = 16;
	for &(key, region, written) in accesses {
		let entries = history.entry(key).or_default();
		if written {
			if region == synchronization::MetalResourceRegion::Whole {
				entries.clear();
				entries.push(synchronization::CrossQueueRegionState {
					region,
					last_writer: Some((queue, signal)),
					last_readers: SmallVec::new(),
				});
			} else if let Some(entry) = entries.iter_mut().find(|entry| entry.region == region) {
				entry.last_writer = Some((queue, signal));
				entry.last_readers.clear();
			} else {
				entries.push(synchronization::CrossQueueRegionState {
					region,
					last_writer: Some((queue, signal)),
					last_readers: SmallVec::new(),
				});
			}
		} else if let Some(entry) = entries.iter_mut().find(|entry| entry.region == region) {
			if let Some((_, rv)) = entry.last_readers.iter_mut().find(|(rq, _)| *rq == queue) {
				*rv = (*rv).max(signal);
			} else {
				entry.last_readers.push((queue, signal));
			}
		} else {
			let mut readers = SmallVec::new();
			readers.push((queue, signal));
			entries.push(synchronization::CrossQueueRegionState {
				region,
				last_writer: None,
				last_readers: readers,
			});
		}
		// Bound per-resource region tracking by collapsing fragmented sub-ranges into one `Whole` entry per writing
		// queue. Signal values of different queues don't compare, so a later access must wait for each queue's writer.
		if entries.len() > MAX_REGIONS_PER_RESOURCE {
			let mut writers: SmallVec<[(usize, u64); 2]> = SmallVec::new();
			let mut readers: SmallVec<[(usize, u64); 2]> = SmallVec::new();
			for entry in entries.drain(..) {
				if let Some(writer) = entry.last_writer {
					keep_latest_signal(&mut writers, writer);
				}
				for reader in entry.last_readers {
					keep_latest_signal(&mut readers, reader);
				}
			}
			let whole = |last_writer, last_readers| synchronization::CrossQueueRegionState {
				region: synchronization::MetalResourceRegion::Whole,
				last_writer,
				last_readers,
			};
			let mut writers = writers.into_iter();
			entries.push(whole(writers.next(), readers));
			entries.extend(writers.map(|writer| whole(Some(writer), SmallVec::new())));
		}
	}
}

/// Raises the signal value `signals` holds for a queue to `signal`, or adds the queue.
fn keep_latest_signal(signals: &mut SmallVec<[(usize, u64); 2]>, (queue, signal): (usize, u64)) {
	match signals.iter_mut().find(|(other, _)| *other == queue) {
		Some((_, latest)) => *latest = (*latest).max(signal),
		None => signals.push((queue, signal)),
	}
}

/// The `Queue` struct provides borrowed Metal queue submission without transferring context ownership.
pub struct Queue<'a> {
	pub(crate) device: &'a mut context::Context,
	pub(crate) queue_handle: graphics_hardware_interface::QueueHandle,
}

/// The `Execution` struct gathers Metal command-buffer recordings before one batched queue submission.
pub struct Execution<'a> {
	frame: Option<super::Frame<'a>>,
	completed_frame: Option<graphics_hardware_interface::FrameKey>,
	command_buffers: SmallVec<[super::FinishedCommandBuffer; 4]>,
}

impl Drop for Execution<'_> {
	fn drop(&mut self) {
		if let Some(frame) = self.frame.as_mut() {
			frame.abandon_unsubmitted(&mut self.command_buffers);
		}
	}
}

impl<'a> crate::submission::queue::QueueExecution<'a> for Execution<'a> {
	type Frame = super::Frame<'a>;

	fn frame(&mut self) -> Option<&mut Self::Frame> {
		self.frame.as_mut()
	}

	fn completed_frame(&self) -> Option<graphics_hardware_interface::FrameKey> {
		self.completed_frame
	}

	fn record_with_present_keys<'record>(
		&'record mut self,
		command_buffer_handle: graphics_hardware_interface::CommandBufferHandle,
		_present_keys: &[graphics_hardware_interface::PresentKey],
		record: impl FnOnce(&mut <Self::Frame as crate::submission::frame::Frame<'a>>::CBR<'record>),
	) where
		Self::Frame: 'record,
	{
		let frame = self.frame.as_mut().expect(
				"Frame is required to record a frame command buffer. The most likely cause is that Queue::execute was called with None and the closure tried to record frame work.",
			);
		let mut command_buffer = crate::submission::frame::Frame::create_command_buffer_recording(frame, command_buffer_handle);
		record(&mut command_buffer);
		self.command_buffers.push(command_buffer.into_finished());
	}
}

impl crate::submission::queue::Queue for Queue<'_> {
	type Frame<'a> = super::Frame<'a>;
	type Execution<'a> = Execution<'a>;

	fn create_command_buffer(&mut self, name: Option<&str>) -> graphics_hardware_interface::CommandBufferHandle {
		self.device.create_command_buffer(name, self.queue_handle)
	}

	fn start_frame<'a>(
		&'a mut self,
		index: u64,
		synchronizer_handle: graphics_hardware_interface::SynchronizerHandle,
	) -> crate::submission::queue::StartedFrame<Self::Frame<'a>> {
		self.device
			.start_frame(index, synchronizer_handle, self.queue_handle, &std::alloc::Global)
	}

	fn execute<'a, P>(
		&'a mut self,
		frame: Option<crate::submission::queue::FrameRequest<'a>>,
		wait_for: &[graphics_hardware_interface::SynchronizerHandle],
		synchronizer: graphics_hardware_interface::SynchronizerHandle,
		execute: impl FnOnce(&mut Self::Execution<'a>) -> P,
	) where
		P: AsRef<[graphics_hardware_interface::PresentKey]>,
	{
		for &wait_synchronizer in wait_for {
			self.device.wait_for_synchronizer(wait_synchronizer);
		}

		let queue_handle = self.queue_handle;
		let frame = frame.map(|frame| {
			self.device
				.start_frame(frame.index, frame.synchronizer, queue_handle, frame.allocator)
		});
		let completed_frame = frame.as_ref().and_then(|frame| frame.completed_frame);
		let frame = frame.map(|frame| frame.frame);
		let mut execution = Execution {
			frame,
			completed_frame,
			command_buffers: SmallVec::new(),
		};
		let present_keys = execute(&mut execution);

		let Some(mut frame) = execution.frame.take() else {
			return;
		};
		let command_buffers = std::mem::take(&mut execution.command_buffers);
		frame.execute_finished_batch(command_buffers, present_keys.as_ref(), synchronizer);
	}
}

use std::ops::Deref;
use std::ptr::NonNull;
use std::sync::Arc;
use std::sync::atomic::{AtomicU64, Ordering};

use block2::StackBlock;
use objc2::runtime::{ImplementedBy, NSObjectProtocol};
use objc2::{Message, msg_send, sel};
use objc2_foundation::NSString;
use objc2_metal::{MTL4CommandAllocator, MTL4CommandBuffer, MTL4CommandQueue, MTL4CommitFeedback, MTLDevice, MTLResidencySet};

use super::*;

#[cfg(test)]
mod tests {
	use std::time::Duration;

	use super::BatchCompletion;

	#[test]
	fn batch_completion_reuses_slots_and_wakes_blocked_waiters() {
		let slot = BatchCompletion::new();
		assert!(slot.try_take().is_none());

		// Fast path: completed before `wait()` runs.
		slot.complete(Ok(()));
		assert_eq!(slot.try_take(), Some(Ok(())));
		assert_eq!(slot.wait(), Ok(()));

		// Reset and test cross-thread error wakeup.
		slot.reset();
		assert!(slot.try_take().is_none());
		std::thread::scope(|scope| {
			let slot_ref = &slot;
			scope.spawn(move || {
				std::thread::sleep(Duration::from_millis(5));
				slot_ref.complete(Err("gpu fault".to_owned()));
			});
			assert_eq!(slot.wait(), Err("gpu fault".to_owned()));
		});

		// Reset and test cross-thread success wakeup.
		slot.reset();
		std::thread::scope(|scope| {
			let slot_ref = &slot;
			scope.spawn(move || {
				std::thread::sleep(Duration::from_millis(5));
				slot_ref.complete(Ok(()));
			});
			assert_eq!(slot.wait(), Ok(()));
		});
	}
}
