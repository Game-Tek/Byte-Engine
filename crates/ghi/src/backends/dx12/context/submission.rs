//! Command-buffer allocation/pooling, queue submission, frame epochs, retirement, fences, and swapchain pacing/presentation.

//! DX12 device operations for presentation.

use windows::Win32::Foundation::WAIT_OBJECT_0;
use windows::Win32::System::Threading::WaitForSingleObjectEx;
use windows::core::BOOL;

use super::super::pacing;
use super::*;


/// How long acquisition waits for room in a swapchain's present queue before it skips the window for the frame. It
/// matches Metal's wait for a drawable, after which a window the compositor does not show stops pacing the loop.
const ACQUIRE_TIMEOUT: std::time::Duration = std::time::Duration::from_secs(1);

/// Returns whether presents may tear on this system: the display, driver, and Windows version all support it.
pub(super) fn supports_tearing(factory: &IDXGIFactory4) -> bool {
	let Ok(factory) = factory.cast::<IDXGIFactory5>() else {
		return false;
	};
	let mut supported = BOOL(0);
	// SAFETY: The feature writes one `BOOL`, the size passed.
	let result = unsafe {
		factory.CheckFeatureSupport(
			DXGI_FEATURE_PRESENT_ALLOW_TEARING,
			(&mut supported as *mut BOOL).cast(),
			std::mem::size_of::<BOOL>() as u32,
		)
	};
	result.is_ok() && supported.as_bool()
}

impl Swapchain {
	/// Reads which present the display showed last, and when, from the swapchain's frame statistics.
	///
	/// Returns `None` before the first present reached the display, while the statistics are disjoint (after a mode
	/// change or while the window is hidden), or when the reported time lies ahead of `now`.
	fn shown_frame(&mut self, now: std::time::Instant) -> Option<pacing::ShownFrame> {
		let Native::Window { swapchain, .. } = &self.native else {
			return None;
		};
		let mut statistics = DXGI_FRAME_STATISTICS::default();
		// SAFETY: Both calls only read the swapchain's presentation history.
		let last_present = unsafe {
			swapchain.GetFrameStatistics(&mut statistics).ok()?;
			swapchain.GetLastPresentCount().ok()?
		};
		if statistics.SyncQPCTime == 0 {
			return None;
		}
		let at = match self.shown_instant {
			Some((qpc, instant)) if qpc == statistics.SyncQPCTime => instant,
			_ => {
				let instant = pacing::qpc_to_instant(statistics.SyncQPCTime)?;
				self.shown_instant = Some((statistics.SyncQPCTime, instant));
				instant
			}
		};
		// No more presents can wait than the latency allows; a larger count means the two reads disagree.
		let pending = last_present.wrapping_sub(statistics.PresentCount).min(self.frame_latency);
		(at <= now).then_some(pacing::ShownFrame { at, pending })
	}
}

impl Context {
	/// Returns one logical proxy whose dynamic storage resolves to the active frame sequence.
	pub(crate) fn get_swapchain_image(&mut self, swapchain_handle: SwapchainHandle, uses: Uses) -> (ImageHandle, Formats) {
		let swapchain = &self.swapchains[swapchain_handle.index() as usize];
		let requested_uses = swapchain.proxy_uses | uses;
		// A storage proxy is copied into the native backbuffer before Present. Other proxy uses should not
		// require optional typed-UAV support or unrelated render/copy capabilities from the BGRA format.
		let presentation_copy_uses = if requested_uses.intersects(Uses::Storage) {
			Uses::BlitSource
		} else {
			Uses::empty()
		};
		// Every proxy is a copy source, which needs no resource flag, so reading back a frame never replaces the proxy
		// it was rendered into.
		let resource_uses =
			swapchain.proxy_resource_uses | requested_uses | Uses::Image | Uses::TransferSource | presentation_copy_uses;
		let needs_new_proxy = swapchain.image.is_none() || !swapchain.proxy_resource_uses.contains(requested_uses);
		let extent = swapchain.extent;

		if needs_new_proxy {
			let image = self.build_image(
				crate::resources::image::Builder::new(Formats::BGRAu8, resource_uses)
					.extent(extent)
					.copies(crate::Copies::PerFrame),
			);
			let swapchain = &mut self.swapchains[swapchain_handle.index() as usize];
			// One logical image with a copy per frame already resolves to distinct native resources for each frame sequence.
			swapchain.image = Some(image);
			swapchain.proxy_resource_uses = resource_uses;
			// Descriptors of the swapchain now name the new proxy's resources.
			self.invalidate_descriptor_reference(DescriptorReferenceKey::Swapchain(swapchain_handle));
		}
		let swapchain = &mut self.swapchains[swapchain_handle.index() as usize];
		swapchain.proxy_uses = requested_uses;
		(
			swapchain.image.expect(
				"Missing DX12 swapchain proxy image. The most likely cause is that swapchain image access did not create the proxy image.",
			),
			Formats::BGRAu8,
		)
	}

	pub(crate) fn wait_for_texture_copy_readback(&mut self, texture_copy_handle: TextureCopyHandle) {
		let Some((synchronizer, value)) = self
			.texture_readbacks
			.get(texture_copy_handle)
			.filter(|readback| readback.resource.is_some())
			.and_then(|readback| readback.completion)
		else {
			return;
		};
		self.wait_for_private_synchronizer_value(synchronizer, value);
	}

	pub(crate) fn create_synchronizer_internal(&mut self, signaled: bool) -> crate::resources::synchronizer::SynchronizerHandle {
		let handle = crate::resources::synchronizer::SynchronizerHandle::from_index(self.synchronizers.len() as u64);
		let initial_value = if signaled { 1 } else { 0 };
		let fence = unsafe { self.device.CreateFence(initial_value, D3D12_FENCE_FLAGS(0)) }
			.expect("Failed to create a D3D12 fence. The most likely cause is that the device does not support fences.");
		self.synchronizers.push(Synchronizer {
			next: None,
			fence,
			value: initial_value,
			last_signal_queue: None,
		});
		handle
	}

	pub(crate) fn start_frame<'a>(&'a mut self, index: u64, synchronizer_handle: SynchronizerHandle) -> super::super::Frame<'a> {
		let frame_key = crate::FrameKey {
			frame_index: index,
			sequence_index: (index % u64::from(self.frames)) as u8,
		};
		assert!(
			!self.has_untracked_submission(),
			"DX12 frame reuse is unavailable after an untracked native submission. The most likely cause is that presentation or its terminal fence signal failed."
		);
		let previous = self.last_frame_synchronizers[frame_key.sequence_index as usize];
		if let Some(previous) = previous {
			self.wait_for_synchronizer_sequence(previous, frame_key.sequence_index);
		}
		if previous != Some(synchronizer_handle) {
			self.wait_for_synchronizer_sequence(synchronizer_handle, frame_key.sequence_index);
		}
		self.last_frame_synchronizers[frame_key.sequence_index as usize] = Some(synchronizer_handle);
		// The sequence's previous frame has completed, so clear its in-flight epoch and reap newly safe retirements.
		self.in_flight_epochs[frame_key.sequence_index as usize] = None;
		self.reap_retired_objects();
		self.current_frame_epoch += 1;
		self.in_flight_epochs[frame_key.sequence_index as usize] = Some(self.current_frame_epoch);
		// The sequence's previous frame has completed, so its resolved timestamps are final.
		self.resolve_counters(frame_key.sequence_index);
		self.process_tasks(frame_key.sequence_index);
		self.reset_acceleration_structure_scratch(frame_key.sequence_index);
		self.advance_acceleration_structures();
		super::super::Frame::new(self, frame_key, synchronizer_handle)
	}

	/// Acquires the next backbuffer of `swapchain_handle` and records it as owned by `sequence_index`.
	///
	/// Waits until the swapchain's present queue has room, so the tick starts when the display takes a frame, then
	/// picks the sync interval for the frame's present and reads when frames reach the display. Returns `None` when
	/// the queue stays full for [`ACQUIRE_TIMEOUT`], as happens when the compositor stops showing the window.
	pub(crate) fn acquire_swapchain_image_for_sequence(
		&mut self,
		sequence_index: u8,
		swapchain_handle: SwapchainHandle,
	) -> Option<crate::submission::frame::SwapchainAcquisition> {
		let frames = self.frames;
		let swapchain = &mut self.swapchains[swapchain_handle.index() as usize];
		assert!(
			swapchain.acquired_sequences.iter().all(|acquired| !acquired),
			"DX12 swapchain already has an acquired image. The most likely cause is that an earlier present key was not submitted."
		);
		// The swapchain starts without a latency, and frames in flight or the buffer count may change between
		// acquisitions, so the latency is set before the wait it governs.
		let Native::Window {
			swapchain: dxgi_swapchain,
			latency_waitable,
			..
		} = &swapchain.native
		else {
			unreachable!("XR views are acquired through the runtime");
		};
		let frame_latency = pacing::frame_latency(frames, swapchain.image_count);
		if frame_latency != swapchain.frame_latency {
			// SAFETY: The swapchain was created with the waitable flag, which this call requires.
			unsafe { dxgi_swapchain.SetMaximumFrameLatency(frame_latency) }.unwrap_or_else(|_| {
				panic!("Failed to set the DXGI swapchain frame latency. The most likely cause is that the swapchain was created without a waitable object.")
			});
			swapchain.frame_latency = frame_latency;
		}
		// SAFETY: The handle stays open for the swapchain's lifetime. An alertable wait lets queued I/O completions run.
		let wait = unsafe { WaitForSingleObjectEx(**latency_waitable, ACQUIRE_TIMEOUT.as_millis() as u32, true) };
		if wait != WAIT_OBJECT_0 {
			return None;
		}

		// A sync interval holds a frame-rate cap on the display's own refreshes. Only caps that are not a whole number
		// of refreshes, and presents that do not wait for a refresh, are held back by sleeping instead.
		let refresh = swapchain.refresh_interval();
		let (sync_interval, sleep_interval) = match swapchain.present_mode {
			PresentationModes::FIFO => match swapchain
				.present_interval
				.zip(refresh)
				.and_then(|(interval, refresh)| pacing::sync_interval_for(interval, refresh))
			{
				Some(sync_interval) => (sync_interval, None),
				None => (1, swapchain.present_interval),
			},
			PresentationModes::Mailbox | PresentationModes::Inmediate => (0, swapchain.present_interval),
		};
		swapchain.sync_interval = sync_interval;
		crate::resources::swapchain::pace_present(&mut swapchain.next_present_slot, sleep_interval);

		let now = std::time::Instant::now();
		let shown = swapchain.shown_frame(now);
		// A frame lands on a predictable refresh only while presents wait for refreshes and nothing sleeps between them.
		let target_present_time = match (shown, refresh) {
			(Some(shown), Some(refresh)) if sync_interval > 0 && sleep_interval.is_none() => Some(pacing::predict_target(
				shown,
				sync_interval,
				refresh,
				now,
				swapchain.last_target,
			)),
			_ => None,
		};
		swapchain.last_target = target_present_time;
		let present_time = shown.map(|shown| shown.at);

		// ResizeBuffers invalidates every old backbuffer token, so ownership must be checked before extent maintenance.
		let extent = self.swapchain_extent(swapchain_handle, sequence_index);
		let image_index = self.next_swapchain_image_index(swapchain_handle);
		let swapchain = &mut self.swapchains[swapchain_handle.index() as usize];
		swapchain.acquired_image_indices[sequence_index as usize] = image_index;
		swapchain.acquired_sequences[sequence_index as usize] = true;
		Some(crate::submission::frame::SwapchainAcquisition {
			present_key: PresentKey {
				image_index,
				sequence_index,
				swapchain: swapchain_handle,
			},
			extent,
			present_time,
			target_present_time,
			view_pose: None,
		})
	}

	/// Returns the monotonic epoch of the most recently started frame.
	pub(crate) fn current_frame_epoch(&self) -> u64 {
		self.current_frame_epoch
	}

	/// Reports whether `epoch` is still among the active frame sequences in flight.
	pub(crate) fn is_frame_epoch_in_flight(&self, epoch: u64) -> bool {
		self.in_flight_epochs[..self.frames as usize].contains(&Some(epoch))
	}

	/// Reports whether any frame sequence at or before `epoch` is still in flight.
	pub(crate) fn is_any_epoch_up_to_in_flight(&self, epoch: u64) -> bool {
		self.in_flight_epochs[..self.frames as usize]
			.iter()
			.flatten()
			.any(|&in_flight| in_flight <= epoch)
	}

	/// Marks every in-flight frame epoch completed and reaps all retired objects after a global GPU idle wait.
	pub(crate) fn mark_all_epochs_completed(&mut self) {
		self.in_flight_epochs = [None; crate::MAX_FRAMES_IN_FLIGHT];
		self.clear_open_recording_set_readers();
		self.reap_retired_objects();
	}

	/// Keeps `resource` alive until every frame recorded up to the current epoch has completed on the GPU.
	pub(crate) fn retire_resource(&mut self, resource: &ID3D12Resource) {
		let epoch = self.current_frame_epoch;
		if self.is_any_epoch_up_to_in_flight(epoch) || self.active_command_buffer.is_some() {
			self.retired_objects
				.push((epoch, RetiredObject::Resource(resource.clone())));
		}
	}

	/// Keeps `heap` alive until every frame recorded up to the current epoch has completed on the GPU.
	pub(crate) fn retire_heap(&mut self, heap: &ID3D12Heap) {
		let epoch = self.current_frame_epoch;
		if self.is_any_epoch_up_to_in_flight(epoch) || self.active_command_buffer.is_some() {
			self.retired_objects.push((epoch, RetiredObject::Heap(heap.clone())));
		}
	}

	/// Schedules a shader-visible descriptor heap range for return to its allocator once every frame up to `epoch` finishes.
	pub(crate) fn retire_descriptor_range(&mut self, epoch: u64, sampler_heap: bool, range: std::ops::Range<usize>) {
		if range.is_empty() {
			return;
		}
		if self.is_any_epoch_up_to_in_flight(epoch) || self.active_command_buffer.is_some() {
			self.retired_objects.push((
				epoch,
				RetiredObject::DescriptorRange { sampler_heap, range },
			));
		} else if let Some(heaps) = self.shader_visible_heaps.as_mut() {
			if sampler_heap {
				heaps.free_samplers.give_back(range);
			} else {
				heaps.free_resources.give_back(range);
			}
		}
	}

	/// Frees retired resources, heaps, and descriptor ranges whose epochs have all completed on the GPU.
	pub(crate) fn reap_retired_objects(&mut self) {
		if self.retired_objects.is_empty() {
			return;
		}
		let min_in_flight = self.in_flight_epochs[..self.frames as usize]
			.iter()
			.flatten()
			.copied()
			.min();
		let mut write = 0usize;
		let total = self.retired_objects.len();
		for read in 0..total {
			let epoch = self.retired_objects[read].0;
			if min_in_flight.is_some_and(|min| epoch >= min) {
				if write != read {
					self.retired_objects.swap(write, read);
				}
				write += 1;
			}
		}
		for (_, object) in self.retired_objects.drain(write..) {
			match object {
				RetiredObject::Resource(resource) => drop(resource),
				RetiredObject::Heap(heap) => drop(heap),
				RetiredObject::DescriptorRange { sampler_heap, range } => {
					if let Some(heaps) = self.shader_visible_heaps.as_mut() {
						if sampler_heap {
							heaps.free_samplers.give_back(range);
						} else {
							heaps.free_resources.give_back(range);
						}
					}
				}
			}
		}
	}

	/// Establishes and waits for one terminal fence on every distinct native queue.
	pub(crate) fn wait_for_all_queues_idle(&mut self) -> windows::core::Result<()> {
		assert!(
			self.active_command_buffer.is_none()
				&& self.command_buffers.iter().all(|command_buffer| {
					!command_buffer.frames_any(|lifecycle| {
						matches!(
							lifecycle,
							CommandBufferLifecycle::Recording | CommandBufferLifecycle::Scheduled
						)
					})
				}),
			"DX12 queue-idle wait started during command recording. The most likely cause is that a resource topology change was requested before its execution finished collecting command buffers."
		);
		// Signal every queue before waiting, so the queues drain together.
		let mut terminal_fences = SmallVec::<[ID3D12Fence; 4]>::new();
		for queue in &self.queues {
			let fence = unsafe { self.device.CreateFence(0, D3D12_FENCE_FLAGS(0)) }?;
			unsafe { queue.queue.Signal(&fence, 1) }?;
			terminal_fences.push(fence);
		}
		for fence in terminal_fences {
			// SAFETY: A null event makes the call block until the fence reaches the value.
			unsafe { fence.SetEventOnCompletion(1, HANDLE::default()) }?;
			// A removed device completes every fence with the maximum value.
			if unsafe { fence.GetCompletedValue() } == u64::MAX {
				return unsafe { self.device.GetDeviceRemovedReason() };
			}
		}
		self.mark_all_epochs_completed();
		Ok(())
	}

	/// Waits for every queue, resets the command lists, and runs deferred work, so a resource topology change, which
	/// `purpose` names for errors, may replace resources that earlier work used.
	///
	/// # Panics
	///
	/// Panics when the device was removed or a completed command list became invalid.
	pub(crate) fn idle_for_topology_change(&mut self, purpose: &str) {
		self.wait_for_all_queues_idle().unwrap_or_else(|error| {
			panic!(
				"Failed to wait for DX12 queues before {purpose}: {error:?}. The most likely cause is that the device was removed."
			)
		});
		self.prepare_for_topology_change().unwrap_or_else(|error| {
			panic!(
				"Failed to reset DX12 command lists before {purpose}: {error:?}. The most likely cause is that a completed command list became invalid."
			)
		});
		self.process_all_tasks_after_idle();
	}

	/// Resets completed command lists and releases engine-owned references before a resource topology change.
	fn prepare_for_topology_change(&mut self) -> windows::core::Result<()> {
		assert!(
			self.active_command_buffer.is_none()
				&& self.command_buffers.iter().all(|command_buffer| {
					!command_buffer.frames_any(|lifecycle| {
						!matches!(lifecycle, CommandBufferLifecycle::Idle | CommandBufferLifecycle::Submitted)
					})
				}),
			"DX12 topology is unavailable while command recording or an untracked native submission is active. The most likely cause is that a resize was requested before its execution completed reliably."
		);
		for command_buffer in &mut self.command_buffers {
			for frame in &mut command_buffer.frames {
				let (allocator, command_list) = (&frame.allocator, &frame.command_list);
				if frame.is_open {
					if let Err(error) = unsafe { command_list.Close() } {
						// D3D12 permanently invalidates a command list whose Close call fails.
						frame.lifecycle = CommandBufferLifecycle::Poisoned;
						self.poisoned_command_buffers = true;
						return Err(error);
					}
					frame.is_open = false;
				}
				unsafe { allocator.Reset() }?;
				unsafe { command_list.Reset(allocator, None) }?;
				if let Err(error) = unsafe { command_list.Close() } {
					// A failed Close permanently retires the list; do not publish it as reusable after topology maintenance.
					frame.lifecycle = CommandBufferLifecycle::Poisoned;
					self.poisoned_command_buffers = true;
					return Err(error);
				}
				frame.is_open = false;
				frame.lifecycle = CommandBufferLifecycle::Idle;
				frame.clear_recording_state();
				frame.release_clear_descriptors(self.shader_visible_heaps.as_mut());
			}
			command_buffer.active_sequence_index = 0;
		}
		self.untracked_present_work = false;
		self.poisoned_command_buffers = false;
		self.reap_retired_objects();
		Ok(())
	}

	/// Returns every fence allocated for a logical synchronizer, including dormant frame sequences.
	pub(crate) fn all_synchronizer_handles(
		&self,
		synchronizer_handle: SynchronizerHandle,
	) -> SmallVec<[crate::resources::synchronizer::SynchronizerHandle; crate::MAX_FRAMES_IN_FLIGHT]> {
		crate::resources::synchronizer::SynchronizerHandle::from_index(synchronizer_handle.index()).get_all(&self.synchronizers)
	}

	/// Returns only the fence chain visible to the current frames-in-flight topology.
	pub(crate) fn synchronizer_handles(
		&self,
		synchronizer_handle: SynchronizerHandle,
	) -> SmallVec<[crate::resources::synchronizer::SynchronizerHandle; crate::MAX_FRAMES_IN_FLIGHT]> {
		let mut handles = self.all_synchronizer_handles(synchronizer_handle);
		handles.truncate(self.frames as usize);
		handles
	}

	pub(crate) fn synchronizer_for_sequence(
		&self,
		synchronizer_handle: SynchronizerHandle,
		sequence_index: u8,
	) -> Option<crate::resources::synchronizer::SynchronizerHandle> {
		let handles = self.synchronizer_handles(synchronizer_handle);
		handles.get(sequence_index as usize).or(handles.last()).copied()
	}

	pub(crate) fn wait_for_private_synchronizer(&self, synchronizer_handle: crate::resources::synchronizer::SynchronizerHandle) {
		let value = self.synchronizers[synchronizer_handle.index() as usize].value;
		self.wait_for_private_synchronizer_value(synchronizer_handle, value);
	}

	/// Reports whether a fence reached `value`, and panics when the device was removed.
	///
	/// A removed device makes every fence report `u64::MAX`, which would read as completed work. Readbacks would then
	/// return undefined bytes as valid data and retirement would free resources the GPU never released.
	pub(crate) fn fence_reached(device: &ID3D12Device10, fence: &ID3D12Fence, value: u64) -> bool {
		// SAFETY: The caller owns the live fence queried here.
		let completed = unsafe { fence.GetCompletedValue() };
		if completed == u64::MAX {
			let report = device_removed_report(device);
			panic!(
				"The DX12 device was removed while waiting for GPU work. The most likely cause is a GPU hang, a page fault, or a driver crash. Run with validation enabled to find the command that faulted.
{report}"
			);
		}
		completed >= value
	}

	/// Blocks without polling until one concrete fence reaches the captured submission value.
	pub(crate) fn wait_for_private_synchronizer_value(
		&self,
		synchronizer_handle: crate::resources::synchronizer::SynchronizerHandle,
		value: u64,
	) {
		let synchronizer = &self.synchronizers[synchronizer_handle.index() as usize];
		if Self::fence_reached(&self.device, &synchronizer.fence, value) {
			return;
		}
		// A null event asks D3D12 to block this thread until completion without a busy-yield loop.
		unsafe { synchronizer.fence.SetEventOnCompletion(value, HANDLE::default()) }.expect(
			"Failed to wait for a DX12 fence. The most likely cause is that the fence was invalid or the device was removed.",
		);
	}

	pub(crate) fn wait_for_synchronizer_sequence(&mut self, synchronizer_handle: SynchronizerHandle, sequence_index: u8) {
		let Some(handle) = self.synchronizer_for_sequence(synchronizer_handle, sequence_index) else {
			return;
		};
		self.wait_for_private_synchronizer(handle);
		self.refresh_readback_texture_copies(Some(sequence_index));
	}

	/// Validates acquired swapchain ownership and uniqueness before command recording or queue presentation mutates state.
	pub(crate) fn validate_present_keys(&self, queue_handle: QueueHandle, sequence_index: u8, present_keys: &[PresentKey]) {
		for (index, &present_key) in present_keys.iter().enumerate() {
			assert!(
				!present_keys[..index].contains(&present_key),
				"Duplicate DX12 present key. The most likely cause is that one execution returned the same acquired image more than once."
			);
			assert_eq!(
				present_key.sequence_index, sequence_index,
				"Invalid DX12 present sequence. The most likely cause is that a present key was reused by a different frame."
			);
			let swapchain = self.swapchains.get(present_key.swapchain.index() as usize).expect(
				"Invalid DX12 swapchain handle. The most likely cause is that the present key came from another device.",
			);
			assert_eq!(
				swapchain.queue_handle, queue_handle,
				"Invalid DX12 presentation queue. The most likely cause is that the swapchain was created for a different queue."
			);
			assert!(
				present_key.image_index < swapchain.image_count,
				"Invalid DX12 swapchain image index. The most likely cause is that the present key predates a swapchain resize."
			);
			let sequence = usize::from(sequence_index);
			assert!(
				swapchain.acquired_sequences[sequence],
				"DX12 swapchain image was not acquired. The most likely cause is that a present key was reused after presentation."
			);
			assert_eq!(
				swapchain.acquired_image_indices[sequence], present_key.image_index,
				"DX12 swapchain image no longer matches the acquired image. The most likely cause is that a stale present key was reused."
			);
		}
	}

	/// Checks that recorded proxy preparation and the final presentation set describe the same storage-present work.
	pub(crate) fn validate_present_preparation(&self, prepared: &[PresentKey], presented: &[PresentKey]) {
		for &present_key in prepared {
			assert!(
				presented.contains(&present_key),
				"Missing DX12 presentation request. The most likely cause is that a prepared swapchain image was omitted from the execution's returned present keys."
			);
		}
		for &present_key in presented {
			let uses_storage_proxy = self
				.swapchains
				.get(present_key.swapchain.index() as usize)
				.is_some_and(|swapchain| swapchain.proxy_uses.intersects(Uses::Storage));
			assert!(
				!uses_storage_proxy || prepared.contains(&present_key),
				"Missing DX12 storage presentation preparation. The most likely cause is that record_with_present_keys omitted a storage-backed swapchain image."
			);
		}
	}

	/// Rejects new work until a global idle boundary recovers any presentation without a terminal fence.
	pub(crate) fn validate_queue_submission_state(&self) {
		assert!(
			!self.has_untracked_submission(),
			"DX12 queue submission is unavailable after untracked native work. The most likely cause is that presentation, command-list closure, or its terminal fence signal failed."
		);
	}

	/// Returns whether native work may still run without a terminal fence that tracks its completion.
	fn has_untracked_submission(&self) -> bool {
		self.untracked_present_work || self.poisoned_command_buffers
	}

	/// Publishes that a successful terminal signal now tracks every presentation in the execution.
	pub(crate) fn complete_present_submission(&mut self, presented: bool) {
		if presented {
			self.untracked_present_work = false;
		}
	}

	pub(crate) fn begin_command_buffer(&mut self, command_buffer_handle: CommandBufferHandle, sequence_index: u8) {
		self.validate_queue_submission_state();
		let command_buffer = &mut self.command_buffers[command_buffer_handle.index() as usize];
		command_buffer.activate_sequence(sequence_index);
		let (lifecycle, last_submission) = (command_buffer.lifecycle, command_buffer.last_submission);
		assert!(
			matches!(
				lifecycle,
				CommandBufferLifecycle::Idle | CommandBufferLifecycle::Recording | CommandBufferLifecycle::Submitted
			),
			"DX12 command buffer cannot be reset. The most likely cause is that it is scheduled or its native submission has no reliable completion fence."
		);
		if let Some((synchronizer_handle, previous_sequence_index)) = last_submission {
			self.wait_for_synchronizer_sequence(synchronizer_handle, previous_sequence_index);
		}
		self.discard_command_buffer_recording(command_buffer_handle);

		let command_buffer = &mut self.command_buffers[command_buffer_handle.index() as usize];
		// One deref selects the active frame, so its fields can be borrowed independently below.
		let frame: &mut CommandBufferFrame = command_buffer;
		let (allocator, command_list) = (&frame.allocator, &frame.command_list);

		if frame.is_open {
			if unsafe { command_list.Close() }.is_err() {
				// Close failure permanently invalidates this native list. Poison the device-facing handle so it is never reset.
				frame.lifecycle = CommandBufferLifecycle::Poisoned;
				self.poisoned_command_buffers = true;
				panic!(
					"Failed to close an abandoned DX12 command list. The most likely cause is that earlier command recording was invalid."
				);
			}
			frame.is_open = false;
		}
		unsafe { allocator.Reset() }.expect(
			"Failed to reset a DX12 command allocator. The most likely cause is that its previous GPU submission is still running.",
		);
		unsafe { command_list.Reset(allocator, None) }.expect(
			"Failed to reset a DX12 command list. The most likely cause is that the list was not closed or its allocator is invalid.",
		);
		// Reset removes recorded references before fence-complete transient resources are released.
		frame.clear_recording_state();
		frame.sequence_index = sequence_index;
		frame.rewind_clear_descriptors(self.shader_visible_heaps.as_mut());
		frame.is_open = true;
		frame.lifecycle = CommandBufferLifecycle::Recording;
		self.begin_command_buffer_state_transaction(command_buffer_handle);
	}

	/// Associates a frame recording with the logical fence that must complete its sequence.
	pub(crate) fn set_command_buffer_frame_synchronizer(
		&mut self,
		command_buffer_handle: CommandBufferHandle,
		synchronizer_handle: SynchronizerHandle,
	) {
		let command_buffer = &mut self.command_buffers[command_buffer_handle.index() as usize];
		command_buffer.frame_synchronizer = Some(synchronizer_handle);
	}

	/// Returns the native list that a command buffer records into.
	pub(crate) fn command_list(&self, command_buffer_handle: CommandBufferHandle) -> ID3D12GraphicsCommandList7 {
		self.command_buffers[command_buffer_handle.index() as usize]
			.command_list
			.clone()
	}

	/// Marks a command buffer as containing GPU-visible work that must be submitted.
	pub(crate) fn mark_command_buffer_work(&mut self, command_buffer_handle: CommandBufferHandle) {
		self.command_buffers[command_buffer_handle.index() as usize].recorded_work = true;
	}
}


impl Context {
	/// Creates one closed allocator and command-list pair for a frame sequence.
	fn create_command_buffer_frame(device: &ID3D12Device10, sequence_index: u8) -> CommandBufferFrame {
		let allocator = unsafe { device.CreateCommandAllocator(D3D12_COMMAND_LIST_TYPE_DIRECT) }.expect(
			"Failed to create a DX12 command allocator. The most likely cause is that the device was removed or is out of memory.",
		);
		// CreateCommandList1 returns a closed list, avoiding an error-prone create-then-close initialization path.
		let command_list = unsafe {
			device.CreateCommandList1::<ID3D12GraphicsCommandList7>(
				0,
				D3D12_COMMAND_LIST_TYPE_DIRECT,
				D3D12_COMMAND_LIST_FLAG_NONE,
			)
		}
		.expect(
			"Failed to create a DX12 command list. The most likely cause is that the device was removed or is out of memory.",
		);

		CommandBufferFrame {
			lifecycle: CommandBufferLifecycle::Idle,
			allocator,
			command_list,
			retained_resources: Vec::new(),
			retained_resource_keys: HashSet::default(),
			descriptor_requirements_scratch: descriptor_sets::DescriptorRequirementCollection::default(),
			present_resources: SmallVec::new(),
			recorded_readbacks: SmallVec::new(),
			recorded_builds: Default::default(),
			vertex_buffer_views: SmallVec::new(),
			vertex_strides: SmallVec::new(),
			original_buffer_states: HashMap::default(),
			original_image_states: HashMap::default(),
			clear_descriptors: None,
			retired_clear_descriptors: SmallVec::new(),
			is_open: false,
			recorded_work: false,
			sequence_index,
			frame_synchronizer: None,
			last_submission: None,
		}
	}

	pub(crate) fn create_command_buffer(&mut self, _name: Option<&str>, queue_handle: QueueHandle) -> CommandBufferHandle {
		assert!(
			(queue_handle.index() as usize) < self.queues.len(),
			"Invalid DX12 queue handle. The most likely cause is that the command buffer references a queue from another device."
		);
		let frames = (0..self.frames)
			.map(|sequence_index| Self::create_command_buffer_frame(&self.device, sequence_index))
			.collect();
		self.command_buffers.push(CommandBuffer {
			queue_handle,
			frames,
			active_sequence_index: 0,
		});

		CommandBufferHandle::from_index((self.command_buffers.len() - 1) as u64)
	}

	/// Returns a pooled command buffer for batch `batch_index` of a [`FramePlan`](super::queue::FramePlan) on
	/// `queue_handle`, creating one only when the batch count exceeds previous frames.
	pub(crate) fn plan_command_buffer(
		&mut self,
		queue_handle: QueueHandle,
		batch_index: usize,
		name: Option<&str>,
	) -> CommandBufferHandle {
		let pool_index = match self
			.plan_command_buffers
			.iter()
			.position(|(queue, _)| *queue == queue_handle)
		{
			Some(index) => index,
			None => {
				self.plan_command_buffers.push((queue_handle, SmallVec::new()));
				self.plan_command_buffers.len() - 1
			}
		};
		if let Some(&handle) = self.plan_command_buffers[pool_index].1.get(batch_index) {
			return handle;
		}
		while self.plan_command_buffers[pool_index].1.len() <= batch_index {
			let handle = self.create_command_buffer(name, queue_handle);
			self.plan_command_buffers[pool_index].1.push(handle);
		}
		self.plan_command_buffers[pool_index].1[batch_index]
	}

	/// Resizes every logical command buffer's frame-local native recording storage at an idle boundary.
	pub(crate) fn resize_command_buffer_frames(&mut self, frames: u8) {
		let device = self.device.clone();
		for command_buffer in &mut self.command_buffers {
			while command_buffer.frames.len() < frames as usize {
				let sequence_index = command_buffer.frames.len() as u8;
				command_buffer
					.frames
					.push(Self::create_command_buffer_frame(&device, sequence_index));
			}
			command_buffer.frames.truncate(frames as usize);
			if command_buffer.active_sequence_index >= frames {
				command_buffer.active_sequence_index = 0;
			}
		}
	}

	/// Records a workload on `queue_handle`, submits it, and waits for it; see [`crate::context::Context::record`].
	///
	/// Each queue keeps one command buffer for its workloads, which the wait frees for the next one.
	pub(crate) fn record_workload<'a, R>(
		&'a mut self,
		queue_handle: QueueHandle,
		name: Option<&str>,
		record: impl FnOnce(&mut super::super::CommandBufferRecording<'a>) -> R,
	) -> R {
		let command_buffer = match self.workload_command_buffers.iter().find(|(queue, _)| *queue == queue_handle) {
			Some(&(_, command_buffer)) => command_buffer,
			None => {
				let command_buffer = self.create_command_buffer(Some("Workload"), queue_handle);
				self.workload_command_buffers.push((queue_handle, command_buffer));
				command_buffer
			}
		};
		let synchronizer = match self.workload_synchronizer {
			Some(synchronizer) => synchronizer,
			None => {
				let synchronizer = self.create_synchronizer(Some("Workload"), false);
				self.workload_synchronizer = Some(synchronizer);
				synchronizer
			}
		};
		let this: *mut Self = self;
		self.begin_command_buffer(command_buffer, 0);
		self.record_ready_compactions(command_buffer);
		let mut recording = super::super::CommandBufferRecording::new(self, command_buffer, None);
		if let Some(name) = name {
			crate::submission::command_buffer::CommonCommandBufferMode::start_region(&mut recording, |label| label.write_str(name));
		}
		let result = record(&mut recording);
		if name.is_some() {
			crate::submission::command_buffer::CommonCommandBufferMode::end_region(&mut recording);
		}
		recording.submit_workload(synchronizer);
		// SAFETY: Submitting consumed the recording, which was the only borrow of the context.
		let this = unsafe { &mut *this };
		this.wait_for_synchronizer(synchronizer);
		this.clear_open_recording_set_readers();
		this.reap_retired_objects();
		result
	}
}

impl Context {
	/// Submits one directly recorded command buffer through the same ordered batch path used by queue executions.
	pub(crate) fn submit_command_buffer(
		&mut self,
		command_buffer_handle: CommandBufferHandle,
		synchronizer_handle: SynchronizerHandle,
	) {
		let command_buffer = &self.command_buffers[command_buffer_handle.index() as usize];
		let (queue_handle, sequence_index) = (command_buffer.queue_handle, command_buffer.sequence_index);
		if let Some(frame_synchronizer) = command_buffer.frame_synchronizer {
			assert_eq!(
				frame_synchronizer, synchronizer_handle,
				"Invalid DX12 frame synchronizer. The most likely cause is that a frame command buffer would signal a different fence than the one used to retire its sequence."
			);
		}
		self.submit_execution(
			queue_handle,
			std::slice::from_ref(&command_buffer_handle),
			&[],
			synchronizer_handle,
			sequence_index,
			&[],
		);
	}

	/// Validates the present keys, submits the command buffers as one native batch, presents, and signals the
	/// execution's terminal fence, in that order.
	///
	/// `prepared_present_keys` lists the keys whose proxy copies the command buffers recorded, and `present_keys` the
	/// keys to present.
	pub(crate) fn submit_execution(
		&mut self,
		queue_handle: QueueHandle,
		command_buffer_handles: &[CommandBufferHandle],
		prepared_present_keys: &[PresentKey],
		synchronizer_handle: SynchronizerHandle,
		sequence_index: u8,
		present_keys: &[PresentKey],
	) {
		self.validate_present_keys(queue_handle, sequence_index, present_keys);
		self.validate_present_preparation(prepared_present_keys, present_keys);
		let readbacks = self.execute_command_buffers(queue_handle, command_buffer_handles);
		for &present_key in present_keys {
			self.present_swapchain(present_key);
		}
		self.complete_command_buffer_execution(
			queue_handle,
			command_buffer_handles,
			synchronizer_handle,
			sequence_index,
			readbacks,
		);
		self.complete_present_submission(!present_keys.is_empty());
	}

	/// Closes and submits one execution as a single native queue batch before presentation and its terminal signal.
	pub(crate) fn execute_command_buffers(
		&mut self,
		queue_handle: QueueHandle,
		command_buffer_handles: &[CommandBufferHandle],
	) -> SmallVec<[TextureCopyHandle; 4]> {
		// Validate the entire execution before closing any list so a rejected batch leaves every recording recoverable.
		// Recording already tied each command buffer to this queue and frame sequence.
		for &handle in command_buffer_handles {
			assert_eq!(
				self.command_buffers[handle.index() as usize].lifecycle,
				CommandBufferLifecycle::Scheduled,
				"DX12 command buffer is not scheduled. The most likely cause is that the recording was abandoned or submitted more than once."
			);
		}

		let mut native_lists = SmallVec::<[Option<ID3D12CommandList>; 4]>::new();
		let mut readback_candidates = SmallVec::<[TextureCopyHandle; 4]>::new();
		let mut submitted_readbacks = SmallVec::<[TextureCopyHandle; 4]>::new();
		for &handle in command_buffer_handles {
			let command_buffer_index = handle.index() as usize;
			let command_list = self.command_buffers[command_buffer_index].command_list.clone();
			if self.command_buffers[command_buffer_index].is_open {
				if unsafe { command_list.Close() }.is_err() {
					// A list whose Close call fails can never be reset. Keep its native references and block later submissions.
					self.command_buffers[command_buffer_index].lifecycle = CommandBufferLifecycle::Poisoned;
					self.poisoned_command_buffers = true;
					self.drain_debug_messages();
					panic!(
						"Failed to close a DX12 command list. The most likely cause is that command list recording failed or the command list was already closed."
					);
				}
				self.command_buffers[command_buffer_index].is_open = false;
			}
			// Closing a list leaves its recorded-work flag unchanged.
			if self.command_buffers[command_buffer_index].recorded_work {
				native_lists.push(Some(command_list.cast::<ID3D12CommandList>().expect(
					"Failed to cast a DX12 graphics command list for execution. The most likely cause is an incompatible command list object.",
				)));
				readback_candidates.extend_from_slice(&self.command_buffers[command_buffer_index].recorded_readbacks);
			} else {
				debug_assert!(self.command_buffers[command_buffer_index].recorded_readbacks.is_empty());
			}
		}

		if !native_lists.is_empty() {
			let queue = &self.queues[queue_handle.index() as usize];
			// SAFETY: All command-list interfaces stay alive through this synchronous queue call.
			unsafe { queue.queue.ExecuteCommandLists(&native_lists) };
			// The debug layer queues what it found while recording and executing these lists. Report it now, as
			// Vulkan's messenger and Metal's validation do, instead of only when a caller asks for errors.
			self.drain_debug_messages();
			// Until a terminal signal succeeds, keep submitted resources permanently retained if unwinding interrupts finalization.
			for &handle in command_buffer_handles {
				self.command_buffers[handle.index() as usize].lifecycle = CommandBufferLifecycle::Poisoned;
			}
			self.poisoned_command_buffers = true;
			for handle in readback_candidates {
				// DX12 tracks readback completion through `completion`, so the shared state carries no synchronizer.
				if self.texture_readbacks.mark_submitted(handle, None) {
					submitted_readbacks.push(handle);
				}
			}
		}

		for &handle in command_buffer_handles {
			self.command_buffers[handle.index() as usize].recorded_readbacks.clear();
			self.commit_command_buffer_resource_states(handle);
		}
		submitted_readbacks
	}

	/// Appends the execution's one terminal queue signal after presentation and publishes its exact completion value.
	pub(crate) fn complete_command_buffer_execution(
		&mut self,
		queue_handle: QueueHandle,
		command_buffer_handles: &[CommandBufferHandle],
		synchronizer_handle: SynchronizerHandle,
		sequence_index: u8,
		submitted_readbacks: SmallVec<[TextureCopyHandle; 4]>,
	) {
		let completion = match self.signal_synchronizer_for_sequence(queue_handle, synchronizer_handle, sequence_index) {
			Some(Ok(completion)) => completion,
			Some(Err(_)) => panic!(
				"Failed to signal a DX12 fence. The most likely cause is that the queue or fence was invalid or the device was removed."
			),
			None => panic!(
				"Invalid DX12 synchronizer sequence. The most likely cause is that the synchronizer was not created for the active frame count."
			),
		};
		for &handle in command_buffer_handles {
			let command_buffer = &mut self.command_buffers[handle.index() as usize];
			command_buffer.last_submission = Some((synchronizer_handle, sequence_index));
			command_buffer.lifecycle = CommandBufferLifecycle::Submitted;
			self.submit_recorded_builds(handle, completion);
		}
		self.poisoned_command_buffers = false;
		for handle in submitted_readbacks {
			if let Some(readback) = self.texture_readbacks.get_mut(handle) {
				readback.completion = Some(completion);
			}
		}
	}

	/// Records terminal swapchain transitions before later command buffers derive their opening layouts.
	pub(crate) fn finish_command_buffer_recording(&mut self, command_buffer_handle: CommandBufferHandle) {
		assert_eq!(
			self.command_buffers[command_buffer_handle.index() as usize].lifecycle,
			CommandBufferLifecycle::Recording,
			"DX12 command buffer is not recording. The most likely cause is that the recording was finished more than once."
		);
		let command_list = self.command_list(command_buffer_handle);
		self.transition_present_resources(command_buffer_handle, &command_list);
		self.finish_command_buffer_state_transaction(command_buffer_handle);
		self.command_buffers[command_buffer_handle.index() as usize].lifecycle = CommandBufferLifecycle::Scheduled;
	}

	pub(crate) fn record_present_preparation(
		&mut self,
		command_buffer_handle: CommandBufferHandle,
		present_keys: &[PresentKey],
	) {
		let command_list = self.command_list(command_buffer_handle);

		let mut copies = SmallVec::<[(ImageHandle, ID3D12Resource, ID3D12Resource, TextureBarrierState); 2]>::new();
		let mut copy_barriers = EnhancedBarrierBatch::default();
		for present_key in present_keys {
			let Some((source_image, proxy_uses, shown_state)) = self
				.swapchains
				.get(present_key.swapchain.index() as usize)
				.and_then(|swapchain| {
					swapchain
						.image
						.map(|image| (image, swapchain.proxy_uses, swapchain.shown_state()))
				})
			else {
				continue;
			};
			if !proxy_uses.intersects(Uses::Storage) {
				continue;
			}
			let Some(source_resource) = self.ensure_image_resource_for_sequence(source_image.0, present_key.sequence_index)
			else {
				continue;
			};
			let Some(destination_resource) =
				self.swapchain_backbuffer_resource(present_key.swapchain, present_key.sequence_index)
			else {
				continue;
			};

			self.transition_tracked_image_into(
				source_image.0,
				&source_resource,
				TextureBarrierState::COPY_SOURCE,
				true,
				&mut copy_barriers,
			);
			self.transition_swapchain_texture_into(
				&destination_resource,
				TextureBarrierState::COPY_DESTINATION,
				&mut copy_barriers,
			);
			copies.push((source_image, source_resource, destination_resource, shown_state));
		}
		if copies.is_empty() {
			return;
		}

		// Transition every proxy first, issue the copies, then return them in one terminal batch.
		copy_barriers.submit(&command_list);
		for (_, source_resource, destination_resource, _) in &copies {
			unsafe {
				command_list.CopyResource(destination_resource, source_resource);
			}
		}
		let mut present_barriers = EnhancedBarrierBatch::default();
		for (_, _, destination_resource, shown_state) in &copies {
			self.transition_swapchain_texture_into(destination_resource, *shown_state, &mut present_barriers);
		}
		present_barriers.submit(&command_list);
		self.mark_command_buffer_work(command_buffer_handle);
	}

	/// Transitions every backbuffer used by one recording into the state its swapchain leaves it in, PRESENT for a
	/// window, through one native barrier batch.
	pub(crate) fn transition_present_resources(
		&mut self,
		command_buffer_handle: CommandBufferHandle,
		command_list: &ID3D12GraphicsCommandList7,
	) {
		let command_buffer_index = command_buffer_handle.index() as usize;
		let mut resources = std::mem::take(&mut self.command_buffers[command_buffer_index].present_resources);
		let mut barriers = EnhancedBarrierBatch::default();
		let mut transition_count = 0;
		for (resource, shown_state) in resources.drain(..) {
			transition_count += usize::from(self.transition_swapchain_texture_into(&resource, shown_state, &mut barriers));
		}
		self.command_buffers[command_buffer_index].present_resources = resources;
		if transition_count != 0 {
			barriers.submit(command_list);
			self.mark_command_buffer_work(command_buffer_handle);
		}
	}

	/// Signals the fence that tracks `sequence_index` of a logical synchronizer on one queue, and returns the fence with
	/// its new value, or `None` when the sequence, queue, or fence is missing.
	pub(crate) fn signal_synchronizer_for_sequence(
		&mut self,
		queue_handle: QueueHandle,
		synchronizer_handle: SynchronizerHandle,
		sequence_index: u8,
	) -> Option<windows::core::Result<(crate::resources::synchronizer::SynchronizerHandle, u64)>> {
		let synchronizer_handle = self.synchronizer_for_sequence(synchronizer_handle, sequence_index)?;
		let queue = self.queues.get(queue_handle.index() as usize)?.queue.clone();
		let synchronizer = self.synchronizers.get(synchronizer_handle.index() as usize)?;
		let fence = synchronizer.fence.clone();
		let current_value = synchronizer.value;
		let last_signal_queue = synchronizer.last_signal_queue;
		let next_value = synchronizer.value.checked_add(1).expect(
			"DX12 fence value overflowed. The most likely cause is that the synchronizer was signaled more than u64::MAX times.",
		);
		if last_signal_queue.is_some_and(|previous| previous != queue_handle) {
			// Serialize a fence handoff before another queue advances the same progress timeline.
			if let Err(error) = unsafe { queue.Wait(&fence, current_value) } {
				return Some(Err(error));
			}
		}
		if let Err(error) = unsafe { queue.Signal(&fence, next_value) } {
			return Some(Err(error));
		}
		self.synchronizers[synchronizer_handle.index() as usize].value = next_value;
		self.synchronizers[synchronizer_handle.index() as usize].last_signal_queue = Some(queue_handle);
		Some(Ok((synchronizer_handle, next_value)))
	}

	/// Inserts GPU-side waits for every concrete fence in one logical synchronizer chain.
	pub(crate) fn queue_wait_for_synchronizer(&self, queue_handle: QueueHandle, synchronizer_handle: SynchronizerHandle) {
		let queue = self
			.queues
			.get(queue_handle.index() as usize)
			.expect("Invalid DX12 queue handle. The most likely cause is that the handle came from another device.");
		for handle in self.synchronizer_handles(synchronizer_handle) {
			let synchronizer = self
				.synchronizers
				.get(handle.index() as usize)
				.expect("Invalid DX12 synchronizer handle. The most likely cause is that the handle came from another device.");
			unsafe { queue.queue.Wait(&synchronizer.fence, synchronizer.value) }.expect(
				"Failed to queue a DX12 fence wait. The most likely cause is that the queue or fence was invalid or the device was removed.",
			);
		}
	}
}

impl Context {
	/// Resizes a swapchain and its proxy textures while every native queue is idle.
	pub(crate) fn swapchain_extent(&mut self, swapchain_handle: SwapchainHandle, sequence_index: u8) -> Extent {
		let Some(swapchain) = self.swapchains.get(swapchain_handle.index() as usize) else {
			return Extent::rectangle(0, 0);
		};
		// An XR view keeps the extent the runtime recommended.
		let Native::Window { handles, .. } = &swapchain.native else {
			return swapchain.extent;
		};
		let extent = Self::query_window_extent(handles, swapchain.extent);
		let image_count = swapchain_image_count(self.frames, swapchain.desired_image_count);
		if (extent != swapchain.extent || image_count != swapchain.image_count) && extent.width() > 0 && extent.height() > 0 {
			self.idle_for_topology_change("resizing a swapchain");
			let swapchain = &mut self.swapchains[swapchain_handle.index() as usize];
			let retired_backbuffers = swapchain
				.backbuffers
				.iter()
				.flatten()
				.map(Self::native_resource_key)
				.collect::<SmallVec<[usize; 8]>>();
			let proxy = swapchain.image;
			swapchain.resize_buffers(image_count, extent);
			self.forget_native_resources(&retired_backbuffers);
			if let Some(proxy) = proxy {
				self.resize_image_internal(proxy, extent, None, sequence_index);
				// Finish replacing all proxy copies before any descriptor can bind them again.
				self.process_all_tasks_after_idle();
				// Swapchain bindings name the swapchain rather than the proxy image handle.
				self.invalidate_descriptor_reference(DescriptorReferenceKey::Swapchain(swapchain_handle));
			}
		}
		extent
	}

	pub(crate) fn next_swapchain_image_index(&mut self, swapchain_handle: SwapchainHandle) -> u8 {
		let Some(swapchain) = self.swapchains.get_mut(swapchain_handle.index() as usize) else {
			return 0;
		};

		let Native::Window { swapchain: dxgi_swapchain, .. } = &swapchain.native else {
			unreachable!("XR views take the image index the runtime hands out");
		};
		let index = unsafe { dxgi_swapchain.GetCurrentBackBufferIndex() } as u8;
		let image_count = swapchain.image_count.max(1);
		swapchain.next_image_index = (index + 1) % image_count;
		index
	}

	pub(crate) fn present_swapchain(&mut self, present_key: PresentKey) {
		let swapchain_index = present_key.swapchain.index() as usize;
		if swapchain_index >= self.swapchains.len() {
			return;
		}
		let dxgi_swapchain = match &self.swapchains[swapchain_index].native {
			Native::Window { swapchain, .. } => swapchain.clone(),
			&Native::XrView(view) => return self.release_xr_view(swapchain_index, view),
		};
		let current_image_index = unsafe { dxgi_swapchain.GetCurrentBackBufferIndex() } as u8;
		assert_eq!(
			current_image_index, present_key.image_index,
			"DX12 swapchain image changed before presentation. The most likely cause is that an acquired image was presented or advanced outside its owning execution."
		);
		// Present queues native work outside command lists. Keep it poisoned until the execution appends its terminal signal.
		self.untracked_present_work = true;
		let swapchain = &mut self.swapchains[swapchain_index];

		// Acquisition chose the sync interval. A present that does not wait for a refresh tears when the swapchain
		// allows it; otherwise the compositor shows the newest frame on the next refresh.
		let flags = if swapchain.sync_interval == 0 && swapchain.allows_tearing {
			DXGI_PRESENT_ALLOW_TEARING
		} else {
			DXGI_PRESENT(0)
		};

		let result = unsafe { dxgi_swapchain.Present(swapchain.sync_interval, flags) };
		if result.is_err() {
			let report = device_removed_report(&self.device);
			self.log_dx12_error(format!("Failed to present DX12 swapchain. HRESULT: {result:?}. {report}"));
			panic!(
				"Failed to present the DXGI swapchain. The most likely cause is that the device was removed or the swapchain became invalid."
			);
		}
		// One swapchain can have only one outstanding acquisition, so a successful Present consumes its full ownership state.
		swapchain.acquired_sequences = [false; 8];
	}
}
