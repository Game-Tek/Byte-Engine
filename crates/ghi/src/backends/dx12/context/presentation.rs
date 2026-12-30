//! DX12 device operations for presentation.

use windows::Win32::Foundation::WAIT_OBJECT_0;
use windows::Win32::System::Threading::WaitForSingleObjectEx;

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

impl Device {
	/// Creates a factory that compiles shaders and pipelines for this context on another thread. See
	/// [`crate::backends::dx12::factory::Factory`].
	pub fn create_factory(&mut self) -> Option<crate::backends::dx12::factory::Factory> {
		Some(crate::backends::dx12::factory::Factory {
			context: Device::from_native_parts(
				self.device.clone(),
				self.device_configuration.clone(),
				self.dxc_compiler.clone(),
				self.format_support.clone(),
				self.resource_heap_tier,
				self.settings,
				self.info_queue.clone(),
				self.debug_log_function,
				Vec::new(),
				FACTORY_RESOURCE_HEAP_CAPACITY,
			),
		})
	}

	/// Returns one logical proxy whose dynamic storage resolves to the active frame sequence.
	pub fn get_swapchain_image(&mut self, swapchain_handle: SwapchainHandle, uses: Uses) -> (ImageHandle, Formats) {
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

	pub fn start_frame<'a>(&'a mut self, index: u64, synchronizer_handle: SynchronizerHandle) -> super::super::Frame<'a> {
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
			let report = super::device_removed_report(device);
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
