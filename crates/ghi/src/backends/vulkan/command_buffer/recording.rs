use super::*;

impl CommandBufferRecording<'_> {
	/// Begins recording, then records the implicit work the caller drained from the context, with
	/// [`Context::take_implicit_work`] or none.
	pub(crate) fn new(
		device: &'_ mut Context,
		command_buffer: graphics_hardware_interface::CommandBufferHandle,
		frame_key: Option<FrameKey>,
		work: ImplicitWork,
	) -> CommandBufferRecording<'_> {
		let mut storage = std::mem::take(&mut device.planning_storage);
		storage.consumptions.clear();
		storage.planned.clear();
		storage.undo_states.clear();
		storage.undo_buffer_states.clear();
		let mut recording = CommandBufferRecording {
			pipeline_bind_point: vk::PipelineBindPoint::GRAPHICS,
			command_buffer,
			frame_key,
			sequence_index: frame_key.map_or(0, |frame_key| frame_key.sequence_index),
			undo_states: storage.undo_states,
			undo_buffer_states: storage.undo_buffer_states,

			bound_pipeline: None,
			bound_descriptor_set_handles: SmallVec::new(),
			bound_descriptor_sets_bind_point: vk::PipelineBindPoint::GRAPHICS,
			pipeline_sets: SmallVec::new(),
			descriptor_bindings_dirty: false,
			descriptor_resources_initialized: false,
			descriptor_heaps_bound: false,
			unordered_group: None,
			render_pass: None,
			active_rendering: false,
			active_render_extent: Extent::rectangle(0, 0),
			texture_readbacks: SmallVec::new(),
			readbacks_finalized: false,
			builds: None,
			consumptions: storage.consumptions,
			planned_transitions: storage.planned,

			device,
		};

		let command_buffer = recording.get_command_buffer();
		let begin_info = vk::CommandBufferBeginInfo::default().flags(vk::CommandBufferUsageFlags::ONE_TIME_SUBMIT);
		unsafe {
			(recording.device)
				.reset_command_pool(command_buffer.command_pool, vk::CommandPoolResetFlags::empty())
				.expect("No command pool reset");
			(recording.device)
				.begin_command_buffer(command_buffer.command_buffer, &begin_info)
				.expect("No command buffer begin");
		}
		recording.clear_internal_buffers(&work.buffer_clears);
		recording.record_compactions(work.compactions);
		recording
	}

	/// Ends the recording and commits the resource states it planned to the context, so a later recording of the same
	/// execution starts from them. Returns the command buffer and its readbacks for submission.
	pub(crate) fn into_submission(
		mut self,
		presentation_keys: &[graphics_hardware_interface::PresentKey],
	) -> (
		graphics_hardware_interface::CommandBufferHandle,
		SmallVec<[graphics_hardware_interface::TextureCopyHandle; 4]>,
	) {
		self.handle_swapchain_proxies(presentation_keys);
		let frame_key = self.frame_key.expect(
			"Vulkan frame recording has no frame key. The most likely cause is a backend bug that submitted a workload as a frame's recording. Submit workloads with submit_workload.",
		);
		// The frame's fence covers every submission of the frame, so its builds complete with the frame.
		self.finish(crate::backends::vulkan::Completion::Frame(frame_key.frame_index));
		(self.command_buffer, std::mem::take(&mut self.texture_readbacks))
	}

	/// Ends the recording, settles its acceleration structure work to complete with `completion`, and commits the
	/// resource states it planned to the context, so a later recording starts from them.
	pub(super) fn finish(&mut self, completion: crate::backends::vulkan::Completion) {
		self.consume_last_resources();
		unsafe { self.device.end_command_buffer(self.get_command_buffer().command_buffer) }
			.expect("Failed to end a Vulkan command buffer. The most likely cause is that the device ran out of memory.");
		self.readbacks_finalized = true;
		if let Some(builds) = self.builds.take() {
			self.device.submit_recorded_builds(builds, completion);
		}
		// The recording will be submitted, so the in-place state updates stop being speculative.
		self.undo_states.clear();
		self.undo_buffer_states.clear();
	}

	/// Updates one resource's whole-resource transition state in place and logs its prior entry for drop rollback.
	pub(super) fn set_state(&mut self, handle: Handles, state: TransitionState) {
		let previous = self.device.states.insert(handle, state);
		self.undo_states.push((handle, previous));
	}

	/// Updates one buffer's ranged transition states in place and logs its prior entry for drop rollback.
	pub(super) fn set_buffer_states(&mut self, handle: Handles, states: BufferTransitionStates) {
		let previous = self.device.buffer_states.insert(handle, states);
		self.undo_buffer_states.push((handle, previous));
	}

	pub(super) fn get_buffer(&self, buffer_handle: BufferHandle) -> &Buffer {
		self.device.buffers.resource(buffer_handle)
	}

	pub(super) fn get_image(&self, image_handle: ImageHandle) -> &Image {
		&self.device.images[image_handle.index() as usize]
	}

	pub(crate) fn get_swapchain(&self, swapchain_handle: graphics_hardware_interface::SwapchainHandle) -> &Swapchain {
		&self.device.swapchains[swapchain_handle.index() as usize]
	}

	pub(crate) fn get_command_buffer(&self) -> &CommandBufferInternal {
		&self.device.command_buffers[self.command_buffer.index() as usize].frames[self.sequence_index as usize]
	}

	/// Returns the copy of each descriptor set this recording binds: its frame's, or the one recordings outside frames
	/// share.
	fn copy_key(&self) -> crate::backends::vulkan::descriptor_set::CopyKey {
		match self.frame_key {
			Some(frame_key) => crate::backends::vulkan::descriptor_set::CopyKey::Frame {
				sequence: frame_key.sequence_index,
				frame: frame_key.frame_index,
			},
			None => crate::backends::vulkan::descriptor_set::CopyKey::Recording,
		}
	}

	/// Binds the context's descriptor heaps once for this command buffer.
	fn bind_descriptor_heaps_once(&mut self) {
		if self.descriptor_heaps_bound {
			return;
		}

		let command_buffer = self.get_command_buffer().command_buffer;
		let heaps = self.device.descriptor_heaps.as_ref().expect(
			"Missing Vulkan descriptor heaps. The most likely cause is that a pipeline with descriptor sets was bound before any set was created. Create the sets a pipeline reads before recording work with it.",
		);
		unsafe {
			self.device
				.descriptor_heap
				.cmd_bind_resource_heap(command_buffer, &heaps.resource.bind_info());
			self.device
				.descriptor_heap
				.cmd_bind_sampler_heap(command_buffer, &heaps.sampler.bind_info());
		}
		self.descriptor_heaps_bound = true;
	}

	/// Finds each set the bound pipeline reads among the bound sets, by layout, readies the copy of it this frame
	/// sequence reads, and pushes the sets' base indices, once after the pipeline or the bound sets change.
	///
	/// # Panics
	///
	/// Panics when the recording belongs to no frame, or when no set is bound for a set whose resources the pipeline
	/// uses.
	fn ensure_descriptor_bindings(&mut self) {
		if !self.descriptor_bindings_dirty {
			return;
		}
		self.descriptor_bindings_dirty = false;
		self.pipeline_sets.clear();
		let pipeline = self.bound_pipeline.expect(
			"No Vulkan pipeline is bound. The most likely cause is that a draw or dispatch was recorded before binding a pipeline.",
		);
		let set_count = self.device.pipelines[pipeline.index() as usize].layout.sets.len();
		if set_count == 0 {
			return;
		}
		let key = self.copy_key();

		// Each pipeline set takes two words: its resource heap base index, then its sampler heap base index. Shaders
		// declare the whole reserved range, so every byte before the push constants is pushed, unused sets as zero.
		let mut bases = [0u32; crate::backends::vulkan::PUSH_CONSTANT_OFFSET as usize / 4];
		for position in 0..set_count {
			let pipeline_set = &self.device.pipelines[pipeline.index() as usize].layout.sets[position];
			let bound = crate::resources::shader::find_unique_bound_set(
				&pipeline_set.layout,
				&self.bound_descriptor_set_handles,
				|set| self.device.descriptor_sets[set.index() as usize].layout.identity(),
			);
			match bound {
				Some(set) => {
					let [resource, sampler] = self.device.bind_descriptor_set(pipeline, position, set, key);
					bases[2 * position] = resource;
					bases[2 * position + 1] = sampler;
				}
				None => assert!(
					!pipeline_set.used(),
					"No Vulkan descriptor set is bound for layout `{}`, which the bound pipeline reads as its set {position}. The most likely cause is that bind_descriptor_sets left out a set the pipeline's shaders declare. Bind a set created from that layout.",
					pipeline_set.layout.name(),
				),
			}
			self.pipeline_sets.push(bound);
		}

		self.bind_descriptor_heaps_once();
		let push_info = vk::PushDataInfoEXT::default()
			.offset(0)
			.data(vk::HostAddressRangeConstEXT::default().address(bytemuck::cast_slice(&bases)));
		// SAFETY: The push data range lies before the pipeline's push constants, which every device's push data holds.
		unsafe {
			self.device
				.descriptor_heap
				.cmd_push_data(self.get_command_buffer().command_buffer, &push_info);
		}
	}

	#[must_use]
	pub(super) fn consume_resources_current(
		&mut self,
		additional_transitions: impl IntoIterator<Item = Consumption>,
	) -> PlannedTransitions {
		let mut consumptions = std::mem::take(&mut self.consumptions);
		let include_read_only = !self.descriptor_resources_initialized;
		self.ensure_descriptor_bindings();
		if let Some(pipeline) = self.bound_pipeline {
			let layout = &self.device.pipelines[pipeline.index() as usize].layout;
			for (pipeline_set, set) in layout.sets.iter().zip(&self.pipeline_sets) {
				let Some(set) = set else {
					continue;
				};
				let set = &self.device.descriptor_sets[set.index() as usize];
				for consumption in &set.copies[self.copy_key().index()].consumptions {
					// The pipeline consumes a resource with the stages that read the layout resources naming it.
					let (mut stages, mut access) = (crate::Stages::empty(), crate::AccessPolicies::empty());
					let mut resources = consumption.resources;
					while resources != 0 {
						let index = resources.trailing_zeros() as usize;
						resources &= resources - 1;
						if !pipeline_set.stages[index].is_empty() {
							stages |= pipeline_set.stages[index];
							access |= set.layout.resources()[index].access();
						}
					}
					if stages.is_empty() {
						continue;
					}
					let writes = access.intersects(crate::AccessPolicies::WRITE);
					if !include_read_only && !writes {
						continue;
					}
					consumptions.push(Consumption {
						handle: consumption.handle,
						stages,
						access,
						layout: consumption.layout,
					});
				}
			}
		}
		// The draw that begins a render pass is the last point where barriers may run until the pass ends, and later
		// draws may bind pipelines that read what this one does not. So it also readies every other resource of the
		// bound sets, for any graphics stage, and the pass's unordered group spares later draws those barriers.
		if !self.active_rendering
			&& self.render_pass.is_some()
			&& self.bound_descriptor_sets_bind_point == vk::PipelineBindPoint::GRAPHICS
		{
			let stages = if self.device.settings.mesh_shading {
				crate::Stages::VERTEX | crate::Stages::TASK | crate::Stages::MESH | crate::Stages::FRAGMENT
			} else {
				crate::Stages::VERTEX | crate::Stages::FRAGMENT
			};
			for set in &self.bound_descriptor_set_handles {
				let set = &self.device.descriptor_sets[set.index() as usize];
				for consumption in &set.copies[self.copy_key().index()].consumptions {
					// The dedupe scans the consumptions planned so far. A set holds at most MAX_LAYOUT_RESOURCES
					// resources, so the list stays in the tens, and this fan-out runs only on the first draw of a
					// render pass.
					if consumptions.iter().any(|planned| planned.handle == consumption.handle) {
						continue;
					}
					let mut access = crate::AccessPolicies::empty();
					let mut resources = consumption.resources;
					while resources != 0 {
						access |= set.layout.resources()[resources.trailing_zeros() as usize].access();
						resources &= resources - 1;
					}
					consumptions.push(Consumption {
						handle: consumption.handle,
						stages,
						access,
						layout: consumption.layout,
					});
				}
			}
		}
		self.descriptor_resources_initialized = true;
		consumptions.extend(additional_transitions);
		if let Some(group) = &mut self.unordered_group {
			// A resource's first consumption in the group was planned against the state from before the group, and
			// that state stands for the whole group, so its later consumptions in the group record nothing.
			consumptions.retain(|consumption| !group.contains(&consumption.handle));
			group.extend(consumptions.iter().map(|consumption| consumption.handle));
		}
		// An empty batch records no barrier and changes no state, which is the common case for draws after the first.
		// It still returns the recycled buffers, so applying it hands them back.
		let transition_scratch = std::mem::take(&mut self.planned_transitions);
		let planned = if consumptions.is_empty() {
			transition_scratch
		} else {
			self.consume_resources(transition_scratch, consumptions.drain(..))
		};
		self.consumptions = consumptions;
		planned
	}

	/// Gives an image-group member new contents. Returns `false` when `image` belongs to no group.
	///
	/// The member's next barrier starts from an undefined layout and waits for every earlier access to the members
	/// whose memory it reuses, since those accesses touched the same bytes.
	pub(super) fn initialize_group_member(&mut self, image: graphics_hardware_interface::BaseImageHandle) -> bool {
		let Some(overwritten) = self.device.image_groups.initialize(image) else {
			return false;
		};
		let handle = Handles::Image(self.get_internal_base_image_handle(image));
		let mut state = self.device.states.get(&handle).copied().unwrap_or(TransitionState::new(
			vk::PipelineStageFlags2::empty(),
			vk::AccessFlags2::empty(),
			vk::ImageLayout::UNDEFINED,
		));
		for other in overwritten {
			let other = Handles::Image(self.get_internal_base_image_handle(other));
			if let Some(other) = self.device.states.get(&other) {
				state.stage |= other.stage | other.last_write_stage;
				state.access |= other.access | other.last_write_access;
				state.last_write_stage |= other.last_write_stage;
				state.last_write_access |= other.last_write_access;
			}
		}
		state.layout = vk::ImageLayout::UNDEFINED;
		self.set_state(handle, state);
		true
	}

	/// Records the barriers `consumptions` need and keeps the states they leave. Use it for consumptions that don't
	/// borrow the recording; the others plan with [`Self::consume_resources`] and apply the result.
	pub(super) fn transition(&mut self, consumptions: impl IntoIterator<Item = Consumption>) {
		let scratch = std::mem::take(&mut self.planned_transitions);
		self.consume_resources(scratch, consumptions).apply(self);
	}

	/// Like [`Self::transition`], with consumptions in Vulkan terms.
	pub(super) fn vulkan_transition(&mut self, consumptions: impl IntoIterator<Item = VulkanConsumption>) {
		let scratch = std::mem::take(&mut self.planned_transitions);
		self.vulkan_consume_resources(scratch, consumptions).apply(self);
	}

	/// Plans the barriers `consumptions` need and records them, returning the states they leave behind.
	///
	/// `scratch` is the recording's emptied [`PlannedTransitions`], which the caller takes from it so planning can
	/// borrow the recording immutably; applying the result hands it back.
	#[must_use]
	pub(super) fn consume_resources(
		&self,
		scratch: PlannedTransitions,
		consumptions: impl IntoIterator<Item = Consumption>,
	) -> PlannedTransitions {
		self.vulkan_consume_resources(
			scratch,
			consumptions
				.into_iter()
				.map(|consumption| self.to_vulkan_consumption(consumption)),
		)
	}

	/// Translates `consumption` into Vulkan stages, accesses, and layout, checking that an image it reads holds
	/// contents.
	pub(super) fn to_vulkan_consumption(&self, consumption: Consumption) -> VulkanConsumption {
		let format = match consumption.handle {
			// A consumption without access only orders earlier writes, such as the barrier that ends a recording, and
			// reads no contents. A group member another member reused since then is no longer live, and need not be.
			Handles::Image(image_handle) if consumption.access.is_empty() => Some(self.get_image(image_handle).format_),
			Handles::Image(image_handle) => {
				self.device.image_groups.assert_initialized(
					graphics_hardware_interface::BaseImageHandle::from_index(image_handle.index()),
					|| {
						self.device.get_object_debug_name(
							graphics_hardware_interface::ImageHandle(graphics_hardware_interface::BaseImageHandle::from_index(
								image_handle.index(),
							))
							.into(),
						)
					},
				);
				Some(self.get_image(image_handle).format_)
			}
			_ => None,
		};

		VulkanConsumption {
			handle: consumption.handle,
			stages: to_pipeline_stage_flags(consumption.stages, Some(consumption.layout), format),
			access: if matches!(consumption.handle, Handles::AccelerationStructure(_)) {
				acceleration_structure_access(consumption.access)
			} else {
				to_access_flags(consumption.access, consumption.stages, consumption.layout, format)
			},
			layout: format.map_or(vk::ImageLayout::UNDEFINED, |format| {
				texture_format_and_resource_use_to_image_layout(format, consumption.layout, Some(consumption.access))
			}),
			range: None,
		}
	}

	/// Flags the passed resources as consumed and records the barriers they need.
	/// Consumptions are specified directly in Vulkan terms.
	///
	/// `scratch` is the recording's emptied [`PlannedTransitions`], taken from it as for [`Self::consume_resources`].
	#[must_use]
	pub(super) fn vulkan_consume_resources(
		&self,
		scratch: PlannedTransitions,
		consumptions: impl IntoIterator<Item = VulkanConsumption>,
	) -> PlannedTransitions {
		let mut planned = Self::plan_vulkan_resource_transitions(
			&self.device.states,
			&self.device.buffer_states,
			consumptions,
			scratch,
			|handle| {
				let image = self.get_image(handle);
				Some((image.image, image.format))
			},
			|handle| Some(self.get_buffer(handle).buffer),
		);

		let has_barriers =
			!planned.image_barriers.is_empty() || !planned.buffer_barriers.is_empty() || planned.memory_barrier.is_some();

		assert!(
			!self.active_rendering || !has_barriers,
			"Vulkan resource transition was requested inside active rendering. The most likely cause is that a resource changed after the first draw; end the render pass before recording work that needs a barrier.",
		);

		planned.updates.acquire_waits = self.chain_acquired_swapchain_images(&mut planned.image_barriers);

		// Skip submitting barriers if there are none (cheaper and leads to cleaner traces in GPU debugging).
		if has_barriers {
			let dependency_info = vk::DependencyInfo::default()
				.image_memory_barriers(&planned.image_barriers)
				.buffer_memory_barriers(&planned.buffer_barriers)
				.memory_barriers(planned.memory_barrier.as_slice())
				.dependency_flags(vk::DependencyFlags::BY_REGION);
			unsafe {
				self.device
					.cmd_pipeline_barrier2(self.get_command_buffer().command_buffer, &dependency_info)
			};
		}

		planned
	}

	/// Chains the first barrier on each freshly acquired swapchain image to the acquire semaphore wait.
	///
	/// The submission waits on the acquire semaphore at the returned first-use stages. A barrier's source scope must
	/// include the wait's stage for its layout transition to follow the presentation engine's release of the image.
	fn chain_acquired_swapchain_images(
		&self,
		image_barriers: &mut [vk::ImageMemoryBarrier2],
	) -> SmallVec<[(usize, vk::PipelineStageFlags2); 2]> {
		if self.frame_key.is_none() || image_barriers.is_empty() {
			return SmallVec::new();
		}

		let sequence_index = self.sequence_index as usize;
		self.device
			.swapchains
			.indexed()
			.filter_map(|(swapchain_index, swapchain)| {
				let native_image = swapchain.native_images[swapchain.acquired_image_indices[sequence_index] as usize];
				let first_use_stage = Self::chain_barriers_to_acquire(image_barriers, self.get_image(native_image).image);
				(!first_use_stage.is_empty()).then_some((swapchain_index, first_use_stage))
			})
			.collect()
	}

	/// Sources each barrier on a freshly acquired image from its own destination stage and returns those stages.
	///
	/// Acquisition resets the image to an empty source state, so only its first barrier in a frame matches.
	pub(super) fn chain_barriers_to_acquire(
		image_barriers: &mut [vk::ImageMemoryBarrier2],
		acquired_image: vk::Image,
	) -> vk::PipelineStageFlags2 {
		let mut first_use_stage = vk::PipelineStageFlags2::NONE;
		for barrier in image_barriers
			.iter_mut()
			.filter(|barrier| barrier.image == acquired_image && barrier.src_stage_mask.is_empty())
		{
			barrier.src_stage_mask = barrier.dst_stage_mask;
			first_use_stage |= barrier.dst_stage_mask;
		}
		first_use_stage
	}

	/// Folds repeated whole-resource consumptions of one handle and layout into a single consumption, reusing `merged`
	/// and `indices` across batches.
	///
	/// Every consumption in a batch is planned against the state from before the batch. Planning a repeat separately,
	/// such as one per uploaded mip, would emit a second barrier whose old layout the first barrier already replaced.
	fn merge_repeated_consumptions(
		consumptions: impl IntoIterator<Item = VulkanConsumption>,
		merged: &mut Vec<VulkanConsumption>,
		indices: &mut HashMap<(Handles, vk::ImageLayout), usize>,
	) {
		const LINEAR_SEARCH_LIMIT: usize = 16;
		merged.clear();
		indices.clear();
		let consumptions = consumptions.into_iter();
		let expected = consumptions.size_hint().0;
		merged.reserve(expected);
		// Small batches search `merged` directly; larger ones index into the reused map.
		let mut use_index = expected > LINEAR_SEARCH_LIMIT;
		if use_index {
			indices.reserve(expected);
		}

		for consumption in consumptions {
			if consumption.range.is_some() {
				merged.push(consumption);
				continue;
			}

			let key = (consumption.handle, consumption.layout);
			if !use_index && merged.len() >= LINEAR_SEARCH_LIMIT {
				indices.reserve(merged.len() + 1);
				indices.extend(
					merged
						.iter()
						.enumerate()
						.filter(|(_, entry)| entry.range.is_none())
						.map(|(index, entry)| ((entry.handle, entry.layout), index)),
				);
				use_index = true;
			}
			let existing = if use_index {
				indices.get(&key).copied()
			} else {
				merged
					.iter()
					.position(|entry| entry.range.is_none() && (entry.handle, entry.layout) == key)
			};
			match existing {
				Some(index) => {
					merged[index].stages |= consumption.stages;
					merged[index].access |= consumption.access;
				}
				None => {
					if use_index {
						indices.insert(key, merged.len());
					}
					merged.push(consumption);
				}
			}
		}
	}

	/// Plans the barriers that `consumptions` need after `states` and `buffer_states`, and the states they leave.
	///
	/// Results go into `planned`, whose emptied buffers the recording passes back in so that planning reuses their
	/// memory.
	pub(super) fn plan_vulkan_resource_transitions(
		states: &HashMap<Handles, TransitionState>,
		buffer_states: &HashMap<Handles, BufferTransitionStates>,
		consumptions: impl IntoIterator<Item = VulkanConsumption>,
		mut planned: PlannedTransitions,
		mut resolve_image: impl FnMut(ImageHandle) -> Option<(vk::Image, vk::Format)>,
		mut resolve_buffer: impl FnMut(BufferHandle) -> Option<vk::Buffer>,
	) -> PlannedTransitions {
		planned.clear();
		Self::merge_repeated_consumptions(consumptions, &mut planned.merged, &mut planned.merge_index);

		for consumption in &planned.merged {
			let handle = consumption.handle;
			let source_state = states.get(&handle).copied();
			let mut transition_state = TransitionState::new(consumption.stages, consumption.access, consumption.layout);
			let mut recorded_state = transition_state;
			let mut read_after_read = false;

			if let Some(source_state) = source_state {
				transition_state = transition_state.inherit_last_write_from(source_state);
				recorded_state = transition_state;

				// Buffers have no layout, and their read-after-read coverage is decided per tracked range below.
				let is_buffer = matches!(handle, Handles::Buffer(_));
				read_after_read =
					source_state.reads_only(transition_state) && (is_buffer || source_state.layout == transition_state.layout);
				if read_after_read {
					recorded_state = source_state.merge_reads(transition_state);
					// Image layout transitions act as writes without write history, so only coverage can skip the barrier.
					if !is_buffer && source_state.covers(transition_state) {
						planned.updates.states.push((handle, recorded_state));
						continue;
					}
				}
			}

			let (src_stage, src_access, src_layout) = match source_state {
				// Earlier readers may not cover the new stages, so order against them and the last write.
				Some(source) if read_after_read => (
					source.stage | source.last_write_stage,
					source.access | source.last_write_access,
					source.layout,
				),
				Some(source) => (source.stage, source.access, source.layout),
				None => (
					vk::PipelineStageFlags2::empty(),
					vk::AccessFlags2::empty(),
					vk::ImageLayout::UNDEFINED,
				),
			};
			let (dst_stage, dst_access) = (transition_state.stage, transition_state.access);
			let buffer_barrier = move |src_stage, src_access, buffer, range: BufferRange| {
				vk::BufferMemoryBarrier2::default()
					.src_stage_mask(src_stage)
					.src_access_mask(src_access)
					.src_queue_family_index(vk::QUEUE_FAMILY_IGNORED)
					.dst_stage_mask(dst_stage)
					.dst_access_mask(dst_access)
					.dst_queue_family_index(vk::QUEUE_FAMILY_IGNORED)
					.buffer(buffer)
					.offset(range.offset)
					.size(range.size)
			};
			let range = consumption.range.unwrap_or(BufferRange::new(0, vk::WHOLE_SIZE));

			match handle {
				Handles::Image(image_handle) => {
					let Some((image, format)) = resolve_image(image_handle).filter(|(image, _)| !image.is_null()) else {
						continue;
					};

					planned.image_barriers.push(
						vk::ImageMemoryBarrier2::default()
							.old_layout(src_layout)
							.src_stage_mask(src_stage)
							.src_access_mask(src_access)
							.src_queue_family_index(vk::QUEUE_FAMILY_IGNORED)
							.new_layout(transition_state.layout)
							.dst_stage_mask(dst_stage)
							.dst_access_mask(dst_access)
							.dst_queue_family_index(vk::QUEUE_FAMILY_IGNORED)
							.image(image)
							.subresource_range(
								vk::ImageSubresourceRange::default()
									.aspect_mask(image_aspect_mask(format))
									.level_count(vk::REMAINING_MIP_LEVELS)
									.layer_count(vk::REMAINING_ARRAY_LAYERS),
							),
					);
				}
				Handles::Buffer(buffer_handle) => {
					let Some(buffer) = resolve_buffer(buffer_handle).filter(|buffer| !buffer.is_null()) else {
						continue;
					};
					let overlapping_states = buffer_states
						.get(&handle)
						.into_iter()
						.flatten()
						.filter(|state| state.range.overlaps(range))
						.copied()
						.collect::<SmallVec<[_; 8]>>();

					// A read carries forward the pending writes of every range it overlaps. Without overlapping ranges it
					// keeps the last write it inherited from the whole-resource state.
					if !TransitionState::access_includes_write(transition_state.access) && !overlapping_states.is_empty() {
						transition_state.last_write_stage = vk::PipelineStageFlags2::empty();
						transition_state.last_write_access = vk::AccessFlags2::empty();
						for overlapping_state in &overlapping_states {
							transition_state.last_write_stage |= overlapping_state.state.last_write_stage;
							transition_state.last_write_access |= overlapping_state.state.last_write_access;
						}
					}

					for overlapping_state in &overlapping_states {
						let existing = overlapping_state.state;
						if existing.reads_only(transition_state)
							&& (existing.covers(transition_state) || !existing.has_write_history())
						{
							continue;
						}

						planned.buffer_barriers.push(buffer_barrier(
							existing.stage | existing.last_write_stage,
							existing.access | existing.last_write_access,
							buffer,
							overlapping_state.range.intersection(range),
						));
					}

					let handle_state_visible = source_state.is_some_and(|source_state| {
						read_after_read && (source_state.covers(transition_state) || !source_state.has_write_history())
					});
					if overlapping_states.is_empty() && consumption.range.is_none() && !handle_state_visible {
						planned
							.buffer_barriers
							.push(buffer_barrier(src_stage, src_access, buffer, range));
					}

					planned
						.updates
						.update_buffer_state(handle, range, transition_state, buffer_states);
					if read_after_read {
						recorded_state.last_write_stage = transition_state.last_write_stage;
						recorded_state.last_write_access = transition_state.last_write_access;
					} else {
						recorded_state = transition_state;
					}
				}
				Handles::AccelerationStructure(_) => {
					let barrier = planned.memory_barrier.get_or_insert_default();
					barrier.src_stage_mask |= src_stage;
					barrier.src_access_mask |= src_access;
					barrier.dst_stage_mask |= dst_stage;
					barrier.dst_access_mask |= dst_access;
				}
			}

			planned.updates.states.push((handle, recorded_state));
		}

		planned
	}

	pub(super) fn get_internal_buffer_handle(&self, handle: graphics_hardware_interface::BaseBufferHandle) -> BufferHandle {
		self.device.buffers.nth_handle(handle, self.sequence_index as _)
	}

	pub(super) fn get_internal_base_image_handle(&self, handle: graphics_hardware_interface::BaseImageHandle) -> ImageHandle {
		let handle = graphics_hardware_interface::ImageHandle(handle);
		self.device
			.resolve_descriptor_image_handle(handle, self.sequence_index as usize, 0)
	}

	pub(super) fn get_attachment_image_handle(
		&self,
		attachment: &graphics_hardware_interface::AttachmentInformation,
	) -> ImageHandle {
		match attachment.target {
			graphics_hardware_interface::ImageOrSwapchain::Image(handle) => self.get_internal_base_image_handle(handle),
			graphics_hardware_interface::ImageOrSwapchain::Swapchain(handle) => {
				let swapchain = self.get_swapchain(handle);
				swapchain.images[swapchain.acquired_image_indices[self.sequence_index as usize] as usize]
			}
		}
	}

	/// Returns the layout `attachment` takes for its whole render pass; see [`attachment_image_layout`].
	pub(super) fn attachment_layout(&self, attachment: &graphics_hardware_interface::AttachmentInformation) -> vk::ImageLayout {
		let image = self.get_image(self.get_attachment_image_handle(attachment));
		attachment_image_layout(
			image.uses,
			attachment.format.unwrap_or(image.format_),
			attachment.role(),
			attachment.layout,
			attachment.read_only,
		)
	}

	/// Selects the native view of `image` that one render-pass attachment declares.
	pub(super) fn attachment_image_view(
		attachment: &graphics_hardware_interface::AttachmentInformation,
		image: &Image,
	) -> vk::ImageView {
		let image_layer_count = image.layers.map_or(1, |layer_count| layer_count.get());
		let requested_layer_count = attachment.layer_count.map_or(1, std::num::NonZeroU32::get);

		assert!(
			attachment.first_layer + requested_layer_count <= image_layer_count,
			"Invalid Vulkan attachment layer range. The most likely cause is that the render pass requested layers the image does not provide."
		);
		assert!(
			attachment.layer.is_none_or(|layer| layer < image_layer_count),
			"Invalid Vulkan attachment layer. The most likely cause is that the render pass requested an array layer outside the image."
		);
		if attachment.layer_count.is_some() {
			assert!(
				attachment.layer.is_none(),
				"Invalid layered Vulkan attachment. The most likely cause is that the attachment selects both one layer and a layered range."
			);
			assert!(
				image.layers.is_some(),
				"Invalid layered Vulkan attachment image. The most likely cause is that layered rendering targeted a non-array image."
			);
			// The rendering info's layer count limits drawing and clearing to the requested layers of the view.
			match attachment.first_layer {
				0 => image.full_image_view,
				first_layer => *image.layer_suffix_views.get(first_layer as usize - 1).expect(
					"Vulkan attachment layer range is unavailable. The most likely cause is that layered rendering started past the first layer of an image that is not a render target.",
				),
			}
		} else {
			// The asserts above keep the layer inside the image, which has a view per layer.
			image.image_views[attachment.layer.unwrap_or(0) as usize]
		}
	}

	/// Begins deferred dynamic rendering only after descriptor-backed resources have been transitioned.
	pub(super) fn begin_rendering_if_needed(&mut self) {
		if self.active_rendering {
			return;
		}
		// The pass keeps its attachments until it ends, for the attachment reads that name them.
		let Some((extent, attachments)) = &self.render_pass else {
			return;
		};

		let render_area = vk::Rect2D::default().extent(vk::Extent2D {
			width: extent.width(),
			height: extent.height(),
		});
		// Each attachment's role decides where rendering binds it.
		let mut color_attachments = SmallVec::<[_; 8]>::new();
		let mut depth_attachment = vk::RenderingAttachmentInfo::default();
		let mut shading_rate_attachment = None;
		for attachment in attachments {
			let image = self.get_image(self.get_attachment_image_handle(attachment));
			attachment.check_format(attachment.format.unwrap_or(image.format_));
			if attachment.role() == graphics_hardware_interface::AttachmentRole::ShadingRate {
				// The image's extent is final only once rendering begins, after earlier commands resized it.
				graphics_hardware_interface::AttachmentInformation::check_shading_rate_image(
					self.device.shading_rate,
					*extent,
					image.extent,
					image.uses,
				);
				// The check above found the device takes a shading-rate attachment.
				let tile_size = self.device.shading_rate.map_or(0, |support| support.tile_size);
				shading_rate_attachment = Some(
					vk::RenderingFragmentShadingRateAttachmentInfoKHR::default()
						.image_view(Self::attachment_image_view(attachment, image))
						.image_layout(self.attachment_layout(attachment))
						.shading_rate_attachment_texel_size(vk::Extent2D {
							width: tile_size,
							height: tile_size,
						}),
				);
				continue;
			}
			// A read-only depth attachment must use STORE_OP_NONE in Vulkan to avoid writing or discarding prior depth contents.
			let store_op = if attachment.read_only {
				vk::AttachmentStoreOp::NONE
			} else {
				to_store_operation(attachment.store)
			};
			let info = vk::RenderingAttachmentInfo::default()
				.image_view(Self::attachment_image_view(attachment, image))
				.image_layout(self.attachment_layout(attachment))
				.load_op(to_load_operation(attachment.load))
				.store_op(store_op)
				.clear_value(to_clear_value(attachment.clear_value()));
			if attachment.role() == graphics_hardware_interface::AttachmentRole::Depth {
				depth_attachment = info;
				continue;
			}
			if info.image_view.is_null() && image.extent.as_array() == [0; 3] {
				log::error!(
					"Vulkan render pass attachment has no image view or extent. The most likely cause is that the image was not resized before rendering. Resize the image before the pass that renders to it."
				);
			}
			color_attachments.push(info);
		}
		let mut rendering_info = vk::RenderingInfoKHR::default()
			.color_attachments(&color_attachments)
			.depth_attachment(&depth_attachment)
			.render_area(render_area)
			.layer_count(graphics_hardware_interface::AttachmentInformation::render_pass_layer_count(
				attachments,
			));
		// The rates apply only inside this rendering instance, so the next pass starts at full rate without any reset.
		if let Some(shading_rate_attachment) = shading_rate_attachment.as_mut() {
			use ash::vk::TaggedStructure as _;

			rendering_info = rendering_info.push(shading_rate_attachment);
		}
		unsafe {
			self.device
				.cmd_begin_rendering(self.get_command_buffer().command_buffer, &rendering_info);
		}
		self.active_rendering = true;
	}

	/// Blits the whole first layer of `source` onto `destination`, after the barriers that move them to `source_layout`
	/// and `destination_layout`.
	///
	/// A destination without an extent, such as a native swapchain image, takes the source's. An image without memory
	/// yet records nothing.
	pub(super) fn record_blit(
		&mut self,
		source: ImageHandle,
		source_layout: crate::Layouts,
		destination: ImageHandle,
		destination_layout: crate::Layouts,
	) {
		self.transition([
			Consumption {
				layout: source_layout,
				..transfer_consumption(Handles::Image(source), crate::AccessPolicies::READ)
			},
			Consumption {
				layout: destination_layout,
				..transfer_consumption(Handles::Image(destination), crate::AccessPolicies::WRITE)
			},
		]);

		let (source, destination) = (self.get_image(source), self.get_image(destination));
		let destination_extent = if destination.extent.as_array().contains(&0) {
			source.extent
		} else {
			destination.extent
		};
		if source.extent.width() == 0 || destination_extent.width() == 0 {
			return;
		}
		let far_corner = |extent: Extent| vk::Offset3D {
			x: extent.width() as i32,
			y: extent.height().max(1) as i32,
			z: extent.depth().max(1) as i32,
		};
		let subresource = |image: &Image| {
			vk::ImageSubresourceLayers::default()
				.aspect_mask(image_aspect_mask(image.format))
				.layer_count(1)
		};
		let blits = [vk::ImageBlit2::default()
			.src_subresource(subresource(source))
			.src_offsets([vk::Offset3D::default(), far_corner(source.extent)])
			.dst_subresource(subresource(destination))
			.dst_offsets([vk::Offset3D::default(), far_corner(destination_extent)])];
		let layout = |image: &Image, layout, access| {
			texture_format_and_resource_use_to_image_layout(image.format_, layout, Some(access))
		};
		let blit_info = vk::BlitImageInfo2::default()
			.src_image(source.image)
			.src_image_layout(layout(source, source_layout, crate::AccessPolicies::READ))
			.dst_image(destination.image)
			.dst_image_layout(layout(destination, destination_layout, crate::AccessPolicies::WRITE))
			.regions(&blits)
			.filter(vk::Filter::LINEAR);
		unsafe {
			self.device
				.cmd_blit_image2(self.get_command_buffer().command_buffer, &blit_info);
		}
	}

	/// Copies `source`'s bytes into `destination`, an image of the same extent and of a format with the same texel
	/// size, without converting them, as a blit into an sRGB image would.
	fn record_copy(&mut self, source: ImageHandle, destination: ImageHandle, extent: vk::Extent2D) {
		self.transition([
			Consumption {
				layout: crate::Layouts::Transfer,
				..transfer_consumption(Handles::Image(source), crate::AccessPolicies::READ)
			},
			Consumption {
				layout: crate::Layouts::Transfer,
				..transfer_consumption(Handles::Image(destination), crate::AccessPolicies::WRITE)
			},
		]);
		let (source, destination) = (self.get_image(source), self.get_image(destination));
		let subresource = |image: &Image| {
			vk::ImageSubresourceLayers::default()
				.aspect_mask(image_aspect_mask(image.format))
				.layer_count(1)
		};
		let regions = [vk::ImageCopy2::default()
			.src_subresource(subresource(source))
			.dst_subresource(subresource(destination))
			.extent(vk::Extent3D::default().width(extent.width).height(extent.height).depth(1))];
		let copy_info = vk::CopyImageInfo2::default()
			.src_image(source.image)
			.src_image_layout(vk::ImageLayout::TRANSFER_SRC_OPTIMAL)
			.dst_image(destination.image)
			.dst_image_layout(vk::ImageLayout::TRANSFER_DST_OPTIMAL)
			.regions(&regions);
		unsafe {
			self.device
				.cmd_copy_image2(self.get_command_buffer().command_buffer, &copy_info);
		}
	}

	pub fn handle_swapchain_proxies(&mut self, presentation_keys: &[graphics_hardware_interface::PresentKey]) {
		// When the swapchain uses proxies, resolve each user-facing proxy image into
		// the native presentable swapchain image before transitioning to present.
		for present_key in presentation_keys {
			let swapchain = self.get_swapchain(present_key.swapchain);
			let proxy_image = swapchain.images[present_key.image_index as usize];
			let native_image = swapchain.native_images[present_key.image_index as usize];
			let (xr_view, extent) = (swapchain.xr_view, swapchain.extent);

			if proxy_image != native_image {
				// Acquisition resets the native image to an undefined, empty state, so its barrier here is chained to the
				// acquire wait. An XR view's native image is sRGB and its proxy holds encoded bytes, so they're copied as
				// they are.
				if xr_view.is_some() {
					self.record_copy(proxy_image, native_image, extent);
				} else {
					self.record_blit(proxy_image, crate::Layouts::Transfer, native_image, crate::Layouts::Transfer);
				}
				self.transition([Consumption {
					layout: crate::Layouts::General,
					..transfer_consumption(Handles::Image(proxy_image), crate::AccessPolicies::NONE)
				}]);
			}
		}

		let transition_scratch = std::mem::take(&mut self.planned_transitions);
		let present_transitions = presentation_keys.iter().map(|present_key| {
			let swapchain = self.get_swapchain(present_key.swapchain);
			Consumption {
				handle: Handles::Image(swapchain.native_images[present_key.image_index as usize]),
				stages: crate::Stages::PRESENTATION,
				access: crate::AccessPolicies::READ,
				// An XR runtime takes its images back in the color attachment layout, as OpenXR requires.
				layout: if swapchain.xr_view.is_some() {
					crate::Layouts::RenderTarget
				} else {
					crate::Layouts::Present
				},
			}
		});
		self.consume_resources(transition_scratch, present_transitions).apply(self);
	}

	/// Transitions all resources which were written to but not consumed by any later command.
	/// If this is skipped validation layers (correctly) complain about missing sync even though no "read" operation was performed.
	pub(crate) fn consume_last_resources(&mut self) {
		self.make_host_readable_writes_visible();

		let consumptions = self
			.device
			.states
			.iter()
			.filter(|(_, state)| state.access == vk::AccessFlags2::TRANSFER_WRITE)
			.map(|(handle, _)| Consumption {
				handle: *handle,
				stages: crate::Stages::TRANSFER,
				access: crate::AccessPolicies::NONE,
				layout: crate::Layouts::General,
			});

		let transition_scratch = std::mem::take(&mut self.planned_transitions);
		self.consume_resources(transition_scratch, consumptions).apply(self);
	}

	/// Makes pending GPU writes to CPU-readable buffers visible to host reads through their mappings.
	///
	/// The fence the host waits on only makes device writes available; a barrier to the host stage makes them visible.
	fn make_host_readable_writes_visible(&self) {
		let (src_stage, src_access) = self
			.device
			.states
			.iter()
			.filter(|(handle, state)| {
				TransitionState::access_includes_write(state.access)
					&& matches!(handle, Handles::Buffer(buffer) if self.get_buffer(*buffer).host_access == crate::HostAccess::Read)
			})
			.fold(
				(vk::PipelineStageFlags2::empty(), vk::AccessFlags2::empty()),
				|(stage, access), (_, state)| (stage | state.stage, access | state.access),
			);
		if src_access.is_empty() {
			return;
		}

		let barriers = [vk::MemoryBarrier2::default()
			.src_stage_mask(src_stage)
			.src_access_mask(src_access)
			.dst_stage_mask(vk::PipelineStageFlags2::HOST)
			.dst_access_mask(vk::AccessFlags2::HOST_READ)];
		unsafe {
			self.device.cmd_pipeline_barrier2(
				self.get_command_buffer().command_buffer,
				&vk::DependencyInfo::default().memory_barriers(&barriers),
			);
		}
	}
}
