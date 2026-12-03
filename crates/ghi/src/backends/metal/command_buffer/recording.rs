use super::*;

impl<'a> CommandBufferRecording<'a> {
	/// Records the zero fill of one buffer copy, such as a new private copy, which the CPU cannot clear itself.
	pub(crate) fn clear_buffer(&mut self, buffer_handle: BufferHandle) {
		let buffer = self.device.buffers.resource(buffer_handle);
		if buffer.size == 0 {
			return;
		}

		let transfer_encoder = self.ensure_compute_encoder().clone();
		self.consume_resources([synchronization::MetalResourceUse::buffer(
			buffer_handle,
			0,
			buffer.size,
			mtl::MTLStages::Blit,
			crate::AccessPolicies::WRITE,
		)]);
		// SAFETY: The whole retained buffer range is valid and tracked for an exclusive transfer write.
		unsafe {
			transfer_encoder.fillBuffer_range_value(&buffer.buffer, NSRange::new(0, buffer.size), 0);
		}
	}

	/// Copies each presented swapchain's image for this frame into the drawable that presents it.
	pub(crate) fn resolve_swapchain_images(
		&mut self,
		present_drawables: &[(
			graphics_hardware_interface::PresentKey,
			Retained<ProtocolObject<dyn CAMetalDrawable>>,
		)],
	) {
		// The region names the shared compute encoder in capture tools, as "Compute: Present Resolve".
		self.start_region(|label| label.write_str("Present Resolve"));
		for (present_key, drawable) in present_drawables {
			let Some(image) =
				self.device.swapchains[present_key.swapchain.index() as usize].images[present_key.sequence_index as usize]
			else {
				continue;
			};
			let source = &self.device.images.resource(image).texture;
			// The resolve command retains every presented drawable, so tracking the drawable write is enough here.
			let destination = drawable.texture();
			let transfer_encoder = self.ensure_compute_encoder().clone();
			self.consume_resources([
				synchronization::MetalResourceUse::image(image, None, None, mtl::MTLStages::Blit, crate::AccessPolicies::READ),
				synchronization::MetalResourceUse::drawable(
					destination.as_ref(),
					mtl::MTLStages::Blit,
					crate::AccessPolicies::WRITE,
				),
			]);
			// SAFETY: Source and drawable textures are retained, and both have the extent the swapchain was acquired at.
			unsafe {
				transfer_encoder.copyFromTexture_toTexture(source, &destination);
			}
		}
		self.end_region();
	}

	/// Starts a recording on `queue_handle` without submitting pending uploads first.
	///
	/// `Context::start_recording` submits pending uploads and then starts caller recordings here. Internal work that is
	/// itself part of an upload or a presentation starts here directly, so it shares the hazard tracking and copy code
	/// of every other recording.
	pub(crate) fn new(
		context: &'a mut context::Context,
		queue_handle: graphics_hardware_interface::QueueHandle,
		label: Option<&str>,
		frame_key: Option<graphics_hardware_interface::FrameKey>,
		allocator: &'a dyn std::alloc::Allocator,
	) -> Self {
		// SAFETY: Detached recordings create and drain the pool on their owning thread.
		let autorelease_pool = frame_key.is_none().then(|| unsafe { NSAutoreleasePool::new() });
		// A frame records into its retained arena, and a recording outside any frame into the transient arena.
		let arena_index = frame_key.map_or(context.frames as usize, |key| key.sequence_index as usize);
		// Acquire one reusable native command from the selected queue's context-local pool.
		let mut command_buffer = context
			.queues
			.get_mut(queue_handle.index() as usize)
			.expect("Metal command queue is missing. The most likely cause is that the queue handle came from another context.")
			.acquire_native_command(label, context.settings.debug_labels);

		let device = RecordingDevice {
			metal_device: context.device.as_ref(),
			buffers: &context.buffers,
			images: &context.images,
			meshes: &context.meshes,
			pipelines: &context.pipelines,
			shader_binding_tables: &context.shader_binding_tables,
			swapchains: &context.swapchains,
			frames: context.frames,
			debug_labels: context.settings.debug_labels,
			counter_heaps: &context.counter_heaps,
			upscalers: &context.upscalers,
		};
		let commit = RecordingCommit {
			queue_handle,
			queue: &mut context.queues[queue_handle.index() as usize],
			synchronizers: &mut context.synchronizers,
			texture_readbacks: &mut context.texture_readbacks,
			descriptor_sets: &mut context.descriptor_sets,
			upload_arena: &mut context.upload_arenas[arena_index],
			scratch_arena: &mut context.scratch_arenas[arena_index],
			pending_compactions: &mut context.pending_compactions,
			acceleration_structures: &mut context.acceleration_structures,
			argument_tables: &mut context.argument_tables,
			image_groups: &mut context.image_groups,
			counters: &mut context.counters,
		};

		let sequence_index = frame_key.map(|key| key.sequence_index).unwrap_or(0);
		let mut resource_tracker = std::mem::take(&mut commit.queue.resource_tracker);
		resource_tracker.begin_recording();
		// Shared argument tables are snapshotted by every command that binds them, so retain them up front.
		for table in commit.argument_tables.iter().flatten() {
			command_buffer.retain_object(&**table);
		}

		Self {
			device,
			commit,
			frame_key,
			sequence_index,
			command_buffer: NativeCommandSlot(Some(command_buffer)),
			debug_regions: Vec::new_in(allocator),
			bound_pipeline: None,
			bound_descriptor_set_roots: SmallVec::new(),
			bound_descriptor_sets: SmallVec::new(),
			bound_vertex_buffers: SmallVec::new(),
			bound_index_buffer: None,
			push_constant_data: Vec::new_in(allocator),
			encoder: None,
			next_encoder_id: 0,
			resource_tracker,
			command_uses: SmallVec::new(),
			texture_readbacks: SmallVec::new(),
			builds: Default::default(),
			_autorelease_pool: autorelease_pool,
		}
	}

	/// Labels a new native encoder and mirrors every active logical debug region into it.
	///
	/// The label reads `<kind>: <region path> → <targets>`, so capture tools list what each encoder does and writes.
	/// Returns how many regions it pushed, which the encoder pops before it ends.
	fn begin_encoder_debug_regions(
		&self,
		encoder: &ProtocolObject<dyn mtl::MTL4CommandEncoder>,
		kind: &str,
		targets: impl IntoIterator<Item = SurfaceResource>,
	) -> usize {
		use std::fmt::Write as _;

		if !self.device.debug_labels {
			return 0;
		}
		let mut label = crate::submission::command_buffer::DebugLabelWriter::new();
		let _ = label.write_str(kind);
		for (index, region) in self.debug_regions.iter().enumerate() {
			let _ = label.write_str(if index == 0 { ": " } else { " › " });
			// Formatting the native string writes it in place, so no temporary String is allocated per region.
			let _ = write!(label, "{region}");
		}
		for (index, target) in targets.into_iter().enumerate() {
			let _ = label.write_str(if index == 0 { " → " } else { ", " });
			let name = match target {
				SurfaceResource::Image(image) => self.device.images.resource(image).name.as_deref().unwrap_or("Unnamed Image"),
				SurfaceResource::Drawable(_) => "Drawable",
			};
			let _ = label.write_str(name);
		}
		encoder.setLabel(Some(&NSString::from_str(label.as_str())));
		for region in &self.debug_regions {
			encoder.pushDebugGroup(region);
		}
		self.debug_regions.len()
	}

	/// Inserts a signpost that names the resources and accesses behind the barrier the tracker just planned.
	///
	/// The label reads `Barrier: <resource> (<earlier access> → <next access>), ...`.
	#[cfg(debug_assertions)]
	fn signpost_barrier_hazards(&self, encoder: &ProtocolObject<dyn mtl::MTL4CommandEncoder>) {
		use std::fmt::Write as _;

		let hazards = self.resource_tracker.hazards();
		if !self.device.debug_labels || hazards.is_empty() {
			return;
		}
		let access = |access: crate::AccessPolicies| {
			if access.contains(crate::AccessPolicies::READ | crate::AccessPolicies::WRITE) {
				"read-write"
			} else if access.intersects(crate::AccessPolicies::WRITE) {
				"write"
			} else {
				"read"
			}
		};
		let mut label = crate::submission::command_buffer::DebugLabelWriter::new();
		let _ = label.write_str("Barrier: ");
		for (index, hazard) in hazards.iter().enumerate() {
			if index > 0 {
				let _ = label.write_str(", ");
			}
			let name = match hazard.key {
				synchronization::MetalResourceKey::Buffer(handle) => self.device.buffers.resource(handle).name.as_deref(),
				synchronization::MetalResourceKey::Image(handle) => self.device.images.resource(handle).name.as_deref(),
				synchronization::MetalResourceKey::SwapchainDrawable(_) => Some("Drawable"),
				synchronization::MetalResourceKey::BottomLevelAccelerationStructures => {
					Some("Bottom-Level Acceleration Structures")
				}
				synchronization::MetalResourceKey::TopLevelAccelerationStructure { .. } => {
					Some("Top-Level Acceleration Structure")
				}
				synchronization::MetalResourceKey::GroupHeap(_) => Some("Image Group Heap"),
			};
			let _ = label.write_str(name.unwrap_or("Unnamed Resource"));
			if let synchronization::MetalResourceRegion::Texture { mip_level, layer } = hazard.region {
				if let Some(mip_level) = mip_level {
					let _ = write!(label, " mip {mip_level}");
				}
				if let Some(layer) = layer {
					let _ = write!(label, " layer {layer}");
				}
			}
			let _ = write!(label, " ({} → {})", access(hazard.previous), access(hazard.next));
		}
		encoder.insertDebugSignpost(&NSString::from_str(label.as_str()));
	}

	/// Makes `encoder` the recording's active encoder.
	///
	/// Call [`Self::end_encoder`] before creating the native encoder, since Metal allows one open encoder per command
	/// buffer. This is the only place encoder-local state is built, so every new encoder starts with no pipeline, no
	/// bound snapshot, and push constants to re-upload. A render encoder also starts with its vertex bindings
	/// unencoded. `kind` and `targets` label the encoder in capture tools.
	pub(super) fn begin_encoder(
		&mut self,
		mut encoder: ActiveEncoder,
		_kind: &str,
		_targets: impl IntoIterator<Item = SurfaceResource>,
	) {
		assert!(
			self.encoder.is_none(),
			"A Metal encoder is already open. The most likely cause is that a new encoder was created before end_encoder.",
		);
		let debug_region_depth = self.begin_encoder_debug_regions(encoder.common(), _kind, _targets);
		if let ActiveEncoder::Render(pass) = &mut encoder {
			pass.vertex_buffers_dirty = !self.bound_vertex_buffers.is_empty();
		}
		let scope = self.next_encoder_scope();
		self.encoder = Some(EncoderState {
			encoder,
			scope,
			pipeline: None,
			descriptors: None,
			tables: SmallVec::new(),
			bound_argument_tables: 0,
			push_constants_dirty: !self.push_constant_data.is_empty(),
			tail_timestamps: SmallVec::new(),
			unwaited_bottom_level_work: false,
			debug_region_depth,
		});
	}

	/// Returns a hazard-tracking identity that no other encoder of this recording has.
	pub(super) fn next_encoder_scope(&mut self) -> synchronization::MetalEncoderScope {
		let id = self.next_encoder_id;
		self.next_encoder_id = id.checked_add(1).expect(
			"Metal encoder identity overflowed. The most likely cause is that one command recording created more than u32::MAX encoders.",
		);
		synchronization::MetalEncoderScope::Encoder(id)
	}

	/// Ends the active encoder, if any, after balancing its mirrored debug regions.
	///
	/// A render encoder also records its attachment writes, so later commands order after them.
	pub(super) fn end_encoder(&mut self) {
		// A pass that recorded no command still runs its load and store actions, which wait for the attachments'
		// earlier accesses.
		if let Some(EncoderState {
			encoder: ActiveEncoder::Render(pass),
			..
		}) = self.encoder.as_mut()
			&& !pass.attachment_uses.is_empty()
		{
			let attachment_uses = std::mem::take(&mut pass.attachment_uses);
			self.consume_resources(attachment_uses);
		}
		let Some(state) = self.encoder.take() else {
			return;
		};
		let encoder = state.encoder.common();
		for _ in 0..state.debug_region_depth {
			encoder.popDebugGroup();
		}
		encoder.endEncoding();
		for slot in state.tail_timestamps {
			self.write_command_buffer_timestamp(slot);
		}
		if let ActiveEncoder::Render(pass) = &state.encoder {
			self.resource_tracker.record_final(state.scope, &pass.attachment_writes);
		}
	}

	/// Ends the active compute encoder before `operation` records into an encoder of its own.
	///
	/// A command can't end an open render pass, which only `end_render_pass` or the pass's own last command ends.
	pub(super) fn end_encoder_outside_render_pass(&mut self, operation: &str) {
		if let Some(ActiveEncoder::Render(_)) = self.encoder.as_ref().map(|state| &state.encoder) {
			panic!(
				"Metal recorded {operation} inside an open render pass. The most likely cause is a missing end_render_pass after the pass's draws. Call end_render_pass before {operation}."
			);
		}
		self.end_encoder();
	}

	/// Marks that the active encoder, if any, recorded a command, so a timestamp before it is no longer its tail.
	pub(super) fn note_command(&mut self) {
		if let Some(state) = self.encoder.as_mut() {
			state.tail_timestamps.clear();
		}
	}

	/// Marks that the active encoder recorded a bottom-level build or compaction, which its next timestamp waits for.
	pub(super) fn note_bottom_level_work(&mut self) {
		self.encoder_state_mut().unwaited_bottom_level_work = true;
	}

	/// Writes one GPU timestamp into pool `slot` from the command buffer, between encoders.
	fn write_command_buffer_timestamp(&mut self, slot: u32) {
		let (sequence_index, index) = crate::submission::counters::heap_entry(slot);
		let heap = &*self.device.counter_heaps[sequence_index as usize];
		// SAFETY: Every slot comes from the context's counters, whose entry index stays below the heap's count.
		unsafe { self.command_buffer.writeTimestampIntoHeap_atIndex(heap, index as usize) };
	}

	/// Records render-target writes after a draw so a later aliased access sees the dependency.
	pub(super) fn record_render_attachment_writes(&mut self) {
		if let Some(EncoderState {
			encoder: ActiveEncoder::Render(pass),
			scope,
			..
		}) = &self.encoder
		{
			self.resource_tracker.record_final(*scope, &pass.attachment_writes);
		}
	}

	/// Returns the active encoder's local state.
	pub(super) fn encoder_state(&self) -> &EncoderState {
		self.encoder
			.as_ref()
			.expect("No active Metal encoder. The most likely cause is that a command was recorded after its encoder ended.")
	}

	/// Returns the active encoder's local state for updates.
	pub(super) fn encoder_state_mut(&mut self) -> &mut EncoderState {
		self.encoder
			.as_mut()
			.expect("No active Metal encoder. The most likely cause is that a command was recorded after its encoder ended.")
	}

	/// Returns the active render encoder, or panics naming `operation` when no render pass is open.
	pub(super) fn render_encoder(&self, operation: &str) -> &Retained<ProtocolObject<dyn mtl::MTL4RenderCommandEncoder>> {
		&self.render_pass(operation).encoder
	}

	/// Returns the open render pass, or panics naming `operation` when no render pass is open.
	pub(super) fn render_pass(&self, operation: &str) -> &RenderPass {
		match self.encoder.as_ref().map(|state| &state.encoder) {
			Some(ActiveEncoder::Render(pass)) => pass,
			_ => no_render_pass(operation),
		}
	}

	/// Returns the open render pass for updates, or panics naming `operation` when no render pass is open.
	pub(super) fn render_pass_mut(&mut self, operation: &str) -> &mut RenderPass {
		match self.encoder.as_mut().map(|state| &mut state.encoder) {
			Some(ActiveEncoder::Render(pass)) => pass,
			_ => no_render_pass(operation),
		}
	}

	pub(crate) fn into_finished(mut self) -> FinishedCommandBuffer {
		self.end_encoder();
		self.publish_resource_states();

		FinishedCommandBuffer {
			queue_handle: self.commit.queue_handle,
			command_buffer: self.command_buffer.take(),
			texture_readbacks: std::mem::take(&mut self.texture_readbacks),
			builds: std::mem::take(&mut self.builds),
		}
	}

	pub(super) fn ensure_compute_encoder(&mut self) -> &Retained<ProtocolObject<dyn mtl::MTL4ComputeCommandEncoder>> {
		// Every compute command asks for the encoder right before it records, so a timestamp before it has a follower.
		self.note_command();
		if !matches!(
			self.encoder.as_ref().map(|state| &state.encoder),
			Some(ActiveEncoder::Compute(_))
		) {
			self.end_encoder_outside_render_pass("a dispatch, copy, or build");
			// One serial MTL4 compute encoder records both copy and dispatch commands. Phase transitions add explicit visibility.
			let encoder = self.command_buffer.computeCommandEncoder().expect(
				"Metal compute command encoder creation failed. The most likely cause is that the command buffer could not start a compute pass.",
			);
			self.begin_encoder(ActiveEncoder::Compute(encoder), "Compute", []);
		}

		match self.encoder.as_ref().map(|state| &state.encoder) {
			Some(ActiveEncoder::Compute(encoder)) => encoder,
			_ => unreachable!("The compute encoder was started above."),
		}
	}

	/// Writes one GPU timestamp into pool `slot`, which selects the frame sequence's heap and the entry in it.
	///
	/// Metal 4 accepts command-buffer timestamps only while no encoder is open, so an open encoder writes the
	/// timestamp itself. Precise granularity asks Metal to sample at the command instead of at encoder boundaries,
	/// which keeps back-to-back passes in one compute encoder apart, at the cost of a possible encoder split.
	pub(super) fn write_timestamp(&mut self, slot: u32) {
		let Some(state) = self.encoder.as_mut() else {
			self.write_command_buffer_timestamp(slot);
			return;
		};
		// A timestamp inside an encoder doesn't wait for its acceleration structure work, but one between encoders
		// waits for everything the encoder recorded.
		if state.unwaited_bottom_level_work {
			self.end_encoder();
			self.write_command_buffer_timestamp(slot);
			return;
		}
		let (sequence_index, index) = crate::submission::counters::heap_entry(slot);
		let heap = &*self.device.counter_heaps[sequence_index as usize];
		let index = index as usize;
		state.tail_timestamps.push(slot);
		// SAFETY: Every slot comes from the context's counters, whose entry index stays below the heap's count.
		unsafe {
			match &state.encoder {
				ActiveEncoder::Compute(encoder) => {
					encoder.writeTimestampWithGranularity_intoHeap_atIndex(mtl::MTL4TimestampGranularity::Precise, heap, index);
				}
				ActiveEncoder::Render(pass) => {
					pass.encoder.writeTimestampWithGranularity_afterStage_intoHeap_atIndex(
						mtl::MTL4TimestampGranularity::Precise,
						mtl::MTLRenderStages::Fragment,
						heap,
						index,
					);
				}
			}
		}
	}

	/// Applies the dependencies one command needs on the active encoder and retains what it uses.
	///
	/// The command's own uses are `additional_uses` plus whatever the caller already put in `command_uses`, which
	/// is left empty. With `bind_descriptors`, the command also binds the active encoder's applied snapshot, whose
	/// uses are read in place. Every one of the command's own uses has its native allocation retained here, so
	/// commands only retain objects hazard tracking never sees.
	pub(super) fn consume_resources_with_descriptors(
		&mut self,
		bind_descriptors: bool,
		additional_uses: impl IntoIterator<Item = synchronization::MetalResourceUse>,
	) {
		let scope = self.encoder_state().scope;
		let Self {
			device,
			commit,
			command_buffer,
			resource_tracker,
			encoder,
			command_uses,
			..
		} = self;
		// The uses are gathered, consolidated and read in the recording's own storage, so no command moves them.
		command_uses.extend(additional_uses);
		for resource_use in command_uses.iter_mut() {
			*resource_use = resource_use.in_group_memory(device.images);
			retain_tracked_use(device, commit.acceleration_structures, command_buffer, resource_use);
		}
		synchronization::MetalResourceTracker::consolidate_in_place(command_uses);
		let additional_uses = &command_uses[..];
		// The applied binding and the tables it indexes stay in the encoder state and are borrowed in place.
		let EncoderState { descriptors, tables, .. } = encoder.as_mut().expect(
			"No active Metal encoder. The most likely cause is that a command consumed resources after its encoder ended.",
		);
		let binding = if bind_descriptors {
			Some(descriptors.as_mut().expect(
				"Metal descriptors are missing. The most likely cause is that descriptor application did not retain its binding.",
			))
		} else {
			None
		};
		// Only debug builds check members; descriptor members' memory is pinned by the sets that hold them.
		if cfg!(debug_assertions) {
			let descriptor_members = binding
				.iter()
				.flat_map(|binding| binding.tables.iter())
				.flat_map(|&table| tables[table as usize].uses.members());
			for member in descriptor_members.chain(additional_uses.iter().filter_map(|resource_use| resource_use.member)) {
				commit.image_groups.assert_initialized(
					graphics_hardware_interface::BaseImageHandle::from_index(member.index()),
					|| device.images.resource(member).name.clone(),
				);
			}
		}
		let barrier = match binding {
			Some(AppliedDescriptorBinding { merged: Some(table), .. }) => {
				resource_tracker.consume_descriptor_tables(scope, std::slice::from_mut(table), &[0], additional_uses)
			}
			// Each set settles on its own, so changing the pipeline does not plan the reads of a set that stays bound
			// again.
			Some(binding) => resource_tracker.consume_descriptor_tables(scope, tables, &binding.tables, additional_uses),
			None => resource_tracker.consume_consolidated(scope, additional_uses),
		};
		command_uses.clear();
		let encoder = self.encoder_state().encoder.common();
		#[cfg(debug_assertions)]
		self.signpost_barrier_hazards(encoder);
		barrier.encode(encoder);
	}

	/// Applies only the queue and encoder dependencies required by the resources one command consumes.
	pub(super) fn consume_resources(&mut self, uses: impl IntoIterator<Item = synchronization::MetalResourceUse>) {
		self.consume_resources_with_descriptors(false, uses);
	}

	/// Publishes this finalized recording's resource history to its queue.
	pub(super) fn publish_resource_states(&mut self) {
		let recording = self.resource_tracker.finish_recording();
		self.command_buffer.set_tracked_recording(recording);
		self.commit.queue.resource_tracker = std::mem::take(&mut self.resource_tracker);
	}

	/// Sets buffer index `binding` of one stage table to `address`; see [`Self::set_stage_binding`].
	pub(super) fn set_stage_buffer_address(&mut self, stage: ArgumentTableStage, binding: u32, address: mtl::MTLGPUAddress) {
		// SAFETY: `binding` is checked against the fixed table size, and `address` names a retained buffer.
		self.set_stage_binding(stage, binding, |table| unsafe {
			table.setAddress_atIndex(address, binding as _)
		});
	}

	/// Sets buffer index `binding` of one stage table to the resource `resource` names, such as a visible function
	/// table; see [`Self::set_stage_binding`]. The caller keeps the resource alive and resident.
	pub(super) fn set_stage_resource(&mut self, stage: ArgumentTableStage, binding: u32, resource: mtl::MTLResourceID) {
		// SAFETY: `binding` is checked against the fixed table size, and the caller retains the resource.
		self.set_stage_binding(stage, binding, |table| unsafe {
			table.setResource_atBufferIndex(resource, binding as _)
		});
	}

	/// Updates one buffer index of a stage table with `write` and associates the table with the active encoder before
	/// its next snapshot command.
	///
	/// Each stage's shared table is created on first use. An encoder keeps the table it was given, and draws and
	/// dispatches snapshot table contents when they are encoded, so each encoder is given each stage's table once.
	fn set_stage_binding(
		&mut self,
		stage: ArgumentTableStage,
		binding: u32,
		write: impl FnOnce(&ProtocolObject<dyn mtl::MTL4ArgumentTable>),
	) {
		assert!(
			(binding as usize) < ARGUMENT_TABLE_BUFFER_COUNT,
			"Metal argument-table buffer binding is out of range. The most likely cause is that a shader declared more descriptor sets than Metal has buffer indices. binding={binding}",
		);
		let Self {
			device,
			commit,
			command_buffer,
			encoder,
			..
		} = self;
		let table = commit.argument_tables[stage as usize].get_or_insert_with(|| {
			let descriptor = mtl::MTL4ArgumentTableDescriptor::new();
			descriptor.setMaxBufferBindCount(ARGUMENT_TABLE_BUFFER_COUNT);
			descriptor.setInitializeBindings(true);
			if device.debug_labels {
				descriptor.setLabel(Some(&NSString::from_str(&format!("{stage:?} Argument Table"))));
			}
			let table = device.metal_device.newArgumentTableWithDescriptor_error(&descriptor).expect(
				"Metal 4 argument table creation failed. The most likely cause is that the device ran out of binding-table memory.",
			);
			command_buffer.retain_object(&*table);
			table
		});
		write(table);

		let state = encoder
			.as_mut()
			.expect("No active Metal encoder. The most likely cause is that a command was recorded after its encoder ended.");
		let stage_bit = 1 << stage as u8;
		if state.bound_argument_tables & stage_bit != 0 {
			return;
		}
		match (stage, &state.encoder) {
			(ArgumentTableStage::Compute, ActiveEncoder::Compute(encoder)) => encoder.setArgumentTable(Some(table.as_ref())),
			(stage, ActiveEncoder::Render(pass)) => {
				pass.encoder.setArgumentTable_atStages(table.as_ref(), stage.render_stage())
			}
			(_, ActiveEncoder::Compute(_)) => panic!(
				"No active Metal render encoder. The most likely cause is that a render table was updated outside a render pass.",
			),
		}
		state.bound_argument_tables |= stage_bit;
	}

	pub(super) fn get_internal_buffer_handle(&self, handle: graphics_hardware_interface::BaseBufferHandle) -> BufferHandle {
		self.device.buffers.nth_handle(handle, self.sequence_index as _)
	}

	pub(super) fn get_internal_image_handle(&self, handle: graphics_hardware_interface::BaseImageHandle) -> ImageHandle {
		self.device.images.nth_handle(handle, self.sequence_index as _)
	}

	/// Resolves an image or swapchain to the surface this frame's commands use.
	///
	/// `frame_offset` selects another frame's copy of a per-frame image; a swapchain only has this frame's surface.
	/// Returns `None` for an unknown handle, or for a swapchain this frame sequence has not acquired at a nonzero extent.
	pub(super) fn surface(&self, target: ImageOrSwapchain, frame_offset: i32) -> Option<Surface> {
		match target {
			ImageOrSwapchain::Image(image) => {
				self.device.images.get_single(image)?;
				let frame_index = crate::submission::frame_resources::frame_index_with_offset(
					self.sequence_index as usize,
					frame_offset,
					self.device.frames as usize,
				);
				Some(self.image_surface(self.device.images.nth_handle(image, frame_index)))
			}
			ImageOrSwapchain::Swapchain(swapchain) => {
				self.swapchain_surface(crate::resources::swapchain::SwapchainHandle::from_index(swapchain.index()))
			}
		}
	}

	/// Returns the surface a swapchain renders into this frame: its acquired drawable directly when
	/// [`Swapchain::direct_drawable`] is enabled and a drawable was acquired, or its proxy image otherwise.
	///
	/// The surface reports the swapchain's uses. Returns `None` in the same cases as [`Self::surface`].
	pub(super) fn swapchain_surface(&self, handle: crate::resources::swapchain::SwapchainHandle) -> Option<Surface> {
		let swapchain = self.device.swapchains.get(handle.index() as usize)?;
		if swapchain.direct_drawable
			&& let Some(drawable) = &swapchain.drawables[self.sequence_index as usize]
		{
			return Some(Surface {
				resource: SurfaceResource::Drawable(handle),
				texture: drawable.texture(),
				format: SWAPCHAIN_FORMAT,
				extent: swapchain.extent,
				array_layers: 1,
				uses: swapchain.uses,
			});
		}
		let image = swapchain.images[self.sequence_index as usize]?;
		Some(Surface {
			uses: swapchain.uses,
			..self.image_surface(image)
		})
	}

	/// Retains the swapchain drawable backing `resource` on the current command buffer so Metal keeps it alive until
	/// GPU completion.
	pub(super) fn retain_surface_drawable(&mut self, resource: SurfaceResource) {
		if let SurfaceResource::Drawable(handle) = resource
			&& let Some(drawable) = &self.device.swapchains[handle.index() as usize].drawables[self.sequence_index as usize]
		{
			self.command_buffer.retain_drawable(drawable.as_ref());
		}
	}

	/// Returns the surface of one frame-local image.
	fn image_surface(&self, handle: ImageHandle) -> Surface {
		let image = self.device.images.resource(handle);
		Surface {
			resource: SurfaceResource::Image(handle),
			texture: image.texture.clone(),
			format: image.description.format,
			extent: image.description.extent,
			array_layers: image.description.array_layers,
			uses: image.description.uses,
		}
	}

	/// Checks that the bound sets give the active pipeline every resource it uses, with `resolved` holding the bound
	/// set of each layout the pipeline declares.
	///
	/// A write already checks a resource's kind and array element against its set's layout. Only debug builds call
	/// this, because it scans every resource the pipeline uses.
	pub(super) fn validate_bound_descriptor_sets(&self, layout: &PipelineLayout, resolved: &[DescriptorSetHandle]) {
		for (set, set_handle) in layout.sets.iter().zip(resolved) {
			let matches = self
				.bound_descriptor_sets
				.iter()
				.filter(|(handle, _)| self.commit.descriptor_sets.resource(*handle).layout.identity() == set.layout.identity())
				.count();
			assert!(
				matches == 1,
				"Ambiguous descriptor sets for layout `{}`. The most likely cause is that two sets created from the same layout were bound for one pipeline.",
				set.layout.name(),
			);

			let descriptor_set = self.commit.descriptor_sets.resource(*set_handle);
			for resource in &set.resources {
				// An array may be populated in part; a single resource the pipeline uses must be written.
				if resource.descriptor.count() != 1 {
					continue;
				}
				assert!(
					descriptor_set.resource_descriptors(resource.resource_index)[0].is_some(),
					"Missing descriptor at resource slot {} of layout `{}`. The most likely cause is that a resource the pipeline uses was not written before rendering.",
					resource.descriptor.slot().index(),
					set.layout.name(),
				);
			}
		}
	}

	/// Binds a pipeline for later commands and starts from zeroed push constants when the pipeline changes.
	pub(super) fn bind_pipeline(&mut self, pipeline_handle: graphics_hardware_interface::PipelineHandle) -> &mut Self {
		if self.bound_pipeline != Some(pipeline_handle) {
			self.bound_pipeline = Some(pipeline_handle);
			let push_constant_size = self.device.pipelines[pipeline_handle.index() as usize]
				.layout
				.push_constant_size;
			self.push_constant_data.clear();
			self.push_constant_data.resize(push_constant_size, 0);
			if let Some(state) = &mut self.encoder {
				state.push_constants_dirty = push_constant_size > 0;
			}
		}
		self
	}

	/// Adds the buffer ranges the next ordinary vertex draw consumes to the uses of the command being prepared.
	pub(super) fn use_bound_vertex_buffers(&mut self) {
		debug_assert!(
			self.command_uses.is_empty(),
			"Metal command uses were left over. The most likely cause is that a command gathered its uses and was never prepared.",
		);
		for index in 0..self.bound_vertex_buffers.len() {
			let (buffer_handle, offset) = self.bound_vertex_buffers[index];
			let handle = self.get_internal_buffer_handle(buffer_handle);
			let buffer = self.device.buffers.resource(handle);
			self.command_uses.push(synchronization::MetalResourceUse::buffer(
				handle,
				offset,
				buffer.size.saturating_sub(offset),
				mtl::MTLStages::Vertex,
				crate::AccessPolicies::READ,
			));
		}
	}

	/// Applies changed logical vertex-buffer addresses once before the next ordinary draw.
	pub(super) fn apply_bound_vertex_buffers(&mut self) {
		if !self.render_pass("a draw").vertex_buffers_dirty {
			return;
		}

		// `bind_vertex_buffers` keeps the bindings below the push-constant slot. The draw that follows tracks these
		// buffers, which retains them.
		let addresses = self
			.bound_vertex_buffers
			.iter()
			.map(|&(buffer_handle, offset)| {
				let buffer = self.device.buffers.resource(self.get_internal_buffer_handle(buffer_handle));
				// The vertex offset comes from the caller unchecked, so a wrapped address must not reach the encoder.
				buffer.gpu_address.checked_add(offset as u64).expect(
					"Metal vertex buffer address overflowed. The most likely cause is that the vertex buffer offset exceeds the native buffer address range. Bind the vertex buffer at an offset inside it.",
				)
			})
			.collect::<SmallVec<[_; PUSH_CONSTANT_BINDING_INDEX as usize]>>();
		self.encode_vertex_addresses(&addresses);
		self.render_pass_mut("a draw").vertex_buffers_dirty = false;
	}

	/// Writes `addresses` into the leading vertex argument-table bindings and zeroes bindings an earlier draw left.
	pub(super) fn encode_vertex_addresses(&mut self, addresses: &[mtl::MTLGPUAddress]) {
		let encoded = self.render_pass("a draw").encoded_vertex_buffer_count;
		for (binding, &address) in addresses.iter().enumerate() {
			self.set_stage_buffer_address(ArgumentTableStage::Vertex, binding as u32, address);
		}
		for binding in addresses.len()..encoded {
			self.set_stage_buffer_address(ArgumentTableStage::Vertex, binding as u32, 0);
		}
		self.render_pass_mut("a draw").encoded_vertex_buffer_count = addresses.len();
	}

	/// Uploads changed push constants once before the next command and binds them for the stages it runs.
	pub(super) fn flush_push_constants(&mut self) {
		let state = self.encoder_state();
		if !state.push_constants_dirty || self.push_constant_data.is_empty() {
			return;
		}

		let pipeline_handle = self
			.bound_pipeline
			.expect("No pipeline bound. The most likely cause is that push constants were flushed before binding a pipeline.");
		// Compute work and tile passes read one table. Draws read the fragment table and either the vertex table or the
		// mesh tables.
		let mut stages = SmallVec::<[ArgumentTableStage; 3]>::new();
		match state.encoder {
			ActiveEncoder::Compute(_) => stages.push(ArgumentTableStage::Compute),
			ActiveEncoder::Render(_) if self.device.pipelines[pipeline_handle.index() as usize].tile().is_some() => {
				stages.push(ArgumentTableStage::Tile);
			}
			ActiveEncoder::Render(_) => {
				let raster = self.device.pipelines[pipeline_handle.index() as usize].raster();
				if raster.mesh_threadgroup_size.is_some() {
					if raster.object_threadgroup_size.is_some() {
						stages.push(ArgumentTableStage::Object);
					}
					stages.push(ArgumentTableStage::Mesh);
				} else {
					stages.push(ArgumentTableStage::Vertex);
				}
				stages.push(ArgumentTableStage::Fragment);
			}
		}
		// The logical push state is copied into an immutable range of the frame's upload arena.
		let (page, offset) = self
			.commit
			.upload_arena
			.upload(self.device.metal_device, &self.push_constant_data);
		let address = page.gpu_address + offset as u64;
		self.command_buffer.retain_allocation(&*page.buffer);
		for stage in stages {
			self.set_stage_buffer_address(stage, PUSH_CONSTANT_BINDING_INDEX, address);
		}
		self.encoder_state_mut().push_constants_dirty = false;
	}
}

/// Panics for `operation`, which needs a render pass while none is open.
#[cold]
fn no_render_pass(operation: &str) -> ! {
	panic!("No active render pass. The most likely cause is that {operation} was called outside start_render_pass.")
}

/// Retains the native allocation behind one tracked use until the command completes.
///
/// Drawables need nothing here: only the present resolve writes one, and its command retains the drawable.
fn retain_tracked_use(
	device: &RecordingDevice<'_>,
	acceleration_structures: &crate::backends::metal::resources::acceleration_structures::AccelerationStructures,
	command_buffer: &mut queue::NativeCommand,
	resource_use: &synchronization::MetalResourceUse,
) {
	match resource_use.key {
		synchronization::MetalResourceKey::Buffer(handle) => {
			command_buffer.retain_allocation(&*device.buffers.resource(handle).buffer);
		}
		synchronization::MetalResourceKey::Image(handle) => {
			command_buffer.retain_allocation(&*device.images.resource(handle).texture);
		}
		synchronization::MetalResourceKey::GroupHeap(_) => {
			let member = resource_use.member.expect(
				"Metal image-group use has no member. The most likely cause is that a heap use was built outside in_group_memory.",
			);
			command_buffer.retain_allocation(&*device.images.resource(member).texture);
		}
		// The commands that use bottom-level structures retain the ones they name, since the key spans all of them.
		synchronization::MetalResourceKey::BottomLevelAccelerationStructures => {}
		synchronization::MetalResourceKey::TopLevelAccelerationStructure { handle, copy } => {
			let handle = graphics_hardware_interface::TopLevelAccelerationStructureHandle::from_bits(handle);
			command_buffer.retain_allocation(&**acceleration_structures.top_level_copy(handle, copy));
		}
		synchronization::MetalResourceKey::SwapchainDrawable(_) => {}
	}
}
