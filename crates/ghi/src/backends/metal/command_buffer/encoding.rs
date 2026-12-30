#![expect(
	clippy::disallowed_types,
	reason = "Not given one owner yet; see \"Give the remaining shared state one owner\" in todo.md"
)]
use super::*;

impl CommandBufferRecording<'_> {
	/// Returns, for each descriptor set the pipeline declares, the bound set created from the same layout.
	///
	/// # Panics
	///
	/// Panics when no bound set was created from a layout the pipeline declares.
	fn resolve_pipeline_sets(&self, layout: &PipelineLayout) -> SmallVec<[DescriptorSetHandle; 4]> {
		layout
			.sets
			.iter()
			.map(|set| {
				crate::resources::shader::resolve_bound_set(&set.layout, &self.bound_descriptor_sets, |(handle, _)| {
					self.commit.descriptor_sets.resource(handle).layout.identity()
				})
				.0
			})
			.collect()
	}

	/// Returns the GPU address of an argument buffer that holds `set_handle` as it is now, and keeps the buffer until
	/// the command completes.
	///
	/// A set keeps a small ring of reusable `MTLBuffer` snapshots, so binding an unchanged set costs nothing, and
	/// modifying a set while an earlier command still reads the previous snapshot reuses an idle buffer from the ring
	/// instead of allocating a new `MTLBuffer` and dirtying queue residency.
	///
	/// The set keeps the resources it names alive and resident itself, see [`DescriptorSet`], so the command retains
	/// none of them. Samplers live as long as the context.
	#[expect(
		clippy::arc_with_non_send_sync,
		reason = "the context that owns the snapshot moves between threads under `unsafe impl Send`, so its count stays atomic"
	)]
	fn descriptor_set_argument_buffer(&mut self, set_handle: DescriptorSetHandle) -> mtl::MTLGPUAddress {
		let Self {
			device,
			commit,
			command_buffer,
			..
		} = self;
		let descriptor_set = commit.descriptor_sets.resource_mut(set_handle);
		let version = descriptor_set.version;
		let words = &descriptor_set.words;
		// Copies the set's entries into `buffer`, which must have room for all of them and no reader.
		let copy_words = |buffer: &ProtocolObject<dyn mtl::MTLBuffer>| {
			// SAFETY: The buffer was allocated with room for every entry, and no command reads it.
			unsafe { std::ptr::copy_nonoverlapping(words.as_ptr(), buffer.contents().as_ptr().cast::<u64>(), words.len()) };
		};

		// Prefer an already-current snapshot, then any idle snapshot in the ring, allocating only when every existing
		// snapshot is still held by an in-flight command.
		let slot_index = if let Some(index) = descriptor_set
			.argument_buffers
			.iter()
			.position(|snapshot| snapshot.version == version)
		{
			index
		} else if let Some((index, snapshot)) = descriptor_set
			.argument_buffers
			.iter_mut()
			.enumerate()
			.find_map(|(index, snapshot)| std::sync::Arc::get_mut(snapshot).map(|snapshot| (index, snapshot)))
		{
			copy_words(&snapshot.buffer);
			snapshot.version = version;
			index
		} else {
				let length = std::mem::size_of_val(words.as_slice()).max(std::mem::size_of::<u64>());
				let buffer = device
					.metal_device
					.newBufferWithLength_options(length, mtl::MTLResourceOptions::StorageModeShared)
					.expect(
						"Metal argument buffer allocation failed. The most likely cause is that the device is out of memory.",
					);
				if device.debug_labels {
					buffer.setLabel(Some(&NSString::from_str(descriptor_set.layout.name())));
				}
				copy_words(&buffer);
			let index = descriptor_set.argument_buffers.len();
			descriptor_set.argument_buffers.push(std::sync::Arc::new(ArgumentBufferSnapshot {
				version,
				address: buffer.gpuAddress(),
				buffer,
			}));
			index
		};

		let snapshot = &descriptor_set.argument_buffers[slot_index];
		// Binding the set again in this recording, as each pipeline that reads it does, retains nothing.
		let reader = Some((slot_index, commit.queue_handle, command_buffer.serial()));
		if descriptor_set.argument_buffer_reader != reader {
			command_buffer.retain_argument_buffer(snapshot);
			descriptor_set.argument_buffer_reader = reader;
		}
		snapshot.address
	}

	/// Binds the descriptor sets the pipeline declares to the active encoder's stage tables, and returns the binding
	/// the encoder now references.
	///
	/// Each pipeline set is matched to the bound set created from its layout, so the order sets were bound in does
	/// not matter, and a bound set the pipeline does not declare is left alone.
	fn apply_argument_buffers(
		&mut self,
		pipeline_handle: graphics_hardware_interface::PipelineHandle,
	) -> AppliedDescriptorBinding {
		// The pipelines outlive the recording, so the layout does not borrow it.
		let pipelines = self.device.pipelines;
		let layout = &pipelines[pipeline_handle.index() as usize].layout;
		let resolved = self.resolve_pipeline_sets(layout);
		// Validation scans every resource the pipeline uses, so only debug builds pay for it.
		if cfg!(debug_assertions) {
			self.validate_bound_descriptor_sets(layout, &resolved);
		}

		let compute = matches!(self.encoder_state().encoder, ActiveEncoder::Compute(_));
		let mut tables = SmallVec::<[u32; 4]>::new();
		for (set, &set_handle) in layout.sets.iter().zip(&resolved) {
			let address = self.descriptor_set_argument_buffer(set_handle);
			for &(stages, binding) in &set.bindings {
				if compute {
					// A ray tracing pipeline binds its sets for its ray generation kernel, which hands their addresses
					// to the closest-hit functions it calls, so every set binding of either kind names a stage here.
					if stages.intersects(crate::Stages::COMPUTE | crate::Stages::RAYGEN) {
						self.set_stage_buffer_address(ArgumentTableStage::Compute, binding, address);
					}
					continue;
				}
				for (stage, table_stage) in [
					(crate::Stages::TASK, ArgumentTableStage::Object),
					(crate::Stages::MESH, ArgumentTableStage::Mesh),
					(crate::Stages::VERTEX, ArgumentTableStage::Vertex),
					(crate::Stages::FRAGMENT, ArgumentTableStage::Fragment),
					(crate::Stages::TILE, ArgumentTableStage::Tile),
				] {
					if stages.intersects(stage) {
						self.set_stage_buffer_address(table_stage, binding, address);
					}
				}
			}
			tables.push(self.track_set_uses(set, set_handle));
		}

		// Sets that reach the same memory, with a write among them, are planned as one table.
		let tracked = &self.encoder_state().tables;
		let conflict = tables.iter().enumerate().any(|(index, &table)| {
			tables[index + 1..]
				.iter()
				.any(|&other| tracked[table as usize].uses.conflicts_with(&tracked[other as usize].uses))
		});
		let merged = conflict.then(|| {
			synchronization::TrackedTable::new(std::sync::Arc::new(synchronization::DescriptorUses::merged(
				tables.iter().map(|&table| &*tracked[table as usize].uses),
			)))
		});

		AppliedDescriptorBinding {
			key: DescriptorBindingKey {
				pipeline: pipeline_handle,
				sets: self.bound_descriptor_sets.clone(),
			},
			tables,
			merged,
		}
	}

	/// Returns the index, among the tables the active encoder tracks, of the resource uses of the bound set
	/// `set_handle` as the pipeline set `set` uses it.
	///
	/// Pipelines that use a set the same way share its uses, so the encoder plans the set's reads once however many
	/// of them bind it. The set keeps the uses of each way a pipeline uses it while it keeps its version, and builds
	/// them again after a write.
	fn track_set_uses(&mut self, set: &PipelineSet, set_handle: DescriptorSetHandle) -> u32 {
		let descriptor_set = self.commit.descriptor_sets.resource_mut(set_handle);
		let version = descriptor_set.version;
		let retained = descriptor_set.uses.iter().position(|uses| uses.usage == set.usage);
		let uses = match retained {
			Some(index) if descriptor_set.uses[index].version == version => descriptor_set.uses[index].uses.clone(),
			_ => {
				// The uses of the version before are built again in their own storage once no encoder tracks them.
				let storage = retained
					.and_then(|index| std::sync::Arc::get_mut(&mut descriptor_set.uses[index].uses))
					.map(synchronization::DescriptorUses::take_storage)
					.unwrap_or_default();
				let uses = std::sync::Arc::new(self.resolve_set_uses(set, set_handle, storage));
				let entry = SetUses {
					usage: set.usage,
					version,
					uses: uses.clone(),
				};
				let retained_uses = &mut self.commit.descriptor_sets.resource_mut(set_handle).uses;
				match retained {
					Some(index) => retained_uses[index] = entry,
					None => retained_uses.push(entry),
				}
				uses
			}
		};
		let tables = &mut self.encoder_state_mut().tables;
		let index = tables
			.iter()
			.position(|table| std::sync::Arc::ptr_eq(&table.uses, &uses))
			.unwrap_or_else(|| {
				tables.push(synchronization::TrackedTable::new(uses));
				tables.len() - 1
			});
		index as u32
	}

	/// Resolves the resource accesses of a pipeline that uses the bound set `set_handle` as `set` describes.
	///
	/// Only the resources the pipeline's shaders use are accesses, with the access the layout declares for them. The
	/// table is built in `uses`, whose contents are discarded.
	fn resolve_set_uses(
		&self,
		set: &PipelineSet,
		set_handle: DescriptorSetHandle,
		mut uses: SmallVec<[synchronization::MetalResourceUse; 16]>,
	) -> synchronization::DescriptorUses {
		let descriptor_set = self.commit.descriptor_sets.resource(set_handle);
		uses.clear();
		for resource in &set.resources {
			let stages = synchronization::to_metal_stages(resource.stages);
			let access = resource.descriptor.access();
			for descriptor in descriptor_set
				.resource_descriptors(resource.resource_index)
				.iter()
				.flatten()
				.copied()
			{
				let resource_use = match descriptor {
					Descriptor::Buffer { buffer } => {
						let size = self.device.buffers.resource(buffer).size;
						synchronization::MetalResourceUse::buffer(buffer, 0, size, stages, access)
					}
					Descriptor::Image {
						image,
						mip_level,
						array_layer,
						..
					} => {
						// Track the mip the view reads, which is the last one when the descriptor names a mip past the chain.
						let description = &self.device.images.resource(image).description;
						let mip_level = mip_level.map(|mip_level| description.viewed_mip(mip_level));
						synchronization::MetalResourceUse::image(image, mip_level, array_layer, stages, access)
					}
					Descriptor::CombinedImageSampler { image, .. } => {
						synchronization::MetalResourceUse::image(image, None, None, stages, access)
					}
					Descriptor::Swapchain { handle } => {
						let surface = self.swapchain_surface(handle).expect(MISSING_SURFACE);
						surface.resource_use(None, stages, access)
					}
					Descriptor::TopLevelAccelerationStructure { handle, copy } => {
						synchronization::MetalResourceUse::top_level(handle, copy, stages, access)
					}
					Descriptor::Sampler { .. } => continue,
				};
				let resource_use = resource_use.in_group_memory(self.device.images);
				// A texture table often names one placeholder in a run of elements, which is one access.
				if uses.last() != Some(&resource_use) {
					uses.push(resource_use);
				}
			}
		}
		synchronization::DescriptorUses::new(uses)
	}

	/// Sets the bound pipeline's native state on the active encoder when the encoder does not hold it yet.
	fn apply_bound_pipeline(&mut self) {
		let Self {
			device,
			command_buffer,
			bound_pipeline,
			encoder,
			..
		} = self;
		let pipeline_handle = bound_pipeline.expect(
			"No pipeline bound. The most likely cause is that a draw or dispatch was recorded before binding a pipeline.",
		);
		let state = encoder.as_mut().expect(
			"No active Metal encoder. The most likely cause is that a draw or dispatch was recorded after its encoder ended.",
		);
		if state.pipeline == Some(pipeline_handle) {
			return;
		}

		match (&state.encoder, &device.pipelines[pipeline_handle.index() as usize].pipeline) {
			// A ray tracing pipeline is its ray generation kernel; its trace binds the closest hits the kernel calls.
			(
				ActiveEncoder::Compute(encoder),
				PipelineState::Compute {
					state: pipeline_state, ..
				}
				| PipelineState::RayTracing {
					state: pipeline_state, ..
				},
			) => {
				command_buffer.retain_allocation(&**pipeline_state);
				encoder.setComputePipelineState(pipeline_state);
			}
			(
				ActiveEncoder::Render(RenderPass {
					encoder,
					has_read_only_depth,
					..
				}),
				PipelineState::Raster(raster),
			) => {
				assert!(
					!(*has_read_only_depth && raster.depth_write),
					"Metal raster pipeline enables depth writes inside a render pass with a read-only depth attachment. The most likely cause is binding a depth-writing pipeline after AttachmentInformation::read_only. Set depth_write(false) on the pipeline."
				);
				command_buffer.retain_allocation(&*raster.state);
				encoder.setFrontFacingWinding(utils::winding(raster.face_winding));
				encoder.setCullMode(utils::cull_mode(raster.cull_mode));
				encoder.setTriangleFillMode(utils::fill_mode(raster.fill_mode));
				encoder.setDepthStencilState(raster.depth_stencil_state.as_deref());
				encoder.setRenderPipelineState(&raster.state);
			}
			(ActiveEncoder::Render(RenderPass { encoder, .. }), PipelineState::Tile(tile)) => {
				command_buffer.retain_allocation(&*tile.state);
				encoder.setRenderPipelineState(&tile.state);
			}
			(ActiveEncoder::Compute(_), PipelineState::Raster(_) | PipelineState::Tile(_)) => panic!(
				"Cannot dispatch a raster or tile Metal pipeline on a compute encoder. The most likely cause is that its handle was passed to bind_compute_pipeline. Record a tile pipeline with start_tile_pass."
			),
			(ActiveEncoder::Render(_), PipelineState::Compute { .. } | PipelineState::RayTracing { .. }) => panic!(
				"Cannot draw with a non-raster Metal pipeline. The most likely cause is that a compute or ray tracing pipeline handle was passed to bind_raster_pipeline.",
			),
		}
		state.pipeline = Some(pipeline_handle);
	}

	/// Refreshes any swapchain-bound entries in `set_handle` lazily when this recording binds the set, and retains the
	/// active swapchain texture only on this command buffer's queue.
	///
	/// Passes that never bind a swapchain descriptor set (including render-target-only terminal passes and idle overlay
	/// sets) skip this completely, and compute queues never pin swapchain drawables.
	fn refresh_swapchain_descriptors(&mut self, set_handle: DescriptorSetHandle) {
		let descriptor_set = self.commit.descriptor_sets.resource_mut(set_handle);
		if descriptor_set.swapchain_elements.is_empty() {
			return;
		}
		let sequence = descriptor_set.sequence as usize;
		let mut changed = false;
		for (word, _, swapchain_handle, encoded_generation) in &mut descriptor_set.swapchain_elements {
			let swapchain = &self.device.swapchains[swapchain_handle.index() as usize];
			let generation = swapchain.drawable_generation[sequence];
			let resource_id = if swapchain.direct_drawable[sequence] {
				if let Some(drawable) = &swapchain.drawables[sequence] {
					self.command_buffer.retain_drawable(drawable.as_ref());
					resources::state::resource_id(drawable.texture().gpuResourceID())
				} else {
					0
				}
			} else if let Some(image) = swapchain.images[sequence] {
				let texture = &self.device.images.resource(image).texture;
				self.command_buffer.retain_allocation(&**texture);
				resources::state::resource_id(texture.gpuResourceID())
			} else {
				0
			};
			if *encoded_generation != generation || descriptor_set.words[*word] != resource_id {
				descriptor_set.words[*word] = resource_id;
				*encoded_generation = generation;
				changed = true;
			}
		}
		if changed {
			descriptor_set.version = descriptor_set.version.wrapping_add(1);
		}
	}

	/// Binds descriptor sets once per pipeline, set version, and native encoder.
	fn apply_bound_descriptors(&mut self) {
		// Refreshing swapchain-bound entries lazily and updating retained-set versions makes writes and new drawables
		// visible before execution without rewriting idle descriptor sets during drawable acquisition.
		let count = self.bound_descriptor_sets.len();
		for index in 0..count {
			let handle = self.bound_descriptor_sets[index].0;
			self.refresh_swapchain_descriptors(handle);
			self.bound_descriptor_sets[index].1 = self.commit.descriptor_sets.resource(handle).version;
		}
		let pipeline_handle = self.bound_pipeline.expect(
			"No pipeline bound. The most likely cause is that a draw or dispatch was recorded before binding a pipeline.",
		);
		// The encoder's tables are current when they name this pipeline and the bound sets at their current versions.
		if self
			.encoder_state()
			.descriptors
			.as_ref()
			.is_some_and(|applied| applied.key.pipeline == pipeline_handle && applied.key.sets == self.bound_descriptor_sets)
		{
			return;
		}

		let applied = self.apply_argument_buffers(pipeline_handle);
		self.encoder_state_mut().descriptors = Some(applied);
	}

	/// Restores encoder-local state and synchronizes only the resources the next draw or dispatch consumes.
	fn prepare_command(&mut self, additional_uses: impl IntoIterator<Item = synchronization::MetalResourceUse>) {
		self.apply_bound_pipeline();
		self.apply_bound_descriptors();
		self.consume_resources_with_descriptors(true, additional_uses);
		self.flush_push_constants();
	}

	/// Prepares the next dispatch on the compute encoder, starting one when needed.
	pub(super) fn prepare_dispatch(&mut self, additional_uses: impl IntoIterator<Item = synchronization::MetalResourceUse>) {
		self.ensure_compute_encoder();
		self.prepare_command(additional_uses);
	}

	/// Records that the render pass just begun writes `attachments`, each an attachment and the image it targets, at
	/// `stages`.
	///
	/// It keeps the attachments' first accesses for the pass's first command, see [`Self::prepare_draw`], marks the
	/// image-group members the pass clears or discards as holding new contents, and keeps the writes that every
	/// command of the pass records.
	pub(super) fn track_render_attachments<'a>(
		&mut self,
		attachments: impl IntoIterator<Item = (&'a graphics_hardware_interface::AttachmentInformation, &'a Surface)>,
		stages: mtl::MTLStages,
	) {
		let mut initial_uses = SmallVec::<[synchronization::MetalResourceUse; 8]>::new();
		let mut final_uses = SmallVec::<[synchronization::MetalResourceUse; 8]>::new();
		for (attachment, surface) in attachments {
			let resource_use = |access| surface.resource_use(attachment.layer, stages, access);
			if attachment.read_only {
				// A read-only depth attachment is never written by the pass, so simultaneous shader reads share READ access with zero hazard.
				initial_uses.push(resource_use(crate::AccessPolicies::READ));
				continue;
			}
			let initial_access = crate::AccessPolicies::WRITE
				| if attachment.loads() {
					crate::AccessPolicies::READ
				} else {
					crate::AccessPolicies::NONE
				};
			initial_uses.push(resource_use(initial_access));
			final_uses.push(resource_use(crate::AccessPolicies::WRITE).in_group_memory(self.device.images));
			// A pass that clears or discards an attachment gives an image-group member new contents.
			if let (ImageOrSwapchain::Image(image), false) = (attachment.target, attachment.loads()) {
				self.commit.image_groups.initialize(image);
			}
		}
		// Every command records the same attachment writes, so they are consolidated once for the whole pass.
		synchronization::MetalResourceTracker::consolidate_in_place(&mut final_uses);
		let pass = self.render_pass_mut("a render pass");
		pass.attachment_uses = initial_uses;
		pass.attachment_writes = final_uses;
	}

	/// Prepares the next draw in the open render pass; `operation` names the draw call if no pass is open.
	///
	/// The pass's first command also consumes the attachments' first accesses. Nothing between the pass's start and
	/// its first command runs on the GPU, so the barrier they need can wait until then and share the command's own.
	pub(super) fn prepare_draw(
		&mut self,
		operation: &str,
		additional_uses: impl IntoIterator<Item = synchronization::MetalResourceUse>,
	) {
		let attachment_uses = std::mem::take(&mut self.render_pass_mut(operation).attachment_uses);
		self.prepare_command(additional_uses.into_iter().chain(attachment_uses));
	}

	/// Encodes one render-pass clear for a compatible group of color and depth images.
	pub(super) fn encode_image_clear_batch(&mut self, images: &[(ImageHandle, graphics_hardware_interface::ClearValue)]) {
		let Some((first_handle, _)) = images.first() else {
			return;
		};
		let first_image = self.device.images.resource(*first_handle);
		let rpd = mtl::MTL4RenderPassDescriptor::new();
		if first_image.description.array_layers > 1 {
			rpd.setRenderTargetArrayLength(first_image.description.array_layers as _);
		}

		let mut color_index = 0;
		for (handle, clear_value) in images {
			let image = self.device.images.resource(*handle);
			attach(
				&rpd,
				&mut color_index,
				&image.texture,
				// A clear batch attaches images, not render-pass attachments, so their format decides the slot.
				image.description.format.is_depth(),
				*clear_value,
				mtl::MTLLoadAction::Clear,
				mtl::MTLStoreAction::Store,
			);
		}

		let encoder = self.command_buffer.renderCommandEncoderWithDescriptor(&rpd).expect(
			"Metal render command encoder creation failed. The most likely cause is that the command buffer could not start an image clear pass.",
		);
		let extent = first_image.description.extent;
		self.begin_encoder(
			ActiveEncoder::Render(RenderPass::new(encoder, extent)),
			"Clear",
			images.iter().map(|(handle, _)| SurfaceResource::Image(*handle)),
		);
		self.consume_resources(images.iter().map(|(handle, _)| {
			synchronization::MetalResourceUse::image(
				*handle,
				Some(0),
				None,
				mtl::MTLStages::Fragment,
				crate::AccessPolicies::WRITE,
			)
		}));
		self.end_encoder();
	}
}
