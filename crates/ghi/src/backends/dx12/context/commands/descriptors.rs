use super::super::*;

/// The `DescriptorAliasState` enum records the enhanced-barrier contract required by one shader-visible alias.
#[derive(Clone, Copy, Debug)]
pub(in super::super) enum DescriptorAliasState {
	Buffer(BufferBarrierState),
	Texture(TextureBarrierState),
}

impl DescriptorAliasState {
	/// Merges compatible aliases: buffer reads (or combined buffer accesses in render pass upfront transitions), and
	/// texture views whose layouts one layout serves.
	fn merge(&mut self, other: Self, key: impl std::fmt::Debug, allow_buffer_rw_union: bool) {
		match (self, other) {
			(Self::Buffer(current), Self::Buffer(other)) => {
				if !allow_buffer_rw_union {
					assert!(
						current.access != D3D12_BARRIER_ACCESS_UNORDERED_ACCESS
							&& other.access != D3D12_BARRIER_ACCESS_UNORDERED_ACCESS,
						"Incompatible DX12 buffer descriptor aliases. The most likely cause is that one whole buffer was bound simultaneously for overlapping shader reads and writes. See https://microsoft.github.io/DirectX-Specs/d3d/D3D12EnhancedBarriers.html#single-queue-simultaneous-access."
					);
				}
				current.sync |= other.sync;
				current.access |= other.access;
			}
			(Self::Texture(current), Self::Texture(other)) => {
				let shader_access = |layout| {
					matches!(
						layout,
						D3D12_BARRIER_LAYOUT_SHADER_RESOURCE
							| D3D12_BARRIER_LAYOUT_UNORDERED_ACCESS
							| D3D12_BARRIER_LAYOUT_DIRECT_QUEUE_COMMON
					)
				};
				let compatible =
					current.layout == other.layout || (shader_access(current.layout) && shader_access(other.layout));
				assert!(
					compatible,
					"Incompatible DX12 image descriptor aliases: {key:?} is bound in layouts {:?} and {:?}. The most likely cause is that the bound sets use one image both through shader views and in a fixed-function role. Bind it in one role per pass. See https://microsoft.github.io/DirectX-Specs/d3d/D3D12EnhancedBarriers.html#layout-access-compatibility.",
					current.layout, other.layout,
				);
				if current.layout != other.layout {
					current.layout = D3D12_BARRIER_LAYOUT_DIRECT_QUEUE_COMMON;
				}
				current.sync |= other.sync;
				current.access |= other.access;
			}
			_ => unreachable!("A DX12 descriptor alias key cannot identify both a buffer and an image."),
		}
	}
}

const DESCRIPTOR_LINEAR_SEARCH_LIMIT: usize = 32;

/// The `DescriptorRequirement` struct groups compatible shader uses of one native resource into one barrier.
pub(in super::super) struct DescriptorRequirement {
	pub(in super::super) resource: ID3D12Resource,
	/// The image whose state tracking the barrier updates, or `None` for a buffer.
	pub(in super::super) image: Option<crate::BaseImageHandle>,
	pub(in super::super) state: DescriptorAliasState,
	/// Whether any descriptor that names the resource may write it.
	pub(in super::super) writes: bool,
}

/// The `DescriptorRequirementCollection` struct merges the requirements of large descriptor tables without quadratic
/// native-resource scans, and keeps small tables allocation-free.
#[derive(Default)]
pub(in super::super) struct DescriptorRequirementCollection {
	/// The requirements by native resource key.
	pub(in super::super) entries: SmallVec<[(usize, DescriptorRequirement); DESCRIPTOR_LINEAR_SEARCH_LIMIT]>,
	/// The position of each key in `entries`, built once the table outgrows a linear search.
	indices: Option<HashMap<usize, usize>>,
}

impl DescriptorRequirementCollection {
	/// Empties the collected requirements while keeping the backing storage and index map capacity for reuse.
	pub(crate) fn clear(&mut self) {
		self.entries.clear();
		if let Some(indices) = &mut self.indices {
			indices.clear();
		}
	}

	/// Merges one requirement into the one of its native resource, or adds it.
	pub(in super::super) fn merge_or_insert(
		&mut self,
		key: usize,
		requirement: DescriptorRequirement,
		allow_buffer_rw_union: bool,
	) {
		let existing_index = match &self.indices {
			Some(indices) => indices.get(&key).copied(),
			None => self.entries.iter().position(|(entry_key, _)| *entry_key == key),
		};
		if let Some(existing_index) = existing_index {
			let existing = &mut self.entries[existing_index].1;
			existing.state.merge(requirement.state, key, allow_buffer_rw_union);
			existing.writes |= requirement.writes;
			return;
		}

		let index = self.entries.len();
		if let Some(indices) = self.indices.as_mut() {
			indices.insert(key, index);
		} else if index == DESCRIPTOR_LINEAR_SEARCH_LIMIT {
			// Build the index once. Typical descriptor tables remain entirely inline.
			let mut indices = self
				.entries
				.iter()
				.enumerate()
				.map(|(entry_index, (entry_key, _))| (*entry_key, entry_index))
				.collect::<HashMap<_, _>>();
			indices.insert(key, index);
			self.indices = Some(indices);
		}
		self.entries.push((key, requirement));
	}
}

impl Device {
	/// Returns the native list only while its reusable command-buffer handle owns an open recording.
	fn assert_descriptor_recording_open(&self, command_buffer_handle: CommandBufferHandle) {
		let command_buffer = &self.command_buffers[command_buffer_handle.index() as usize];
		assert!(
			command_buffer.lifecycle == CommandBufferLifecycle::Recording && command_buffer.is_open,
			"DX12 descriptors require an open command-buffer recording. The most likely cause is that descriptor barriers or native tables were bound before recording began or after it ended."
		);
	}

	/// Returns, for each set the pipeline's stages read, the logical index into [`Self::descriptor_sets`] of the bound
	/// set created from the same layout.
	///
	/// # Panics
	///
	/// Panics when no bound set, or more than one, was created from a layout the pipeline reads.
	pub(crate) fn resolve_bound_sets(
		&self,
		pipeline_handle: PipelineHandle,
		sets: &[DescriptorSetHandle],
	) -> SmallVec<[usize; 4]> {
		let pipeline = &self.pipelines[pipeline_handle.index() as usize];
		let layout = &self.pipeline_layouts[pipeline.layout.index() as usize];
		layout
			.sets
			.iter()
			.map(|pipeline_set| {
				crate::resources::shader::resolve_bound_set(&pipeline_set.layout, sets, |set| {
					self.descriptor_sets[set.index() as usize].layout.identity()
				})
				.index() as usize
			})
			.collect()
	}

	/// Adds the cached deduplicated consumptions of one set copy (masked by `used_mask`) into `requirements`.
	/// Returns `true` if any texture consumption was skipped because it matched `skip_image_keys`.
	pub(crate) fn collect_set_copy_requirements(
		&self,
		set_index: usize,
		copy_index: usize,
		used_mask: u64,
		pipeline_kind: PipelineKind,
		skip_image_keys: &[usize],
		allow_buffer_rw_union: bool,
		requirements: &mut DescriptorRequirementCollection,
		retained_structures: &mut SmallVec<[ID3D12Resource; 4]>,
	) -> bool {
		let set = &self.descriptor_sets[set_index];
		let copy = &set.copies[copy_index];
		let layout_resources = set.layout.resources();
		let mut skipped_attachment = false;
		for consumption in &copy.consumptions {
			let mut active_mask = consumption.resources & used_mask;
			if active_mask == 0 {
				continue;
			}
			if consumption.acceleration_structure {
				retained_structures.push(consumption.resource.clone());
				continue;
			}
			if consumption.image.is_some() && skip_image_keys.contains(&consumption.resource_key) {
				skipped_attachment = true;
				continue;
			}
			while active_mask != 0 {
				let resource_index = active_mask.trailing_zeros() as usize;
				active_mask &= active_mask - 1;
				let resource_descriptor = layout_resources[resource_index];
				let writes = resource_descriptor.access().intersects(crate::AccessPolicies::WRITE);
				let state = if consumption.image.is_some() {
					DescriptorAliasState::Texture(Self::descriptor_image_state(resource_descriptor, pipeline_kind))
				} else {
					DescriptorAliasState::Buffer(Self::descriptor_buffer_state(resource_descriptor, pipeline_kind))
				};
				requirements.merge_or_insert(
					consumption.resource_key,
					DescriptorRequirement {
						resource: consumption.resource.clone(),
						image: consumption.image,
						state,
						writes,
					},
					allow_buffer_rw_union,
				);
			}
		}
		skipped_attachment
	}

	/// Collects only the dirty consumptions of a settled read-only texture set copy for a raster pass, avoiding O(table)
	/// work when only a handful of bindless textures changed since the previous frame.
	/// Returns `true` if any dirty texture matched `skip_image_keys`.
	pub(crate) fn collect_settled_raster_set_dirty_requirements(
		&mut self,
		set_index: usize,
		copy_index: usize,
		skip_image_keys: &[usize],
		requirements: &mut DescriptorRequirementCollection,
	) -> bool {
		let set = &mut self.descriptor_sets[set_index];
		let copy = &mut set.copies[copy_index];
		let mut skipped_attachment = false;
		let state = DescriptorAliasState::Texture(TextureBarrierState::shader_resource(D3D12_BARRIER_SYNC_ALL_SHADING));
		for dirty_index in copy.dirty_consumptions.drain(..) {
			let Some(consumption) = copy.consumptions.get(dirty_index as usize) else {
				continue;
			};
			let Some(image) = consumption.image else {
				continue;
			};
			if skip_image_keys.contains(&consumption.resource_key) {
				skipped_attachment = true;
				continue;
			}
			requirements.merge_or_insert(
				consumption.resource_key,
				DescriptorRequirement {
					resource: consumption.resource.clone(),
					image: Some(image),
					state,
					writes: false,
				},
				true,
			);
		}
		skipped_attachment
	}

	/// Transitions the resources the bound sets give the pipeline into the states its stages use them in, using each
	/// set copy's incrementally maintained deduplicated consumption list.
	pub(crate) fn flush_pending_descriptor_texture_syncs(
		&mut self,
		command_buffer_handle: CommandBufferHandle,
		pipeline_handle: PipelineHandle,
		sets: &[DescriptorSetHandle],
		copy_key: SetCopyKey,
	) {
		self.assert_descriptor_recording_open(command_buffer_handle);
		let resolved = self.resolve_bound_sets(pipeline_handle, sets);
		for &set_index in &resolved {
			self.prepare_set_for_bind(set_index, copy_key);
		}
		let copy_index = copy_key.index();
		let pipeline = &self.pipelines[pipeline_handle.index() as usize];
		let pipeline_kind = pipeline.kind;
		let layout_handle = pipeline.layout;

		let mut requirements = std::mem::take(
			&mut self.command_buffers[command_buffer_handle.index() as usize].descriptor_requirements_scratch,
		);
		requirements.clear();
		let mut retained_structures = SmallVec::<[ID3D12Resource; 4]>::new();

		let set_count = self.pipeline_layouts[layout_handle.index() as usize].sets.len();
		for position in 0..set_count {
			let used = self.pipeline_layouts[layout_handle.index() as usize].sets[position].used;
			self.collect_set_copy_requirements(
				resolved[position],
				copy_index,
				used,
				pipeline_kind,
				&[],
				false,
				&mut requirements,
				&mut retained_structures,
			);
		}
		for structure in &retained_structures {
			self.retain_command_buffer_resource(command_buffer_handle, structure);
		}

		let mut barriers = EnhancedBarrierBatch::default();
		for (_, requirement) in &requirements.entries {
			match (requirement.image, requirement.state) {
				(None, DescriptorAliasState::Buffer(state)) => {
					self.transition_tracked_buffer_into(&requirement.resource, state, requirement.writes, &mut barriers);
				}
				(Some(image), DescriptorAliasState::Texture(state)) => {
					self.transition_tracked_image_into(image, &requirement.resource, state, requirement.writes, &mut barriers);
				}
				_ => unreachable!("A DX12 descriptor requirement names an image exactly when it holds a texture state."),
			}
		}
		if !requirements.entries.is_empty() {
			self.mark_command_buffer_work(command_buffer_handle);
		}
		requirements.clear();
		self.command_buffers[command_buffer_handle.index() as usize].descriptor_requirements_scratch = requirements;
		if !barriers.is_empty() {
			let command_list = &self.command_buffers[command_buffer_handle.index() as usize].command_list;
			barriers.submit(command_list);
		}
	}

	/// Validates single-resource completeness and rejects bound sets that read an active writable render-pass
	/// attachment, in O(layout_resources + active_attachments) time instead of O(array_elements).
	pub(crate) fn validate_descriptor_binding_contract(
		&self,
		pipeline_handle: PipelineHandle,
		resolved: &[usize],
		copy_index: usize,
		active_attachments: &[(crate::BaseImageHandle, usize, bool)],
	) {
		let pipeline = &self.pipelines[pipeline_handle.index() as usize];
		let layout = &self.pipeline_layouts[pipeline.layout.index() as usize];

		for (pipeline_set, &set_index) in layout.sets.iter().zip(resolved) {
			let set = &self.descriptor_sets[set_index];
			for (resource_index, &resource) in set.layout.resources().iter().enumerate() {
				// An array may be populated in part; a single resource a stage uses must be written.
				if pipeline_set.used & (1 << resource_index) == 0 || resource.count() != 1 {
					continue;
				}
				assert!(
					set.descriptors[set.layout.element_base(resource_index) as usize].is_some(),
					"Missing descriptor at resource slot {} of layout `{}`. The most likely cause is that a resource the pipeline uses was not written before rendering. Write the resource into the set before binding it.",
					resource.slot().index(),
					set.layout.name(),
				);
			}

			if active_attachments.is_empty() {
				continue;
			}
			let copy = &set.copies[copy_index];
			for &(_, attachment_key, read_only) in active_attachments {
				let Some(pos) = copy.find_consumption(attachment_key) else {
					continue;
				};
				let mut used = copy.consumptions[pos].resources & pipeline_set.used;
				if used == 0 {
					continue;
				}
				if !read_only {
					panic!(
						"Incompatible DX12 attachment and descriptor aliases. The most likely cause is that one whole image was bound simultaneously as an attachment and shader resource. See https://microsoft.github.io/DirectX-Specs/d3d/D3D12EnhancedBarriers.html#layout-access-compatibility."
					);
				}
				while used != 0 {
					let resource_index = used.trailing_zeros() as usize;
					used &= used - 1;
					assert!(
						!set.layout.resources()[resource_index]
							.access()
							.intersects(crate::AccessPolicies::WRITE),
						"Incompatible DX12 attachment and descriptor aliases. The most likely cause is that a read-only depth attachment was bound simultaneously as a writable storage image. See https://microsoft.github.io/DirectX-Specs/d3d/D3D12EnhancedBarriers.html#layout-access-compatibility."
					);
				}
			}
		}
	}

	/// Validates native allocation requirements that are stricter than retained descriptor kinds.
	pub(crate) fn validate_descriptor_resource(&self, shader_resource: ShaderResourceDescriptor, retained: RetainedDescriptor) {
		match retained.descriptor {
			WriteData::Buffer { handle } if shader_resource.kind() == ResourceKind::UniformBuffer => {
				let buffer = self.buffer(handle);
				assert!(
					buffer.uses.intersects(Uses::Uniform),
					"Invalid DX12 uniform-buffer descriptor. The most likely cause is that the buffer was not created with uniform usage."
				);
				assert!(
					buffer.size != 0 && buffer.size <= 64 * 1024,
					"Invalid DX12 constant-buffer view size. The most likely cause is that the requested range is empty or exceeds the 64-KiB shader-visible constant-buffer limit. See https://learn.microsoft.com/en-us/windows/win32/direct3d12/constants."
				);
			}
			WriteData::Buffer { handle, .. } if shader_resource.kind() == ResourceKind::StorageBuffer => {
				let buffer = self.buffer(handle);
				assert!(
					buffer.uses.intersects(Uses::Storage),
					"Invalid DX12 storage-buffer descriptor. The most likely cause is that the buffer was not created with storage usage."
				);
			}
			WriteData::Image { handle, array_layer, .. } => {
				self.validate_image_descriptor_resource(shader_resource, handle, array_layer)
			}
			WriteData::CombinedImageSampler { image_handle, .. } => {
				self.validate_image_descriptor_resource(shader_resource, image_handle, None)
			}
			_ => {}
		}
	}

	/// Validates image usage, dimension metadata, and an optional selected layer.
	///
	/// A selected mip needs no check: a mip past the chain views the last mip.
	pub(crate) fn validate_image_descriptor_resource(
		&self,
		shader_resource: ShaderResourceDescriptor,
		image_handle: crate::BaseImageHandle,
		layer: Option<u32>,
	) {
		let image = self
			.images
			.get(image_handle.index() as usize)
			.expect("Invalid DX12 image descriptor. The most likely cause is that the retained image handle is stale.");
		// A zero-sized image has no memory yet, so its descriptor is a null view that reads zeros. Passes bind such images
		// for sources they skip this frame, behind a flag the shader reads.

		if shader_resource.texture_view() == TextureViewTypes::Texture3D {
			assert!(
				image.is_3d && image.array_layers == 1 && layer.is_none(),
				"Invalid DX12 Texture3D descriptor view. The most likely cause is that the image is 2D, has array metadata, or selects a 2D array layer."
			);
		} else {
			assert!(
				!image.is_3d,
				"Invalid DX12 2D descriptor view. The most likely cause is that a Texture3D image was bound to a 2D, array, or cubemap shader resource."
			);
		}
		if shader_resource.texture_view() == TextureViewTypes::TextureCubeArray {
			assert!(
				layer.is_none() && image.array_layers > 0 && image.array_layers.is_multiple_of(6),
				"Invalid DX12 cube-array descriptor view. The most likely cause is that the image layer count is not divisible by six."
			);
		}
		let required_use = Self::descriptor_image_use(shader_resource);
		assert!(
			required_use.is_empty() || image.uses.intersects(required_use),
			"Invalid DX12 image descriptor usage. The most likely cause is that the image was not created for the shader resource kind declared by the active pipeline."
		);
		if shader_resource.kind() == ResourceKind::StorageImage {
			self.validate_typed_uav_format_support(image.format, shader_resource.access());
		}
		if let Some(layer) = layer {
			assert!(
				shader_resource.texture_view() == TextureViewTypes::Texture2DArray,
				"Invalid DX12 selected-layer descriptor. The most likely cause is that the shader resource declares Texture2D instead of Texture2DArray."
			);
			assert!(
				layer < image.array_layers.max(1),
				"Invalid DX12 image descriptor layer. The most likely cause is that the selected layer exceeds the image array size."
			);
		} else if shader_resource.texture_view() == TextureViewTypes::Texture2D {
			assert!(
				image.array_layers <= 1,
				"Invalid DX12 Texture2D descriptor view. The most likely cause is that an array image requires Texture2DArray metadata."
			);
		}
	}

	/// Gives the pipeline's stages the bound sets: materializes stale descriptors, validates the binding contract, and
	/// writes each stage's set bases into its root constants only when they differ from `cached_stage_bases`.
	pub(crate) fn bind_descriptor_sets_native(
		&mut self,
		command_buffer_handle: CommandBufferHandle,
		pipeline_handle: PipelineHandle,
		sets: &[DescriptorSetHandle],
		copy_key: SetCopyKey,
		active_attachments: &[(crate::BaseImageHandle, usize, bool)],
		cached_stage_bases: &mut SmallVec<[(u32, u32, [u32; 32]); 3]>,
	) {
		self.assert_descriptor_recording_open(command_buffer_handle);
		let resolved = self.resolve_bound_sets(pipeline_handle, sets);
		for &set_index in &resolved {
			self.prepare_set_for_bind(set_index, copy_key);
		}
		let copy_index = copy_key.index();
		self.validate_descriptor_binding_contract(pipeline_handle, &resolved, copy_index, active_attachments);

		let pipeline = &self.pipelines[pipeline_handle.index() as usize];
		let compute_root = matches!(pipeline.kind, PipelineKind::Compute | PipelineKind::RayTracing);
		let layout = &self.pipeline_layouts[pipeline.layout.index() as usize];
		let command_list = &self.command_buffers[command_buffer_handle.index() as usize].command_list;
		for (stage_idx, stage) in layout.stages.iter().enumerate() {
			// Set `s` keeps its resource base at value `2s` and its sampler base after it; sets the stage doesn't read
			// and the padding of the last `uint4` stay zero.
			let mut bases = [0u32; 32];
			for (position, set) in stage.sets.iter().enumerate() {
				if let Some(set) = set {
					let descriptor_set = &self.descriptor_sets[resolved[*set as usize]];
					bases[position * 2] = descriptor_set.copies[copy_index].resource_base;
					bases[position * 2 + 1] = descriptor_set.sampler_base;
				}
			}
			let count = Self::set_base_dwords(stage.sets.len());
			if cached_stage_bases.get(stage_idx).is_some_and(|&(param, cached_count, cached)| {
				param == stage.root_parameter && cached_count == count && cached[..count as usize] == bases[..count as usize]
			}) {
				continue;
			}
			unsafe {
				if compute_root {
					command_list.SetComputeRoot32BitConstants(stage.root_parameter, count, bases.as_ptr().cast(), 0);
				} else {
					command_list.SetGraphicsRoot32BitConstants(stage.root_parameter, count, bases.as_ptr().cast(), 0);
				}
			}
			if stage_idx < cached_stage_bases.len() {
				cached_stage_bases[stage_idx] = (stage.root_parameter, count, bases);
			} else {
				cached_stage_bases.push((stage.root_parameter, count, bases));
			}
		}
		cached_stage_bases.truncate(layout.stages.len());
	}

	pub(crate) fn write_push_constants_native(
		&self,
		command_buffer_handle: CommandBufferHandle,
		pipeline_handle: PipelineHandle,
		offset: u32,
		bytes: &[u8],
	) {
		let pipeline = &self.pipelines[pipeline_handle.index() as usize];
		let layout = &self.pipeline_layouts[pipeline.layout.index() as usize];
		let Some(root_parameter_index) = layout.push_constant_root else {
			return;
		};

		assert!(
			offset.is_multiple_of(4) && bytes.len().is_multiple_of(4),
			"Invalid DX12 push-constant write alignment. The most likely cause is that the offset or data size is not a multiple of four bytes."
		);
		if bytes.is_empty() {
			return;
		}
		let byte_count = u32::try_from(bytes.len()).expect(
			"Invalid DX12 push-constant write size. The most likely cause is that the data exceeds the addressable root-constant range.",
		);
		let end = offset.checked_add(byte_count).expect(
			"Invalid DX12 push-constant write range. The most likely cause is that the offset and data size overflow the root-constant range.",
		);
		assert!(
			layout
				.push_constant_ranges
				.iter()
				.any(|range| offset >= range.offset && end <= range.offset.saturating_add(range.size)),
			"Invalid DX12 push-constant write range. The most likely cause is that no active pipeline range contains the requested bytes.",
		);

		let destination_offset = offset / 4;
		let word_count = byte_count / 4;
		let compute_root = matches!(pipeline.kind, PipelineKind::Compute | PipelineKind::RayTracing);
		let command_list = &self.command_buffers[command_buffer_handle.index() as usize].command_list;
		unsafe {
			if compute_root {
				command_list.SetComputeRoot32BitConstants(
					root_parameter_index,
					word_count,
					bytes.as_ptr().cast(),
					destination_offset,
				);
			} else {
				command_list.SetGraphicsRoot32BitConstants(
					root_parameter_index,
					word_count,
					bytes.as_ptr().cast(),
					destination_offset,
				);
			}
		}
	}
}
