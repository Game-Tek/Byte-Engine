//! Logical descriptor sets, incremental resource consumption tracking, and shader-visible binding.

use super::*;

const CONSUMPTION_LINEAR_SEARCH_LIMIT: usize = 16;

impl Context {
	/// Creates a logical descriptor set with one shared sampler range and one resource range per copy (copy `0` for
	/// out-of-frame recordings, and copies `1..=frames` for each frame sequence).
	pub(crate) fn create_descriptor_set_internal(
		&mut self,
		layout: &crate::resources::shader::DescriptorSetLayout,
	) -> DescriptorSetHandle {
		self.ensure_shader_visible_heaps();
		let mut sampler_count = 0u32;
		let sampler_bases = layout
			.resources()
			.iter()
			.map(|resource| {
				let base = sampler_count;
				if Self::holds_sampler(*resource) {
					sampler_count += resource.count();
				}
				base
			})
			.collect::<Box<[_]>>();

		let read_only_textures_only = layout.resources().iter().all(|resource| {
			matches!(
				resource.kind(),
				ResourceKind::SampledImage
					| ResourceKind::InputAttachment
					| ResourceKind::CombinedImageSampler
					| ResourceKind::Sampler
			) && !resource.access().intersects(crate::AccessPolicies::WRITE)
		});
		let sampler_base = self.lease_sampler_range(layout, sampler_count, None);
		let element_count = layout.element_count();
		let mut copies = SmallVec::with_capacity(self.frames as usize + 1);
		for _ in 0..=self.frames {
			copies.push(self.allocate_set_copy(layout, None));
		}

		let handle = DescriptorSetHandle::from_index(self.descriptor_sets.len() as u64);
		self.descriptor_sets.push(DescriptorSet {
			layout: layout.clone(),
			read_only_textures_only,
			sampler_bases,
			sampler_count,
			descriptors: vec![None; element_count as usize].into_boxed_slice(),
			sampler_base,
			sampler_reader: None,
			sampler_stale: Vec::new(),
			copies,
		});
		handle
	}

	/// Allocates one [`SetCopy`] with a fresh shader-visible resource heap range, writing null descriptors only for
	/// unwritten elements (`None` in `existing_set_index`'s descriptors, or all elements on initial creation).
	fn allocate_set_copy(
		&mut self,
		layout: &crate::resources::shader::DescriptorSetLayout,
		existing_set_index: Option<usize>,
	) -> SetCopy {
		let element_count = layout.element_count();
		let resource_base = self.lease_resource_range(layout, existing_set_index);
		let mut stale = Vec::new();
		if let Some(set_index) = existing_set_index {
			stale.extend(
				self.descriptor_sets[set_index]
					.descriptors
					.iter()
					.enumerate()
					.filter(|(_, descriptor)| descriptor.is_some())
					.map(|(element, _)| element as u32),
			);
		}
		SetCopy {
			resource_base,
			reader: None,
			stale,
			resolved_elements: vec![None; element_count as usize].into_boxed_slice(),
			consumptions: Vec::new(),
			consumption_index: None,
			settled_raster_read_only: false,
			dirty_consumptions: Vec::new(),
		}
	}

	/// Leases a shader-visible resource range for `layout` and writes null descriptors for elements not yet written.
	fn lease_resource_range(
		&mut self,
		layout: &crate::resources::shader::DescriptorSetLayout,
		existing_set_index: Option<usize>,
	) -> u32 {
		let resource_base = self.lease_shader_visible_range(false, layout.element_count());
		for (resource_index, &resource) in layout.resources().iter().enumerate() {
			let element_base = layout.element_base(resource_index);
			for array_element in 0..resource.count() {
				let element = element_base + array_element;
				if existing_set_index
					.is_some_and(|set_index| self.descriptor_sets[set_index].descriptors[element as usize].is_some())
				{
					continue;
				}
				let cpu_handle = self.shader_visible_cpu_handle(false, resource_base + element);
				self.write_null_cbv_srv_uav_descriptor(resource, cpu_handle);
			}
		}
		resource_base
	}

	/// Leases a shader-visible sampler range for `layout` and writes default samplers for unwritten sampler elements.
	fn lease_sampler_range(
		&mut self,
		layout: &crate::resources::shader::DescriptorSetLayout,
		sampler_count: u32,
		existing_set_index: Option<usize>,
	) -> u32 {
		if sampler_count == 0 {
			return 0;
		}
		let sampler_base = self.lease_shader_visible_range(true, sampler_count);
		let mut sampler_offset = 0;
		for (resource_index, &resource) in layout.resources().iter().enumerate() {
			if !Self::holds_sampler(resource) {
				continue;
			}
			let element_base = layout.element_base(resource_index);
			for array_element in 0..resource.count() {
				let element = element_base + array_element;
				if existing_set_index
					.is_some_and(|set_index| self.descriptor_sets[set_index].descriptors[element as usize].is_some())
				{
					continue;
				}
				let cpu_handle = self.shader_visible_cpu_handle(true, sampler_base + sampler_offset + array_element);
				self.write_default_sampler_descriptor(cpu_handle);
			}
			sampler_offset += resource.count();
		}
		sampler_base
	}

	/// Retains descriptor writes across one logical set, updating the reverse resource index and dirtying only the
	/// resource or sampler descriptors that actually changed.
	pub(crate) fn write_descriptors(&mut self, descriptor_set_writes: &[DescriptorWrite]) {
		for write in descriptor_set_writes {
			if let Some(frame_offset) = write.frame_offset {
				crate::resources::descriptors::assert_frame_offset(
					self.descriptor_resource_copies(write.descriptor),
					frame_offset,
				);
			}
			let set_index = write.descriptor_set.index() as usize;
			let (resource_index, element) = write.target(&self.descriptor_sets[set_index].layout);
			let resource = self.descriptor_sets[set_index].layout.resources()[resource_index];
			let retained = RetainedDescriptor {
				descriptor: write.descriptor,
				frame_offset: write.frame_offset.unwrap_or(0),
			};
			let previous = self.descriptor_sets[set_index].descriptors[element as usize];
			if previous == Some(retained) {
				continue;
			}
			// Fail fast on image/buffer `Uses`, view-type, or UAV-format mismatches at `Context::write` time rather
			// than deferring the panic until a later draw or dispatch materializes the descriptor.
			self.validate_descriptor_resource(resource, retained);
			self.descriptor_sets[set_index].descriptors[element as usize] = Some(retained);

			let resource_changed = previous.is_none_or(|prev| {
				prev.frame_offset != retained.frame_offset
					|| !Self::same_resource_descriptor(prev.descriptor, retained.descriptor)
			});
			let sampler_changed = Self::holds_sampler(resource)
				&& previous.is_none_or(|prev| Self::sampler_of(prev.descriptor) != Self::sampler_of(retained.descriptor));

			let set = &mut self.descriptor_sets[set_index];
			if resource_changed {
				for copy in &mut set.copies {
					copy.stale.push(element);
					Self::bound_stale_list(&mut copy.stale, set.descriptors.len());
				}
			}
			if sampler_changed {
				set.sampler_stale.push(element);
				Self::bound_stale_list(&mut set.sampler_stale, set.descriptors.len());
			}

			// Maintain the reverse index so resizing or replacing a resource invalidates only referencing elements.
			let previous_key = previous.and_then(|prev| Self::descriptor_reference_key(prev.descriptor));
			let next_key = Self::descriptor_reference_key(retained.descriptor);
			if previous_key != next_key {
				if let Some(previous_key) = previous_key
					&& let Some(references) = self.descriptor_references.get_mut(&previous_key)
				{
					if let Some(position) = references
						.iter()
						.position(|reference| *reference == (set_index as u32, element))
					{
						references.swap_remove(position);
					}
					if references.is_empty() {
						self.descriptor_references.remove(&previous_key);
					}
				}
				if let Some(next_key) = next_key {
					self.descriptor_references
						.entry(next_key)
						.or_default()
						.push((set_index as u32, element));
				}
			}

			self.materialize_descriptor_base_image_resource(write.descriptor);
		}
	}

	/// Returns whether two writes name the exact same underlying resource view (ignoring any paired sampler handle).
	fn same_resource_descriptor(a: WriteData, b: WriteData) -> bool {
		match (a, b) {
			(
				WriteData::CombinedImageSampler {
					image_handle: image_a,
					layout: layout_a,
					..
				},
				WriteData::CombinedImageSampler {
					image_handle: image_b,
					layout: layout_b,
					..
				},
			) => image_a == image_b && layout_a == layout_b,
			(WriteData::Sampler(_), WriteData::Sampler(_)) => true,
			_ => a == b,
		}
	}

	/// Extracts the sampler handle carried by a descriptor write, if any.
	fn sampler_of(descriptor: WriteData) -> Option<SamplerHandle> {
		match descriptor {
			WriteData::CombinedImageSampler { sampler_handle, .. } | WriteData::Sampler(sampler_handle) => {
				Some(sampler_handle)
			}
			_ => None,
		}
	}

	/// Returns the reverse-index key for a write whose backing resource can be replaced or resized.
	fn descriptor_reference_key(descriptor: WriteData) -> Option<DescriptorReferenceKey> {
		match descriptor {
			WriteData::Buffer { handle } => Some(DescriptorReferenceKey::Buffer(handle)),
			WriteData::Image { handle, .. }
			| WriteData::CombinedImageSampler {
				image_handle: handle, ..
			} => Some(DescriptorReferenceKey::Image(handle)),
			WriteData::Swapchain(handle) => Some(DescriptorReferenceKey::Swapchain(handle)),
			WriteData::Sampler(_) | WriteData::AccelerationStructure { .. } => None,
		}
	}

	/// Marks every descriptor set element referencing `key` stale across all copies, in O(references) time.
	pub(crate) fn invalidate_descriptor_reference(&mut self, key: DescriptorReferenceKey) {
		let Some(references) = self.descriptor_references.get(&key) else {
			return;
		};
		for &(set_index, element) in references {
			let set = &mut self.descriptor_sets[set_index as usize];
			let max_len = set.descriptors.len();
			for copy in &mut set.copies {
				copy.stale.push(element);
				Self::bound_stale_list(&mut copy.stale, max_len);
			}
		}
	}

	/// Marks every written element of every descriptor set stale across all copies (used after frames-in-flight changes).
	pub(crate) fn mark_all_descriptors_stale(&mut self) {
		for set in &mut self.descriptor_sets {
			for (element, descriptor) in set.descriptors.iter().enumerate() {
				if descriptor.is_some() {
					for copy in &mut set.copies {
						copy.stale.push(element as u32);
					}
				}
			}
			let max_len = set.descriptors.len();
			for copy in &mut set.copies {
				Self::bound_stale_list(&mut copy.stale, max_len);
				copy.settled_raster_read_only = false;
				copy.dirty_consumptions.clear();
			}
		}
	}

	/// Marks `resource_key` dirty in every settled read-only raster set copy that references `image`.
	pub(crate) fn invalidate_settled_image_consumptions(&mut self, image: crate::BaseImageHandle, resource_key: usize) {
		let Some(references) = self.descriptor_references.get(&DescriptorReferenceKey::Image(image)) else {
			return;
		};
		let mut visited = SmallVec::<[u32; 4]>::new();
		for &(set_index, _) in references {
			if visited.contains(&set_index) {
				continue;
			}
			visited.push(set_index);
			let set = &mut self.descriptor_sets[set_index as usize];
			if !set.read_only_textures_only {
				continue;
			}
			for copy in &mut set.copies {
				if copy.settled_raster_read_only
					&& let Some(pos) = copy.find_consumption(resource_key)
				{
					copy.mark_dirty_consumption(pos as u32);
				}
			}
		}
	}

	/// Resets settled raster read-only caches on every set copy (used on state rollback).
	pub(crate) fn invalidate_all_settled_consumptions(&mut self) {
		for set in &mut self.descriptor_sets {
			for copy in &mut set.copies {
				copy.settled_raster_read_only = false;
				copy.dirty_consumptions.clear();
			}
		}
	}

	/// Readies copy `key` of set `set_index` for binding, materializing only stale resource and sampler descriptors
	/// and relocating whichever heap range (resource or sampler, independently) may still be read by in-flight GPU work.
	pub(crate) fn prepare_set_for_bind(&mut self, set_index: usize, key: SetCopyKey) {
		let copy_index = key.index();
		let reader = key.reader();

		// 1. Update resource heap copy if stale.
		if !self.descriptor_sets[set_index].copies[copy_index].stale.is_empty() {
			let previous = self.descriptor_sets[set_index].copies[copy_index].reader;
			let in_use = match previous {
				Some(SetReader::Frame(epoch)) => self.is_frame_epoch_in_flight(epoch),
				Some(SetReader::OpenRecording) => true,
				None => false,
			};
			if in_use {
				let layout = self.descriptor_sets[set_index].layout.clone();
				let old_base = self.descriptor_sets[set_index].copies[copy_index].resource_base;
				let count = layout.element_count();
				let new_base = self.lease_resource_range(&layout, Some(set_index));
				if count != 0 {
					let retire_epoch = match previous {
						Some(SetReader::Frame(epoch)) => epoch,
						Some(SetReader::OpenRecording) | None => self.current_frame_epoch,
					};
					self.retire_descriptor_range(retire_epoch, false, old_base as usize..(old_base + count) as usize);
				}
				let set = &mut self.descriptor_sets[set_index];
				let copy = &mut set.copies[copy_index];
				copy.resource_base = new_base;
				copy.stale.clear();
				copy.stale.extend(
					set.descriptors
						.iter()
						.enumerate()
						.filter(|(_, descriptor)| descriptor.is_some())
						.map(|(element, _)| element as u32),
				);
			}
			self.write_stale_resource_descriptors(set_index, key);
		}
		self.descriptor_sets[set_index].copies[copy_index].reader = Some(reader);

		// 2. Update shared sampler range only when a sampler handle actually changed.
		if !self.descriptor_sets[set_index].sampler_stale.is_empty() {
			let previous = self.descriptor_sets[set_index].sampler_reader;
			let in_use = match previous {
				Some(SetReader::Frame(epoch)) => self.is_any_epoch_up_to_in_flight(epoch),
				Some(SetReader::OpenRecording) => true,
				None => false,
			};
			if in_use {
				let layout = self.descriptor_sets[set_index].layout.clone();
				let sampler_count = self.descriptor_sets[set_index].sampler_count;
				let old_base = self.descriptor_sets[set_index].sampler_base;
				let new_base = self.lease_sampler_range(&layout, sampler_count, Some(set_index));
				if sampler_count != 0 {
					let retire_epoch = match previous {
						Some(SetReader::Frame(epoch)) => epoch,
						Some(SetReader::OpenRecording) | None => self.current_frame_epoch,
					};
					self.retire_descriptor_range(retire_epoch, true, old_base as usize..(old_base + sampler_count) as usize);
				}
				let set = &mut self.descriptor_sets[set_index];
				set.sampler_base = new_base;
				set.sampler_stale.clear();
				for (resource_index, &resource) in set.layout.resources().iter().enumerate() {
					if !Self::holds_sampler(resource) {
						continue;
					}
					let base = set.layout.element_base(resource_index);
					for array_element in 0..resource.count() {
						let element = base + array_element;
						if set.descriptors[element as usize].is_some() {
							set.sampler_stale.push(element);
						}
					}
				}
			}
			self.write_stale_sampler_descriptors(set_index);
		}
		// Keep the highest frame epoch reading the shared sampler range; non-frame workloads wait synchronously before returning.
		let previous_reader = self.descriptor_sets[set_index].sampler_reader;
		let previous_frame_in_flight = match previous_reader {
			Some(SetReader::Frame(prev)) => self.is_any_epoch_up_to_in_flight(prev),
			_ => false,
		};
		self.descriptor_sets[set_index].sampler_reader = match (previous_reader, reader) {
			(Some(SetReader::Frame(prev)), SetReader::Frame(curr)) => Some(SetReader::Frame(prev.max(curr))),
			(Some(SetReader::Frame(prev)), SetReader::OpenRecording) if previous_frame_in_flight => {
				Some(SetReader::Frame(prev))
			}
			_ => Some(reader),
		};
	}

	/// Clears `OpenRecording` readers once a synchronous workload (`Context::record`) finishes on the GPU.
	pub(crate) fn clear_open_recording_set_readers(&mut self) {
		for set in &mut self.descriptor_sets {
			if set.copies[SetCopyKey::Recording.index()].reader == Some(SetReader::OpenRecording) {
				set.copies[SetCopyKey::Recording.index()].reader = None;
			}
			if set.sampler_reader == Some(SetReader::OpenRecording) {
				set.sampler_reader = None;
			}
		}
	}

	/// Returns whether a resource takes application-bound samplers from its set's sampler range, one per element.
	pub(crate) fn holds_sampler(resource: ShaderResourceDescriptor) -> bool {
		matches!(resource.kind(), ResourceKind::CombinedImageSampler | ResourceKind::Sampler)
	}

	/// Returns the position in `layout.resources()` of the resource that holds descriptor `element`.
	pub(crate) fn element_resource(layout: &crate::resources::shader::DescriptorSetLayout, element: u32) -> usize {
		let (mut low, mut high) = (0, layout.resources().len());
		while high - low > 1 {
			let middle = (low + high) / 2;
			if layout.element_base(middle) <= element {
				low = middle;
			} else {
				high = middle;
			}
		}
		low
	}

	/// Extends every descriptor set to hold `frames` frame-sequence copies (plus copy `0` for non-frame recordings).
	/// Call this only after all queues are idle.
	pub(crate) fn resize_descriptor_set_chains(&mut self, frames: u8) {
		let wanted_copies = frames as usize + 1;
		for set_index in 0..self.descriptor_sets.len() {
			while self.descriptor_sets[set_index].copies.len() < wanted_copies {
				let layout = self.descriptor_sets[set_index].layout.clone();
				let copy = self.allocate_set_copy(&layout, Some(set_index));
				self.descriptor_sets[set_index].copies.push(copy);
			}
		}
	}

	/// Deduplicates a stale list once it exceeds the set's element count so repeated writes without binds stay bounded.
	fn bound_stale_list(stale: &mut Vec<u32>, max_len: usize) {
		if stale.len() > max_len {
			stale.sort_unstable();
			stale.dedup();
		}
	}

	/// Writes deduplicated stale resource descriptors of copy `key` and incrementally updates its cached consumptions.
	fn write_stale_resource_descriptors(&mut self, set_index: usize, key: SetCopyKey) {
		let copy_index = key.index();
		let mut stale = std::mem::take(&mut self.descriptor_sets[set_index].copies[copy_index].stale);
		if stale.len() > 1 {
			stale.sort_unstable();
			stale.dedup();
		}
		for &element in &stale {
			self.write_set_resource_element(set_index, key, element);
		}
		stale.clear();
		let copy = &mut self.descriptor_sets[set_index].copies[copy_index];
		stale.append(&mut copy.stale);
		copy.stale = stale;
	}

	/// Writes deduplicated stale sampler descriptors of `set_index` into its shared sampler heap range.
	fn write_stale_sampler_descriptors(&mut self, set_index: usize) {
		let mut stale = std::mem::take(&mut self.descriptor_sets[set_index].sampler_stale);
		if stale.len() > 1 {
			stale.sort_unstable();
			stale.dedup();
		}
		for &element in &stale {
			let set = &self.descriptor_sets[set_index];
			let Some(retained) = set.descriptors[element as usize] else {
				continue;
			};
			let Some(sampler_handle) = Self::sampler_of(retained.descriptor) else {
				continue;
			};
			let resource_index = Self::element_resource(&set.layout, element);
			let resource = set.layout.resources()[resource_index];
			if !Self::holds_sampler(resource) {
				continue;
			}
			let array_element = element - set.layout.element_base(resource_index);
			let sampler_slot = set.sampler_base + set.sampler_bases[resource_index] + array_element;
			self.write_native_sampler_descriptor(sampler_handle, sampler_slot);
		}
		stale.clear();
		let set = &mut self.descriptor_sets[set_index];
		stale.append(&mut set.sampler_stale);
		set.sampler_stale = stale;
	}

	/// Writes one resource element's native descriptor into the shader-visible heap and updates `SetCopy::consumptions` in O(1).
	fn write_set_resource_element(&mut self, set_index: usize, key: SetCopyKey, element: u32) {
		let copy_index = key.index();
		let (retained, resource_index, resource, slot) = {
			let set = &self.descriptor_sets[set_index];
			let Some(retained) = set.descriptors[element as usize] else {
				return;
			};
			let resource_index = Self::element_resource(&set.layout, element);
			let resource = set.layout.resources()[resource_index];
			let slot = set.copies[copy_index].resource_base + element;
			(retained, resource_index, resource, slot)
		};
		let resource_sequence = self.frame_index_with_offset(key.sequence(), retained.frame_offset);

		// Validate the descriptor contract once on materialization instead of on every draw or bind.
		self.validate_descriptor_resource(resource, retained);

		let resolved: Option<(ID3D12Resource, Option<crate::BaseImageHandle>, bool)> = match retained.descriptor {
			WriteData::Buffer { handle } => {
				self.write_native_buffer_descriptor(resource, handle, resource_sequence, slot);
				self.buffer(handle)
					.memory(resource_sequence)
					.resource
					.clone()
					.map(|native| (native, None, false))
			}
			WriteData::Image {
				handle,
				mip_level,
				array_layer,
				..
			} => {
				let native = self.write_native_image_descriptor(
					resource,
					handle,
					resource_sequence,
					array_layer,
					mip_level,
					slot,
				);
				native.map(|native| (native, Some(handle), false))
			}
			WriteData::CombinedImageSampler { image_handle, .. } => {
				let native =
					self.write_native_image_descriptor(resource, image_handle, resource_sequence, None, None, slot);
				native.map(|native| (native, Some(image_handle), false))
			}
			WriteData::Swapchain(handle) => {
				let uses = Self::descriptor_image_use(resource);
				let image = self.get_swapchain_image(handle, uses).0;
				let native =
					self.write_native_image_descriptor(resource, image.into(), resource_sequence, None, None, slot);
				native.map(|native| (native, Some(image.into()), false))
			}
			WriteData::AccelerationStructure { handle } => {
				self.write_native_acceleration_structure_descriptor(handle, resource_sequence, slot);
				self.top_level_copy_resource(handle, resource_sequence)
					.map(|native| (native, None, true))
			}
			WriteData::Sampler(_) => None,
		};

		let copy = &mut self.descriptor_sets[set_index].copies[copy_index];
		Self::update_copy_consumption(copy, element as usize, resource_index as u8, resolved);
	}

	/// Incrementally updates `copy.consumptions` for one element change in O(1) time.
	fn update_copy_consumption(
		copy: &mut SetCopy,
		element: usize,
		resource_index: u8,
		next: Option<(ID3D12Resource, Option<crate::BaseImageHandle>, bool)>,
	) {
		let next_key = next
			.as_ref()
			.map(|(resource, _, _)| (Self::native_resource_key(resource), resource_index));
		let previous = copy.resolved_elements[element];
		if previous == next_key {
			return;
		}
		copy.resolved_elements[element] = next_key;

		// Decrement the previous entry if this element was previously counted.
		if let Some((old_key, old_res_index)) = previous
			&& let Some(pos) = copy.find_consumption(old_key)
		{
			let entry = &mut copy.consumptions[pos];
			if let Some(slot_pos) = entry.resource_counts.iter().position(|(idx, _)| *idx == old_res_index) {
				entry.resource_counts[slot_pos].1 -= 1;
				if entry.resource_counts[slot_pos].1 == 0 {
					entry.resource_counts.swap_remove(slot_pos);
					entry.resources &= !(1u64 << old_res_index);
				}
			}
			if entry.resource_counts.is_empty() {
				copy.consumptions.swap_remove(pos);
				if let Some(index) = &mut copy.consumption_index {
					index.remove(&old_key);
					if let Some(swapped) = copy.consumptions.get(pos) {
						index.insert(swapped.resource_key, pos);
					}
				}
				if pos < copy.consumptions.len() {
					copy.mark_dirty_consumption(pos as u32);
				}
			}
		}

		// Increment or insert the new entry.
		let Some((resource, image, acceleration_structure)) = next else {
			return;
		};
		let key = Self::native_resource_key(&resource);
		if let Some(pos) = copy.find_consumption(key) {
			let entry = &mut copy.consumptions[pos];
			entry.resources |= 1u64 << resource_index;
			match entry.resource_counts.iter_mut().find(|(idx, _)| *idx == resource_index) {
				Some((_, count)) => *count += 1,
				None => entry.resource_counts.push((resource_index, 1)),
			}
			copy.mark_dirty_consumption(pos as u32);
			return;
		}

		let pos = copy.consumptions.len();
		if let Some(index) = &mut copy.consumption_index {
			index.insert(key, pos);
		} else if pos == CONSUMPTION_LINEAR_SEARCH_LIMIT {
			let mut index = copy
				.consumptions
				.iter()
				.enumerate()
				.map(|(i, existing)| (existing.resource_key, i))
				.collect::<HashMap<_, _>>();
			index.insert(key, pos);
			copy.consumption_index = Some(index);
		}
		let mut resource_counts = SmallVec::new();
		resource_counts.push((resource_index, 1));
		copy.consumptions.push(SetConsumption {
			resource,
			resource_key: key,
			image,
			acceleration_structure,
			resources: 1u64 << resource_index,
			resource_counts,
		});
		copy.mark_dirty_consumption(pos as u32);
	}

	/// Returns how many copies the resource a descriptor names has, which bounds the frame offsets a write may use.
	pub(crate) fn descriptor_resource_copies(&self, descriptor: WriteData) -> usize {
		match descriptor {
			WriteData::Buffer { handle } => self.buffer(handle).copies.count(self.frames) as usize,
			WriteData::Image { handle, .. } => self.image_copy_count(handle),
			WriteData::CombinedImageSampler { image_handle, .. } => self.image_copy_count(image_handle),
			_ => 1,
		}
	}
}

/// The `DescriptorAliasState` enum records the enhanced-barrier contract required by one shader-visible alias.
#[derive(Clone, Copy, Debug)]
pub(super) enum DescriptorAliasState {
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
pub(super) struct DescriptorRequirement {
	pub(super) resource: ID3D12Resource,
	/// The image whose state tracking the barrier updates, or `None` for a buffer.
	pub(super) image: Option<crate::BaseImageHandle>,
	pub(super) state: DescriptorAliasState,
	/// Whether any descriptor that names the resource may write it.
	pub(super) writes: bool,
}

/// The `DescriptorRequirementCollection` struct merges the requirements of large descriptor tables without quadratic
/// native-resource scans, and keeps small tables allocation-free.
#[derive(Default)]
pub(super) struct DescriptorRequirementCollection {
	/// The requirements by native resource key.
	pub(super) entries: SmallVec<[(usize, DescriptorRequirement); DESCRIPTOR_LINEAR_SEARCH_LIMIT]>,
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
	pub(super) fn merge_or_insert(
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

impl Context {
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
			let count = Factory::set_base_dwords(stage.sets.len());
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
