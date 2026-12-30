use super::super::*;

const CONSUMPTION_LINEAR_SEARCH_LIMIT: usize = 16;

impl Device {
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
