//! Layered resource readiness for the visibility pipeline: textures, materials, and per-instance material sets.
//!
//! Each level's capacity is set once at startup rather than hardcoded. Texture and material readiness live in dense
//! bitsets, and each renderable owns a compact [`RenderableMaterials`] token so per-instance material sets are checked
//! without a general dependency graph, cycle detection, or per-instance edge lists.

use smallvec::SmallVec;

use super::super::loader::FailedSlot;

/// The `BitSet` struct tracks boolean readiness for dense indices `0..capacity`, sized once at startup.
struct BitSet {
	words: Box<[u64]>,
	capacity: u32,
}

impl BitSet {
	fn new(capacity: usize) -> Self {
		let words = capacity.div_ceil(u64::BITS as usize);
		Self {
			words: vec![0; words].into_boxed_slice(),
			capacity: u32::try_from(capacity)
				.expect("Readiness bitset capacity exceeds u32::MAX. Use a smaller startup capacity."),
		}
	}

	#[inline]
	fn contains(&self, index: u32) -> bool {
		if index >= self.capacity {
			return false;
		}
		let word = index as usize / u64::BITS as usize;
		let bit = 1u64 << (index % u64::BITS);
		self.words[word] & bit != 0
	}

	/// Sets `index` to `value` and returns whether the bit changed.
	#[inline]
	fn set(&mut self, index: u32, value: bool) -> bool {
		debug_assert!(
			index < self.capacity,
			"Readiness index {index} exceeds startup capacity {}. Raise the corresponding capacity at startup.",
			self.capacity
		);
		if index >= self.capacity {
			return false;
		}
		let word = &mut self.words[index as usize / u64::BITS as usize];
		let bit = 1u64 << (index % u64::BITS);
		let was_set = *word & bit != 0;
		if was_set == value {
			return false;
		}
		if value {
			*word |= bit;
		} else {
			*word &= !bit;
		}
		true
	}
}

/// The `RenderableMaterials` struct is a compact per-instance token naming every distinct material a renderable needs.
///
/// Single-material renderables store their material index inline with zero side storage; multi-material renderables
/// reference a slot in [`ResourceReadiness`]. Retain this token on each `SceneMeshInstance` and pass
/// it to [`ResourceReadiness::is_renderable_ready`] during admission and [`ResourceReadiness::remove_renderable`] once
/// when the renderable is removed.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct RenderableMaterials(u32);

const _: () = assert!(std::mem::size_of::<RenderableMaterials>() == 4);

impl RenderableMaterials {
	/// MSB set marks a multi-material slot index; clear marks an inline single material index.
	const MULTI_BIT: u32 = 1 << 31;
	const INDEX_MASK: u32 = !Self::MULTI_BIT;

	/// Creates a single-material readiness token for `material`.
	#[inline]
	pub fn single(material: u32) -> Self {
		assert!(
			material & Self::MULTI_BIT == 0,
			"Material index {material} exceeds the 31-bit RenderableMaterials limit."
		);
		Self(material)
	}

	/// Creates a multi-material readiness token referencing `slot` in [`ResourceReadiness`].
	#[inline]
	fn multi(slot: u32) -> Self {
		assert!(
			slot & Self::MULTI_BIT == 0,
			"Multi-material renderable slot {slot} exceeds the 31-bit RenderableMaterials limit."
		);
		Self(slot | Self::MULTI_BIT)
	}

	/// Returns whether this token references a multi-material slot.
	#[inline]
	pub fn is_multi(self) -> bool {
		self.0 & Self::MULTI_BIT != 0
	}

	/// Returns the multi-material slot index when multi-material, or `None` when single.
	#[inline]
	fn as_multi(self) -> Option<u32> {
		self.is_multi().then_some(self.0 & Self::INDEX_MASK)
	}
}

/// The `ResourceReadiness` struct tracks whether textures, materials, and per-instance material sets are ready to draw.
///
/// A material is ready when it is drawable (its shaders are published and it did not fail to load) and every texture
/// it samples is ready. A renderable is ready when every material in its [`RenderableMaterials`] set is ready.
/// Materials and textures that failed are tracked apart, for whoever must not wait for them.
pub struct ResourceReadiness {
	ready_textures: BitSet,
	material_drawable: BitSet,
	ready_materials: BitSet,
	failed_textures: BitSet,
	failed_materials: BitSet,
	material_textures: Box<[SmallVec<[u32; 4]>]>,
	multi_materials: Vec<SmallVec<[u32; 4]>>,
	free_multi_slots: Vec<u32>,
}

impl ResourceReadiness {
	/// Creates a readiness tracker sized at startup for `texture_capacity` textures and `material_capacity` materials.
	pub fn new(texture_capacity: usize, material_capacity: usize) -> Self {
		Self {
			ready_textures: BitSet::new(texture_capacity),
			material_drawable: BitSet::new(material_capacity),
			ready_materials: BitSet::new(material_capacity),
			failed_textures: BitSet::new(texture_capacity),
			failed_materials: BitSet::new(material_capacity),
			material_textures: vec![SmallVec::new(); material_capacity].into_boxed_slice(),
			multi_materials: Vec::new(),
			free_multi_slots: Vec::new(),
		}
	}

	/// Marks `slot` as failed until it loads after all, so [`Self::is_renderable_settled`] doesn't wait for it.
	pub(crate) fn set_failed(&mut self, slot: FailedSlot) {
		match slot {
			FailedSlot::Material(material) => self.failed_materials.set(material, true),
			FailedSlot::Texture(texture) => self.failed_textures.set(texture, true),
		};
	}

	/// Marks `texture` ready or not ready and returns whether any material's readiness changed.
	pub fn set_texture_ready(&mut self, texture: u32, ready: bool) -> bool {
		self.failed_textures.set(texture, false);
		if !self.ready_textures.set(texture, ready) {
			return false;
		}
		let mut materials_changed = false;
		for material in 0..self.material_textures.len() as u32 {
			if self.material_drawable.contains(material) {
				materials_changed |= self.recompute_material(material);
			}
		}
		materials_changed
	}

	/// Replaces `material`'s texture dependencies and drawable state, returning whether its readiness changed.
	pub fn set_material(&mut self, material: u32, textures: impl IntoIterator<Item = u32>, drawable: bool) -> bool {
		let Some(slot) = self.material_textures.get_mut(material as usize) else {
			debug_assert!(
				(material as usize) < self.material_textures.len(),
				"Material index {material} exceeds startup capacity {}.",
				self.material_textures.len()
			);
			return false;
		};
		slot.clear();
		slot.extend(textures);
		self.failed_materials.set(material, false);
		self.material_drawable.set(material, drawable);
		self.recompute_material(material)
	}

	/// Updates whether `material`'s shaders are published and available, returning whether its readiness changed.
	pub fn set_material_drawable(&mut self, material: u32, drawable: bool) -> bool {
		if (material as usize) >= self.material_textures.len() {
			return false;
		}
		if drawable {
			self.failed_materials.set(material, false);
		}
		self.material_drawable.set(material, drawable);
		self.recompute_material(material)
	}

	fn recompute_material(&mut self, material: u32) -> bool {
		let ready = self.material_drawable.contains(material)
			&& self.material_textures[material as usize]
				.iter()
				.all(|&texture| self.ready_textures.contains(texture));
		self.ready_materials.set(material, ready)
	}

	/// Returns whether `material` is drawable and every texture it samples is ready.
	#[inline]
	pub fn is_material_ready(&self, material: u32) -> bool {
		self.ready_materials.contains(material)
	}

	/// Registers one renderable's distinct materials and returns its compact readiness token, or `None` when empty.
	pub fn add_renderable(&mut self, materials: impl IntoIterator<Item = u32>) -> Option<RenderableMaterials> {
		let mut unique = SmallVec::<[u32; 4]>::new();
		for material in materials {
			if !unique.contains(&material) {
				unique.push(material);
			}
		}
		match unique.len() {
			0 => None,
			1 => Some(RenderableMaterials::single(unique[0])),
			_ => {
				let slot = if let Some(slot) = self.free_multi_slots.pop() {
					self.multi_materials[slot as usize] = unique;
					slot
				} else {
					let slot =
						u32::try_from(self.multi_materials.len()).expect("Multi-material renderable count exceeds u32::MAX.");
					self.multi_materials.push(unique);
					slot
				};
				Some(RenderableMaterials::multi(slot))
			}
		}
	}

	/// Releases any per-instance slot owned by `materials` in O(1) time.
	pub fn remove_renderable(&mut self, materials: RenderableMaterials) {
		if let Some(slot) = materials.as_multi() {
			self.multi_materials[slot as usize].clear();
			self.free_multi_slots.push(slot);
		}
	}

	/// Returns whether every material in `materials` is ready.
	#[inline]
	pub fn is_renderable_ready(&self, materials: RenderableMaterials) -> bool {
		match materials.as_multi() {
			None => self.is_material_ready(materials.0),
			Some(slot) => self.multi_materials[slot as usize]
				.iter()
				.all(|&material| self.is_material_ready(material)),
		}
	}

	/// Returns whether waiting for `materials` is over: every one of them is ready, or one can't become ready since it
	/// or a texture it samples failed, so the renderable never draws.
	pub(crate) fn is_renderable_settled(&self, materials: RenderableMaterials) -> bool {
		if self.is_renderable_ready(materials) {
			return true;
		}
		let material_failed = |material: u32| {
			self.failed_materials.contains(material)
				|| self.material_textures[material as usize]
					.iter()
					.any(|&texture| self.failed_textures.contains(texture))
		};
		match materials.as_multi() {
			None => material_failed(materials.0),
			Some(slot) => self.multi_materials[slot as usize]
				.iter()
				.copied()
				.any(material_failed),
		}
	}
}

#[cfg(test)]
mod tests {
	use super::*;

	#[test]
	fn texture_and_shader_readiness_gate_materials_and_multi_material_renderables() {
		let mut readiness = ResourceReadiness::new(128, 128);
		let single = readiness.add_renderable([2]).unwrap();
		let multi = readiness.add_renderable([2, 7, 2]).unwrap();
		assert_eq!(single, RenderableMaterials::single(2));
		assert!(multi.is_multi());

		// Material 2 needs textures 1 and 65 (across word boundary); material 7 needs no textures.
		assert!(!readiness.set_material(2, [1, 65], true));
		assert!(readiness.set_material(7, [], true));
		assert!(!readiness.is_material_ready(2));
		assert!(readiness.is_material_ready(7));
		assert!(!readiness.is_renderable_ready(single));
		assert!(!readiness.is_renderable_ready(multi));

		// First texture alone does not make material 2 ready, so set_texture_ready reports no material change.
		assert!(!readiness.set_texture_ready(1, true));
		assert!(!readiness.is_renderable_ready(single));
		// Second texture completes material 2 and both renderables become ready.
		assert!(readiness.set_texture_ready(65, true));
		// Duplicate texture completion (e.g. mip refinement) reports no change.
		assert!(!readiness.set_texture_ready(65, true));
		assert!(readiness.is_renderable_ready(single));
		assert!(readiness.is_renderable_ready(multi));

		// Dropping shader drawability hides the material and every renderable that uses it.
		assert!(readiness.set_material_drawable(7, false));
		assert!(readiness.is_renderable_ready(single));
		assert!(!readiness.is_renderable_ready(multi));
	}

	#[test]
	fn failed_materials_and_textures_settle_a_renderable_without_making_it_ready() {
		let mut readiness = ResourceReadiness::new(16, 16);
		let failed_material = readiness.add_renderable([1, 2]).unwrap();
		let failed_texture = readiness.add_renderable([3]).unwrap();
		readiness.set_material(2, [], true);
		readiness.set_material(3, [5, 6], true);
		assert!(!readiness.is_renderable_settled(failed_material));
		assert!(!readiness.is_renderable_settled(failed_texture));

		readiness.set_failed(FailedSlot::Material(1));
		readiness.set_failed(FailedSlot::Texture(6));
		for renderable in [failed_material, failed_texture] {
			assert!(readiness.is_renderable_settled(renderable));
			assert!(!readiness.is_renderable_ready(renderable));
		}

		// Both load on a later try, so only the texture that never failed is still waited for.
		readiness.set_material(1, [], true);
		readiness.set_texture_ready(6, true);
		assert!(readiness.is_renderable_ready(failed_material));
		assert!(!readiness.is_renderable_settled(failed_texture));
		readiness.set_texture_ready(5, true);
		assert!(readiness.is_renderable_settled(failed_texture));
	}

	#[test]
	fn multi_material_slots_recycle_on_removal() {
		let mut readiness = ResourceReadiness::new(16, 16);
		let first = readiness.add_renderable([0, 1]).unwrap();
		let second = readiness.add_renderable([2, 3]).unwrap();
		readiness.remove_renderable(first);
		let reused = readiness.add_renderable([4, 5]).unwrap();
		assert_eq!(reused, first);
		assert_ne!(reused, second);

		readiness.set_material(4, [], true);
		readiness.set_material(5, [], true);
		assert!(readiness.is_renderable_ready(reused));
		assert!(!readiness.is_renderable_ready(second));
	}
}
