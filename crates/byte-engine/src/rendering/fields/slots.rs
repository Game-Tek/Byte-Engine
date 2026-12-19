//! Which field holds which slot of the field table, by name.
//!
//! This is the bookkeeping only: it knows nothing of images or the GPU. [`super::Fields`] applies its answers.

use crate::core::handle::Handle;

/// How many fields with a 2D image, and how many with a 3D image, can exist at once. Match `FIELDS_PER_KIND` in
/// `assets/rendering/layouts/field_records.besl`.
pub const MAX_FIELDS_PER_KIND: usize = 16;

/// How many slots the field table has: the 2D fields' slots, then the 3D fields'.
pub const MAX_FIELDS: usize = MAX_FIELDS_PER_KIND * 2;

/// The `FieldKind` enum tells the two shapes of field image apart, because each has its own slots and its own image
/// array in the shaders.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum FieldKind {
	/// A 2D image, which spans the field's box along x and z.
	Plane,
	/// A 3D image, which fills the field's box.
	Volume,
}

impl FieldKind {
	/// Returns the kind of a field whose image has `extent`: a volume when it is more than one texel deep.
	pub fn of(extent: utils::Extent) -> Self {
		if extent.depth() > 1 { Self::Volume } else { Self::Plane }
	}

	/// The first slot of this kind's range.
	const fn first_slot(self) -> usize {
		match self {
			Self::Plane => 0,
			Self::Volume => MAX_FIELDS_PER_KIND,
		}
	}

	/// Returns the kind whose range holds `slot`.
	pub const fn of_slot(slot: u32) -> Self {
		if (slot as usize) < MAX_FIELDS_PER_KIND {
			Self::Plane
		} else {
			Self::Volume
		}
	}

	/// Returns the index of `slot` in this kind's image array.
	pub const fn image_index(slot: u32) -> u32 {
		slot % MAX_FIELDS_PER_KIND as u32
	}
}

/// The `SlotError` enum says why a field got no slot, so the caller can tell the application what to change.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum SlotError {
	/// Another live field already has the name.
	NameTaken,
	/// Every slot of the field's kind is held.
	Full,
}

/// One held slot.
#[derive(Clone, Debug)]
struct Held {
	handle: Handle,
	name: String,
}

/// The `Slots` struct assigns each live field a slot of the field table, so shaders can find a field by the number
/// its name resolves to.
///
/// A name resolves only while a field holds it, so anything that stored a slot must resolve the name again when
/// [`Self::generation`] changes.
#[derive(Clone, Debug, Default)]
pub struct Slots {
	held: [Option<Held>; MAX_FIELDS],
	generation: u64,
}

impl Slots {
	/// Returns the slot of the field named `name`, or `None` while no field has that name.
	pub fn slot(&self, name: &str) -> Option<u32> {
		self.position(|held| held.name == name)
	}

	/// Returns the slot `handle`'s field holds.
	pub fn slot_of(&self, handle: Handle) -> Option<u32> {
		self.position(|held| held.handle == handle)
	}

	/// Returns a number that changes whenever a name starts or stops resolving, or resolves to another slot.
	pub fn generation(&self) -> u64 {
		self.generation
	}

	/// Gives `handle`'s field, named `name`, the lowest free slot of `kind`.
	pub fn take(&mut self, handle: Handle, name: &str, kind: FieldKind) -> Result<u32, SlotError> {
		if self.slot(name).is_some() {
			return Err(SlotError::NameTaken);
		}
		let mut range = kind.first_slot()..kind.first_slot() + MAX_FIELDS_PER_KIND;
		let slot = range.find(|slot| self.held[*slot].is_none()).ok_or(SlotError::Full)?;
		self.held[slot] = Some(Held {
			handle,
			name: name.to_string(),
		});
		self.generation += 1;
		Ok(slot as u32)
	}

	/// Frees the slot `handle`'s field holds and returns it, or `None` when the handle holds none.
	pub fn release(&mut self, handle: Handle) -> Option<u32> {
		let slot = self.slot_of(handle)?;
		self.held[slot as usize] = None;
		self.generation += 1;
		Some(slot)
	}

	fn position(&self, matches: impl Fn(&Held) -> bool) -> Option<u32> {
		// At most MAX_FIELDS entries, so a scan beats a map.
		self.held
			.iter()
			.position(|held| held.as_ref().is_some_and(&matches))
			.map(|slot| slot as u32)
	}
}

#[cfg(test)]
mod tests {
	use super::*;

	#[test]
	fn a_name_resolves_only_while_a_field_holds_it() {
		let mut slots = Slots::default();
		let wind = Handle::new();
		assert_eq!(slots.slot("wind"), None);

		let slot = slots.take(wind, "wind", FieldKind::Volume).unwrap();
		assert_eq!(slots.slot("wind"), Some(slot));
		assert_eq!(slots.slot_of(wind), Some(slot));

		assert_eq!(slots.release(wind), Some(slot));
		assert_eq!(slots.slot("wind"), None);
		assert_eq!(slots.release(wind), None);
	}

	#[test]
	fn each_kind_has_its_own_slots_and_image_indices() {
		let mut slots = Slots::default();
		let plane = slots.take(Handle::new(), "flow", FieldKind::Plane).unwrap();
		let volume = slots.take(Handle::new(), "wind", FieldKind::Volume).unwrap();

		assert_eq!(FieldKind::of_slot(plane), FieldKind::Plane);
		assert_eq!(FieldKind::of_slot(volume), FieldKind::Volume);
		// Each is the first of its kind, so both take the first image of their own array.
		assert_eq!(FieldKind::image_index(plane), 0);
		assert_eq!(FieldKind::image_index(volume), 0);
	}

	#[test]
	fn a_taken_name_and_a_full_kind_are_refused() {
		let mut slots = Slots::default();
		slots.take(Handle::new(), "wind", FieldKind::Volume).unwrap();
		assert_eq!(slots.take(Handle::new(), "wind", FieldKind::Plane), Err(SlotError::NameTaken));

		for index in 1..MAX_FIELDS_PER_KIND {
			slots
				.take(Handle::new(), &format!("volume {index}"), FieldKind::Volume)
				.unwrap();
		}
		assert_eq!(slots.take(Handle::new(), "one more", FieldKind::Volume), Err(SlotError::Full));
		// The other kind's slots are still free.
		assert!(slots.take(Handle::new(), "flow", FieldKind::Plane).is_ok());
	}

	#[test]
	fn a_freed_slot_is_reused_and_the_generation_reports_every_change() {
		let mut slots = Slots::default();
		let first = Handle::new();
		let slot = slots.take(first, "wind", FieldKind::Volume).unwrap();
		let taken = slots.generation();

		slots.release(first);
		assert_ne!(slots.generation(), taken);
		let released = slots.generation();

		assert_eq!(slots.take(Handle::new(), "gust", FieldKind::Volume), Ok(slot));
		assert_ne!(slots.generation(), released);
	}

	#[test]
	fn the_kind_of_an_extent_follows_its_depth() {
		assert_eq!(FieldKind::of(utils::Extent::rectangle(64, 64)), FieldKind::Plane);
		assert_eq!(FieldKind::of(utils::Extent::cube(64, 32, 64)), FieldKind::Volume);
	}
}
