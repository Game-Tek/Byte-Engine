#![expect(
	clippy::disallowed_types,
	reason = "A synchronization primitive: lanes write disjoint slots through shared references, which these cells implement"
)]
use std::{
	alloc::{Allocator, Global},
	cell::UnsafeCell,
	num::NonZeroU32,
	ops::Range,
};

/// The `StableVecHandle` struct provides generation-aware access to a live [`StableVec`] slot.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
// Keep the dense index in the first word when the generation provides the niche.
#[repr(C)]
pub struct StableVecHandle {
	index: u32,
	// The nonzero generation keeps optional handles compact without decoding the hot slot index.
	generation: NonZeroU32,
}

impl StableVecHandle {
	pub fn index(self) -> usize {
		self.index as usize
	}

	pub fn generation(self) -> u32 {
		self.generation.get()
	}

	/// Checks that a slot can also be encoded in the compact free list.
	fn new(index: usize, generation: NonZeroU32) -> Self {
		let index = u32::try_from(index)
			.expect("StableVec handle space is exhausted. The vector exceeded u32::MAX slots. Use fewer stored values.");
		assert!(
			index < u32::MAX,
			"StableVec handle space is exhausted. The vector reached u32::MAX slots. Use fewer stored values."
		);

		Self { index, generation }
	}
}

const _: () = assert!(size_of::<Option<StableVecHandle>>() == size_of::<StableVecHandle>());

struct Entry<T> {
	/// The slot's value. It is in a cell so that [`StableVec::slots_mut_unchecked`] can hand out the values of
	/// different slots to different threads.
	value: UnsafeCell<Option<T>>,
	generation: NonZeroU32,
	// Slot indices already fit the handle's 32-bit index.
	next_free: Option<NonZeroU32>,
}

impl<T> Entry<T> {
	fn value(&self) -> Option<&T> {
		// SAFETY: Only `StableVec::slots_mut_unchecked` changes a value through a shared reference, and its caller
		// keeps the slot from being read until that borrow ends.
		unsafe { &*self.value.get() }.as_ref()
	}

	fn value_mut(&mut self) -> &mut Option<T> {
		self.value.get_mut()
	}
}

impl<T: Clone> Clone for Entry<T> {
	fn clone(&self) -> Self {
		Self {
			value: UnsafeCell::new(self.value().cloned()),
			generation: self.generation,
			next_free: self.next_free,
		}
	}
}

impl<T: std::fmt::Debug> std::fmt::Debug for Entry<T> {
	fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
		f.debug_struct("Entry")
			.field("value", &self.value())
			.field("generation", &self.generation)
			.field("next_free", &self.next_free)
			.finish()
	}
}

// SAFETY: A shared `StableVec` only hands out shared references to its values, except through
// `slots_mut_unchecked`, whose caller keeps threads to different slots. That one can move a value's use to another
// thread, so the values have to be `Send` too.
unsafe impl<T: Send + Sync, A: Allocator + Sync> Sync for StableVec<T, A> {}

/// The `SlotsMut` struct yields the live values in a range of a [`StableVec`]'s slots, each with its slot, for one
/// thread to change. [`StableVec::slots_mut_unchecked`] returns it.
pub struct SlotsMut<'a, T> {
	entries: std::slice::Iter<'a, Entry<T>>,
	/// The slots of the entries that are left.
	slots: Range<usize>,
}

impl<T> SlotsMut<'_, T> {
	/// Returns an iterator over the values that are left, for as long as this one is borrowed. This one yields them
	/// again afterwards.
	pub fn reborrow(&mut self) -> SlotsMut<'_, T> {
		SlotsMut {
			entries: self.entries.clone(),
			slots: self.slots.clone(),
		}
	}
}

impl<'a, T> Iterator for SlotsMut<'a, T> {
	type Item = (usize, &'a mut T);

	fn next(&mut self) -> Option<Self::Item> {
		loop {
			let (entry, slot) = (self.entries.next()?, self.slots.next()?);
			// SAFETY: Whoever made this iterator keeps everything else from the values in its slots, and it yields
			// each slot once, so this is the only reference to the value.
			if let Some(value) = unsafe { &mut *entry.value.get() }.as_mut() {
				return Some((slot, value));
			}
		}
	}

	fn size_hint(&self) -> (usize, Option<usize>) {
		(0, Some(self.entries.len()))
	}
}

/// The `StableVec` struct provides vector-like storage whose handles reject stale slot reuse.
#[derive(Clone)]
pub struct StableVec<T, A: Allocator = Global> {
	entries: Vec<Entry<T>, A>,
	first_free: Option<NonZeroU32>,
	len: usize,
}

impl<T> StableVec<T> {
	pub fn new() -> Self {
		Self::new_in(Global)
	}

	pub fn with_capacity(capacity: usize) -> Self {
		Self::with_capacity_in(capacity, Global)
	}
}

impl<T, A: Allocator> StableVec<T, A> {
	pub fn new_in(allocator: A) -> Self {
		Self {
			entries: Vec::new_in(allocator),
			first_free: None,
			len: 0,
		}
	}

	pub fn with_capacity_in(capacity: usize, allocator: A) -> Self {
		Self {
			entries: Vec::with_capacity_in(capacity, allocator),
			first_free: None,
			len: 0,
		}
	}

	/// Collects an iterator into a new `StableVec` backed by `allocator`.
	pub fn from_iter_in<I: IntoIterator<Item = T>>(iter: I, allocator: A) -> Self {
		let iter = iter.into_iter();
		let mut values = Self::with_capacity_in(iter.size_hint().0, allocator);

		for value in iter {
			values.push(value);
		}

		values
	}

	pub fn allocator(&self) -> &A {
		self.entries.allocator()
	}

	pub fn len(&self) -> usize {
		self.len
	}

	pub fn is_empty(&self) -> bool {
		self.len == 0
	}

	pub fn capacity(&self) -> usize {
		self.entries.capacity()
	}

	pub fn slots_len(&self) -> usize {
		self.entries.len()
	}

	/// Stores a value in the first available slot and returns its handle.
	pub fn push(&mut self, value: T) -> StableVecHandle {
		if let Some(index) = self.first_free {
			let entry = &mut self.entries[index.get() as usize - 1];
			self.first_free = entry.next_free;
			entry.next_free = None;
			*entry.value_mut() = Some(value);
			self.len += 1;

			return StableVecHandle {
				index: index.get() - 1,
				generation: entry.generation,
			};
		}

		let index = self.entries.len();
		let handle = StableVecHandle::new(index, NonZeroU32::MIN);
		self.entries.push(Entry {
			value: UnsafeCell::new(Some(value)),
			generation: NonZeroU32::MIN,
			next_free: None,
		});
		self.len += 1;

		handle
	}

	/// Replaces the value for a live handle and returns the previous value.
	pub fn insert(&mut self, handle: StableVecHandle, value: T) -> Option<T> {
		let entry = self.valid_entry_mut(handle)?;
		let current = entry.value_mut().as_mut()?;
		Some(std::mem::replace(current, value))
	}

	pub fn get(&self, handle: StableVecHandle) -> Option<&T> {
		self.valid_entry(handle).and_then(Entry::value)
	}

	pub fn get_mut(&mut self, handle: StableVecHandle) -> Option<&mut T> {
		self.valid_entry_mut(handle).and_then(|entry| entry.value_mut().as_mut())
	}

	pub fn contains_handle(&self, handle: StableVecHandle) -> bool {
		self.get(handle).is_some()
	}

	/// Returns a live value by raw slot for algorithms that use temporary slot IDs.
	pub fn get_slot(&self, index: usize) -> Option<&T> {
		self.entries.get(index).and_then(Entry::value)
	}

	/// Returns a mutable live value by raw slot for algorithms that use temporary slot IDs.
	pub fn get_slot_mut(&mut self, index: usize) -> Option<&mut T> {
		self.entries.get_mut(index).and_then(|entry| entry.value_mut().as_mut())
	}

	/// Removes a value addressed by a live handle without shifting any remaining slots.
	pub fn remove(&mut self, handle: StableVecHandle) -> Option<T> {
		let first_free = self.first_free;
		let entry = self.valid_entry_mut(handle)?;
		let value = entry.value_mut().take()?;

		// Retire the slot at the last generation instead of reissuing a stale handle after wraparound.
		if let Some(generation) = entry.generation.checked_add(1) {
			entry.generation = generation;
			entry.next_free = first_free;
			self.first_free = NonZeroU32::new(handle.index + 1);
		}
		self.len -= 1;

		Some(value)
	}

	/// Removes the last occupied value without shifting any remaining slots.
	pub fn pop(&mut self) -> Option<T> {
		let (index, entry) = self.entries.iter().enumerate().rfind(|(_, entry)| entry.value().is_some())?;
		let handle = StableVecHandle::new(index, entry.generation);
		self.remove(handle)
	}

	pub fn clear(&mut self) {
		self.entries.clear();
		self.first_free = None;
		self.len = 0;
	}

	pub fn iter(&self) -> impl DoubleEndedIterator<Item = &T> {
		self.entries.iter().filter_map(Entry::value)
	}

	pub fn iter_mut(&mut self) -> impl DoubleEndedIterator<Item = &mut T> {
		self.entries.iter_mut().filter_map(|entry| entry.value_mut().as_mut())
	}

	pub fn indexed_iter(&self) -> impl DoubleEndedIterator<Item = (usize, &T)> {
		self.entries
			.iter()
			.enumerate()
			.filter_map(|(index, entry)| entry.value().map(|value| (index, value)))
	}

	pub fn indexed_iter_mut(&mut self) -> impl DoubleEndedIterator<Item = (usize, &mut T)> {
		self.entries
			.iter_mut()
			.enumerate()
			.filter_map(|(index, entry)| entry.value_mut().as_mut().map(|value| (index, value)))
	}

	/// Returns the live values in `slots` with their slots, for one thread to change while other threads change the
	/// values of other slots. Slots past the last one are left out.
	///
	/// Use it to split work over every value between threads that share the vector, giving each a range of
	/// `0..`[`Self::slots_len`].
	///
	/// # Safety
	///
	/// Until the last use of the values this returns, nothing else may reach the values in `slots`: not another call
	/// with a range that overlaps, and not any other method, on any thread.
	pub unsafe fn slots_mut_unchecked(&self, slots: Range<usize>) -> SlotsMut<'_, T> {
		let slots = slots.start.min(self.entries.len())..slots.end.min(self.entries.len());
		SlotsMut {
			entries: self.entries[slots.clone()].iter(),
			slots,
		}
	}

	pub fn handled_iter(&self) -> impl DoubleEndedIterator<Item = (StableVecHandle, &T)> {
		self.entries.iter().enumerate().filter_map(|(index, entry)| {
			entry
				.value()
				.map(|value| (StableVecHandle::new(index, entry.generation), value))
		})
	}

	pub fn handled_iter_mut(&mut self) -> impl DoubleEndedIterator<Item = (StableVecHandle, &mut T)> {
		self.entries.iter_mut().enumerate().filter_map(|(index, entry)| {
			let generation = entry.generation;
			entry
				.value_mut()
				.as_mut()
				.map(|value| (StableVecHandle::new(index, generation), value))
		})
	}

	fn valid_entry(&self, handle: StableVecHandle) -> Option<&Entry<T>> {
		let entry = self.entries.get(handle.index())?;
		(entry.generation == handle.generation).then_some(entry)
	}

	fn valid_entry_mut(&mut self, handle: StableVecHandle) -> Option<&mut Entry<T>> {
		let entry = self.entries.get_mut(handle.index())?;
		(entry.generation == handle.generation).then_some(entry)
	}
}

impl<T: std::fmt::Debug, A: Allocator> std::fmt::Debug for StableVec<T, A> {
	fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
		f.debug_struct("StableVec")
			.field("entries", &self.entries)
			.field("first_free", &self.first_free)
			.field("len", &self.len)
			.finish()
	}
}

impl<T, A: Allocator + Default> Default for StableVec<T, A> {
	fn default() -> Self {
		Self::new_in(A::default())
	}
}

impl<T, A: Allocator> std::ops::Index<StableVecHandle> for StableVec<T, A> {
	type Output = T;

	fn index(&self, handle: StableVecHandle) -> &Self::Output {
		self.get(handle).expect(
			"StableVec handle does not contain a value. The most likely cause is that the handle was removed or belongs to another StableVec.",
		)
	}
}

impl<T, A: Allocator> std::ops::IndexMut<StableVecHandle> for StableVec<T, A> {
	fn index_mut(&mut self, handle: StableVecHandle) -> &mut Self::Output {
		self.get_mut(handle).expect(
			"StableVec handle does not contain a value. The most likely cause is that the handle was removed or belongs to another StableVec.",
		)
	}
}

impl<T> FromIterator<T> for StableVec<T> {
	fn from_iter<I: IntoIterator<Item = T>>(iter: I) -> Self {
		Self::from_iter_in(iter, Global)
	}
}

#[cfg(test)]
mod tests {
	use super::{StableVec, StableVecHandle};

	#[test]
	fn scattered_slot_reuse_preserves_live_handles_and_rejects_removed_ones() {
		let mut values = StableVec::new();
		let handles: Vec<_> = (0..1025).map(|value| values.push(value)).collect();
		for &handle in handles.iter().step_by(3) {
			assert_eq!(values.remove(handle), Some(handle.index()));
		}
		let replacements: Vec<_> = (0..handles.iter().step_by(3).count())
			.map(|value| (values.push(value + 1025), value + 1025))
			.collect();
		for (replacement, value) in replacements {
			assert_eq!(values.get(replacement), Some(&value));
		}
		for &removed in handles.iter().step_by(3) {
			assert_eq!(values.get(removed), None);
		}
		assert_eq!(values.len(), handles.len());
		assert_eq!(values.slots_len(), handles.len());
		for (index, &handle) in handles.iter().enumerate().filter(|(index, _)| index % 3 != 0) {
			assert_eq!(values.get(handle), Some(&index));
		}
	}

	#[test]
	fn push_reuses_removed_slots_with_new_generation() {
		let mut values = StableVec::new();

		let first = values.push("first");
		let second = values.push("second");
		let third = values.push("third");

		assert_eq!(values.remove(second), Some("second"));

		let reused = values.push("replacement");

		assert_eq!(reused.index(), second.index());
		assert_ne!(reused.generation(), second.generation());
		assert_eq!(values.get(first), Some(&"first"));
		assert_eq!(values.get(second), None);
		assert_eq!(values.get(reused), Some(&"replacement"));
		assert_eq!(values.get(third), Some(&"third"));
	}

	#[test]
	fn threads_change_the_values_of_their_own_slots() {
		let mut values: StableVec<usize> = (0..100).collect();
		let removed = values.handled_iter().nth(40).map(|(handle, _)| handle).unwrap();
		values.remove(removed);

		std::thread::scope(|scope| {
			for slots in [0..30, 30..75, 75..200] {
				let values = &values;
				scope.spawn(move || {
					// SAFETY: The ranges do not overlap, and nothing else uses the vector while the threads run.
					for (slot, value) in unsafe { values.slots_mut_unchecked(slots) } {
						assert_eq!(*value, slot);
						*value += 1_000;
					}
				});
			}
		});

		let expected = (0..100).filter(|slot| *slot != 40).map(|slot| (slot, slot + 1_000));
		assert!(values.indexed_iter().map(|(slot, value)| (slot, *value)).eq(expected));
	}

	#[test]
	fn insert_rejects_stale_handle() {
		let mut values = StableVec::new();

		let handle = values.push("first");

		assert_eq!(values.remove(handle), Some("first"));
		assert_eq!(values.insert(handle, "stale"), None);
		assert_eq!(values.len(), 0);
	}

	#[test]
	fn stale_foreign_generation_is_rejected() {
		let mut values = StableVec::new();
		let handle = values.push("first");
		let stale = StableVecHandle::new(handle.index(), handle.generation.checked_add(1).unwrap());

		assert_eq!(values.get(stale), None);
		assert_eq!(values.remove(stale), None);
		assert_eq!(values.get(handle), Some(&"first"));
	}
}
