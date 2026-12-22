//! Lock-free lane-partitioned storage for [`Alley`](super::Alley) dispatches: [`LaneOwned`] (per-lane slots) and [`LaneRanges`] (disjoint slices or [`PairBatches`](super::PairBatches)).
//! Both are bound to one alley via `lend` and switch between split writes and joined reads in single-lane stages (e.g. [`ConcreteLane::broadcast_mut`]).

#![expect(
	clippy::disallowed_types,
	reason = "A synchronization primitive: lanes write disjoint parts of this storage through shared references, which these cells implement, and its checks keep each lane to its own part"
)]

use std::{
	cell::{Cell, UnsafeCell},
	num::NonZeroUsize,
	ops::{Deref, DerefMut, Range},
};

use utils::{StableVec, stable_vec::SlotsMut};

use super::{ConcreteLane, Lane as _, shared_range};

/// Unique identity for a live [`Alley`](super::Alley) (from [`Alley::id`](super::Alley::id)), passed to `lend`.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct AlleyId(NonZeroUsize);

impl AlleyId {
	/// Derives an id from the address of an alley-owned heap allocation (unique among live alleys; reuse after drop is harmless).
	pub(super) fn owning<T>(allocation: &T) -> Self {
		Self(NonZeroUsize::new(std::ptr::from_ref(allocation).addr()).expect("A reference is never null."))
	}
}

/// Cache-line-aligned wrapper preventing false sharing between adjacent lane slots.
#[repr(align(128))]
pub(super) struct Padded<T>(pub(super) T);

/// Panics unless `lane` belongs to the alley that owns this storage (distinct alleys can share lane indices).
pub(super) fn check_lent(lent_to: Option<AlleyId>, lane: &ConcreteLane<'_>) {
	assert!(
		lent_to == Some(lane.alley()),
		"Lane storage is not lent to this alley. The most likely cause is a dispatch that started without a call to `lend` with the identifier of the alley it runs on."
	);
}

/// Marks a lane's part of some storage as taken, and panics if it already was.
pub(super) fn take(taken: &Cell<bool>) {
	assert!(
		!taken.replace(true),
		"Lane storage is already taken. The most likely cause is a lane that takes its part a second time while it still holds the first."
	);
}

/// Per-lane lock-free storage: call [`Self::lend`] and [`Self::grow`] before dispatch, [`Self::own`] per lane, and [`Self::iter_mut`] or [`Self::join`]/[`Self::all`] in single-lane stages.
pub struct LaneOwned<S> {
	slots: Vec<Padded<Slot<S>>>,
	/// The alley whose lanes may take the slots.
	lent_to: Option<AlleyId>,
	/// Whether every lane may read every slot, and none may write one.
	joined: bool,
}

/// The `Slot` struct holds one lane's value.
struct Slot<S> {
	/// Whether the lane holds an [`Owned`] to the value. Only that lane reads or writes this.
	taken: Cell<bool>,
	value: UnsafeCell<S>,
}

// SAFETY: `own` restricts writes to unique lane indices of one lent alley while unjoined, `all` only reads while joined (requiring `Sync`), and switching requires `&mut self`; `S: Send` covers cross-thread access.
#[allow(unsafe_code, reason = "Lanes each reach their own slot.")]
unsafe impl<S: Send> Sync for LaneOwned<S> {}

impl<S> Default for LaneOwned<S> {
	fn default() -> Self {
		Self {
			slots: Vec::new(),
			lent_to: None,
			joined: false,
		}
	}
}

impl<S> LaneOwned<S> {
	/// Lets the lanes of `alley`, and no others, take the slots. Call it before a dispatch on that alley.
	pub fn lend(&mut self, alley: AlleyId) {
		self.lent_to = Some(alley);
	}

	/// Grows storage to at least `lanes` slots, preserving existing slot values.
	pub fn grow(&mut self, lanes: usize)
	where
		S: Default,
	{
		if self.slots.len() < lanes {
			self.slots.resize_with(lanes, || {
				Padded(Slot {
					taken: Cell::new(false),
					value: UnsafeCell::new(S::default()),
				})
			});
		}
	}

	/// Switches to shared read mode via [`Self::all`], blocking [`Self::own`] until [`Self::split`].
	pub fn join(&mut self) {
		self.joined = true;
	}

	/// Lets each lane take its own slot with [`Self::own`] again, after [`Self::join`].
	pub fn split(&mut self) {
		self.joined = false;
	}

	/// Iterates over all slots mutably in lane order (single-lane collection).
	pub fn iter_mut(&mut self) -> impl ExactSizeIterator<Item = &mut S> {
		self.slots.iter_mut().map(|slot| slot.0.value.get_mut())
	}

	/// Exclusively borrows this lane's slot until dropped; panics if unlent, joined, out of bounds, or already taken.
	pub fn own<'a>(&'a self, lane: &ConcreteLane<'_>) -> Owned<'a, S> {
		check_lent(self.lent_to, lane);
		assert!(
			!self.joined,
			"Lane storage is joined. The most likely cause is a lane that takes its own slot after `join`, without a `split` in a one-lane stage in between."
		);
		let Some(slot) = self.slots.get(lane.idx()) else {
			panic!(
				"Lane storage has no slot for lane {}. The most likely cause is a dispatch with more lanes than `grow` made slots for.",
				lane.idx()
			);
		};
		take(&slot.0.taken);
		Owned { slot: &slot.0 }
	}

	/// Iterates over all slots immutably in lane order; panics unless [`Self::join`]ed.
	#[allow(unsafe_code, reason = "Joined slots are only read.")]
	pub fn all(&self) -> impl ExactSizeIterator<Item = &S> + Clone
	where
		S: Sync,
	{
		assert!(
			self.joined,
			"Lane storage is not joined. The most likely cause is reading every lane's slot before a one-lane stage called `join`."
		);
		// SAFETY: Joined mode blocks `own` writes, and leaving joined mode requires `&mut self`.
		self.slots.iter().map(|slot| unsafe { &*slot.0.value.get() })
	}
}

/// The `Owned` struct lends a lane its value in a [`LaneOwned`] until it is dropped.
pub struct Owned<'a, S> {
	slot: &'a Slot<S>,
}

impl<S> Deref for Owned<'_, S> {
	type Target = S;

	#[allow(unsafe_code, reason = "The guard is the only access to its lane's slot.")]
	fn deref(&self) -> &S {
		// SAFETY: `LaneOwned::own` proved unique lane access and marked the slot taken.
		unsafe { &*self.slot.value.get() }
	}
}

impl<S> DerefMut for Owned<'_, S> {
	#[allow(unsafe_code, reason = "The guard is the only access to its lane's slot.")]
	fn deref_mut(&mut self) -> &mut S {
		// SAFETY: As for `deref`, and this borrows the guard exclusively.
		unsafe { &mut *self.slot.value.get() }
	}
}

impl<S> Drop for Owned<'_, S> {
	fn drop(&mut self) {
		self.slot.taken.set(false);
	}
}

/// Storage partitionable into disjoint mutable ranges for [`LaneRanges`].
/// # Safety: Disjoint ranges must not alias or overlap `&self` writes, out-of-bounds ranges must clamp/panic, `reborrow` must stay within its piece, and pieces of `Sync` storage must be usable across threads.
#[allow(unsafe_code, reason = "Implementors promise that pieces of different ranges are apart.")]
pub unsafe trait SplitByRange {
	/// What one thread gets of its range, such as a slice of it.
	type Piece<'a>
	where
		Self: 'a;

	/// Returns the number of items that ranges are taken of.
	fn count(&self) -> usize;

	/// Returns a mutable piece for `range`.
	/// # Safety: Caller must ensure exclusive access to `range` across all threads for the piece's lifetime.
	#[allow(unsafe_code, reason = "The caller keeps everything else from the range.")]
	unsafe fn piece(&self, range: Range<usize>) -> Self::Piece<'_>;

	/// Reborrows `piece` for the guard's borrow lifetime so [`RangeOwned`] cannot leak it.
	fn reborrow<'piece>(piece: &'piece mut Self::Piece<'_>) -> Self::Piece<'piece>;
}

/// Slice-backed `UnsafeCell` array for disjoint parallel writes via [`LaneRanges`]; resize with [`Self::resize`].
pub struct LaneCells<T> {
	pub(super) items: Vec<UnsafeCell<T>>,
}

// SAFETY: `&self` only reads unless callers uphold `SplitByRange::piece` / `LaneRanges` exclusivity; `T: Send + Sync` covers cross-thread access.
#[allow(unsafe_code, reason = "Writers through a shared reference keep to their own items.")]
unsafe impl<T: Send + Sync> Sync for LaneCells<T> {}

impl<T> Default for LaneCells<T> {
	fn default() -> Self {
		Self { items: Vec::new() }
	}
}

impl<T> LaneCells<T> {
	/// Makes the array `len` items long. Items are added as copies of `value` and removed from the end.
	pub fn resize(&mut self, len: usize, value: T)
	where
		T: Clone,
	{
		self.items.resize_with(len, || UnsafeCell::new(value.clone()));
	}
}

impl<T> Deref for LaneCells<T> {
	type Target = [T];

	#[allow(unsafe_code, reason = "Cells have the layout of their items.")]
	fn deref(&self) -> &[T] {
		// SAFETY: `UnsafeCell<T>` is layout-compatible with `T`, and no concurrent writer aliases while `&self` is read.
		unsafe { std::slice::from_raw_parts(self.items.as_ptr().cast::<T>(), self.items.len()) }
	}
}

impl<T> DerefMut for LaneCells<T> {
	#[allow(unsafe_code, reason = "Cells have the layout of their items.")]
	fn deref_mut(&mut self) -> &mut [T] {
		// SAFETY: An `UnsafeCell<T>` is laid out like a `T`, and this has the only reference to the items.
		unsafe { std::slice::from_raw_parts_mut(self.items.as_mut_ptr().cast::<T>(), self.items.len()) }
	}
}

// SAFETY: Non-overlapping sub-slices are disjoint, out-of-bounds panics, and no `&self` method mutates.
#[allow(unsafe_code, reason = "Slices of ranges that do not overlap are apart.")]
unsafe impl<T> SplitByRange for LaneCells<T> {
	type Piece<'a>
		= &'a mut [T]
	where
		Self: 'a;

	fn count(&self) -> usize {
		self.items.len()
	}

	#[allow(unsafe_code, reason = "The caller keeps everything else from the range.")]
	unsafe fn piece(&self, range: Range<usize>) -> &mut [T] {
		let cells = &self.items[range];
		// SAFETY: Caller guarantees exclusive access to `range` through `UnsafeCell`.
		unsafe { std::slice::from_raw_parts_mut(UnsafeCell::raw_get(cells.as_ptr()), cells.len()) }
	}

	fn reborrow<'piece>(piece: &'piece mut &mut [T]) -> &'piece mut [T] {
		piece
	}
}

// SAFETY: Disjoint slot ranges do not alias, trailing out-of-bounds slots are skipped, and no `&self` method mutates.
#[allow(unsafe_code, reason = "The values of different slots are apart.")]
unsafe impl<T> SplitByRange for StableVec<T> {
	type Piece<'a>
		= SlotsMut<'a, T>
	where
		Self: 'a;

	fn count(&self) -> usize {
		self.slots_len()
	}

	#[allow(unsafe_code, reason = "The caller keeps everything else from the range.")]
	unsafe fn piece(&self, range: Range<usize>) -> SlotsMut<'_, T> {
		// SAFETY: The caller keeps everything else from the values in these slots.
		unsafe { self.slots_mut_unchecked(range) }
	}

	fn reborrow<'piece>(piece: &'piece mut SlotsMut<'_, T>) -> SlotsMut<'piece, T> {
		piece.reborrow()
	}
}

/// How a [`LaneRanges`] is split between lanes.
pub(super) enum RangeSplit {
	/// Every lane may read every item, and none may write one.
	Joined,
	/// Each of this many lanes has a balanced range, as [`ConcreteLane::share_range`] gives.
	Even(usize),
	/// Each lane's range starts at its entry of `starts` and ends at the next one.
	At,
	/// Partitioned by [`PairBatches`](super::PairBatches) groups.
	Batches,
}

/// Lock-free disjoint range partitioning of `C` across alley lanes: [`Self::lend`], then [`Self::split`]/[`Self::split_at`] for [`Self::own`] or [`Self::join`] for [`Self::all`].
pub struct LaneRanges<C> {
	pub(super) items: C,
	/// The alley whose lanes may take ranges.
	pub(super) lent_to: Option<AlleyId>,
	pub(super) split: RangeSplit,
	/// Where each lane's range starts, followed by where the last one ends, for [`RangeSplit::At`].
	starts: Vec<usize>,
	/// For each lane, whether it holds its part of the items. Only that lane reads or writes its entry.
	pub(super) taken: Vec<Padded<Cell<bool>>>,
	/// Pair batches coupled to these items for [`RangeSplit::Batches`] access, lazily allocated on first rebuild.
	pub(super) batches: Option<Box<super::pair_batches::PairBatches>>,
}

// SAFETY: `own` hands each unique lane of one lent alley a disjoint range while split, `all` reads only while joined, switching requires `&mut self`, `taken[i]` is lane-local, and `SplitByRange + Sync` makes pieces cross-thread sound.
#[allow(unsafe_code, reason = "Lanes each reach their own range.")]
unsafe impl<C: SplitByRange + Sync> Sync for LaneRanges<C> {}

impl<C: Default> Default for LaneRanges<C> {
	fn default() -> Self {
		Self::new(C::default())
	}
}

impl<C> LaneRanges<C> {
	/// Wraps `items`, which every lane may read until they are split. Call [`Self::lend`] next.
	pub fn new(items: C) -> Self {
		Self {
			items,
			lent_to: None,
			split: RangeSplit::Joined,
			starts: Vec::new(),
			taken: Vec::new(),
			batches: None,
		}
	}

	/// Lets the lanes of `alley`, and no others, take ranges. Call it before a dispatch on that alley.
	pub fn lend(&mut self, alley: AlleyId) {
		self.lent_to = Some(alley);
	}

	/// Splits into balanced ranges for `lanes` (computed dynamically from current item count on [`Self::own`]).
	pub fn split(&mut self, lanes: usize) {
		self.split = RangeSplit::Even(lanes);
		self.track(lanes);
	}

	/// Splits by explicit ascending boundary offsets `starts` (length = lanes + 1); panics if not sorted.
	pub fn split_at(&mut self, starts: impl IntoIterator<Item = usize>) {
		self.starts.clear();
		self.starts.extend(starts);
		assert!(
			self.starts.is_sorted(),
			"Lane ranges do not ascend. The most likely cause is split points that were worked out for other items than these."
		);
		self.split = RangeSplit::At;
		self.track(self.starts.len().saturating_sub(1));
	}

	/// Switches to shared read mode via [`Self::all`], blocking [`Self::own`] until re-split.
	pub fn join(&mut self) {
		self.split = RangeSplit::Joined;
	}

	/// Returns the items, to change them however they are split.
	pub fn get_mut(&mut self) -> &mut C {
		&mut self.items
	}

	/// Returns shared access to all items; panics if not [`Self::join`]ed.
	pub fn all(&self) -> &C {
		assert!(
			matches!(self.split, RangeSplit::Joined),
			"Lane ranges are not joined. The most likely cause is reading every item after `split`, before a one-lane stage called `join`."
		);
		&self.items
	}

	/// Makes sure each of `lanes` lanes has an entry that tells whether it holds its part of the items.
	pub(super) fn track(&mut self, lanes: usize) {
		if self.taken.len() < lanes {
			self.taken.resize_with(lanes, || Padded(Cell::new(false)));
		}
	}
}

impl<C: SplitByRange> LaneRanges<C> {
	/// Exclusively borrows this lane's range until dropped; panics if unlent, joined, batch-split, out of bounds, or already taken.
	#[allow(unsafe_code, reason = "Lanes of one alley take ranges that do not overlap.")]
	pub fn own<'a>(&'a self, lane: &ConcreteLane<'_>) -> RangeOwned<'a, C> {
		check_lent(self.lent_to, lane);
		let index = lane.idx();
		let range = match self.split {
			RangeSplit::Joined => panic!(
				"Lane ranges are joined. The most likely cause is a lane that takes its range after `join`, without a `split` in a one-lane stage in between."
			),
			RangeSplit::Even(lanes) if index < lanes => shared_range(self.items.count(), index, lanes),
			RangeSplit::At if index + 1 < self.starts.len() => self.starts[index]..self.starts[index + 1],
			RangeSplit::Batches => panic!(
				"Lane ranges are split by batch. The most likely cause is a lane that takes a range of items that a one-lane stage split with `split_by`."
			),
			_ => panic!(
				"Lane ranges have no range for lane {index}. The most likely cause is a dispatch with more lanes than the items were split between."
			),
		};
		let taken = &self.taken[index].0;
		take(taken);
		// SAFETY: Unique lane index of lent alley + disjoint even/ascending ranges + `taken` guard + no reads while split guarantee exclusive access.
		let piece = unsafe { self.items.piece(range.clone()) };
		RangeOwned { piece, range, taken }
	}
}

/// RAII guard for one lane's [`LaneRanges`] slice; access via [`Self::items`], [`Self::range`], or `Deref` for [`LaneCells`].
pub struct RangeOwned<'a, C: SplitByRange + 'a> {
	/// The lane's items. They are only handed out for as long as this guard is borrowed, so that none outlives it.
	piece: C::Piece<'a>,
	range: Range<usize>,
	taken: &'a Cell<bool>,
}

impl<C: SplitByRange> RangeOwned<'_, C> {
	/// Returns the range of items this lane has.
	pub fn range(&self) -> Range<usize> {
		self.range.clone()
	}

	/// Returns this lane's items, to read and write while this guard is borrowed.
	pub fn items(&mut self) -> C::Piece<'_> {
		C::reborrow(&mut self.piece)
	}
}

impl<T> Deref for RangeOwned<'_, LaneCells<T>> {
	type Target = [T];

	fn deref(&self) -> &[T] {
		self.piece
	}
}

impl<T> DerefMut for RangeOwned<'_, LaneCells<T>> {
	fn deref_mut(&mut self) -> &mut [T] {
		self.piece
	}
}

impl<'a, C: SplitByRange + 'a> Drop for RangeOwned<'a, C> {
	fn drop(&mut self) {
		self.taken.set(false);
	}
}

#[cfg(test)]
pub(super) mod tests {
	use std::panic::resume_unwind;

	use utils::StableVec;

	use super::{LaneCells, LaneOwned, LaneRanges};
	use crate::core::execution::alley::{Alley, ConcreteLane, Lane as _, LanePhased};

	/// Returns what a panic said.
	pub(in super::super) fn message(panic: Box<dyn std::any::Any + Send>) -> String {
		match panic.downcast::<String>() {
			Ok(message) => *message,
			Err(panic) => panic
				.downcast::<&str>()
				.map_or_else(|_| String::new(), |message| message.to_string()),
		}
	}

	/// Runs `stages` on every lane of `alley` with `storage`, and returns what it panicked with, if it did.
	fn dispatch<T: Send + Sync>(
		alley: &mut Alley,
		storage: &mut T,
		stages: impl Fn(&mut ConcreteLane<'_>, &LanePhased<'_, T>) + Sync,
	) -> Option<String> {
		let lanes = alley.parallelism();
		alley.execute_phased(storage, lanes, stages).err().map(message)
	}

	#[test]
	fn lanes_write_their_own_slots_and_one_lane_collects_them() {
		let mut alley = Alley::with_parallelism(4);
		let mut slots = LaneOwned::<Vec<usize>>::default();
		slots.lend(alley.id());
		slots.grow(4);

		let failed = dispatch(&mut alley, &mut slots, |lane, slots| {
			for round in 0..3 {
				let _ = lane.each_ref(slots, |slots, lane| slots.own(lane).push(lane.idx() * 10 + round));
			}
		});

		assert_eq!(failed, None);
		let collected: Vec<Vec<usize>> = slots.iter_mut().map(|slot| slot.clone()).collect();
		assert_eq!(collected, [[0, 1, 2], [10, 11, 12], [20, 21, 22], [30, 31, 32]]);
	}

	#[test]
	fn joined_slots_are_read_by_every_lane_until_they_are_split() {
		let mut alley = Alley::with_parallelism(3);
		let mut slots = LaneOwned::<usize>::default();
		slots.lend(alley.id());
		slots.grow(3);

		let sums = alley.execute_phased(&mut slots, 3, |lane, slots| {
			let _ = lane.each_ref(slots, |slots, lane| *slots.own(lane) = lane.idx() + 1);
			lane.broadcast_mut(slots, |slots| slots.join());
			let sums = lane.each_ref(slots, |slots, _| slots.all().sum::<usize>());
			lane.broadcast_mut(slots, |slots| slots.split());
			let _ = lane.each_ref(slots, |slots, lane| *slots.own(lane) += 10);
			sums.sum::<usize>()
		});

		assert_eq!(sums.unwrap_or_else(|panic| resume_unwind(panic)), [18, 18, 18]);
		assert_eq!(slots.iter_mut().map(|slot| *slot).collect::<Vec<_>>(), [11, 12, 13]);
	}

	/// Runs `stages` on one lane (calling thread) and returns its panic message, if any.
	fn refusal<T: Send + Sync>(
		alley: &mut Alley,
		storage: &mut T,
		stages: impl Fn(&mut ConcreteLane<'_>, &LanePhased<'_, T>) + Sync,
	) -> Option<String> {
		alley.execute_phased(storage, 1, stages).err().map(message)
	}

	#[test]
	fn slots_refuse_lanes_they_are_not_split_for() {
		let mut alley = Alley::with_parallelism(2);
		let mut other_alley = Alley::with_parallelism(2);
		let mut slots = LaneOwned::<usize>::default();
		let take = |lane: &mut ConcreteLane<'_>, slots: &LanePhased<'_, _>| {
			let _ = lane.each_ref(slots, |slots: &LaneOwned<usize>, lane| *slots.own(lane) += 1);
		};
		let refused = |refusal: Option<String>, with: &str| refusal.is_some_and(|message| message.starts_with(with));

		// Not lent at all, and then lent to another alley.
		assert!(refused(
			refusal(&mut alley, &mut slots, take),
			"Lane storage is not lent to this alley."
		));
		slots.lend(other_alley.id());
		assert!(refused(
			refusal(&mut alley, &mut slots, take),
			"Lane storage is not lent to this alley."
		));

		// A lane has no slot before there is one for it.
		assert!(refused(
			refusal(&mut other_alley, &mut slots, take),
			"Lane storage has no slot for lane 0."
		));
		slots.grow(2);
		assert_eq!(dispatch(&mut other_alley, &mut slots, take), None);

		// Joined slots are only read, and split ones are only taken.
		slots.join();
		assert!(refused(
			refusal(&mut other_alley, &mut slots, take),
			"Lane storage is joined."
		));
		slots.split();
		let read = refusal(&mut other_alley, &mut slots, |lane, slots| {
			let _ = lane.each_ref(slots, |slots, _| slots.all().count());
		});
		assert!(refused(read, "Lane storage is not joined."));

		// A lane holds its slot once.
		let twice = refusal(&mut other_alley, &mut slots, |lane, slots| {
			let _ = lane.each_ref(slots, |slots, lane| {
				let held = slots.own(lane);
				*held + *slots.own(lane)
			});
		});
		assert!(refused(twice, "Lane storage is already taken."));

		// Only the one dispatch that was let through changed the slots.
		assert_eq!(slots.iter_mut().map(|slot| *slot).collect::<Vec<_>>(), [1, 1]);
	}

	#[test]
	fn lanes_write_balanced_ranges_that_cover_every_item_once() {
		let mut alley = Alley::with_parallelism(4);
		let mut items = LaneRanges::<LaneCells<usize>>::default();
		items.get_mut().resize(10, 0);
		items.lend(alley.id());
		items.split(4);

		let failed = dispatch(&mut alley, &mut items, |lane, items| {
			let _ = lane.each_ref(items, |items, lane| {
				let mut own = items.own(lane);
				let first = own.range().start;
				for (place, item) in own.iter_mut().enumerate() {
					*item += (lane.idx() + 1) * 100 + first + place;
				}
			});
			lane.broadcast_mut(items, |items| items.join());
			// Every lane reads every item, also the ones other lanes wrote.
			let _ = lane.each_ref(items, |items, _| assert_eq!(items.all().len(), 10));
		});

		assert_eq!(failed, None);
		assert_eq!(items.all()[..], [100, 101, 102, 203, 204, 205, 306, 307, 408, 409]);
	}

	#[test]
	fn lanes_write_the_ranges_they_are_given() {
		let mut alley = Alley::with_parallelism(3);
		let mut items = LaneRanges::<LaneCells<usize>>::default();
		items.get_mut().resize(8, 0);
		items.lend(alley.id());
		// The last lane has nothing, and the last two items belong to no lane.
		items.split_at([0, 1, 6, 6]);

		let failed = dispatch(&mut alley, &mut items, |lane, items| {
			let _ = lane.each_ref(items, |items, lane| items.own(lane).fill(lane.idx() + 1));
		});

		assert_eq!(failed, None);
		items.join();
		assert_eq!(items.all()[..], [1, 2, 2, 2, 2, 2, 0, 0]);
	}

	#[test]
	fn ranges_refuse_lanes_they_are_not_split_for() {
		let mut alley = Alley::with_parallelism(2);
		let mut items = LaneRanges::<LaneCells<usize>>::default();
		items.get_mut().resize(4, 0);
		let take = |lane: &mut ConcreteLane<'_>, items: &LanePhased<'_, _>| {
			let _ = lane.each_ref(items, |items: &LaneRanges<LaneCells<usize>>, lane| items.own(lane).fill(1));
		};
		let refused = |refusal: Option<String>, with: &str| refusal.is_some_and(|message| message.starts_with(with));

		items.split(2);
		assert!(refused(
			refusal(&mut alley, &mut items, take),
			"Lane storage is not lent to this alley."
		));
		items.lend(alley.id());
		items.join();
		assert!(refused(refusal(&mut alley, &mut items, take), "Lane ranges are joined."));
		items.split(0);
		assert!(refused(
			refusal(&mut alley, &mut items, take),
			"Lane ranges have no range for lane 0."
		));
		let read = refusal(&mut alley, &mut items, |lane, items| {
			let _ = lane.each_ref(items, |items, _| items.all().len());
		});
		assert!(refused(read, "Lane ranges are not joined."));
		items.split(2);
		let twice = refusal(&mut alley, &mut items, |lane, items| {
			let _ = lane.each_ref(items, |items, lane| {
				let held = items.own(lane);
				held.len() + items.own(lane).len()
			});
		});
		assert!(refused(twice, "Lane storage is already taken."));

		// No refused lane wrote an item.
		items.join();
		assert_eq!(items.all()[..], [0; 4]);
	}

	#[test]
	#[should_panic(expected = "Lane ranges do not ascend.")]
	fn ranges_that_do_not_ascend_are_refused() {
		let mut items = LaneRanges::<LaneCells<usize>>::default();
		items.get_mut().resize(4, 0);
		items.split_at([0, 3, 2, 4]);
	}

	#[test]
	fn lanes_change_the_values_in_their_ranges_of_a_stable_vec() {
		let mut alley = Alley::with_parallelism(3);
		let mut values = LaneRanges::new((0..7usize).collect::<StableVec<usize>>());
		let removed = values.get_mut().handled_iter().nth(4).map(|(handle, _)| handle).unwrap();
		values.get_mut().remove(removed);
		values.lend(alley.id());
		values.split(3);

		let failed = dispatch(&mut alley, &mut values, |lane, values| {
			let _ = lane.each_ref(values, |values, lane| {
				for (slot, value) in values.own(lane).items() {
					*value = slot * 10 + lane.idx();
				}
			});
		});

		assert_eq!(failed, None);
		values.join();
		// Seven slots split as three, two, and two. The removed one is left out.
		let changed: Vec<(usize, usize)> = values.all().indexed_iter().map(|(slot, value)| (slot, *value)).collect();
		assert_eq!(changed, [(0, 0), (1, 10), (2, 20), (3, 31), (5, 52), (6, 62)]);
	}
}
