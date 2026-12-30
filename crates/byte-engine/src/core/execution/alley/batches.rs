//! Batches of items that lanes work through side by side, because no two items of a batch write the same entry.
//!
//! Some work reads and writes a few entries of an array for each of many items, where items share entries: every
//! contact between two bodies changes both, and a body is in several contacts. Lanes cannot split such items by
//! range. [`PairBatches`] sorts them into batches in which every entry is written by at most one item, so that
//! lanes can share a batch, and names each group of a batch's items with a [`Claim`]. The [`LaneRanges`] whose
//! entries the items write keeps the batches, and [`LaneRanges::batch`] lets a lane reach exactly the entries of the
//! groups that are its share of the stage's batch.

#![expect(
	clippy::disallowed_types,
	reason = "A synchronization primitive: lanes write disjoint parts of this storage through shared references, which these cells implement, and its checks keep each lane to its own part"
)]

use std::cell::Cell;

use super::{
	Lane as _, Stage,
	pair_batches::{Claim, PairBatches},
	shared_range,
	split::{LaneCells, LaneRanges, RangeSplit, check_lent, take},
};

// ALLOW: Immutable empty sentinel returned by `&PairBatches` when `LaneRanges::batches` is `None`; `PairBatches` owns
// `Vec` fields (`Drop`), so Rust cannot const-promote `&EMPTY_BATCHES` from a `const`.
static EMPTY_BATCHES: PairBatches = PairBatches::empty();

impl<T> LaneRanges<LaneCells<T>> {
	/// Returns the batches that the items are split by with [`Self::split_by`].
	pub fn batches(&self) -> &PairBatches {
		self.batches.as_deref().unwrap_or(&EMPTY_BATCHES)
	}

	/// Returns the batches, to rebuild them for the items with [`PairBatches::rebuild`] before [`Self::split_by`].
	pub fn batches_mut(&mut self) -> &mut PairBatches {
		self.batches.get_or_insert_with(Default::default)
	}

	/// Gives each of `lanes` lanes the items that its share of the groups of a batch name, to reach with
	/// [`Self::batch`] in a stage for that batch, and keeps lanes from every other access until the items are split
	/// again or joined.
	pub fn split_by(&mut self, lanes: usize) {
		self.split = RangeSplit::Batches;
		self.track(lanes);
	}

	/// Returns this lane's share of the groups of the batch that the stage's key names, each as a claim on the
	/// entries of up to `W` items and the items themselves.
	///
	/// The claims let this lane, in a stage with this key, read and write those entries through [`Self::batch`].
	///
	/// # Panics
	///
	/// Panics if the items are not lent to the lane's alley, or if the stage's key is not a batch.
	pub fn share<'a, const W: usize>(&'a self, stage: &Stage<'_, '_>) -> impl Iterator<Item = (Claim<W>, &'a [u32])> + 'a {
		let lane = stage.lane();
		check_lent(self.lent_to, lane);
		let batches = self.batches();
		let items = batches.batch(stage.key() as usize);
		let groups = shared_range(items.len().div_ceil(W), lane.idx(), lane.lane_count);
		batches.groups(
			stage.key(),
			&items[(groups.start * W).min(items.len())..(groups.end * W).min(items.len())],
			groups.start,
		)
	}

	/// Returns access to the items that this lane's share of the stage's batch names, until the returned guard is
	/// dropped. The guard cannot be kept past the stage.
	///
	/// # Panics
	///
	/// Panics if the items are not lent to the lane's alley, if they are not split by batch, or if the lane still
	/// holds a part of the items from an earlier call.
	pub fn batch<'a, const W: usize>(&'a self, stage: &'a Stage<'_, '_>) -> BatchOwned<'a, T, W> {
		let lane = stage.lane();
		check_lent(self.lent_to, lane);
		assert!(
			matches!(self.split, RangeSplit::Batches),
			"Lane ranges are not split by batch. The most likely cause is a batch stage that runs before a one-lane stage called `split_by`."
		);
		let Some(taken) = self.taken.get(lane.idx()) else {
			panic!(
				"Lane ranges have no entry for lane {}. The most likely cause is a dispatch with more lanes than the items were split between.",
				lane.idx()
			);
		};
		take(&taken.0);
		// The lane's share is worked out once here, so that each access only checks a claim against it.
		let batches = self.batches();
		let items = batches.batch(stage.key() as usize);
		BatchOwned {
			cells: &self.items,
			batches,
			share: Some(LaneShare {
				batch: stage.key(),
				items,
				groups: shared_range(items.len().div_ceil(W), lane.idx(), lane.lane_count),
			}),
			taken: Some(&taken.0),
		}
	}

	/// Returns access to the items of any group, for one thread to work through groups that lanes cannot share,
	/// such as [`PairBatches::leftover_groups`].
	pub fn batch_mut<const W: usize>(&mut self) -> BatchOwned<'_, T, W> {
		BatchOwned {
			cells: &self.items,
			batches: self.batches.as_deref().unwrap_or(&EMPTY_BATCHES),
			share: None,
			taken: None,
		}
	}
}

/// The `LaneShare` struct names the groups one lane may reach in a stage: its share of the groups of one batch.
struct LaneShare<'a> {
	batch: u32,
	/// The items of the batch.
	items: &'a [u32],
	/// The lane's groups of the batch.
	groups: std::ops::Range<usize>,
}

/// The `BatchOwned` struct lets one lane reach the items that its share of the stage's batch names, while every
/// lane works through the same batch, by claims on groups of up to `W` items. [`LaneRanges::batch`] returns it.
pub struct BatchOwned<'a, T, const W: usize> {
	cells: &'a LaneCells<T>,
	/// The batches the items are split by, which claims are looked up in.
	batches: &'a PairBatches,
	/// Which groups this access reaches. `None` reaches every group, because the access is exclusive.
	share: Option<LaneShare<'a>>,
	/// Whether the lane holds this access. `None` for exclusive access, which no lane can hold at the same time.
	taken: Option<&'a Cell<bool>>,
}

impl<'a, T, const W: usize> BatchOwned<'a, T, W> {
	/// Returns the batches the items are split by, to take groups of them with exclusive access.
	pub fn batches(&self) -> &'a PairBatches {
		self.batches
	}

	/// Returns the entries of the group that `claim` names and the places whose entry it writes.
	///
	/// # Panics
	///
	/// Panics unless the group is in this lane's share of this stage's batch, or this access is exclusive.
	#[inline]
	fn entries(&self, claim: &Claim<W>) -> ([[u32; W]; 2], [u8; 2]) {
		let group = match &self.share {
			Some(share) => {
				let group = claim.group() as usize;
				assert!(
					claim.batch() == share.batch && share.groups.contains(&group),
					"Claim is not this lane's for this batch. The most likely cause is a group that is worked through in the stage of another batch, or on another lane."
				);
				&share.items[group * W..(group * W + W).min(share.items.len())]
			}
			None => self.batches.group(claim),
		};
		self.batches.entries(group)
	}

	/// Returns the items that `claim` names, for each of the two sides of its group's items.
	///
	/// # Panics
	///
	/// Panics if the group is not this lane's share of this stage's batch, or doesn't exist.
	#[allow(
		unsafe_code,
		reason = "A group's items are only written by the lane whose share holds the group."
	)]
	#[inline]
	pub fn get(&self, claim: &Claim<W>) -> [[&T; W]; 2] {
		let (entries, _) = self.entries(claim);
		// SAFETY: Indexing keeps within the items. The group is this lane's share of the batch that every lane works
		// through in this stage, looked up in the batches the items were split by, or this access is exclusive. No
		// other group of a batch writes an item that this group names, and a batch is only worked through in its own
		// stage, so only this lane writes these items now. It does so through `write`, which borrows this access
		// exclusively, so not while these references live.
		entries.map(|entries| entries.map(|entry| unsafe { &*self.cells.items[entry as usize].get() }))
	}

	/// Calls `change` with each item that the group of `claim` writes, along with the side and the place of the
	/// group's item that it belongs to.
	///
	/// # Panics
	///
	/// Panics if the group is not this lane's share of this stage's batch, or doesn't exist.
	#[allow(
		unsafe_code,
		reason = "A group's written items are only reached by the lane whose share holds the group."
	)]
	#[inline]
	pub fn write(&mut self, claim: &Claim<W>, mut change: impl FnMut(usize, usize, &mut T)) {
		let (entries, writable) = self.entries(claim);
		for side in 0..2 {
			let mut places = writable[side];
			while places != 0 {
				let place = places.trailing_zeros() as usize;
				places &= places - 1;
				let cell = &self.cells.items[entries[side][place] as usize];
				// SAFETY: As for `get`, only this lane reaches the items its group writes, and no item that a group
				// writes is read as fixed by another group. This borrows the access exclusively, the lane has no
				// other access, and each reference ends before the next one is made, so it is the only one.
				change(side, place, unsafe { &mut *cell.get() });
			}
		}
	}
}

impl<T, const W: usize> Drop for BatchOwned<'_, T, W> {
	fn drop(&mut self) {
		if let Some(taken) = self.taken {
			taken.set(false);
		}
	}
}

#[cfg(test)]
mod tests {
	use super::{Claim, PairBatches};
	use crate::core::execution::alley::split::tests::message;
	use crate::core::execution::alley::{Alley, Lane as _, LaneCells, LaneOwned, LaneRanges, Stage};

	/// The entry that stands for something no item writes, among nine that items do.
	const FLOOR: u32 = floor(9);

	/// Returns the entry after `count` others, as one that items only read.
	const fn floor(count: u32) -> u32 {
		count | PairBatches::FIXED
	}

	/// Returns the entries of items that chain `count` entries to their neighbors and to one fixed entry, the one
	/// after them.
	fn chained_items(count: u32) -> Vec<[u32; 2]> {
		let mut items = Vec::new();
		for entry in 0..count {
			items.push([entry, floor(count)]);
			if entry + 1 < count {
				items.push([entry, entry + 1]);
			}
		}
		items
	}

	#[test]
	fn a_batch_writes_each_entry_once() {
		let items = chained_items(9);
		let mut batches = PairBatches::default();
		batches.rebuild(10, [items.as_slice()].into_iter());

		for batch in 0..batches.len() {
			let mut seen = [false; 9];
			let written = batches.batch(batch).iter().flat_map(|item| items[*item as usize]);
			for entry in written.filter(|entry| *entry != FLOOR) {
				assert!(!seen[entry as usize]);
				seen[entry as usize] = true;
			}
		}
	}

	#[test]
	fn every_item_is_placed_once() {
		let items = chained_items(9);
		let mut batches = PairBatches::default();
		batches.rebuild(10, [items.as_slice()].into_iter());

		let mut placed = (0..batches.len())
			.flat_map(|batch| batches.batch(batch).iter().copied())
			.chain(batches.leftover().iter().copied())
			.collect::<Vec<_>>();
		placed.sort_unstable();

		assert_eq!(placed, (0..items.len() as u32).collect::<Vec<_>>());
	}

	#[test]
	fn items_that_only_share_fixed_entries_fill_one_batch() {
		// The items come as two runs, as two lanes would have found them.
		let items = (0..5).map(|entry| [entry, FLOOR]).collect::<Vec<_>>();
		let mut batches = PairBatches::default();
		batches.rebuild(10, [&items[..2], &items[2..]].into_iter());

		assert_eq!(batches.len(), 1);
		assert_eq!(batches.batch(0), [0, 1, 2, 3, 4]);
	}

	#[test]
	fn items_beyond_the_batch_limit_are_left_over_in_order() {
		// One entry in more items than there are batches.
		let limit = PairBatches::LIMIT as u32;
		let items = (0..limit + 3).map(|other| [0, other + 1]).collect::<Vec<_>>();
		let mut batches = PairBatches::default();
		batches.rebuild(PairBatches::LIMIT + 4, [items.as_slice()].into_iter());

		assert_eq!(batches.len(), PairBatches::LIMIT);
		assert_eq!(batches.leftover(), [limit, limit + 1, limit + 2]);
		// Each is a group of its own, because they share an entry.
		let groups: Vec<Vec<u32>> = batches.leftover_groups::<4>().map(|(_, group)| group.to_vec()).collect();
		assert_eq!(groups, [[limit], [limit + 1], [limit + 2]]);
	}

	#[test]
	fn rebuilding_replaces_the_previous_batches() {
		let mut batches = PairBatches::default();
		batches.rebuild(10, [chained_items(9).as_slice()].into_iter());
		batches.rebuild(2, [[[0, 1]].as_slice()].into_iter());

		assert_eq!(batches.len(), 1);
		assert_eq!(batches.batch(0), [0]);
		assert!(batches.leftover().is_empty());
	}

	#[test]
	#[should_panic(expected = "Batched item writes an entry past the end.")]
	fn an_item_that_writes_past_the_array_is_refused() {
		PairBatches::default().rebuild(4, [[[0, 4]].as_slice()].into_iter());
	}

	#[test]
	#[should_panic(expected = "Batched item reads an entry as fixed that another item writes.")]
	fn an_entry_that_is_both_fixed_and_written_is_refused() {
		PairBatches::default().rebuild(4, [[[0, 1], [2, 1 | PairBatches::FIXED]].as_slice()].into_iter());
	}

	/// The `Counted` struct holds what a test's lanes count: how many items wrote each entry, with the batches of the
	/// items, and the claims each lane keeps between its stages.
	#[derive(Default)]
	struct Counted {
		counts: LaneRanges<LaneCells<u32>>,
		claims: LaneOwned<Vec<(u32, Claim<4>)>>,
	}

	/// Returns counts for `entries` entries and batches of `items`, lent to `alley` and split between `lanes` lanes.
	fn counted(alley: &Alley, entries: usize, items: &[[u32; 2]], lanes: usize) -> Counted {
		let mut counted = Counted::default();
		counted.counts.get_mut().resize(entries, 0);
		counted.counts.lend(alley.id());
		counted.counts.batches_mut().rebuild(entries, [items].into_iter());
		counted.counts.split_by(lanes);
		counted.claims.lend(alley.id());
		counted.claims.grow(lanes);
		counted
	}

	#[test]
	fn lanes_write_the_entries_of_their_groups_batch_after_batch() {
		let mut alley = Alley::with_parallelism(4);
		// Enough entries for every lane to have groups of a batch, each in few enough items for all to fit in batches.
		let items = chained_items(64).repeat(8);
		let mut counted = counted(&alley, 65, &items, 4);
		assert!(counted.counts.batches().leftover().is_empty());
		let batches = counted.counts.batches().len() as u32;

		let run = alley.execute_phased(&mut counted, 4, |lane, counted| {
			for batch in 0..batches {
				let _ = lane.each_ref_keyed(counted, batch, |counted, stage| {
					let mut counts = counted.counts.batch(stage);
					let mut kept = counted.claims.own(stage.lane());
					for (claim, _) in counted.counts.share::<4>(stage) {
						// A group reads its entries, the fixed one among them, and adds one to each it writes.
						let before = counts.get(&claim).map(|side| side.map(|count| *count));
						counts.write(&claim, |side, place, count| *count = before[side][place] + 1);
						kept.push((batch, claim));
					}
				});
			}
			// A second pass over the same groups, with the claims the lane kept.
			for batch in 0..batches {
				let _ = lane.each_ref_keyed(counted, batch, |counted, stage| {
					let mut counts = counted.counts.batch(stage);
					let kept = counted.claims.own(stage.lane());
					for (_, claim) in kept.iter().filter(|(kept, _)| *kept == batch) {
						counts.write(claim, |_, _, count| *count += 1);
					}
				});
			}
		});

		assert!(run.is_ok());
		counted.counts.join();
		// Each entry is written by every item that names it, once in each pass, and nothing wrote the fixed one.
		let mut expected = [0u32; 65];
		for entry in items.iter().flatten().filter(|entry| **entry != floor(64)) {
			expected[*entry as usize] += 2;
		}
		assert_eq!(counted.counts.all()[..], expected);
	}

	#[test]
	fn a_claim_is_refused_outside_its_lane_and_batch() {
		const REFUSED: &str = "Claim is not this lane's for this batch.";
		let mut alley = Alley::with_parallelism(2);
		let items = chained_items(9).repeat(8);
		let mut counted = counted(&alley, 10, &items, 2);
		// Keeps the claims a lane takes of the first batch, and then adds one to every entry the kept claims write.
		let keep = |counted: &Counted, stage: &Stage<'_, '_>| {
			let claims = counted.counts.share::<4>(stage).map(|(claim, _)| (0, claim));
			counted.claims.own(stage.lane()).extend(claims);
		};
		let count = |counted: &Counted, stage: &Stage<'_, '_>| {
			let mut counts = counted.counts.batch(stage);
			for (_, claim) in counted.claims.own(stage.lane()).iter() {
				counts.write(claim, |_, _, count| *count += 1);
			}
		};

		// In the stage of the next batch. One lane runs these, so that what it panics with is what comes back.
		let late = alley.execute_phased(&mut counted, 1, |lane, counted| {
			let _ = lane.each_ref_keyed(counted, 0, keep);
			let _ = lane.each_ref_keyed(counted, 1, count);
		});
		assert!(message(late.unwrap_err()).starts_with(REFUSED));

		// On another lane: the lanes trade the claims they kept.
		counted.claims.iter_mut().for_each(Vec::clear);
		let traded = alley.execute_phased(&mut counted, 2, |lane, counted| {
			let _ = lane.each_ref_keyed(counted, 0, keep);
			lane.broadcast_mut(counted, |counted| {
				let mut kept: Vec<_> = counted.claims.iter_mut().map(std::mem::take).collect();
				kept.reverse();
				counted.claims.iter_mut().zip(kept).for_each(|(slot, kept)| *slot = kept);
			});
			let _ = lane.each_ref_keyed(counted, 0, count);
		});
		assert!(traded.is_err());

		// Nothing above wrote an entry, and exclusive access takes every group of a batch.
		counted.counts.join();
		assert_eq!(counted.counts.all()[..], [0; 10]);
		let written = (counted.counts.batches().batch(0).iter())
			.flat_map(|item| items[*item as usize])
			.filter(|entry| *entry != FLOOR)
			.count();
		let mut counts = counted.counts.batch_mut();
		let batches = counts.batches();
		for (claim, _) in batches.batch_groups::<4>(0) {
			counts.write(&claim, |_, _, count| *count += 1);
		}
		drop(counts);
		assert_eq!(counted.counts.all().iter().sum::<u32>(), written as u32);
	}

	#[test]
	#[should_panic(expected = "Claimed group does not exist.")]
	fn a_claim_past_the_rebuilt_groups_is_refused() {
		let mut counts = LaneRanges::new(LaneCells::<u32>::default());
		counts.get_mut().resize(10, 0);
		counts
			.batches_mut()
			.rebuild(10, [chained_items(9).repeat(8).as_slice()].into_iter());
		let kept: Vec<Claim<4>> = counts.batches().batch_groups(0).map(|(claim, _)| claim).collect();
		// The same entries, now written by one item, which is one group.
		counts.batches_mut().rebuild(10, [[[0, 1]].as_slice()].into_iter());
		let mut access = counts.batch_mut();
		access.write(&kept[1], |_, _, count| *count += 1);
	}

	#[test]
	fn lanes_that_name_different_batches_fail_the_stage() {
		let mut alley = Alley::with_parallelism(2);
		let mut value = 0usize;

		let run = alley.execute_phased(&mut value, 2, |lane, value| {
			let key = lane.idx() as u32;
			let _ = lane.each_ref_keyed(value, key, |_, stage| stage.key());
		});

		assert!(run.is_err());
	}
}
