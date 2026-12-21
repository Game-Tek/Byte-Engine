//! Sorting of items that each write up to two entries of an array into batches in which no entry is written twice.
//!
//! [`PairBatches`] is the pure bookkeeping: which items share a batch and how each batch splits into [`Claim`]ed
//! groups. The lane storage in `super::batches` keeps one beside the entries it batches, so a lane can only reach
//! those entries through it.

/// The `PairBatches` struct sorts items that each write up to two entries of an array into batches in which no
/// entry is written twice, so that the items of one batch can be worked through in any order, or by several lanes
/// at the same time, with the same result.
///
/// The `LaneRanges` of the array the items write keeps it, so that a lane can only reach entries through the
/// batches of that array. In a stage that runs on one lane, call [`Self::rebuild`] through
/// `LaneRanges::batches_mut` with the entries of every item, and then `LaneRanges::split_by`. Then run one stage
/// for each batch, in order, with `ConcreteLane::each_ref_keyed` and the batch
/// as the key: each lane takes its groups of the batch with `LaneRanges::share`, and reaches their entries through
/// `LaneRanges::batch`. Work through [`Self::leftover_groups`] on one lane after every batch.
#[derive(Default)]
pub struct PairBatches {
	/// Item indices, grouped by batch.
	order: Vec<u32>,
	/// Where each batch ends in `order`.
	ends: Vec<usize>,
	/// The items that fit in no batch, in the order they were given.
	leftover: Vec<u32>,
	/// The batch each item was given, kept between rebuilds so batching does not allocate.
	assigned: Vec<u8>,
	/// For each entry, the batches that already hold an item that writes it, one bit per batch.
	taken: Vec<u64>,
	/// The two entries of each item, as they were given.
	pairs: Vec<[u32; 2]>,
	/// The entries that items only read, as they were given, each at least once. Working storage of
	/// [`Self::rebuild`].
	fixed: Vec<u32>,
}

impl PairBatches {
	/// Empty batches for [`LaneRanges::batches`](super::LaneRanges::batches) before any [`Self::rebuild`].
	pub(super) const fn empty() -> Self {
		Self {
			order: Vec::new(),
			ends: Vec::new(),
			leftover: Vec::new(),
			assigned: Vec::new(),
			taken: Vec::new(),
			pairs: Vec::new(),
			fixed: Vec::new(),
		}
	}

	/// Marks an entry of an item as one the item only reads. Any number of a batch's items can read an entry that
	/// none writes, such as a body that contacts never move.
	pub const FIXED: u32 = 1 << 31;

	/// The most batches there can be, one for each bit of an entry's record of the batches that write it.
	pub const LIMIT: usize = u64::BITS as usize;

	/// Replaces the batches with ones for the items in `runs`, taken one run after the other. Each item is given
	/// as its two entries of an array of `entries` entries, with [`Self::FIXED`] added to an entry it only reads.
	///
	/// Each item joins the first batch that holds no item that writes one of its entries, so the batches depend
	/// only on the order of the items.
	///
	/// # Panics
	///
	/// Panics if the array is longer than [`Self::FIXED`], if an item writes an entry past its end, or if one item
	/// reads an entry as fixed that another one writes. No lane can take groups of the batches after that until they
	/// are rebuilt.
	pub fn rebuild<'a>(&mut self, entries: usize, runs: impl Iterator<Item = &'a [[u32; 2]]>) {
		assert!(
			entries <= Self::FIXED as usize,
			"Batched array is too long. The most likely cause is an array with more entries than the 31 bits an item names one with."
		);
		// Groups are only taken of batches that are complete.
		self.ends.clear();
		// One more entry stands in for every entry that items only read. It stays empty, so those never fill a
		// batch.
		self.taken.clear();
		self.taken.resize(entries + 1, 0);
		self.assigned.clear();
		self.leftover.clear();
		self.pairs.clear();
		self.fixed.clear();
		let mut sizes = [0usize; Self::LIMIT];
		// Whether an item writes an entry past the array's end.
		let mut past_end = false;
		// The fixed entry that was noted last. An entry that many items read, such as a floor, comes many times in a
		// row, and is noted once.
		let mut noted = 0;
		for run in runs {
			self.assigned.reserve(run.len());
			self.pairs.extend_from_slice(run);
			// The items of one entry with the entries after it follow each other. Its batches are kept at hand
			// while they do, because reading them back for every item makes each wait for the one before it.
			let (mut held, mut held_taken) = (entries, 0);
			for pair in run {
				for entry in *pair {
					if entry & Self::FIXED == 0 {
						past_end |= entry as usize >= entries;
					} else if entry != noted {
						self.fixed.push(entry);
						noted = entry;
					}
				}
				// A fixed entry is above every entry of the array.
				let [first, second] = pair.map(|entry| (entry as usize).min(entries));
				if first != held {
					self.taken[held] = held_taken;
					(held, held_taken) = (first, self.taken[first]);
				}
				let taken = held_taken | self.taken[second];
				let batch = (!taken).trailing_zeros() as usize;
				if batch == Self::LIMIT {
					// One of the entries is already written in every batch.
					self.leftover.push(self.assigned.len() as u32);
				} else {
					if first != entries {
						held_taken |= 1 << batch;
					}
					if second != entries {
						self.taken[second] |= 1 << batch;
					}
					sizes[batch] += 1;
				}
				self.assigned.push(batch as u8);
			}
			self.taken[held] = held_taken;
		}

		// An item only opens a batch when its entries fill every earlier one, so the used batches are the first ones.
		let mut starts = [0usize; Self::LIMIT];
		let mut ends = [0usize; Self::LIMIT];
		let (mut batches, mut end) = (0, 0);
		for (batch, size) in sizes.into_iter().enumerate().take_while(|(_, size)| *size != 0) {
			starts[batch] = end;
			end += size;
			ends[batch] = end;
			batches = batch + 1;
		}
		self.order.clear();
		self.order.resize(end, 0);
		for (item, batch) in self.assigned.iter().map(|batch| usize::from(*batch)).enumerate() {
			if batch != Self::LIMIT {
				self.order[starts[batch]] = item as u32;
				starts[batch] += 1;
			}
		}

		// Lanes write what an item writes while others read what theirs only read, so no entry may be both, and the
		// batches only hold when every written entry is one of the array's.
		assert!(
			!past_end,
			"Batched item writes an entry past the end. The most likely cause is an item that names an entry of a longer array than the one the batches were rebuilt for."
		);
		let written = |entry: &u32| {
			let taken = self.taken.get((entry & !Self::FIXED) as usize);
			taken.is_some_and(|taken| *taken != 0)
		};
		assert!(
			!self.fixed.iter().any(written),
			"Batched item reads an entry as fixed that another item writes. The most likely cause is an entry that only some of its items mark with `PairBatches::FIXED`."
		);
		self.ends.extend_from_slice(&ends[..batches]);
	}

	/// Returns the number of batches. Batches fill from the first one, so the large ones lead.
	pub fn len(&self) -> usize {
		self.ends.len()
	}

	/// Returns whether there are no batches.
	pub fn is_empty(&self) -> bool {
		self.ends.is_empty()
	}

	/// Returns the items of one batch, in the order they were given to [`Self::rebuild`].
	///
	/// # Panics
	///
	/// Panics if there is no such batch.
	pub fn batch(&self, batch: usize) -> &[u32] {
		let Some(end) = self.ends.get(batch).copied() else {
			panic!(
				"Batch {batch} does not exist. The most likely cause is a stage whose key is not a batch of the last rebuild."
			);
		};
		let start = if batch == 0 { 0 } else { self.ends[batch - 1] };
		&self.order[start..end]
	}

	/// Returns the items that fit in no batch, in the order they were given to [`Self::rebuild`].
	///
	/// Work through them one at a time after every batch, because they share entries with each other.
	pub fn leftover(&self) -> &[u32] {
		&self.leftover
	}

	/// Returns every group of `batch`, each as a claim on the entries of up to `W` items and the items themselves,
	/// for one thread with exclusive access to the array to work through. Use the claims with
	/// `LaneRanges::batch_mut`.
	///
	/// # Panics
	///
	/// Panics if there is no such batch.
	pub fn batch_groups<const W: usize>(&self, batch: usize) -> impl Iterator<Item = (Claim<W>, &[u32])> + '_ {
		self.groups(batch as u32, self.batch(batch), 0)
	}

	/// Returns each item that fit in no batch as a group of its own, like [`Self::batch_groups`].
	pub fn leftover_groups<const W: usize>(&self) -> impl Iterator<Item = (Claim<W>, &[u32])> + '_ {
		self.leftover.chunks(1).enumerate().map(|(group, item)| {
			let claim = Claim {
				batch: Claim::<W>::LEFTOVER,
				group: group as u32,
			};
			(claim, item)
		})
	}

	/// Returns the entry on `side` of the item at `place` of the group that `claim` names.
	///
	/// # Panics
	///
	/// Panics if the group does not exist in the batches as they are now.
	pub fn entry<const W: usize>(&self, claim: &Claim<W>, side: usize, place: usize) -> usize {
		let group = self.group(claim);
		(self.pairs[group[place.min(group.len() - 1)] as usize][side] & !Self::FIXED) as usize
	}

	/// Returns `items`, the groups of `batch` from group `first` on, in groups of up to `W`, each with its claim.
	pub(super) fn groups<'a, const W: usize>(
		&'a self,
		batch: u32,
		items: &'a [u32],
		first: usize,
	) -> impl Iterator<Item = (Claim<W>, &'a [u32])> + 'a {
		items.chunks(W).enumerate().map(move |(group, items)| {
			let claim = Claim {
				batch,
				group: (first + group) as u32,
			};
			(claim, items)
		})
	}

	/// Returns the number of groups of up to `W` items that `batch` holds.
	fn group_count<const W: usize>(&self, batch: u32) -> usize {
		if batch == Claim::<W>::LEFTOVER {
			self.leftover.len()
		} else {
			self.ends
				.get(batch as usize)
				.map_or(0, |_| self.batch(batch as usize).len().div_ceil(W))
		}
	}

	/// Returns the items of the group that `claim` names.
	///
	/// # Panics
	///
	/// Panics if the group does not exist in the batches as they are now.
	pub(super) fn group<const W: usize>(&self, claim: &Claim<W>) -> &[u32] {
		let group = claim.group as usize;
		assert!(
			group < self.group_count::<W>(claim.batch),
			"Claimed group does not exist. The most likely cause is a claim kept from before the batches were rebuilt with fewer items."
		);
		if claim.batch == Claim::<W>::LEFTOVER {
			&self.leftover[group..group + 1]
		} else {
			let items = self.batch(claim.batch as usize);
			&items[group * W..(group * W + W).min(items.len())]
		}
	}

	/// Returns the entries of `group`, which holds up to `W` items, for each of an item's two sides, and the places
	/// whose entry the group writes, one bit per place.
	pub(super) fn entries<const W: usize>(&self, group: &[u32]) -> ([[u32; W]; 2], [u8; 2]) {
		let (mut entries, mut writable) = ([[0; W]; 2], [0; 2]);
		for place in 0..W {
			// The places past the last item repeat it, so that reading a whole group reads real entries. Nothing
			// is written for them.
			let held = place < group.len();
			let pair = self.pairs[group[place.min(group.len() - 1)] as usize];
			for side in 0..2 {
				entries[side][place] = pair[side] & !Self::FIXED;
				writable[side] |= u8::from(held && pair[side] & Self::FIXED == 0) << place;
			}
		}
		(entries, writable)
	}
}

/// The `Claim` struct names one group of up to `W` batched items, whose entries a lane may reach while its batch is
/// worked through.
///
/// `LaneRanges::share` gives each lane its own. Keep it with what is worked out for the group, and pass it to
/// `BatchOwned::get` and `BatchOwned::write` on every pass over the batch. It is only a number: the
/// `LaneRanges` looks its entries up in the batches it keeps, and checks that the group is the lane's share of the
/// stage's batch, so a claim kept past a rebuild or taken to another array can't reach another lane's entries.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Claim<const W: usize> {
	/// The batch, or [`Self::LEFTOVER`] for an item that fit in no batch.
	batch: u32,
	/// The group's position among the groups of its batch.
	group: u32,
}

impl<const W: usize> Claim<W> {
	/// The batch of the groups that [`PairBatches::leftover_groups`] names.
	const LEFTOVER: u32 = u32::MAX;

	/// Returns the batch this claim's group is in, or [`Self::LEFTOVER`].
	pub(super) fn batch(&self) -> u32 {
		self.batch
	}

	/// Returns the group's position among the groups of its batch.
	pub(super) fn group(&self) -> u32 {
		self.group
	}
}
