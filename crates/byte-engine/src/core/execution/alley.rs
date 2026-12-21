#![expect(
	clippy::disallowed_types,
	reason = "A synchronization primitive: lanes write disjoint parts of this storage through shared references, which these cells implement, and its checks keep each lane to its own part"
)]
/// Reusable multi-lane parallel executor (Fleury's Multi-Core By Default): lanes run one function and coordinate via lock-free collective sections.
/// All lanes must enter identical sections in the same order (max 32 valued sections <= 64B/64-align per dispatch); mismatches or panics fail the dispatch cleanly.
pub struct Alley {
	pool: LanePool,
	/// Persistent collective rendezvous storage (avoids per-dispatch allocation and identifies this alley via [`Sections::alley`]).
	sections: Sections,
	/// Monotonic first section index for the next dispatch so stale posts from earlier dispatches are ignored.
	next_section: u64,
}

/// Shared value-producing function executed by every lane during an [`Alley`] dispatch.
pub trait AlleyFunction<R> = for<'dispatch> Fn(&mut ConcreteLane<'dispatch>) -> R + Sync;

/// The `Lane` trait identifies a logical parallel path through an [`Alley`].
pub trait Lane {
	fn idx(&self) -> usize;
}

/// The `LaneMut` struct provides one stable lane with exclusive access to a mutable resource.
pub struct LaneMut<'value, T> {
	owner_lane: usize,
	value: UnsafeCell<&'value mut T>,
}

impl<'value, T> LaneMut<'value, T> {
	fn new(owner_lane: usize, value: &'value mut T) -> Self {
		Self {
			owner_lane,
			value: UnsafeCell::new(value),
		}
	}
}

// SAFETY: Only `owner_lane` dereferences `value` in `only_one_runs_mut`, and the blocking dispatch bounds its lifetime.
#[allow(unsafe_code, reason = "A stable owner lane provides exclusive mutable resource access.")]
unsafe impl<T: Send> Sync for LaneMut<'_, T> {}

/// Grants lanes alternating exclusive ([`ConcreteLane::broadcast_mut`]) and shared ([`ConcreteLane::each_ref`]) access to one resource via [`Alley::execute_phased`].
pub struct LanePhased<'value, T> {
	value: UnsafeCell<&'value mut T>,
}

// SAFETY: Collective sections strictly separate exclusive (`broadcast_mut`) and shared (`each_ref`) access (see `Sections`), and the blocking dispatch bounds lifetimes to `&mut T`.
#[allow(unsafe_code, reason = "Collective sections separate exclusive and shared resource access.")]
unsafe impl<T: Send + Sync> Sync for LanePhased<'_, T> {}

mod lane_resources_private {
	// This token keeps wrapper construction inside the Alley dispatch API.
	pub struct BindToken;
}

/// Binds 1 to 8 mutable references to stable owner lanes for an [`Alley`] dispatch.
pub trait IntoLaneResources {
	/// The wrappers shared with every lane during the blocking dispatch.
	type Bound: Sync;

	fn bind(self, parallelism: usize, next_index: &mut usize, _token: lane_resources_private::BindToken) -> Self::Bound;
}

impl<'value, T: Send> IntoLaneResources for &'value mut T {
	type Bound = LaneMut<'value, T>;

	fn bind(self, parallelism: usize, next_index: &mut usize, _token: lane_resources_private::BindToken) -> Self::Bound {
		let owner_lane = *next_index % parallelism;
		*next_index += 1;
		LaneMut::new(owner_lane, self)
	}
}

macro_rules! impl_into_lane_resources_for_tuple {
	($(($resource_type:ident, $resource:ident)),+) => {
		impl<'value, $($resource_type: Send),+> IntoLaneResources for ($(&'value mut $resource_type,)+) {
			type Bound = ($(LaneMut<'value, $resource_type>,)+);

			fn bind(
				self,
				parallelism: usize,
				next_index: &mut usize,
				_token: lane_resources_private::BindToken,
			) -> Self::Bound {
				let ($($resource,)+) = self;
				($($resource.bind(parallelism, next_index, lane_resources_private::BindToken),)+)
			}
		}
	};
}

impl_into_lane_resources_for_tuple!((T0, resource0));
impl_into_lane_resources_for_tuple!((T0, resource0), (T1, resource1));
impl_into_lane_resources_for_tuple!((T0, resource0), (T1, resource1), (T2, resource2));
impl_into_lane_resources_for_tuple!((T0, resource0), (T1, resource1), (T2, resource2), (T3, resource3));
impl_into_lane_resources_for_tuple!(
	(T0, resource0),
	(T1, resource1),
	(T2, resource2),
	(T3, resource3),
	(T4, resource4)
);
impl_into_lane_resources_for_tuple!(
	(T0, resource0),
	(T1, resource1),
	(T2, resource2),
	(T3, resource3),
	(T4, resource4),
	(T5, resource5)
);
impl_into_lane_resources_for_tuple!(
	(T0, resource0),
	(T1, resource1),
	(T2, resource2),
	(T3, resource3),
	(T4, resource4),
	(T5, resource5),
	(T6, resource6)
);
impl_into_lane_resources_for_tuple!(
	(T0, resource0),
	(T1, resource1),
	(T2, resource2),
	(T3, resource3),
	(T4, resource4),
	(T5, resource5),
	(T6, resource6),
	(T7, resource7)
);

/// The `LaneValues` struct provides lane-ordered iteration over completed collective values.
pub struct LaneValues<'dispatch, T> {
	/// Lane 0's value pointer (strided by `size_of::<LaneBlock>()`); unused for ZSTs.
	first: *const u8,
	next_lane: usize,
	lane_count: usize,
	marker: PhantomData<&'dispatch T>,
}

impl<'dispatch, T> LaneValues<'dispatch, T> {
	/// Makes the values of `lane_count` lanes, the first one's at `first`, which is only read for values with a size.
	fn new(first: *const u8, lane_count: usize) -> Self {
		Self {
			first,
			next_lane: 0,
			lane_count,
			marker: PhantomData,
		}
	}

	#[allow(unsafe_code, reason = "Lane values are copied from synchronized strided storage.")]
	fn read_lane(&self, lane_idx: usize) -> T
	where
		T: Copy,
	{
		if size_of::<T>() == 0 {
			// SAFETY: Every lane produced a `T`, and reading a ZST from any aligned dangling pointer is valid.
			return unsafe { NonNull::<T>::dangling().as_ptr().read() };
		}
		// SAFETY: `lane_idx < lane_count` and lane blocks are contiguous within `Sections::lanes`.
		let lane = unsafe { self.first.add(lane_idx * size_of::<LaneBlock>()) };
		// SAFETY: Section validated size/alignment/type, all lanes wrote before barrier, and slots are write-once per dispatch.
		unsafe { lane.cast::<T>().read() }
	}
}

impl<T> Clone for LaneValues<'_, T> {
	fn clone(&self) -> Self {
		Self {
			first: self.first,
			next_lane: self.next_lane,
			lane_count: self.lane_count,
			marker: PhantomData,
		}
	}
}

impl<T: Copy> Iterator for LaneValues<'_, T> {
	type Item = T;

	fn next(&mut self) -> Option<Self::Item> {
		if self.next_lane == self.lane_count {
			return None;
		}

		let lane_idx = self.next_lane;
		self.next_lane += 1;
		Some(self.read_lane(lane_idx))
	}

	fn size_hint(&self) -> (usize, Option<usize>) {
		let remaining = self.lane_count - self.next_lane;
		(remaining, Some(remaining))
	}
}

impl<T: Copy> ExactSizeIterator for LaneValues<'_, T> {}
impl<T: Copy> std::iter::FusedIterator for LaneValues<'_, T> {}

/// Lane-local collective context; lock-free and allocation-free, with the first arriving lane running claims/broadcasts.
pub struct ConcreteLane<'dispatch> {
	lane_idx: usize,
	lane_count: usize,
	/// The alley that runs the dispatch.
	alley: AlleyId,
	sections: &'dispatch Sections,
	/// Dispatch's starting section number; distinguishes this dispatch's posts from earlier ones.
	first_section: u64,
	/// The collective section this lane runs next.
	next_section: u64,
	/// The slot that the next collective section with values keeps them in.
	next_slot: usize,
	/// Makes `ConcreteLane` `!Sync` so `&ConcreteLane` proves the caller is on this lane's thread (used by [`LaneOwned`]).
	on_its_thread: PhantomData<Cell<()>>,
}

impl<'dispatch> ConcreteLane<'dispatch> {
	fn new(lane_idx: usize, lane_count: usize, alley: AlleyId, sections: &'dispatch Sections, first_section: u64) -> Self {
		Self {
			lane_idx,
			lane_count,
			alley,
			sections,
			first_section,
			next_section: first_section,
			next_slot: 0,
			on_its_thread: PhantomData,
		}
	}

	/// Unique identity of this lane's alley, checked by [`LaneOwned`] and [`LaneRanges`].
	pub fn alley(&self) -> AlleyId {
		self.alley
	}

	/// Runs `f` on the first lane to reach this claim section without blocking other lanes; all lanes must reach it in order.
	pub fn only_one_runs<F>(&mut self, f: F)
	where
		F: FnOnce(),
	{
		self.with_limited_parallelism(1, f);
	}

	/// Runs `f` with `resource` only on its stable owner lane (single branch, no synchronization).
	#[allow(
		unsafe_code,
		reason = "The resource owner lane exclusively dereferences its bound mutable value."
	)]
	pub fn only_one_runs_mut<T, R>(&mut self, resource: &LaneMut<'_, T>, f: impl FnOnce(&mut T) -> R) -> Option<R> {
		if self.lane_idx != resource.owner_lane {
			return None;
		}

		// SAFETY: Only `owner_lane` enters this branch and executes calls sequentially before dispatch returns.
		let value = unsafe { &mut **resource.value.get() };
		Some(f(value))
	}

	/// Runs `f` on up to the first `limit` lanes to reach this claim section without blocking; all lanes must pass the same `limit` in order.
	pub fn with_limited_parallelism<F>(&mut self, limit: usize, f: F)
	where
		F: FnOnce(),
	{
		if limit >= self.lane_count {
			// All lanes run it so no claim is needed; still abort if the dispatch already failed.
			self.check_failure();
			f();
		} else if limit > 0 && self.claim(limit) {
			f();
		}
	}

	/// Runs `f` exclusively on `resource` on the first arriving lane and broadcasts its result; other lanes wait so later [`Self::each_ref`] sees all writes.
	/// Return `()` in loops so it does not consume the 32-slot valued-section limit.
	#[allow(
		unsafe_code,
		reason = "The lane that runs the broadcast exclusively dereferences the phased resource."
	)]
	pub fn broadcast_mut<T, R, F>(&mut self, resource: &LanePhased<'_, T>, f: F) -> R
	where
		R: Copy + Send + Sync + 'static,
		F: FnOnce(&mut T) -> R,
	{
		let section = self.next_section::<R>();
		self.run_broadcast(section, true, || {
			// SAFETY: Only the winning broadcast lane runs this after verifying no lane holds shared access; concurrent entrants fail before touching `resource`.
			let value = unsafe { &mut **resource.value.get() };
			f(value)
		})
	}

	/// Runs `f` on every lane with shared access to `resource` and returns lane-ordered results after all lanes finish.
	/// Return `()` in loops to avoid the 32-slot valued-section limit.
	#[allow(unsafe_code, reason = "Every lane shares the phased resource for one collective section.")]
	pub fn each_ref<T, R, F>(&mut self, resource: &LanePhased<'_, T>, f: F) -> LaneValues<'dispatch, R>
	where
		R: Copy + Send + Sync + 'static,
		F: FnOnce(&T, &Self) -> R,
	{
		let section = self.next_section::<R>();
		let lane = &*self;
		lane.run_each(section, Some(0), || {
			// SAFETY: Entry post verified no active broadcast; any concurrent broadcast sees our post and fails; barrier ensures shared borrows end before later exclusive sections.
			let value = unsafe { &**resource.value.get() };
			f(value, lane)
		})
	}

	/// Like [`Self::each_ref`], passing a [`Stage`] proving all lanes entered this stage with the same `key` (mismatched keys fail the dispatch).
	#[allow(unsafe_code, reason = "Every lane shares the phased resource for one collective section.")]
	pub fn each_ref_keyed<T, R, F>(&mut self, resource: &LanePhased<'_, T>, key: u32, f: F) -> LaneValues<'dispatch, R>
	where
		R: Copy + Send + Sync + 'static,
		F: FnOnce(&T, &Stage<'_, 'dispatch>) -> R,
	{
		let section = self.next_section::<R>();
		let stage = Stage { lane: &*self, key };
		stage.lane.run_each(section, Some(key), || {
			// SAFETY: Same as `each_ref`: entry post with `key` verified no active broadcast, and barrier bounds shared borrows to this section.
			let value = unsafe { &**resource.value.get() };
			f(value, &stage)
		})
	}

	/// Returns this lane's balanced slice partition; all lanes must pass the same slice to cover it once.
	pub fn share<'values, T>(&self, values: &'values [T]) -> &'values [T] {
		&values[self.share_range(values.len())]
	}

	/// Returns this lane's balanced index range of `len` items for partitioning parallel arrays; all lanes must pass the same `len`.
	pub fn share_range(&self, len: usize) -> Range<usize> {
		shared_range(len, self.lane_idx, self.lane_count)
	}

	/// Runs `f` on the first arriving lane and broadcasts its result to all lanes (max 32 valued sections per dispatch; ZSTs unlimited).
	pub fn broadcast<T, F>(&mut self, f: F) -> T
	where
		T: Copy + Send + Sync + 'static,
		F: FnOnce() -> T,
	{
		let section = self.next_section::<T>();
		self.run_broadcast(section, false, f)
	}

	/// Runs `f` on every lane and returns lane-ordered values once all finish (max 32 valued sections per dispatch; ZSTs unlimited).
	pub fn each<T, F>(&mut self, f: F) -> LaneValues<'dispatch, T>
	where
		T: Copy + Send + Sync + 'static,
		F: FnOnce() -> T,
	{
		let section = self.next_section::<T>();
		self.run_each(section, None, f)
	}

	/// Runs `f` on each lane's balanced partition of `values` and returns all lane results in order.
	pub fn each_shared<T, R, F>(&mut self, values: &[T], f: F) -> LaneValues<'dispatch, R>
	where
		T: Sync,
		R: Copy + Send + Sync + 'static,
		F: FnOnce(&[T]) -> R,
	{
		let partition = self.share(values);
		self.each(move || f(partition))
	}

	/// Takes this lane's turn at the next collective section, which returns a `T` to the lane.
	fn next_section<T>(&mut self) -> Section {
		// A lane that caught the panic of a failed dispatch runs no further section.
		self.check_failure();
		let index = self.next_section;
		self.next_section += 1;
		let valued = size_of::<T>() != 0;
		let slot = self.next_slot;
		// A value without size needs no storage, so only the other sections take one of the dispatch's slots.
		if valued {
			if size_of::<T>() > COLLECTIVE_VALUE_SIZE || align_of::<T>() > COLLECTIVE_VALUE_ALIGNMENT {
				self.fail();
				panic!(
					"Collective value does not fit. Section {} returns a value of more than {COLLECTIVE_VALUE_SIZE} bytes or aligned to more than {COLLECTIVE_VALUE_ALIGNMENT}. The most likely cause is returning the data itself where a count or an index would do.",
					index - self.first_section
				);
			}
			if slot == COLLECTIVE_SECTION_COUNT {
				self.fail();
				panic!(
					"Collective value capacity exceeded. A dispatch keeps the values of at most {COLLECTIVE_SECTION_COUNT} collective sections. The most likely cause is a loop of sections that return a value where `()` would do."
				);
			}
			self.next_slot += 1;
		}
		Section { index, valued, slot }
	}

	/// Returns the number of `section` within the dispatch, counted from one, as a [`Turn`] names it.
	fn number(&self, section: &Section) -> u64 {
		section.index - self.first_section + 1
	}

	/// Runs broadcast `section` on the first arriving lane (`exclusive` guards `LanePhased` access) and returns its value to all lanes.
	fn run_broadcast<T, F>(&self, section: Section, exclusive: bool, f: F) -> T
	where
		T: Copy + Send + Sync + 'static,
		F: FnOnce() -> T,
	{
		if self.lane_count == 1 {
			// One lane has no other lane to meet.
			return self.guarded(f);
		}
		self.meet_at_broadcast(section, exclusive, f)
	}

	/// Multi-lane broadcast slow path; kept out of line so single-lane callers stay small.
	#[inline(never)]
	#[allow(
		unsafe_code,
		reason = "The lane that runs a broadcast hands its value to the other lanes through the section's slot."
	)]
	fn meet_at_broadcast<T, F>(&self, section: Section, exclusive: bool, f: F) -> T
	where
		T: Copy + Send + Sync + 'static,
		F: FnOnce() -> T,
	{
		if !self.take_broadcast(&section, exclusive) {
			return self.receive_broadcast(&section);
		}
		if exclusive {
			self.check_exclusive(&section);
		}
		let value = self.guarded(f);
		if section.valued {
			// SAFETY: `next_section` validated `T` fits; only the broadcast winner writes this unique slot before releasing `turn`.
			unsafe { self.sections.values[section.slot].keep(section.index, value) };
		}
		let ended = Turn::broadcast(self.number(&section), section.valued).ended();
		self.sections.turn.0.store(ended.0, Ordering::Release);
		value
	}

	/// Attempts to claim broadcast `section` for this lane; returns `true` if this lane won.
	fn take_broadcast(&self, section: &Section, exclusive: bool) -> bool {
		let number = self.number(section);
		let taken = Turn::broadcast(number, section.valued);
		let turns = &self.sections.turn.0;
		let mut turn = Turn(turns.load(Ordering::Acquire));
		while turn.section() < number {
			// Lanes pass a broadcast only once it ended, so one that has not is in a section this lane ran differently.
			if !turn.has_ended() {
				self.mismatch(section);
			}
			// `SeqCst` for exclusive broadcasts pairs with `enter_shared` so neither side can miss the other.
			let order = if exclusive { Ordering::SeqCst } else { Ordering::Acquire };
			match turns.compare_exchange_weak(turn.0, taken.0, order, Ordering::Acquire) {
				Ok(_) => return true,
				Err(current) => turn = Turn(current),
			}
		}
		false
	}

	/// Fails the dispatch if any other lane currently holds shared resource access; later entrants see our turn and fail instead.
	fn check_exclusive(&self, section: &Section) {
		// Orders our turn write before reading other lanes' posts (see `Sections`).
		fence(Ordering::SeqCst);
		for (lane_idx, block) in self.sections.lanes[..self.lane_count].iter().enumerate() {
			if lane_idx != self.lane_idx
				&& LaneBlock::reaches(block.post.load(Ordering::Relaxed), self.first_section, section.index)
			{
				self.mismatch(section);
			}
		}
	}

	/// Waits for the broadcast `section` winner to finish and reads its value, failing on operation or type mismatch.
	#[allow(unsafe_code, reason = "Reads the value the lane that ran the broadcast kept in its slot.")]
	fn receive_broadcast<T: Copy + 'static>(&self, section: &Section) -> T {
		let number = self.number(section);
		let slot = self.sections.values.get(section.slot);
		let mut waits = 0;
		let kept = loop {
			let turn = Turn(self.sections.turn.0.load(Ordering::Acquire));
			if turn.section() > number {
				// Turn advanced past us; slot holds `section.index` iff the winner stored a value for this section.
				break slot.is_some_and(|slot| slot.holds(section.index));
			}
			// A lane that took this section took it before this lane looked, and the turn never goes back.
			if turn.is_claim() || turn.valued() != section.valued {
				self.mismatch(section);
			}
			if turn.has_ended() {
				break section.valued;
			}
			self.pause(&mut waits);
		};
		if kept != section.valued {
			self.mismatch(section);
		}
		let Some(slot) = slot.filter(|_| section.valued) else {
			// SAFETY: Winner returned a `T` and ZST reads are valid at any aligned address.
			return unsafe { NonNull::<T>::dangling().as_ptr().read() };
		};
		// SAFETY: Winner wrote value + type before releasing `turn` (acquired above), and slot is write-once per dispatch.
		if unsafe { slot.value_type() } != TypeId::of::<T>() {
			self.type_mismatch(section);
		}
		// SAFETY: As above, the slot holds a `T`, which the check above confirmed.
		unsafe { slot.read() }
	}

	/// Claims a spot in the next claim section (up to `limit` lanes); returns whether this lane won a spot.
	#[inline(never)]
	fn claim(&mut self, limit: usize) -> bool {
		let section = self.next_section::<()>();
		let number = self.number(&section);
		let limit = limit.min(Turn::MOST_CLAIMS);
		let turns = &self.sections.turn.0;
		let mut turn = Turn(turns.load(Ordering::Acquire));
		loop {
			let taken = if turn.section() > number {
				// A lane ahead took a later section, which leaves this one to the lanes that reached it before.
				return false;
			} else if turn.section() == number {
				if !turn.is_claim() {
					self.mismatch(&section);
				}
				if turn.count() >= limit {
					return false;
				}
				turn.taken_again()
			} else {
				// Lanes pass a broadcast only once it ended, so one that has not is in a section this lane ran differently.
				if !turn.has_ended() {
					self.mismatch(&section);
				}
				Turn::claim(number)
			};
			match turns.compare_exchange_weak(turn.0, taken.0, Ordering::Acquire, Ordering::Acquire) {
				Ok(_) => return true,
				Err(current) => turn = Turn(current),
			}
		}
	}

	/// Runs `each` section `section` on every lane (`entry` = `Some(key)` guards shared resource access) and returns lane-ordered values.
	#[allow(
		unsafe_code,
		reason = "Each lane writes its value to its own slot, which the other lanes read once it arrived."
	)]
	fn run_each<T, F>(&self, section: Section, entry: Option<u32>, f: F) -> LaneValues<'dispatch, T>
	where
		T: Copy + Send + Sync + 'static,
		F: FnOnce() -> T,
	{
		if self.lane_count == 1 {
			// One lane has no other lane to meet.
			let value = self.guarded(f);
			if section.valued {
				// SAFETY: `Self::next_section` checked that a `T` fits a slot, and only this lane reaches it.
				unsafe { self.sections.lanes[0].slots[section.slot].write(value) };
			}
			return self.values(&section);
		}
		self.meet_at_each(section, entry, f)
	}

	/// Multi-lane `each` slow path; kept out of line so single-lane callers stay small.
	#[inline(never)]
	#[allow(
		unsafe_code,
		reason = "Each lane writes its value to its own slot, which the other lanes read once it arrived."
	)]
	fn meet_at_each<T, F>(&self, section: Section, entry: Option<u32>, f: F) -> LaneValues<'dispatch, T>
	where
		T: Copy + Send + Sync + 'static,
		F: FnOnce() -> T,
	{
		let block = &self.sections.lanes[self.lane_idx];
		if let Some(key) = entry {
			self.enter_shared(&section, key);
		}
		let value = self.guarded(f);
		if section.valued {
			// SAFETY: `next_section` validated `T` fits; only this lane writes its slot once before releasing arrival.
			unsafe { block.slots[section.slot].put(value) };
		}
		let shared = entry.is_some();
		block.arrive(section.index, shared, section.valued);
		self.await_others::<T>(&section, shared);
		// A lane that has not seen this lane arrive yet finds out from this that the section ended.
		block.complete(section.index);
		self.values(&section)
	}

	/// Posts shared-resource entry with `key` (SeqCst) and checks `turn`/other posts so conflicting broadcasts or keys fail before touching the resource.
	fn enter_shared(&self, section: &Section, key: u32) {
		let entered = LaneBlock::entered(section.index, section.valued);
		self.sections.lanes[self.lane_idx].enter(entered, key);
		let turn = Turn(self.sections.turn.0.load(Ordering::SeqCst));
		// Lanes pass a broadcast only once it ended, so one that has not is in a section this lane ran differently.
		if turn.section() >= self.number(section) || !turn.has_ended() {
			self.mismatch(section);
		}
		let arrived = LaneBlock::arrived_at(section.index, true, section.valued);
		for (lane_idx, block) in self.sections.lanes[..self.lane_count].iter().enumerate() {
			if lane_idx == self.lane_idx {
				continue;
			}
			let posted = block.post.load(Ordering::SeqCst);
			if posted == entered || posted == arrived {
				// The lane wrote its key before its post, which this load acquired, and keeps it until this lane arrives.
				if block.key.load(Ordering::Relaxed) != key {
					self.mismatch(section);
				}
			} else if LaneBlock::posted(posted).0 >= section.index {
				// No lane can leave before we arrive, so any other post at or past this section is a mismatch.
				self.mismatch(section);
			}
		}
	}

	/// Waits for all other lanes to arrive at `each` section `section`, verifying matching kind/type (trusts a lane that already completed it).
	#[allow(unsafe_code, reason = "Reads the types the other lanes kept with their values.")]
	fn await_others<T: 'static>(&self, section: &Section, shared: bool) {
		let arrived = LaneBlock::arrived_at(section.index, shared, section.valued);
		// A lane that reaches the resource here is still at work while its post says that it entered.
		let working = if shared {
			LaneBlock::entered(section.index, section.valued)
		} else {
			arrived
		};
		for (lane_idx, block) in self.sections.lanes[..self.lane_count].iter().enumerate() {
			if lane_idx == self.lane_idx {
				continue;
			}
			let mut waits = 0;
			loop {
				let posted = block.post.load(Ordering::Acquire);
				if posted == arrived {
					// SAFETY: Peer wrote value + type before releasing arrival, and slots are write-once per dispatch.
					if section.valued && unsafe { block.slots[section.slot].value_type() } != TypeId::of::<T>() {
						self.type_mismatch(section);
					}
					break;
				}
				let (posted_section, finished) = LaneBlock::posted(posted);
				// What lanes posted in an earlier dispatch numbers sections before this one's.
				if posted_section >= self.first_section {
					if posted_section > section.index || finished {
						// Peer advanced or finished; it could only legally leave if it recorded completing this section.
						if block.completed.load(Ordering::Acquire) != section.index {
							self.mismatch(section);
						}
						break;
					}
					if posted_section == section.index && posted != working {
						// The lane is in this section, but not as this lane is.
						self.mismatch(section);
					}
				}
				self.pause(&mut waits);
			}
		}
	}

	/// Returns the values every lane gave `section`, which has ended.
	fn values<T>(&self, section: &Section) -> LaneValues<'dispatch, T> {
		let first = if section.valued {
			self.sections.lanes[0].slots[section.slot].value_ptr()
		} else {
			NonNull::<u8>::dangling().as_ptr().cast_const()
		};
		LaneValues::new(first, self.lane_count)
	}

	/// Spins briefly then yields while waiting for peers, aborting if any lane failed the dispatch.
	fn pause(&self, waits: &mut u32) {
		self.check_failure();
		if *waits < SECTION_SPINS {
			*waits += 1;
			spin_loop();
		} else {
			yield_now();
		}
	}

	/// Runs `f`, and fails the dispatch for every lane if it panics, before the panic leaves the section.
	fn guarded<T>(&self, f: impl FnOnce() -> T) -> T {
		let guard = FailOnUnwind(self);
		let value = f();
		std::mem::forget(guard);
		value
	}

	/// Panics if a lane failed the dispatch.
	fn check_failure(&self) {
		if self.sections.failed(self.first_section) {
			panic!(
				"Collective failed. The most likely cause is a lane of this dispatch that panicked or ran a different collective operation."
			);
		}
	}

	/// Fails the dispatch for every lane, as this lane's doing.
	fn fail(&self) {
		self.sections.fail(self.first_section, self.lane_idx);
	}

	/// Fails the dispatch for every lane with what this lane panicked with.
	#[allow(unsafe_code, reason = "A lane writes its own panic while it runs.")]
	fn fail_with(&self, panic: Box<dyn Any + Send>) {
		// SAFETY: Only this lane writes its panic, and the caller reads it once every lane finished.
		unsafe { *self.sections.lanes[self.lane_idx].panic.get() = Some(panic) };
		self.fail();
	}

	/// Posts lane completion so peers waiting in a later section fail instead of hanging.
	fn finish(&self) {
		self.sections.lanes[self.lane_idx].finish(self.next_section);
	}

	#[cold]
	#[inline(never)]
	fn mismatch(&self, section: &Section) -> ! {
		self.fail();
		panic!(
			"Collective operation mismatch at section {}. The most likely cause is that lanes took different branches, so they did not all run the same operation, with or without a value and with the same key, in the same order.",
			section.index - self.first_section
		)
	}

	#[cold]
	#[inline(never)]
	fn type_mismatch(&self, section: &Section) -> ! {
		self.fail();
		panic!(
			"Collective type mismatch at section {}. The most likely cause is lanes that return values of different types from the same section.",
			section.index - self.first_section
		)
	}
}

/// Drop guard that fails the dispatch if lane work unwinds, preventing peers from hanging.
struct FailOnUnwind<'lane, 'dispatch>(&'lane ConcreteLane<'dispatch>);

impl Drop for FailOnUnwind<'_, '_> {
	fn drop(&mut self) {
		self.0.fail();
	}
}

/// Scoped token from [`ConcreteLane::each_ref_keyed`] proving all lanes are in the same keyed stage.
pub struct Stage<'lane, 'dispatch> {
	lane: &'lane ConcreteLane<'dispatch>,
	key: u32,
}

impl<'lane, 'dispatch> Stage<'lane, 'dispatch> {
	/// Returns the lane that runs the stage.
	pub fn lane(&self) -> &'lane ConcreteLane<'dispatch> {
		self.lane
	}

	/// Returns the key every lane runs the stage with.
	pub fn key(&self) -> u32 {
		self.key
	}
}

/// The `SharedLane` struct provides lane-local access to one exclusive partition of shared mutable data.
pub struct SharedLane<'dispatch, 'values, T> {
	lane: &'values mut ConcreteLane<'dispatch>,
	values: &'values mut [T],
}

impl<'dispatch, 'values, T> SharedLane<'dispatch, 'values, T> {
	fn new(lane: &'values mut ConcreteLane<'dispatch>, values: &'values mut [T]) -> Self {
		Self { lane, values }
	}

	/// Mutates this lane's partition and returns all lane results in order; all lanes must enter in order with the same `R`.
	pub fn each_shared_mut<R, F>(&mut self, f: F) -> LaneValues<'dispatch, R>
	where
		R: Copy + Send + Sync + 'static,
		F: FnOnce(&mut [T]) -> R,
	{
		let values = &mut *self.values;
		self.lane.each(move || f(values))
	}
}

impl<'dispatch, T> Deref for SharedLane<'dispatch, '_, T> {
	type Target = ConcreteLane<'dispatch>;

	fn deref(&self) -> &Self::Target {
		self.lane
	}
}

impl<T> DerefMut for SharedLane<'_, '_, T> {
	fn deref_mut(&mut self) -> &mut Self::Target {
		self.lane
	}
}

impl Lane for ConcreteLane<'_> {
	fn idx(&self) -> usize {
		self.lane_idx
	}
}

impl<T> Lane for SharedLane<'_, '_, T> {
	fn idx(&self) -> usize {
		self.lane.idx()
	}
}

/// Returns the balanced index range assigned to one lane out of `value_count` values.
fn shared_range(value_count: usize, lane_idx: usize, lane_count: usize) -> Range<usize> {
	let minimum_len = value_count / lane_count;
	let larger_partition_count = value_count % lane_count;
	let start = lane_idx * minimum_len + lane_idx.min(larger_partition_count);
	start..start + minimum_len + usize::from(lane_idx < larger_partition_count)
}

/// Max valued collective sections per dispatch (ZSTs like `()` are unlimited).
const COLLECTIVE_SECTION_COUNT: usize = 32;
const COLLECTIVE_VALUE_SIZE: usize = 64;
const COLLECTIVE_VALUE_ALIGNMENT: usize = 64;

/// Spin iterations (~10 us) before yielding while waiting on peer lanes in a section.
const SECTION_SPINS: u32 = 1 << 10;

/// The `Section` struct names one lane's turn at a collective section.
struct Section {
	/// The section's number, counted across the alley's dispatches.
	index: u64,
	/// Whether the section's value has a size, so that lanes keep it in a slot.
	valued: bool,
	/// Value slot index (or [`COLLECTIVE_SECTION_COUNT`] when full for unvalued sections).
	slot: usize,
}

/// Lock-free collective rendezvous state: per-lane [`LaneBlock`]s avoid false sharing, and [`Self::turn`] arbitrates broadcasts/claims.
/// SeqCst store-then-load between `enter_shared` and exclusive `take_broadcast` guarantees conflicting resource accesses detect each other.
struct Sections {
	/// Latest claimed/broadcast section within this dispatch (reset before each dispatch).
	turn: TurnLine,
	failure: FailureLine,
	/// The values of the dispatch's broadcasts, one slot for each section with values.
	values: Box<[Slot; COLLECTIVE_SECTION_COUNT]>,
	/// One block for each lane of the alley, each lane's after the one before it.
	lanes: Box<[LaneBlock]>,
}

impl Sections {
	/// Stable alley identity derived from the heap-pinned broadcast slots address.
	fn alley(&self) -> AlleyId {
		AlleyId::owning(&*self.values)
	}

	fn new(lanes: usize) -> Self {
		Self {
			turn: TurnLine(AtomicU64::new(Turn::NONE.0)),
			failure: FailureLine {
				dispatch: AtomicU64::new(0),
				lane: AtomicUsize::new(0),
			},
			values: Box::new(std::array::from_fn(|_| Slot::new())),
			lanes: (0..lanes).map(|_| LaneBlock::new()).collect(),
		}
	}

	/// Clears the turn for a dispatch whose lanes have not started.
	fn start(&self) {
		self.turn.0.store(Turn::NONE.0, Ordering::Relaxed);
	}

	/// Records `lane` as the first failure for `first_section` if none was recorded yet.
	fn fail(&self, first_section: u64, lane: usize) {
		if self.failure.dispatch.fetch_max(first_section, Ordering::AcqRel) < first_section {
			self.failure.lane.store(lane, Ordering::Relaxed);
		}
	}

	/// Returns whether a lane failed the dispatch whose first section is `first_section`.
	fn failed(&self, first_section: u64) -> bool {
		self.failure.dispatch.load(Ordering::Relaxed) == first_section
	}

	/// Returns the first lane that failed `first_section`; call only after all lanes finish.
	fn failed_lane(&self, first_section: u64) -> Option<usize> {
		self.failed(first_section).then(|| self.failure.lane.load(Ordering::Relaxed))
	}

	/// Returns the next dispatch's starting section number past all posts/turns of this dispatch; call after all lanes finish.
	fn after(&self, first_section: u64, lane_count: usize) -> u64 {
		// Every lane finishes with a post of the section after its last one.
		let finished = |block: &LaneBlock| LaneBlock::posted(block.post.load(Ordering::Relaxed)).0;
		// Healthy dispatches reach the same final section on every lane; failed ones may diverge.
		let last = if self.failed(first_section) {
			self.lanes[..lane_count].iter().map(finished).max().unwrap_or(first_section)
		} else {
			finished(&self.lanes[0])
		};
		let turn = Turn(self.turn.0.load(Ordering::Relaxed));
		// A finish post names the section after the lane's last, so the next dispatch starts one later still.
		last.max(first_section + turn.section()) + 1
	}
}

/// The `TurnLine` struct holds the [`Turn`] of a dispatch on cache lines of its own.
#[repr(align(128))]
struct TurnLine(AtomicU64);

/// Packed atomic turn state (1-based section, claim/ended/valued flags, claim count); section monotonically increases within a dispatch.
#[derive(Clone, Copy)]
struct Turn(u64);

impl Turn {
	const CLAIM: u64 = 1;
	const ENDED: u64 = 1 << 1;
	const VALUED: u64 = 1 << 2;
	const COUNT_SHIFT: u32 = 4;
	const SECTION_SHIFT: u32 = 20;
	/// The most lanes that take one claim.
	const MOST_CLAIMS: usize = (1 << (Self::SECTION_SHIFT - Self::COUNT_SHIFT)) - 1;
	/// What a dispatch starts with: no section, and none to wait for.
	const NONE: Self = Self(Self::ENDED);

	/// The broadcast `section`, which a lane runs.
	fn broadcast(section: u64, valued: bool) -> Self {
		Self(section << Self::SECTION_SHIFT | if valued { Self::VALUED } else { 0 })
	}

	/// The claim `section`, which one lane took. A claim has nothing to wait for, so it has ended.
	fn claim(section: u64) -> Self {
		Self(section << Self::SECTION_SHIFT | 1 << Self::COUNT_SHIFT | Self::ENDED | Self::CLAIM)
	}

	/// The same broadcast, once its lane ran it.
	fn ended(self) -> Self {
		Self(self.0 | Self::ENDED)
	}

	/// The same claim, which one more lane took.
	fn taken_again(self) -> Self {
		Self(self.0 + (1 << Self::COUNT_SHIFT))
	}

	fn section(self) -> u64 {
		self.0 >> Self::SECTION_SHIFT
	}

	fn is_claim(self) -> bool {
		self.0 & Self::CLAIM != 0
	}

	fn has_ended(self) -> bool {
		self.0 & Self::ENDED != 0
	}

	fn valued(self) -> bool {
		self.0 & Self::VALUED != 0
	}

	fn count(self) -> usize {
		(self.0 >> Self::COUNT_SHIFT) as usize & Self::MOST_CLAIMS
	}
}

/// The `FailureLine` struct records the dispatch that a lane failed last, on cache lines of its own.
#[repr(align(128))]
struct FailureLine {
	/// The first section of the dispatch that failed last.
	dispatch: AtomicU64,
	/// The lane that failed it first, whose panic the dispatch returns.
	lane: AtomicUsize,
}

/// Per-lane cache-line-isolated state; written only by its owning lane during a dispatch.
#[repr(C, align(128))]
struct LaneBlock {
	/// The lane's last post: the `each` section it entered or arrived at and how it runs it, or that it finished.
	post: AtomicU64,
	/// Stage key of the last shared-resource entry; published by `post`.
	key: AtomicU32,
	/// The last `each` section the lane left, which it left once it saw every other lane arrive there.
	completed: AtomicU64,
	/// What the lane panicked with in the last dispatch.
	panic: UnsafeCell<Option<Box<dyn Any + Send>>>,
	/// The values the lane gave the dispatch's `each` sections, one slot for each section with values.
	slots: [Slot; COLLECTIVE_SECTION_COUNT],
}

impl LaneBlock {
	const FINISHED: u64 = 1;
	const VALUED: u64 = 1 << 1;
	const SHARED: u64 = 1 << 2;
	const ARRIVED: u64 = 1 << 3;
	const SECTION_SHIFT: u32 = 4;

	fn new() -> Self {
		Self {
			post: AtomicU64::new(0),
			key: AtomicU32::new(0),
			completed: AtomicU64::new(0),
			panic: UnsafeCell::new(None),
			slots: std::array::from_fn(|_| Slot::new()),
		}
	}

	/// Encodes a shared-resource entry post for `section`.
	fn entered(section: u64, valued: bool) -> u64 {
		section << Self::SECTION_SHIFT | Self::SHARED | if valued { Self::VALUED } else { 0 }
	}

	/// Encodes an arrival post for `section`.
	fn arrived_at(section: u64, shared: bool, valued: bool) -> u64 {
		let shared = if shared { Self::SHARED } else { 0 };
		section << Self::SECTION_SHIFT | Self::ARRIVED | shared | if valued { Self::VALUED } else { 0 }
	}

	/// Returns the section a lane's post names, and whether the post says that the lane finished, before that section.
	fn posted(posted: u64) -> (u64, bool) {
		(posted >> Self::SECTION_SHIFT, posted & Self::FINISHED != 0)
	}

	/// Returns whether `posted` indicates active shared-resource access in this dispatch at or overlapping `section`.
	fn reaches(posted: u64, first_section: u64, section: u64) -> bool {
		let (posted_section, _) = Self::posted(posted);
		posted_section >= first_section
			&& posted & Self::SHARED != 0
			&& (posted & Self::ARRIVED == 0 || posted_section >= section)
	}

	/// Publishes `key` and `entered` with `SeqCst` ordering before subsequent resource/turn reads.
	fn enter(&self, entered: u64, key: u32) {
		// Lanes read the key only after they saw the post below, which publishes it.
		self.key.store(key, Ordering::Relaxed);
		self.post.store(entered, Ordering::SeqCst);
	}

	/// Posts that the lane arrived at `section`, which publishes its value.
	fn arrive(&self, section: u64, shared: bool, valued: bool) {
		self.post.store(Self::arrived_at(section, shared, valued), Ordering::Release);
	}

	/// Records that the lane left the `each` section `section`, once it saw every other lane arrive there.
	fn complete(&self, section: u64) {
		self.completed.store(section, Ordering::Release);
	}

	/// Posts that the lane finished, before section `next_section`.
	fn finish(&self, next_section: u64) {
		self.post
			.store(next_section << Self::SECTION_SHIFT | Self::FINISHED, Ordering::Release);
	}

	/// Returns whether the lane panicked; SAFETY: the lane must have finished.
	#[allow(unsafe_code, reason = "Reads a lane's panic once it finished.")]
	unsafe fn panicked(&self) -> bool {
		// SAFETY: The caller guarantees that the lane finished, so it writes its panic no more.
		unsafe { (*self.panic.get()).is_some() }
	}

	/// Takes the lane's panic payload; SAFETY: the lane must have finished.
	#[allow(unsafe_code, reason = "Takes a lane's panic once it finished.")]
	unsafe fn take_panic(&self) -> Option<Box<dyn Any + Send>> {
		// SAFETY: The caller guarantees that the lane finished, so it writes its panic no more.
		unsafe { (*self.panic.get()).take() }
	}
}

// SAFETY: Only the owning lane writes its slots/panic; peers read slots after Release/Acquire arrival, and caller reads panics after all lanes finish.
#[allow(unsafe_code, reason = "Section posts order every access to a lane's block.")]
unsafe impl Sync for LaneBlock {}

/// Inline cache-line-aligned slot holding one collective section's value and `TypeId` for the dispatch.
#[repr(C, align(128))]
struct Slot {
	/// The broadcast section whose value the slot holds. Only broadcasts record it.
	section: AtomicU64,
	/// The type of the value.
	value_type: UnsafeCell<MaybeUninit<TypeId>>,
	value: UnsafeCell<CollectiveStorage>,
}

// SAFETY: Written once per dispatch by one lane; peers read only after Release/Acquire synchronization on arrival, turn, or `section`.
#[allow(unsafe_code, reason = "Section posts order every access to a slot.")]
unsafe impl Sync for Slot {}

impl Slot {
	fn new() -> Self {
		Self {
			section: AtomicU64::new(0),
			value_type: UnsafeCell::new(MaybeUninit::uninit()),
			value: UnsafeCell::new(CollectiveStorage::new()),
		}
	}

	/// Writes `value` without its type; SAFETY: `T` must fit the slot and no other lane may access it concurrently.
	#[allow(unsafe_code, reason = "Collective values occupy cache-line-sized inline slots.")]
	unsafe fn write<T>(&self, value: T) {
		// SAFETY: The caller checked that a `T` fits, and keeps other lanes away.
		unsafe { self.value.get().cast::<T>().write(value) };
	}

	/// Writes `value` and its `TypeId`; SAFETY: same as [`Self::write`].
	#[allow(unsafe_code, reason = "Collective values occupy cache-line-sized inline slots.")]
	unsafe fn put<T: 'static>(&self, value: T) {
		// SAFETY: The caller keeps other lanes away.
		unsafe { self.value_type.get().write(MaybeUninit::new(TypeId::of::<T>())) };
		// SAFETY: The caller checked that a `T` fits, and keeps other lanes away.
		unsafe { self.write(value) };
	}

	/// Writes broadcast `value`, its `TypeId`, and releases `section`; SAFETY: same as [`Self::write`].
	#[allow(unsafe_code, reason = "Collective values occupy cache-line-sized inline slots.")]
	unsafe fn keep<T: 'static>(&self, section: u64, value: T) {
		// SAFETY: The caller checked that a `T` fits, and keeps other lanes away.
		unsafe { self.put(value) };
		// Publishes the type and the value to a lane that finds the section here.
		self.section.store(section, Ordering::Release);
	}

	/// Returns whether the slot holds the value of the broadcast `section`.
	fn holds(&self, section: u64) -> bool {
		self.section.load(Ordering::Acquire) == section
	}

	/// Reads the stored `TypeId`; SAFETY: a value+type must have been published and not concurrently mutated.
	#[allow(unsafe_code, reason = "Reads the type a lane kept with its value.")]
	unsafe fn value_type(&self) -> TypeId {
		// SAFETY: The caller guarantees that the type was written and that nothing writes it now.
		unsafe { self.value_type.get().read().assume_init() }
	}

	/// Copies the stored `T`; SAFETY: a `T` must have been published and not concurrently mutated.
	#[allow(unsafe_code, reason = "Reads a value a lane published.")]
	unsafe fn read<T: Copy>(&self) -> T {
		// SAFETY: The caller guarantees that a `T` was written and that nothing writes it now.
		unsafe { self.value.get().cast::<T>().read() }
	}

	fn value_ptr(&self) -> *const u8 {
		self.value.get().cast_const().cast()
	}
}

#[repr(C, align(64))]
struct CollectiveStorage {
	bytes: [MaybeUninit<u8>; COLLECTIVE_VALUE_SIZE],
}

impl CollectiveStorage {
	fn new() -> Self {
		Self {
			bytes: [MaybeUninit::uninit(); COLLECTIVE_VALUE_SIZE],
		}
	}
}

/// Raw pointer wrapper letting each lane access its disjoint slice/entry of an array.
struct LaneParts<T>(*mut T);

impl<T> LaneParts<T> {
	/// Writes `value` at `index`; SAFETY: in-bounds and exclusive to this lane.
	#[allow(unsafe_code, reason = "Each lane writes only its own entry.")]
	unsafe fn write(&self, index: usize, value: T) {
		// SAFETY: The caller guarantees that the entry is within the array and that only this lane reaches it.
		unsafe { self.0.add(index).write(value) };
	}

	/// Drops entry `index`; SAFETY: initialized and uniquely owned.
	#[allow(unsafe_code, reason = "Drops a result that a lane wrote.")]
	unsafe fn drop_entry(&self, index: usize) {
		// SAFETY: The caller guarantees that the entry holds a value that nothing else owns.
		unsafe { self.0.add(index).drop_in_place() };
	}

	/// Borrows `range` mutably; SAFETY: in-bounds, valid for `'a`, and disjoint from other lanes.
	#[allow(unsafe_code, reason = "Each lane reaches only its own range.")]
	unsafe fn slice<'a>(&self, range: Range<usize>) -> &'a mut [T] {
		// SAFETY: The caller guarantees that the range is within the array and that only this lane reaches it.
		unsafe { std::slice::from_raw_parts_mut(self.0.add(range.start), range.len()) }
	}
}

// SAFETY: Lanes only access disjoint entries, and `T: Send` allows cross-thread transfer back to the caller.
#[allow(unsafe_code, reason = "Each lane reaches only its own entries.")]
unsafe impl<T: Send> Sync for LaneParts<T> {}

/// The `TakeOnce` struct hands a value between the caller and the one worker of a dispatch.
struct TakeOnce<T>(UnsafeCell<Option<T>>);

impl<T> TakeOnce<T> {
	fn new(value: Option<T>) -> Self {
		Self(UnsafeCell::new(value))
	}

	/// Takes the inner value; SAFETY: no concurrent access.
	#[allow(unsafe_code, reason = "One worker takes the value.")]
	unsafe fn take(&self) -> Option<T> {
		// SAFETY: The caller keeps other threads away.
		unsafe { (*self.0.get()).take() }
	}

	/// Stores `value`; SAFETY: no concurrent access.
	#[allow(unsafe_code, reason = "One worker puts the value.")]
	unsafe fn put(&self, value: T) {
		// SAFETY: The caller keeps other threads away.
		unsafe { *self.0.get() = Some(value) };
	}

	fn into_inner(self) -> Option<T> {
		self.0.into_inner()
	}
}

// SAFETY: Only one worker reaches the value while the dispatch runs, and the caller only before and after it.
#[allow(unsafe_code, reason = "One worker at a time reaches the value.")]
unsafe impl<T: Send> Sync for TakeOnce<T> {}

/// The `JoinJobs` trait lets [`Alley::join`] run several different jobs at once, next to caller-bound work.
///
/// Startup work is a typical use: each job opens or builds a different subsystem, and none of them shares the
/// function or the result type of the others, so they don't fit one [`Alley::execute`] dispatch. The trait is
/// implemented for tuples of one to four `FnOnce() -> R + Send` jobs, and the jobs' results come back as a tuple in
/// the same order.
///
/// Pass a tuple to [`Alley::join`]; there is no need to implement this trait.
pub trait JoinJobs {
	/// The jobs' results, in job order.
	type Output;

	/// Hands `dispatch` the job count and a function that runs the job with a given index, then returns the jobs'
	/// results with what `dispatch` returned.
	///
	/// # Safety
	///
	/// `dispatch` must call the function once for each index below the count, never twice for one index, and return
	/// only after every call finished. Calls for different indices may run at the same time on different threads.
	#[allow(unsafe_code, reason = "Each job runs once, on one thread, as the caller guarantees.")]
	unsafe fn run<C>(
		self,
		dispatch: impl FnOnce(usize, &(dyn Fn(usize) + Sync)) -> std::thread::Result<C>,
	) -> std::thread::Result<(Self::Output, C)>;
}

/// The `JoinSlot` struct carries one [`JoinJobs`] job to the worker that runs it, and its result back.
struct JoinSlot<F, R> {
	job: TakeOnce<F>,
	result: TakeOnce<R>,
}

impl<F: FnOnce() -> R, R> JoinSlot<F, R> {
	fn new(job: F) -> Self {
		Self {
			job: TakeOnce::new(Some(job)),
			result: TakeOnce::new(None),
		}
	}

	/// Runs the job and keeps its result.
	///
	/// # Safety
	///
	/// No other thread may reach the slot during the call.
	#[allow(unsafe_code, reason = "One worker runs the job.")]
	unsafe fn run(&self) {
		// SAFETY: The caller keeps other threads away.
		let job = unsafe { self.job.take() }.expect("Alley join failed. A job ran twice.");
		let value = job();
		// SAFETY: The caller keeps other threads away.
		unsafe { self.result.put(value) };
	}

	fn into_result(self) -> R {
		self.result
			.into_inner()
			.expect("Alley join failed. A worker finished without running its job.")
	}
}

/// Implements [`JoinJobs`] for a tuple of jobs. Job `$index` lives in slot `$index`, and the dispatch's function runs
/// the slot its index names.
macro_rules! join_jobs {
	($count:literal; $(($job:ident, $result:ident, $index:tt)),+) => {
		impl<$($job, $result),+> JoinJobs for ($($job,)+)
		where
			$($job: FnOnce() -> $result + Send, $result: Send,)+
		{
			type Output = ($($result,)+);

			#[allow(unsafe_code, reason = "Each job runs once, on one thread, as the caller guarantees.")]
			unsafe fn run<C>(
				self,
				dispatch: impl FnOnce(usize, &(dyn Fn(usize) + Sync)) -> std::thread::Result<C>,
			) -> std::thread::Result<(Self::Output, C)> {
				let slots = ($(JoinSlot::new(self.$index),)+);
				let job = |index: usize| match index {
					// SAFETY: The dispatch runs each index once, so only this thread reaches the slot.
					$($index => unsafe { slots.$index.run() },)+
					_ => unreachable!("Alley join failed. The dispatch ran job {index}, but there are only {} jobs.", $count),
				};
				let caller = dispatch($count, &job)?;
				Ok((($(slots.$index.into_result(),)+), caller))
			}
		}
	};
}

join_jobs!(1; (A, RA, 0));
join_jobs!(2; (A, RA, 0), (B, RB, 1));
join_jobs!(3; (A, RA, 0), (B, RB, 1), (D, RD, 2));
join_jobs!(4; (A, RA, 0), (B, RB, 1), (D, RD, 2), (E, RE, 3));

impl Alley {
	/// Creates an alley with one lane per hardware thread.
	pub fn new() -> Self {
		Self::with_pool(LanePool::new())
	}

	/// Creates an alley with `count` persistent worker lanes.
	pub fn with_parallelism(count: usize) -> Self {
		Self::with_pool(LanePool::with_parallelism(count))
	}

	fn with_pool(pool: LanePool) -> Self {
		Self {
			sections: Sections::new(pool.parallelism()),
			pool,
			next_section: 1,
		}
	}

	/// Number of lanes in a full dispatch (use to size per-lane storage indexed by [`Lane::idx`]).
	pub fn parallelism(&self) -> usize {
		self.pool.parallelism()
	}

	/// Unique alley identity for [`LaneOwned::lend`] and [`LaneRanges::lend`].
	pub fn id(&self) -> AlleyId {
		self.sections.alley()
	}

	/// Runs a tuple of heterogeneous jobs on workers alongside `!Send` `caller` work on this thread; every job finishes before any panic is returned.
	#[allow(unsafe_code, reason = "The pool runs every job once and waits for all of them.")]
	pub fn join<J: JoinJobs, C>(&mut self, jobs: J, caller: impl FnOnce() -> C) -> std::thread::Result<(J::Output, C)> {
		let pool = &mut self.pool;
		let workers = pool.parallelism();
		// SAFETY: Worker `w` runs jobs `w`, `w + workers`, ... so each index runs once, and `pool.run` waits for all workers.
		unsafe {
			jobs.run(|count, job| {
				let stride = |worker: usize| {
					for index in (worker..count).step_by(workers) {
						job(index);
					}
				};
				pool.run(0..count.min(workers), &stride, caller)
			})
		}
	}

	/// Runs `job` on a worker while `caller` runs on this thread with the alley, and returns once both finished.
	///
	/// Use it to overlap one piece of work with work that dispatches on the alley itself: `caller` may call
	/// [`Self::execute`], [`Self::execute_phased`], [`Self::for_each_mut`], and the other dispatches whose first lane
	/// is the calling thread, and they run on as many lanes as without the job. `job` may borrow from the caller's
	/// stack, and neither `caller` nor its result has to be `Send`. Every lane runs dispatches, so for the time of
	/// the job one more thread than the machine has for them wants a core.
	///
	/// Both finish before a panic is returned, and the job's panic is returned before the caller's.
	///
	/// # Panics
	///
	/// A dispatch inside `caller` that hands the first worker work panics: [`Self::join`],
	/// [`Self::execute_with_caller`], [`Self::join_with_mut`], and another `beside`.
	#[allow(unsafe_code, reason = "One worker runs the job once, and this call waits for it.")]
	pub fn beside<J, R, C>(&mut self, job: J, caller: impl FnOnce(&mut Self) -> C) -> std::thread::Result<(R, C)>
	where
		J: FnOnce() -> R + Send,
		R: Send,
	{
		let slot = JoinSlot::new(job);
		// SAFETY: The pool's first worker calls this once, so only that thread reaches the slot.
		let run = |_worker: usize| unsafe { slot.run() };
		// SAFETY: The job and what it borrows outlive `finish` below, which also runs when `caller` panics.
		let started = unsafe { self.pool.start_beside(&run) };
		let caller = catch_unwind(AssertUnwindSafe(|| caller(self)));
		started.finish(&mut self.pool)?;
		caller.map(|caller| (slot.into_result(), caller))
	}

	/// Runs `f` on every lane (calling thread runs lane 0) and returns lane-ordered results or the first panic; `&mut self` prevents nested deadlocks.
	pub fn execute<R>(&mut self, f: impl AlleyFunction<R>) -> std::thread::Result<Vec<R>>
	where
		R: Send,
	{
		let lanes = self.parallelism();
		self.dispatch(lanes, true, f, || ()).map(|(values, ())| values)
	}

	/// Runs `f` on worker lanes alongside `!Send` `caller` work on this thread; all finish before any panic is returned.
	pub fn execute_with_caller<R, C>(
		&mut self,
		f: impl AlleyFunction<R>,
		caller: impl FnOnce() -> C,
	) -> std::thread::Result<(Vec<R>, C)>
	where
		R: Send,
	{
		let lanes = self.parallelism();
		self.dispatch(lanes, false, f, caller)
	}

	/// Runs every lane with round-robin bound mutable resources accessed lock-free via [`ConcreteLane::only_one_runs_mut`].
	pub fn execute_with_mut<Resources, R, F>(&mut self, resources: Resources, f: F) -> std::thread::Result<Vec<R>>
	where
		Resources: IntoLaneResources,
		R: Send,
		F: for<'dispatch, 'lane, 'resources> Fn(&'lane mut ConcreteLane<'dispatch>, &'resources Resources::Bound) -> R + Sync,
	{
		let parallelism = self.parallelism();
		let mut next_index = 0;
		let resources = resources.bind(parallelism, &mut next_index, lane_resources_private::BindToken);
		let resources = &resources;
		self.execute(move |lane| f(lane, resources))
	}

	/// Runs up to `lanes` lanes (calling thread = lane 0; excess lanes stay asleep) with phased exclusive/shared access to `resource`.
	/// Use [`ConcreteLane::broadcast_mut`] for serial stages and [`ConcreteLane::each_ref`] for parallel stages.
	pub fn execute_phased<T, R, F>(&mut self, resource: &mut T, lanes: usize, f: F) -> std::thread::Result<Vec<R>>
	where
		T: Send + Sync,
		R: Send,
		F: for<'dispatch, 'lane, 'resource, 'value> Fn(
				&'lane mut ConcreteLane<'dispatch>,
				&'resource LanePhased<'value, T>,
			) -> R
			+ Sync,
	{
		let resource = LanePhased {
			value: UnsafeCell::new(resource),
		};
		let resource = &resource;
		let lanes = lanes.min(self.parallelism());
		self.dispatch(lanes, true, move |lane| f(lane, resource), || ())
			.map(|(values, ())| values)
	}

	/// Runs resource-owning worker lanes alongside `!Send` `caller` work (overlapping CPU setup with thread-bound graphics work).
	pub fn join_with_mut<Resources, F, C>(
		&mut self,
		resources: Resources,
		f: F,
		caller: impl FnOnce() -> C,
	) -> std::thread::Result<C>
	where
		Resources: IntoLaneResources,
		F: for<'dispatch> Fn(&mut ConcreteLane<'dispatch>, &Resources::Bound) + Sync,
	{
		let parallelism = self.parallelism();
		let mut resource_count = 0;
		let resources = resources.bind(parallelism, &mut resource_count, lane_resources_private::BindToken);
		let resources = &resources;
		// Lanes without resources have no work in this dispatch. Keep them asleep.
		let active_lanes = resource_count.min(parallelism);
		self.dispatch(active_lanes, false, move |lane| f(lane, resources), caller)
			.map(|(_, caller)| caller)
	}

	/// Runs every lane with an exclusive balanced partition of `values`; `&mut self` prevents nested collective deadlocks.
	#[allow(unsafe_code, reason = "Each lane borrows its own balanced range of the values.")]
	pub fn execute_shared_mut<T, F>(&mut self, values: &mut [T], f: F)
	where
		T: Send,
		F: for<'dispatch, 'values> Fn(&mut SharedLane<'dispatch, 'values, T>) + Sync,
	{
		let lane_count = self.parallelism();
		let len = values.len();
		let parts = LaneParts(values.as_mut_ptr());
		// Run all lanes even with empty partitions so every lane participates in collectives.
		let executed = self.dispatch(
			lane_count,
			true,
			|lane| {
				// SAFETY: Balanced ranges are disjoint and in-bounds for the duration of this blocking dispatch.
				let partition = unsafe { parts.slice(shared_range(len, lane.idx(), lane_count)) };
				f(&mut SharedLane::new(lane, partition));
			},
			|| (),
		);
		if let Err(panic) = executed {
			resume_unwind(panic);
		}
	}

	/// Splits `items` across `min(lanes, items.len(), parallelism)` lanes (calling thread = lane 0) with exclusive mutable slices.
	#[allow(unsafe_code, reason = "Each lane borrows its own balanced range of the items.")]
	pub fn for_each_mut<T, F>(&mut self, items: &mut [T], lanes: usize, f: F)
	where
		T: Send,
		F: for<'dispatch> Fn(&mut ConcreteLane<'dispatch>, &mut [T]) + Sync,
	{
		// Lanes without items have no work, so only as many lanes run as there are items.
		let lane_count = self.parallelism().min(items.len()).min(lanes);
		let len = items.len();
		let parts = LaneParts(items.as_mut_ptr());
		let executed = self.dispatch(
			lane_count,
			true,
			|lane| {
				// SAFETY: Balanced ranges are disjoint and in-bounds for the duration of this blocking dispatch.
				let chunk = unsafe { parts.slice(shared_range(len, lane.idx(), lane_count)) };
				f(lane, chunk);
			},
			|| (),
		);
		if let Err(panic) = executed {
			resume_unwind(panic);
		}
	}

	/// Core dispatch: runs `lane_count` lanes (`caller_leads` puts lane 0 on the calling thread) alongside `caller`, prioritizing the first failing lane's panic.
	#[allow(unsafe_code, reason = "Lanes write their results to the vector's spare capacity.")]
	fn dispatch<R, C>(
		&mut self,
		lane_count: usize,
		caller_leads: bool,
		f: impl AlleyFunction<R>,
		caller: impl FnOnce() -> C,
	) -> std::thread::Result<(Vec<R>, C)>
	where
		R: Send,
	{
		if lane_count == 0 {
			return catch_unwind(AssertUnwindSafe(caller)).map(|caller| (Vec::new(), caller));
		}
		let Self {
			pool,
			sections,
			next_section,
		} = self;
		let (alley, sections, first_section) = (sections.alley(), &*sections, *next_section);
		if lane_count == 1 && caller_leads {
			// One lane meets no other, so it runs here without touching the workers or posting anything.
			let mut lane = ConcreteLane::new(0, 1, alley, sections, first_section);
			let value = catch_unwind(AssertUnwindSafe(|| f(&mut lane)));
			// The next dispatch numbers its sections after this one's, so that a failure of this one stays here.
			*next_section = lane.next_section + 1;
			let caller = catch_unwind(AssertUnwindSafe(caller));
			return value.and_then(|value| caller.map(|caller| (vec![value], caller)));
		}
		// Results without size need no storage, so their vector allocates nothing.
		let mut values = Vec::<R>::with_capacity(lane_count);
		let results = LaneParts(values.as_mut_ptr());
		let lane = |lane_idx: usize| {
			let mut lane = ConcreteLane::new(lane_idx, lane_count, alley, sections, first_section);
			match catch_unwind(AssertUnwindSafe(|| f(&mut lane))) {
				// SAFETY: The vector has room for every lane, and each lane writes only its own entry.
				Ok(value) => unsafe { results.write(lane_idx, value) },
				Err(panic) => lane.fail_with(panic),
			}
			lane.finish();
		};
		// The turn of the last dispatch numbered its sections within it, so a lane would take it for one of this one's.
		sections.start();
		let caller = pool.run(usize::from(caller_leads)..lane_count, &lane, || {
			if caller_leads {
				lane(0);
			}
			caller()
		});
		*next_section = sections.after(first_section, lane_count);

		// SAFETY: Every lane finished.
		let panicked = sections.lanes[..lane_count].iter().any(|block| unsafe { block.panicked() });
		if !panicked {
			// SAFETY: Every lane finished without a panic, so each wrote its result.
			unsafe { values.set_len(lane_count) };
			return caller.map(|caller| (values, caller));
		}
		let failed = sections.failed_lane(first_section);
		let mut panic = None;
		for (lane_idx, block) in sections.lanes[..lane_count].iter().enumerate() {
			// SAFETY: Every lane finished.
			match unsafe { block.take_panic() } {
				Some(payload) if panic.is_none() || failed == Some(lane_idx) => panic = Some(payload),
				Some(_) => {}
				// SAFETY: A lane that finished without a panic wrote its result, which the vector does not own yet.
				None => unsafe { results.drop_entry(lane_idx) },
			}
		}
		Err(panic.expect("Alley dispatch failed. A lane panicked without leaving its panic."))
	}
}

impl Default for Alley {
	fn default() -> Self {
		Self::new()
	}
}

#[cfg(test)]
mod tests;

mod batches;
mod pair_batches;
mod split;

use std::{
	any::{Any, TypeId},
	cell::{Cell, UnsafeCell},
	hint::spin_loop,
	marker::PhantomData,
	mem::{MaybeUninit, align_of, size_of},
	ops::{Deref, DerefMut, Range},
	panic::{AssertUnwindSafe, catch_unwind, resume_unwind},
	ptr::NonNull,
	sync::atomic::{AtomicU32, AtomicU64, AtomicUsize, Ordering, fence},
	thread::yield_now,
};

pub use batches::BatchOwned;
pub use pair_batches::{Claim, PairBatches};
pub use split::{AlleyId, LaneCells, LaneOwned, LaneRanges, Owned, RangeOwned, SplitByRange};

use crate::core::execution::threadpool::LanePool;
