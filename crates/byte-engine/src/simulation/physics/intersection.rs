//! The broad phase finds the world bounds that overlap, so the narrow phase only tests those pairs.

use std::{
	ops::Range,
	simd::{
		cmp::{SimdOrd as _, SimdPartialOrd as _},
		f32x4,
		num::SimdFloat as _,
		u32x4,
	},
};

use math::AABB;
use smallvec::SmallVec;

use crate::core::execution::alley::{Alley, AlleyId, ConcreteLane, Lane as _, LaneCells, LaneOwned, LaneRanges, RangeOwned};

/// The number of bounds one sweep step tests at once.
const WIDTH: usize = 4;

/// Grid cell edge size in multiples of typical box extent (balances per-cell neighbors vs. multi-cell straddling).
const CELL_EXTENTS: f32 = 4.0;

/// Max cell-widths a box may span on either grid axis before bypassing the grid into `wide` (avoids listing floors in every cell).
const WIDE_BOX_CELLS: f32 = 2.0;

/// The most cells the grid has along one axis.
const MAX_AXIS_CELLS: u32 = 1024;

/// Box count threshold for switching from pure 1D sweep to 2D grid + sweep (below this, grid setup costs more than it saves).
const GRID_BOXES: usize = 4096;

/// Broadphase sweep-and-prune over the least-crowded axis with a 2D spatial grid on the other two axes.
/// Rebuild via [`Self::rebuild`] (or phased `lend` -> `stage` -> `repair` -> `share_order` -> `merge` -> `lay_out`, optionally `fill` -> `share_cells`), then query [`Self::overlaps`].
#[derive(Default)]
pub struct SweepBounds {
	/// Every box, sorted along the sweep axis. Lanes write it side by side, each the boxes of its part.
	sorted: SortedBounds,
	/// The sorted indices of the boxes that are too wide for the grid. Each is scanned against every box.
	wide: Vec<u32>,
	/// The grid over the two axes that are not swept.
	grid: Grid,
	/// Per-lane cell partitions holding disjoint runs of neighboring grid cells.
	parts: LaneOwned<CellPart>,
	/// Exclusive end cell index for each laid-out part (empty when not using grid cells).
	part_ends: Vec<usize>,
	/// The boxes as they were received, kept between rebuilds so staging them does not allocate.
	staged: Vec<StagedBounds>,
	/// Retained sorted key runs from the last rebuild so lanes can incrementally repair temporal coherence.
	runs: LaneOwned<OrderRun>,
	/// What each lane merged of the repaired runs, until [`Self::lay_out`] takes it.
	merged: LaneOwned<MergedRun>,
	/// How many of `runs` hold the order of the last rebuild. None before the first one.
	ordered_runs: usize,
	/// Active staged run count between [`Self::stage`] and [`Self::lay_out`].
	staged_runs: usize,
	/// Working storage for sorting boxes that have no order to repair.
	unordered: Vec<SweepKey>,
	/// Sorted run-start splitters used by [`Self::share_order`] to partition merges across lanes.
	splitters: Vec<SweepKey>,
	/// The keys each part takes of each run, for every part in turn, as [`Self::share_order`] worked them out.
	takes: Vec<Range<usize>>,
	/// Exclusive start offsets per merge part in `sorted`, terminated by total box count.
	starts: Vec<usize>,
	/// The number of boxes.
	boxes: usize,
	/// Cell edge lengths along the two non-sweep axes from the last [`Self::stage`].
	edges: [f32; 2],
	/// The axis the last rebuild sorted along.
	axis: usize,
}

/// The `Boxes` struct reads boxes that are held as one array per corner coordinate, wherever those arrays are kept.
#[derive(Clone, Copy)]
struct Boxes<'a> {
	/// The identifier each box was staged with.
	ids: &'a [u32],
	/// The smallest corner of each box as one array per axis. Index 0 is the sweep axis.
	min: [&'a [f32]; 3],
	/// The largest corner of each box, laid out like `min`.
	max: [&'a [f32]; 3],
}

impl Boxes<'_> {
	/// Returns the corners of the box at entry `index`.
	fn get(&self, index: usize) -> ([f32; 3], [f32; 3]) {
		(
			[0, 1, 2].map(|axis| self.min[axis][index]),
			[0, 1, 2].map(|axis| self.max[axis][index]),
		)
	}
}

/// SoA sorted AABB storage written in parallel per lane (`resize` -> `split_at` -> `own` -> `join`).
#[derive(Default)]
struct SortedBounds {
	ids: LaneRanges<LaneCells<u32>>,
	/// The corners, each followed by `WIDTH` entries that overlap nothing.
	min: [LaneRanges<LaneCells<f32>>; 3],
	max: [LaneRanges<LaneCells<f32>>; 3],
	/// Whether each box is too wide for the grid.
	is_wide: LaneRanges<LaneCells<bool>>,
}

/// The `SortedPart` struct lends a lane the entries of one part of a [`SortedBounds`], to write its boxes to.
struct SortedPart<'a> {
	ids: RangeOwned<'a, LaneCells<u32>>,
	min: [RangeOwned<'a, LaneCells<f32>>; 3],
	max: [RangeOwned<'a, LaneCells<f32>>; 3],
	is_wide: RangeOwned<'a, LaneCells<bool>>,
}

impl SortedBounds {
	/// Returns every array of corners.
	fn corners_mut(&mut self) -> impl Iterator<Item = &mut LaneRanges<LaneCells<f32>>> {
		self.min.iter_mut().chain(&mut self.max)
	}

	/// Lets the lanes of `alley` write the boxes.
	fn lend(&mut self, alley: AlleyId) {
		self.ids.lend(alley);
		self.is_wide.lend(alley);
		self.corners_mut().for_each(|corner| corner.lend(alley));
	}

	/// Resizes for `count` boxes plus `WIDTH` NaN padding entries; caller must overwrite all `count` slots.
	fn resize(&mut self, count: usize) {
		self.ids.get_mut().resize(count, 0);
		self.is_wide.get_mut().resize(count, false);
		for corner in self.corners_mut() {
			// NaN padding lets SIMD scans read full `WIDTH` lanes past the end without false overlaps.
			let corner = corner.get_mut();
			corner.resize(count + WIDTH, f32::NAN);
			corner[count..].fill(f32::NAN);
		}
	}

	/// Gives each lane the boxes from its entry of `starts` to the next one, to write through [`Self::own`].
	fn split_at(&mut self, starts: &[usize]) {
		self.ids.split_at(starts.iter().copied());
		self.is_wide.split_at(starts.iter().copied());
		self.corners_mut().for_each(|corner| corner.split_at(starts.iter().copied()));
	}

	/// Lets every lane read every box.
	fn join(&mut self) {
		self.ids.join();
		self.is_wide.join();
		self.corners_mut().for_each(LaneRanges::join);
	}

	/// Returns the entries of this lane's boxes.
	fn own(&self, lane: &ConcreteLane<'_>) -> SortedPart<'_> {
		SortedPart {
			ids: self.ids.own(lane),
			min: self.min.each_ref().map(|corner| corner.own(lane)),
			max: self.max.each_ref().map(|corner| corner.own(lane)),
			is_wide: self.is_wide.own(lane),
		}
	}

	/// Returns the boxes, once they are joined.
	fn boxes(&self) -> Boxes<'_> {
		Boxes {
			ids: self.ids.all(),
			min: self.min.each_ref().map(|corner| &corner.all()[..]),
			max: self.max.each_ref().map(|corner| &corner.all()[..]),
		}
	}

	/// Returns whether each box is too wide for the grid, once the boxes are joined.
	fn is_wide(&self) -> &[bool] {
		self.is_wide.all()
	}
}

/// SoA box arrays enabling SIMD comparison of one coordinate across `WIDTH` boxes at once.
#[derive(Default)]
struct BoundsArrays {
	/// The identifier each box was staged with.
	ids: Vec<u32>,
	/// The smallest corner of each box as one array per axis. Index 0 is the sweep axis.
	min: [Vec<f32>; 3],
	/// The largest corner of each box, laid out like `min`.
	max: [Vec<f32>; 3],
}

impl BoundsArrays {
	/// Returns how many boxes the arrays hold.
	fn len(&self) -> usize {
		self.ids.len()
	}

	/// Resizes for `count` entries; caller must overwrite every entry via [`Self::set`] or [`Self::set_empty`].
	fn resize(&mut self, count: usize) {
		self.ids.resize(count, 0);
		for corner in self.min.iter_mut().chain(&mut self.max) {
			corner.resize(count, f32::NAN);
		}
	}

	/// Makes entry `index` overlap nothing.
	fn set_empty(&mut self, index: usize) {
		for corner in self.min.iter_mut().chain(&mut self.max) {
			// A comparison with NaN is never true, so the entry overlaps nothing, not even an unbounded box.
			corner[index] = f32::NAN;
		}
	}

	/// Writes a box to entry `index`.
	fn set(&mut self, index: usize, id: u32, min: [f32; 3], max: [f32; 3]) {
		self.ids[index] = id;
		for axis in 0..3 {
			self.min[axis][index] = min[axis];
			self.max[axis][index] = max[axis];
		}
	}

	/// Returns the boxes, to read.
	fn view(&self) -> Boxes<'_> {
		Boxes {
			ids: &self.ids,
			min: self.min.each_ref().map(Vec::as_slice),
			max: self.max.each_ref().map(Vec::as_slice),
		}
	}
}

/// The `OrderRun` struct holds one run of the sweep order, which one lane keeps in order.
#[derive(Default)]
struct OrderRun {
	keys: Vec<SweepKey>,
	/// Whether `keys` are in order for the boxes of the last [`SweepBounds::stage`].
	repaired: bool,
}

/// Per-lane merge output collected by [`SweepBounds::lay_out`].
#[derive(Default)]
struct MergedRun {
	/// The keys of the part, in order. They become the run its lane repairs in the next rebuild.
	keys: Vec<SweepKey>,
	/// Working storage for the keys that came from other runs than the lane's longest.
	strays: Vec<SweepKey>,
	/// The sorted indices of the part's boxes that are too wide for the grid, in order.
	wide: Vec<u32>,
	/// The smallest and largest corner of the part's other boxes along the two axes that are not swept.
	low: [f32; 2],
	high: [f32; 2],
	/// Whether the part was merged for the boxes of the last [`SweepBounds::stage`].
	merged: bool,
}

/// Contiguous run of grid cells filled independently by one lane.
#[derive(Default)]
struct CellPart {
	/// The cells the part holds.
	cells: Range<usize>,
	/// Where each cell's boxes start in `boxes`, followed by where the last cell's end.
	starts: Vec<u32>,
	/// Cell-grouped boxes in sweep order, each non-empty cell followed by `WIDTH` NaN sentinel entries.
	boxes: BoundsArrays,
	/// The number of boxes placed in each cell so far, kept between rebuilds so filling the cells does not allocate.
	fills: Vec<u32>,
	/// The sorted indices of the boxes that may reach into the part's cells, kept between rebuilds like `fills`.
	members: Vec<u32>,
}

impl CellPart {
	/// Replaces the part's boxes with the ones `bounds` has in `cells`.
	fn fill(&mut self, bounds: &SweepBounds, cells: Range<usize>) {
		let (sorted, is_wide) = (bounds.sorted.boxes(), bounds.sorted.is_wide());
		if cells.len() == bounds.grid.count() {
			// A part that holds every cell holds every box of the grid, so there are no members to pick.
			let every_box = (0..bounds.boxes()).filter(|index| !is_wide[*index]);
			self.list(sorted, bounds.grid, cells, every_box);
		} else {
			let mut members = std::mem::take(&mut self.members);
			bounds.cell_members(sorted, is_wide, &cells, &mut members);
			self.list(sorted, bounds.grid, cells, members.iter().map(|index| *index as usize));
			self.members = members;
		}
	}

	/// Two-pass counting sort of `members` into `cells`, preserving sweep order and NaN-padding each non-empty cell.
	fn list(&mut self, sorted: Boxes<'_>, grid: Grid, cells: Range<usize>, members: impl Iterator<Item = usize> + Clone) {
		/// Invokes `entry(local_cell, sorted_index)` for each cell in `cells` overlapped by `members`.
		fn for_each_entry(
			sorted: Boxes<'_>,
			grid: Grid,
			cells: &Range<usize>,
			members: impl Iterator<Item = usize>,
			mut entry: impl FnMut(usize, usize),
		) {
			for index in members {
				let (min, max) = sorted.get(index);
				for cell in grid.cells(min, max).filter(|cell| cells.contains(cell)) {
					entry(cell - cells.start, index);
				}
			}
		}

		self.fills.clear();
		self.fills.resize(cells.len(), 0);
		let fills = &mut self.fills;
		for_each_entry(sorted, grid, &cells, members.clone(), |cell, _| fills[cell] += 1);

		self.starts.clear();
		let mut start = 0;
		for fill in &mut self.fills {
			self.starts.push(start);
			// A cell with boxes ends in entries that overlap nothing, so a scan can read whole groups past its end.
			let entries = if *fill == 0 { 0 } else { *fill + WIDTH as u32 };
			*fill = start;
			start += entries;
		}
		self.starts.push(start);

		self.boxes.resize(start as usize);
		let (fills, boxes) = (&mut self.fills, &mut self.boxes);
		for_each_entry(sorted, grid, &cells, members, |cell, index| {
			let fill = &mut fills[cell];
			let (min, max) = sorted.get(index);
			boxes.set(*fill as usize, sorted.ids[index], min, max);
			*fill += 1;
		});
		// Every fill now points past its cell's last box, at the entries that have to overlap nothing.
		for (fill, end) in self.fills.iter().zip(&self.starts[1..]) {
			for entry in *fill..*end {
				self.boxes.set_empty(entry as usize);
			}
		}
		self.cells = cells;
	}
}

/// The `Grid` struct maps positions on the two axes that are not swept to the cells boxes are split into.
#[derive(Clone, Copy)]
struct Grid {
	/// Where the first cell starts on each axis.
	origin: [f32; 2],
	/// The number of cells in one unit of length on each axis.
	cells_per_unit: [f32; 2],
	/// The number of cells along each axis, at least one.
	cells: [u32; 2],
}

impl Default for Grid {
	fn default() -> Self {
		Self {
			origin: [0.0; 2],
			cells_per_unit: [0.0; 2],
			cells: [1; 2],
		}
	}
}

impl Grid {
	/// Clamped grid coordinate for `position` along `axis` (outside positions map to edge cells).
	fn coordinate(&self, axis: usize, position: f32) -> u32 {
		// The conversion turns a negative or NaN offset into the first cell and saturates large ones.
		(((position - self.origin[axis]) * self.cells_per_unit[axis]) as u32).min(self.cells[axis] - 1)
	}

	/// Returns the indices of the cells a box reaches into.
	fn cells(self, min: [f32; 3], max: [f32; 3]) -> impl Iterator<Item = usize> {
		let [first, second] = [0, 1].map(|axis| self.coordinate(axis, min[axis + 1])..=self.coordinate(axis, max[axis + 1]));
		second.flat_map(move |second| first.clone().map(move |first| self.cell(first, second)))
	}

	/// Returns the index of the cell at the given coordinates.
	fn cell(&self, first: u32, second: u32) -> usize {
		(second * self.cells[0] + first) as usize
	}

	/// Returns the number of cells.
	fn count(&self) -> usize {
		(self.cells[0] * self.cells[1]) as usize
	}
}

/// The `StagedBounds` struct holds one box between being received and being sorted along the sweep axis.
struct StagedBounds {
	id: u32,
	min: [f32; 3],
	max: [f32; 3],
}

/// The `SweepKey` struct places one staged box in the sweep order.
#[derive(Clone, Copy)]
struct SweepKey {
	/// Where the box starts on the sweep axis.
	start: f32,
	id: u32,
	/// The box's index in the staged boxes.
	staged: u32,
}

impl SweepKey {
	/// Orders by sweep `start`, breaking ties by `id` for deterministic order across rebuilds and lane counts.
	fn cmp(&self, other: &Self) -> std::cmp::Ordering {
		self.start.total_cmp(&other.start).then_with(|| self.id.cmp(&other.id))
	}
}

impl SweepBounds {
	/// Total scan positions for [`Self::overlaps`] (may exceed box count when multi-cell boxes appear in several cells).
	pub fn count(&self) -> usize {
		if self.in_cells() {
			self.wide.len() + self.laid_out_parts().map(|part| part.boxes.len()).sum::<usize>()
		} else {
			self.boxes()
		}
	}

	/// Returns the parts the last [`Self::stage`] laid out, once [`Self::share_cells`] let every lane read them.
	fn laid_out_parts(&self) -> impl Iterator<Item = &CellPart> {
		self.parts.all().take(self.part_ends.len())
	}

	/// Returns the number of boxes.
	fn boxes(&self) -> usize {
		self.boxes
	}

	/// Returns whether the boxes are split into cells. Few boxes are scanned as one sorted list instead.
	fn in_cells(&self) -> bool {
		self.boxes() >= GRID_BOXES
	}

	/// Rebuilds the sweep-and-grid structure across `alley`, reusing prior order for temporal coherence and deterministic pair output.
	pub fn rebuild(&mut self, bounds: impl Iterator<Item = (usize, AABB)>, alley: &mut Alley) {
		let parts = alley.parallelism();
		self.lend(alley.id());
		self.stage(bounds, parts);
		let rebuilt = alley.execute_phased(self, parts, |lane, sweep| {
			let _ = lane.each_ref(sweep, |sweep, lane| sweep.repair(lane));
			lane.broadcast_mut(sweep, |sweep| sweep.share_order());
			let _ = lane.each_ref(sweep, |sweep, lane| sweep.merge(lane));
			if lane.broadcast_mut(sweep, |sweep| sweep.lay_out(parts)) {
				let _ = lane.each_ref(sweep, |sweep, lane| sweep.fill(lane));
				lane.broadcast_mut(sweep, |sweep| sweep.share_cells());
			}
		});
		if let Err(panic) = rebuilt {
			std::panic::resume_unwind(panic);
		}
	}

	/// Binds internal per-lane buffers to `alley` before a phased rebuild dispatch.
	pub fn lend(&mut self, alley: AlleyId) {
		self.sorted.lend(alley);
		self.runs.lend(alley);
		self.merged.lend(alley);
		self.parts.lend(alley);
	}

	/// Stages `bounds` for a `parts`-lane phased rebuild (choosing sweep axis and cell sizes); follow with [`Self::repair`] then [`Self::share_order`].
	pub fn stage(&mut self, bounds: impl Iterator<Item = (usize, AABB)>, parts: usize) {
		debug_assert!(
			parts != 0,
			"Broad-phase part count is zero. The most likely cause is staging the bounds for a step that runs on no lane."
		);
		// Staging over the last rebuild's boxes shows whether these are the same boxes.
		let mut count = 0;
		let mut same_boxes = true;
		for (id, bounds) in bounds {
			debug_assert!(
				u32::try_from(id).is_ok(),
				"Broad-phase identifier is too large. The most likely cause is a body index above the 32-bit slot range."
			);
			let staged = StagedBounds {
				id: id as u32,
				min: bounds.min().to_array(),
				max: bounds.max().to_array(),
			};
			match self.staged.get_mut(count) {
				Some(previous) => {
					same_boxes &= previous.id == staged.id;
					*previous = staged;
				}
				None => {
					same_boxes = false;
					self.staged.push(staged);
				}
			}
			count += 1;
		}
		same_boxes &= count == self.staged.len();
		self.staged.truncate(count);

		let sweep_axis = least_crowded_axis(&self.staged);
		let axes = [sweep_axis, (sweep_axis + 1) % 3, (sweep_axis + 2) % 3];
		// The last order only helps for the same boxes along the same axis, in the runs it was left in.
		let repairable = same_boxes && sweep_axis == self.axis && self.ordered_runs == parts;
		self.axis = sweep_axis;
		self.runs.grow(parts);
		self.merged.grow(parts);
		// Each lane repairs its own run, whatever the last rebuild left the runs as.
		self.runs.split();
		// Rebalance if drifting boxes piled up in one run (over 2x average) and starved other lanes.
		let longest = self.runs.iter_mut().take(parts).map(|run| run.keys.len()).max();
		let uneven = longest.is_some_and(|longest| longest > 2 * count.div_ceil(parts));
		if !repairable || uneven {
			self.unordered.clear();
			if repairable {
				// The runs follow each other in order, so together they are the last order.
				for run in self.runs.iter_mut().take(parts) {
					self.unordered.extend_from_slice(&run.keys);
				}
			} else {
				self.unordered
					.extend(self.staged.iter().enumerate().map(|(index, staged)| SweepKey {
						start: staged.min[sweep_axis],
						id: staged.id,
						staged: index as u32,
					}));
				self.unordered.sort_unstable_by(SweepKey::cmp);
			}
			// The boxes go to the runs in equal shares. From the next rebuild on, lanes keep them in order.
			for (part, run) in self.runs.iter_mut().take(parts).enumerate() {
				run.keys.clear();
				run.keys
					.extend_from_slice(&self.unordered[part * count / parts..(part + 1) * count / parts]);
			}
		}
		for (run, merged) in self.runs.iter_mut().zip(self.merged.iter_mut()).take(parts) {
			run.repaired = false;
			merged.merged = false;
		}
		self.staged_runs = parts;
		self.boxes = count;

		// Lanes write the sorted boxes, each a range of them, so the room for all of them is made here.
		self.sorted.resize(count);
		// Size grid cells to `CELL_EXTENTS` times median box extent (use infinity for degenerate flat axes).
		self.edges = [axes[1], axes[2]].map(|axis| {
			let extent = |index: usize| self.staged[index].max[axis] - self.staged[index].min[axis];
			let edge = CELL_EXTENTS * typical(count, extent);
			if edge > 0.0 && edge.is_finite() { edge } else { f32::INFINITY }
		});
	}

	/// Per-lane stage: updates and repairs this lane's sorted key run; follow with [`Self::share_order`].
	pub fn repair(&self, lane: &ConcreteLane<'_>) {
		if lane.idx() >= self.staged_runs {
			return;
		}
		let mut run = self.runs.own(lane);
		for key in &mut run.keys {
			key.start = self.staged[key.staged as usize].min[self.axis];
		}
		if !repair(&mut run.keys) {
			run.keys.sort_unstable_by(SweepKey::cmp);
		}
		run.repaired = true;
	}

	/// Serial stage: partitions repaired runs by splitter keys into disjoint ordered merge ranges for [`Self::merge`].
	pub fn share_order(&mut self) {
		let runs = self.staged_runs;
		self.splitters.clear();
		let mut keys = 0;
		for run in self.runs.iter_mut().take(runs) {
			assert!(
				run.repaired,
				"Sweep order is not repaired. The most likely cause is sharing the order before every lane repaired its run."
			);
			self.splitters.extend(run.keys.first());
			keys += run.keys.len();
		}
		assert!(
			keys == self.boxes,
			"Sweep order holds other boxes than were staged. The most likely cause is a run that was changed outside a rebuild."
		);
		// The parts start where the runs do, in order. A part past the last run that has boxes is empty.
		self.splitters.sort_unstable_by(SweepKey::cmp);
		self.takes.clear();
		self.starts.clear();
		for part in 0..runs {
			let (from, to) = (self.splitters.get(part).filter(|_| part != 0), self.splitters.get(part + 1));
			let empty = part != 0 && part >= self.splitters.len();
			// The boxes before the part in every run are the ones before it in the order.
			let mut first = 0;
			for run in self.runs.iter_mut().take(runs) {
				let keys = &run.keys;
				let before = |end: &SweepKey| keys.partition_point(|key| key.cmp(end).is_lt());
				let take = if empty {
					keys.len()..keys.len()
				} else {
					from.map_or(0, before)..to.map_or(keys.len(), before)
				};
				first += take.start;
				self.takes.push(take);
			}
			self.starts.push(first);
		}
		self.starts.push(self.boxes);
		self.sorted.split_at(&self.starts);
		self.runs.join();
	}

	/// Per-lane stage: merges this lane's key slices into `sorted` and tracks wide boxes/grid bounds; follow with [`Self::lay_out`].
	pub fn merge(&self, lane: &ConcreteLane<'_>) {
		let (part, runs) = (lane.idx(), self.staged_runs);
		if part >= runs {
			return;
		}
		let mut merged = self.merged.own(lane);
		let merged = &mut *merged;
		let takes = &self.takes[part * runs..(part + 1) * runs];
		let taken: SmallVec<[&[SweepKey]; 8]> = (self.runs.all().take(runs).zip(takes))
			.map(|(run, take)| &run.keys[take.clone()])
			.collect();
		let mut sorted = self.sorted.own(lane);
		let (first, count) = (sorted.ids.range().start, sorted.ids.len());
		// The slices are taken once, so that writing a box does not look each of them up again.
		let (ids, is_wide) = (&mut sorted.ids[..], &mut sorted.is_wide[..]);
		let (sorted_min, sorted_max) = (
			sorted.min.each_mut().map(|corner| &mut corner[..]),
			sorted.max.each_mut().map(|corner| &mut corner[..]),
		);

		// Fast path: merge the dominant run with the small sorted set of strays from other runs.
		let longest = (0..taken.len()).max_by_key(|run| taken[*run].len()).unwrap_or(0);
		merged.keys.clear();
		merged.keys.reserve(count);
		merged.strays.clear();
		merged.wide.clear();
		for (_, keys) in taken.iter().enumerate().filter(|(run, _)| *run != longest) {
			merged.strays.extend_from_slice(keys);
		}
		merged.strays.sort_unstable_by(SweepKey::cmp);
		let longest = taken.get(longest).copied().unwrap_or(&[]);

		let axes = [self.axis, (self.axis + 1) % 3, (self.axis + 2) % 3];
		let in_cells = self.in_cells();
		let (mut low, mut high) = ([f32::INFINITY; 2], [f32::NEG_INFINITY; 2]);
		let (mut longest, mut strays) = (longest.iter().peekable(), merged.strays.iter().peekable());
		loop {
			let key = match (longest.peek(), strays.peek()) {
				(Some(key), Some(stray)) if stray.cmp(key).is_lt() => strays.next(),
				(Some(_), _) => longest.next(),
				(None, _) => strays.next(),
			};
			let Some(key) = key else {
				break;
			};
			// The box's place among this part's boxes.
			let place = merged.keys.len();
			merged.keys.push(*key);
			let staged = &self.staged[key.staged as usize];
			let (min, max) = (axes.map(|axis| staged.min[axis]), axes.map(|axis| staged.max[axis]));
			ids[place] = key.id;
			for slot in 0..3 {
				sorted_min[slot][place] = min[slot];
				sorted_max[slot][place] = max[slot];
			}
			if in_cells {
				// Written so that a box with a NaN or unbounded extent is wide: the grid cannot place it.
				let fits = (0..2).all(|axis| max[axis + 1] - min[axis + 1] <= WIDE_BOX_CELLS * self.edges[axis]);
				is_wide[place] = !fits;
				if fits {
					for axis in 0..2 {
						low[axis] = low[axis].min(min[axis + 1]);
						high[axis] = high[axis].max(max[axis + 1]);
					}
				} else {
					merged.wide.push((first + place) as u32);
				}
			}
		}
		debug_assert_eq!(
			merged.keys.len(),
			count,
			"Sweep part holds other boxes than it was given room for. The most likely cause is a run that changed after the order was shared."
		);
		(merged.low, merged.high) = (low, high);
		merged.merged = true;
	}

	/// Serial stage: joins `sorted`, collects wide boxes, and lays out grid cell partitions; returns whether [`Self::fill`]/[`Self::share_cells`] are needed.
	pub fn lay_out(&mut self, parts: usize) -> bool {
		let runs = std::mem::take(&mut self.staged_runs);
		self.sorted.join();
		self.wide.clear();
		let (mut low, mut high) = ([f32::INFINITY; 2], [f32::NEG_INFINITY; 2]);
		for (run, merged) in self.runs.iter_mut().zip(self.merged.iter_mut()).take(runs) {
			assert!(
				merged.merged,
				"Sweep order is not merged. The most likely cause is laying out the cells before every lane merged its part."
			);
			// The parts follow each other in order, so they are the runs the next rebuild repairs.
			std::mem::swap(&mut run.keys, &mut merged.keys);
			self.wide.extend_from_slice(&merged.wide);
			for axis in 0..2 {
				low[axis] = low[axis].min(merged.low[axis]);
				high[axis] = high[axis].max(merged.high[axis]);
			}
		}
		self.ordered_runs = runs;
		self.part_ends.clear();
		if self.in_cells() {
			self.lay_out_cells(low, high, parts);
		}
		self.in_cells()
	}

	/// Per-lane stage: populates this lane's grid cell partition; follow with [`Self::share_cells`].
	pub fn fill(&self, lane: &ConcreteLane<'_>) {
		let part = lane.idx();
		let Some(end) = self.part_ends.get(part).copied() else {
			return;
		};
		let start = part.checked_sub(1).map_or(0, |previous| self.part_ends[previous]);
		self.parts.own(lane).fill(self, start..end);
	}

	/// Serial stage: joins filled cell partitions for shared reading by [`Self::count`] and [`Self::overlaps`].
	pub fn share_cells(&mut self) {
		self.parts.join();
	}

	/// Configures the 2D grid over `low..high` (capped at `count` total cells) and partitions cells into `parts` balanced runs.
	fn lay_out_cells(&mut self, low: [f32; 2], high: [f32; 2], parts: usize) {
		let (count, edges) = (self.boxes, self.edges);
		let mut cells = [0, 1].map(|axis| {
			let span = high[axis] - low[axis];
			if span > 0.0 && edges[axis].is_finite() {
				((span / edges[axis]).ceil() as u32).clamp(1, MAX_AXIS_CELLS)
			} else {
				1
			}
		});
		// Cap total cells at box count so sparse scenes don't waste work on empty cells.
		let most = count.max(1) as f32;
		let total = (cells[0] * cells[1]) as f32;
		if total > most {
			let shrink = (total / most).sqrt();
			cells = cells.map(|axis_cells| ((axis_cells as f32 / shrink) as u32).max(1));
		}
		self.grid = Grid {
			origin: low,
			cells_per_unit: [0, 1].map(|axis| {
				let span = high[axis] - low[axis];
				if span > 0.0 && span.is_finite() {
					cells[axis] as f32 / span
				} else {
					0.0
				}
			}),
			cells,
		};

		self.parts.grow(parts);
		// Each lane fills its own part.
		self.parts.split();
		if parts > 1 {
			self.split_cells(count, parts);
		}
		self.part_ends.push(self.grid.count());
	}

	/// Partitions grid cells into `parts` balanced runs using a 1024-box quantile sample.
	fn split_cells(&mut self, count: usize, parts: usize) {
		/// Sample size balancing split accuracy against per-rebuild sort cost.
		const SAMPLES: usize = 1024;
		// Sample box start cells to pick quantile cell boundaries per part.
		let samples = count.min(SAMPLES);
		let mut sample = [0u32; SAMPLES];
		let (grid, sorted) = (self.grid, self.sorted.boxes());
		for (slot, cell) in sample.iter_mut().enumerate().take(samples) {
			let (min, _) = sorted.get(slot * count / samples);
			*cell = grid.cell(grid.coordinate(0, min[1]), grid.coordinate(1, min[2])) as u32;
		}
		let sample = &mut sample[..samples];
		sample.sort_unstable();
		self.part_ends
			.extend((1..parts).map(|part| sample[part * samples / parts] as usize));
	}

	/// Collects sorted indices of non-wide boxes whose cell range intersects `cells` (SIMD-filtered in sweep order).
	fn cell_members(&self, sorted: Boxes<'_>, is_wide: &[bool], cells: &Range<usize>, members: &mut Vec<u32>) {
		members.clear();
		if cells.is_empty() {
			return;
		}
		let (grid, count) = (self.grid, self.boxes());
		// Mirror `Grid::coordinate`/`Grid::cell` in 4-wide SIMD so membership matches insertion exactly.
		let coordinate = |axis: usize, positions: &[f32]| {
			let offset = f32x4::from_slice(positions) - f32x4::splat(grid.origin[axis]);
			(offset * f32x4::splat(grid.cells_per_unit[axis]))
				.cast::<u32>()
				.simd_min(u32x4::splat(grid.cells[axis] - 1))
		};
		let cell = |corner: &[&[f32]; 3], group: Range<usize>| {
			coordinate(1, &corner[2][group.clone()]) * u32x4::splat(grid.cells[0]) + coordinate(0, &corner[1][group])
		};
		let (start, end) = (u32x4::splat(cells.start as u32), u32x4::splat(cells.end as u32));
		for group in (0..count).step_by(WIDTH) {
			// NaN tail padding allows full `WIDTH` loads; a box overlaps `cells` if `[min_cell, max_cell]` intersects `[start, end)`.
			let group_range = group..group + WIDTH;
			let reaches = cell(&sorted.max, group_range.clone()).simd_ge(start) & cell(&sorted.min, group_range).simd_lt(end);
			let mut lanes = reaches.to_bitmask();
			while lanes != 0 {
				let index = group + lanes.trailing_zeros() as usize;
				lanes &= lanes - 1;
				if index < count && !is_wide[index] {
					members.push(index as u32);
				}
			}
		}
	}

	/// Reports overlapping/touching box pairs starting in `range`; partitioning `0..Self::count` reports each pair once in deterministic order.
	pub fn overlaps(&self, range: Range<usize>, mut found: impl FnMut([usize; 2])) {
		let sorted = self.sorted.boxes();
		if !self.in_cells() {
			// Every box is a neighbor of every other one, as if they shared one cell.
			return self.scan_cell(sorted, None, range, self.boxes(), &mut found);
		}
		// The wide boxes take the first positions, and the entries of each part in turn follow.
		let wide = self.wide.len();
		for position in range.start.min(wide)..range.end.min(wide) {
			self.scan_wide(sorted, self.wide[position] as usize, &mut found);
		}
		let mut first = wide;
		for part in self.laid_out_parts() {
			let entries = part.boxes.len();
			let range = range.start.saturating_sub(first).min(entries)..range.end.saturating_sub(first).min(entries);
			if !range.is_empty() {
				self.scan_part(part, range, &mut found);
			}
			first += entries;
		}
	}

	/// Calls `found` with the pairs each box in `entries` of `part` forms with the boxes after it in its cell.
	fn scan_part(&self, part: &CellPart, entries: Range<usize>, found: &mut impl FnMut([usize; 2])) {
		let first_cell = part
			.starts
			.partition_point(|start| *start as usize <= entries.start)
			.saturating_sub(1);
		for cell in first_cell..part.starts.len().saturating_sub(1) {
			let (start, end) = (part.starts[cell] as usize, part.starts[cell + 1] as usize);
			if start >= entries.end {
				break;
			}
			if start < end {
				let boxes_end = end - WIDTH;
				let range = entries.start.max(start)..entries.end.min(boxes_end);
				self.scan_cell(part.boxes.view(), Some(part.cells.start + cell), range, boxes_end, found);
			}
		}
	}

	/// SIMD sweep scan over `range` within `boxes[..boxes_end]` (deduplicating multi-cell pairs when `cell` is `Some`).
	// Forced inline so the cell-less path compiles without deduplication checks.
	#[inline(always)]
	fn scan_cell(
		&self,
		boxes: Boxes<'_>,
		cell: Option<usize>,
		range: Range<usize>,
		boxes_end: usize,
		found: &mut impl FnMut([usize; 2]),
	) {
		let [min_sweep, min_second, min_third] = boxes.min;
		let [max_sweep, max_second, max_third] = boxes.max;
		for first in range {
			let reach = f32x4::splat(max_sweep[first]);
			let (low_second, high_second) = (f32x4::splat(min_second[first]), f32x4::splat(max_second[first]));
			let (low_third, high_third) = (f32x4::splat(min_third[first]), f32x4::splat(max_third[first]));
			let mut next = first + 1;
			while next < boxes_end {
				let group = next..next + WIDTH;
				let within_reach = f32x4::from_slice(&min_sweep[group.clone()]).simd_le(reach);
				let overlapping = within_reach
					& f32x4::from_slice(&min_second[group.clone()]).simd_le(high_second)
					& f32x4::from_slice(&max_second[group.clone()]).simd_ge(low_second)
					& f32x4::from_slice(&min_third[group.clone()]).simd_le(high_third)
					& f32x4::from_slice(&max_third[group]).simd_ge(low_third);
				let mut lanes = overlapping.to_bitmask();
				while lanes != 0 {
					let second = next + lanes.trailing_zeros() as usize;
					lanes &= lanes - 1;
					// Deduplicate multi-cell pairs by reporting only in the cell containing their overlap's min corner.
					let reports = cell.is_none_or(|cell| {
						let corner = [
							min_second[first].max(min_second[second]),
							min_third[first].max(min_third[second]),
						];
						self.grid
							.cell(self.grid.coordinate(0, corner[0]), self.grid.coordinate(1, corner[1]))
							== cell
					});
					if reports {
						found([boxes.ids[first] as usize, boxes.ids[second] as usize]);
					}
				}
				// Sweep-sorted order guarantees no subsequent box can overlap once `min_sweep > reach`.
				if !within_reach.all() {
					break;
				}
				next += WIDTH;
			}
		}
	}

	/// Tests wide box `index` against all boxes (wide-wide pairs report only from the lower index).
	fn scan_wide(&self, sorted: Boxes<'_>, index: usize, found: &mut impl FnMut([usize; 2])) {
		let (count, is_wide) = (self.boxes(), self.sorted.is_wide());
		let (min, max) = sorted.get(index);
		let (low, high) = (min.map(f32x4::splat), max.map(f32x4::splat));
		for next in (0..count).step_by(WIDTH) {
			let group = next..next + WIDTH;
			let mut overlapping = f32x4::from_slice(&sorted.min[0][group.clone()]).simd_le(high[0])
				& f32x4::from_slice(&sorted.max[0][group.clone()]).simd_ge(low[0]);
			for axis in 1..3 {
				overlapping &= f32x4::from_slice(&sorted.min[axis][group.clone()]).simd_le(high[axis])
					& f32x4::from_slice(&sorted.max[axis][group.clone()]).simd_ge(low[axis]);
			}
			let mut lanes = overlapping.to_bitmask();
			while lanes != 0 {
				let other = next + lanes.trailing_zeros() as usize;
				lanes &= lanes - 1;
				if other != index && !(is_wide[other] && other < index) {
					found([sorted.ids[index] as usize, sorted.ids[other] as usize]);
				}
			}
		}
	}
}

/// Median of 64 evenly-spaced extents (robust to outlier floors), or 0 if empty.
fn typical(count: usize, extent: impl Fn(usize) -> f32) -> f32 {
	/// Enough boxes to find the usual size, and few enough to sort on every rebuild.
	const SAMPLES: usize = 64;
	let samples = count.min(SAMPLES);
	if samples == 0 {
		return 0.0;
	}
	let mut sample = [0.0f32; SAMPLES];
	for (slot, value) in sample.iter_mut().enumerate().take(samples) {
		*value = extent(slot * count / samples);
	}
	let sample = &mut sample[..samples];
	sample.sort_unstable_by(f32::total_cmp);
	sample[samples / 2]
}

/// Insertion-sort repair for nearly-sorted `keys`; aborts and returns `false` if moves exceed `8 * len`.
fn repair(keys: &mut [SweepKey]) -> bool {
	/// The moves allowed for each key on average before a full sort is the better choice.
	const MOVES_PER_KEY: usize = 8;
	let mut moves_left = keys.len() * MOVES_PER_KEY;
	for sorted in 1..keys.len() {
		let key = keys[sorted];
		let mut place = sorted;
		while place > 0 && key.cmp(&keys[place - 1]).is_lt() {
			keys[place] = keys[place - 1];
			place -= 1;
		}
		keys[place] = key;
		let moves = sorted - place;
		if moves > moves_left {
			return false;
		}
		moves_left -= moves;
	}
	true
}

/// Picks the axis with fewest sampled pairwise overlaps (tie-breaking to lower axis) so outliers don't skew sweep choice.
fn least_crowded_axis(boxes: &[StagedBounds]) -> usize {
	/// Enough boxes to tell a crowded axis from a sparse one, and few enough to compare every pair of them.
	const SAMPLES: usize = 64;
	let samples = boxes.len().min(SAMPLES);
	let sample = |index: usize| &boxes[index * boxes.len() / samples];
	let mut overlaps = [0u32; 3];
	for first in 0..samples {
		for second in first + 1..samples {
			let (first, second) = (sample(first), sample(second));
			for axis in 0..3 {
				overlaps[axis] += u32::from(first.min[axis] <= second.max[axis] && second.min[axis] <= first.max[axis]);
			}
		}
	}
	let mut least = 0;
	for axis in 1..3 {
		if overlaps[axis] < overlaps[least] {
			least = axis;
		}
	}
	least
}

#[cfg(test)]
mod tests {
	use math::{Point, Vector};

	use super::*;

	/// Returns an alley that rebuilds on the calling thread.
	fn one_lane() -> Alley {
		Alley::with_parallelism(1)
	}

	/// Returns a box from its center and half extents.
	fn bounds(center: [f32; 3], half_extents: [f32; 3]) -> AABB {
		AABB::from_center_and_half_extents(Point::from_array(center), Vector::from_array(half_extents))
	}

	/// Returns the pairs a sweep of `boxes` reports, each ordered by identifier and sorted.
	fn swept_pairs(boxes: &[AABB]) -> Vec<(usize, usize)> {
		let mut sweep = SweepBounds::default();
		sweep.rebuild(boxes.iter().copied().enumerate(), &mut one_lane());
		let mut pairs = Vec::new();
		sweep.overlaps(0..sweep.count(), |[first, second]| {
			pairs.push((first.min(second), first.max(second)))
		});
		pairs.sort_unstable();
		pairs
	}

	/// Returns boxes scattered through a volume by a fixed integer hash, densely enough that many overlap.
	fn scattered_boxes(count: usize) -> Vec<AABB> {
		let unit = |seed: u32| (seed.wrapping_mul(0x9E37_79B9) >> 8) as f32 / (1u32 << 24) as f32;
		(0..count as u32)
			.map(|index| {
				let center = [unit(index * 3) * 12.0, unit(index * 3 + 1) * 4.0, unit(index * 3 + 2) * 9.0];
				let half_extents = [0.2 + unit(index + 500), 0.2 + unit(index + 900), 0.2 + unit(index + 1300)];
				bounds(center, half_extents)
			})
			.collect()
	}

	#[test]
	fn boxes_that_overlap_on_every_axis_are_paired() {
		let boxes = [
			bounds([0.0, 0.0, 0.0], [1.0, 1.0, 1.0]),
			// Overlaps the first box on every axis.
			bounds([1.5, 0.5, -0.5], [1.0, 1.0, 1.0]),
			// Overlaps the first box on two axes only.
			bounds([0.0, 5.0, 0.0], [1.0, 1.0, 1.0]),
			// Lies inside the first box.
			bounds([0.2, 0.2, 0.2], [0.1, 0.1, 0.1]),
		];

		assert_eq!(swept_pairs(&boxes), [(0, 1), (0, 3)]);

		// Boxes that only touch are paired too.
		for axis in 0..3 {
			let mut center = [0.0; 3];
			center[axis] = 2.0;
			let boxes = [bounds([0.0; 3], [1.0; 3]), bounds(center, [1.0; 3])];

			assert_eq!(swept_pairs(&boxes), [(0, 1)]);
		}
	}

	#[test]
	fn sweep_reports_the_pairs_an_exhaustive_test_finds() {
		// More boxes than one group holds, in an order unrelated to their positions, swept on one lane and on
		// several.
		let boxes = scattered_boxes(67);
		let expected = exhaustive_pairs(&boxes);
		assert!(expected.len() > boxes.len());
		assert_eq!(swept_pairs(&boxes), expected);

		let mut sweep = SweepBounds::default();
		sweep.rebuild(boxes.iter().copied().enumerate(), &mut Alley::with_parallelism(4));
		assert_eq!(sweep.count(), 67);
		let mut pairs = Vec::new();
		sweep.overlaps(0..sweep.count(), |[first, second]| {
			pairs.push((first.min(second), first.max(second)))
		});
		pairs.sort_unstable();
		assert_eq!(pairs, expected);
	}

	/// Returns every pair of `boxes` that overlap, found by testing each pair.
	fn exhaustive_pairs(boxes: &[AABB]) -> Vec<(usize, usize)> {
		let mut pairs = Vec::new();
		for first in 0..boxes.len() {
			for second in first + 1..boxes.len() {
				let (a_min, a_max) = (boxes[first].min().to_array(), boxes[first].max().to_array());
				let (b_min, b_max) = (boxes[second].min().to_array(), boxes[second].max().to_array());
				if (0..3).all(|axis| a_min[axis] <= b_max[axis] && b_min[axis] <= a_max[axis]) {
					pairs.push((first, second));
				}
			}
		}
		pairs
	}

	/// The small boxes [`spread_boxes`] returns, enough for them to be split into cells.
	const SPREAD_BOXES: usize = GRID_BOXES + 100;

	/// Returns small boxes spread over a wide, flat area by a fixed integer hash, with two floors under them: boxes
	/// in many cells, boxes that straddle cells, and boxes too wide for any cell.
	fn spread_boxes() -> Vec<AABB> {
		let unit = |seed: u32| (seed.wrapping_mul(0x9E37_79B9) >> 8) as f32 / (1u32 << 24) as f32;
		let mut boxes = (0..SPREAD_BOXES as u32)
			.map(|index| {
				let center = [
					unit(index * 3) * 200.0,
					unit(index * 3 + 1) * 6.0,
					unit(index * 3 + 2) * 200.0,
				];
				let half_extents = [0.3 + unit(index + 500), 0.3 + unit(index + 900), 0.3 + unit(index + 1300)];
				bounds(center, half_extents)
			})
			.collect::<Vec<_>>();
		boxes.push(bounds([100.0, -0.5, 100.0], [250.0, 0.6, 250.0]));
		boxes.push(bounds([150.0, 0.0, 100.0], [75.0, 0.6, 250.0]));
		boxes
	}

	#[test]
	fn boxes_across_many_cells_pair_once_with_each_other_and_with_wide_boxes() {
		let boxes = spread_boxes();
		let expected = exhaustive_pairs(&boxes);

		// The floors overlap each other and many of the small boxes.
		assert!(expected.contains(&(SPREAD_BOXES, SPREAD_BOXES + 1)));
		assert!(expected.len() > boxes.len());
		assert_eq!(swept_pairs(&boxes), expected);
	}

	#[test]
	fn split_ranges_cover_cells_and_wide_boxes_like_one_scan() {
		for boxes in [scattered_boxes(67), spread_boxes()] {
			let mut sweep = SweepBounds::default();
			sweep.rebuild(boxes.iter().copied().enumerate(), &mut one_lane());
			let mut whole = Vec::new();
			sweep.overlaps(0..sweep.count(), |pair| whole.push(pair));

			let mut split = Vec::new();
			let count = sweep.count();
			for range in [
				0..1,
				1..3,
				3..count / 3,
				count / 3..count / 3,
				count / 3..count - 5,
				count - 5..count,
			] {
				sweep.overlaps(range, |pair| split.push(pair));
			}

			assert_eq!(split, whole);
		}
	}

	#[test]
	fn boxes_rebuilt_on_several_lanes_report_the_same_sequence_as_on_one() {
		let boxes = spread_boxes();
		// Every other box moves along each axis, so neighbors trade places in the order.
		let step = Vector::new(0.4, 0.4, 0.4);
		let moved: Vec<AABB> = (boxes.iter().enumerate())
			.map(|(index, bounds)| {
				if index % 2 == 0 {
					AABB::new(bounds.min() + step, bounds.max() + step)
				} else {
					*bounds
				}
			})
			.collect();
		let mut whole = SweepBounds::default();
		whole.rebuild(moved.iter().copied().enumerate(), &mut one_lane());
		let mut expected = Vec::new();
		whole.overlaps(0..whole.count(), |pair| expected.push(pair));

		for lanes in [2, 3, 7] {
			let mut alley = Alley::with_parallelism(lanes);
			let mut sweep = SweepBounds::default();
			// The second time, the boxes have moved and each lane repairs its part of the first order.
			for boxes in [&boxes, &moved] {
				sweep.rebuild(boxes.iter().copied().enumerate(), &mut alley);
			}
			let mut pairs = Vec::new();
			let count = sweep.count();
			for range in [0..count / 2, count / 2..count] {
				sweep.overlaps(range, |pair| pairs.push(pair));
			}

			assert_eq!(count, whole.count());
			assert_eq!(pairs, expected, "with {lanes} lanes");
		}
	}

	#[test]
	fn boxes_that_trade_ends_along_the_sweep_axis_report_the_same_sequence_as_a_first_sweep() {
		// Few boxes on one lane, and boxes in cells on several.
		for (boxes, lanes) in [(scattered_boxes(67), 1), (spread_boxes(), 3)] {
			// Every rebuild moves the boxes one way, the first ones the furthest, so they pass the others and gather
			// at one end of the order.
			let moved = |round: usize| {
				let travel = |index: usize| Vector::new(1.0, 1.0, 1.0) * (round * (boxes.len() - index)) as f32 * 0.05;
				let moved = boxes.iter().enumerate();
				moved
					.map(|(index, bounds)| AABB::new(bounds.min() + travel(index), bounds.max() + travel(index)))
					.collect::<Vec<AABB>>()
			};
			let mut alley = Alley::with_parallelism(lanes);
			let mut sweep = SweepBounds::default();

			for round in 0..6 {
				let boxes = moved(round);
				sweep.rebuild(boxes.iter().copied().enumerate(), &mut alley);
				let mut pairs = Vec::new();
				sweep.overlaps(0..sweep.count(), |pair| pairs.push(pair));

				let mut first = SweepBounds::default();
				first.rebuild(boxes.iter().copied().enumerate(), &mut one_lane());
				let mut expected = Vec::new();
				first.overlaps(0..first.count(), |pair| expected.push(pair));
				assert_eq!(pairs, expected, "in round {round} on {lanes} lanes");
			}
		}
	}

	#[test]
	fn rebuilding_replaces_the_previous_boxes() {
		let mut sweep = SweepBounds::default();
		sweep.rebuild(scattered_boxes(67).into_iter().enumerate(), &mut one_lane());
		sweep.rebuild(
			[
				bounds([0.0; 3], [1.0; 3]),
				bounds([1.5, 0.0, 0.0], [1.0; 3]),
				bounds([9.0, 0.0, 0.0], [1.0; 3]),
			]
			.into_iter()
			.enumerate(),
			&mut one_lane(),
		);
		let mut pairs = Vec::new();
		sweep.overlaps(0..sweep.count(), |pair| pairs.push(pair));

		assert_eq!(pairs, [[0, 1]]);
	}
}
