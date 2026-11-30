//! Arrival-ordered control records and which sink captured each one.
//!
//! The queue holds the records not every sink has pulled yet and retains the
//! last value of every control as records leave it. Retained values live in a
//! dense table with one cell per seat, device, and trigger, so reading a
//! control is an index computation rather than a hash. The queue applies the
//! capture rules on its own: a captured press stays with its sink through
//! platform key repeats and the release, impulses never claim anything, and a
//! record captured by one sink is invisible to every other sink.
//! [`InputCollector`](super::InputCollector) validates values before pushing
//! them here, and [`InputSink`](super::InputSink) reads through
//! [`Queue::pending`] and [`Queue::visible`].

use std::{alloc::Allocator, num::NonZeroU32};

use super::{DeviceHandle, SeatHandle, Value};
use crate::core::handle::Handle;

/// The `SinkHandle` struct identifies one sink pulling from a collector.
///
/// Take one per sink from `InputCollector::add_sink` and give it to that
/// sink's `InputSink`. The order sinks pull in decides
/// their priority.
#[derive(Copy, Clone, Debug, PartialEq, Eq)]
pub struct SinkHandle(NonZeroU32);

impl SinkHandle {
	/// Wraps a sink's index; the niche keeps a record's optional owner at four bytes.
	pub(super) fn new(index: u32) -> Self {
		Self(NonZeroU32::new(index + 1).expect("Sink handle space is exhausted."))
	}

	pub(super) fn index(self) -> usize {
		self.0.get() as usize - 1
	}
}

/// Identifies one physical control for a device and seat.
pub(super) type Source = (u32, u32, u32);

/// The `Record` struct keeps a control value and the sink that captured it together.
#[derive(Copy, Clone, Debug)]
// Dense indices stay inside the queue and gesture evaluator; public events encode handles at the boundary.
pub(super) struct Record {
	pub(super) seat: u32,
	pub(super) device: u32,
	pub(super) trigger: u32,
	pub(super) value: Value,
	/// The window the control was used in, or `None` for input from no window, such as a gamepad.
	pub(super) window: Option<Handle>,
	/// The increasing arrival number within the queue; zero marks an empty retained cell.
	pub(super) sequence: u64,
	/// An impulse: the record is a one-time sample, not the state of a held control.
	pub(super) transient: bool,
	/// A platform key repeat of a held press. It cannot start a second interaction, regardless of later capture; sinks
	/// offer it only to actions that ask for repeats.
	pub(super) repeated: bool,
	owner: Option<SinkHandle>,
}

impl Record {
	const EMPTY: Self = Self {
		seat: 0,
		device: 0,
		trigger: 0,
		value: Value::Bool(false),
		window: None,
		sequence: 0,
		transient: false,
		repeated: false,
		owner: None,
	};

	pub(super) fn source(&self) -> Source {
		(self.seat, self.device, self.trigger)
	}

	/// Reports whether capturing this record keeps its control until release.
	fn claims(&self) -> bool {
		!self.transient && self.value == Value::Bool(true)
	}
}

/// The `Queue` struct provides arrival order and capture ownership for control records.
pub(super) struct Queue<A: Allocator + Clone> {
	records: Vec<Record, A>,
	/// The last record of every control, one cell per seat, device, and trigger.
	retained: Vec<Record, A>,
	seats: u32,
	devices: u32,
	triggers: u32,
	/// The sequence each sink has pulled through; records every sink passed are retained.
	cursors: Vec<u64, A>,
	sequence: u64,
}

impl<A: Allocator + Clone> Queue<A> {
	pub(super) fn new_in(allocator: A) -> Self {
		Self {
			records: Vec::with_capacity_in(64, allocator.clone()),
			retained: Vec::new_in(allocator.clone()),
			seats: 0,
			devices: 0,
			triggers: 0,
			cursors: Vec::new_in(allocator),
			sequence: 0,
		}
	}

	/// Registers a sink that starts reading at the next record.
	pub(super) fn add_sink(&mut self) -> SinkHandle {
		self.cursors.push(self.sequence);
		SinkHandle::new(self.cursors.len() as u32 - 1)
	}

	/// Sizes the retained table for the registered devices and triggers, keeping its records.
	pub(super) fn layout(&mut self, devices: u32, triggers: u32) {
		self.rebuild(self.seats, devices, triggers);
	}

	fn rebuild(&mut self, seats: u32, devices: u32, triggers: u32) {
		if (seats, devices, triggers) == (self.seats, self.devices, self.triggers) {
			return;
		}
		let cells = (seats as usize)
			.checked_mul(devices as usize)
			.and_then(|rows| rows.checked_mul(triggers as usize))
			.expect("Input state grid capacity exceeded. The source counts exceed addressable memory. Register fewer seats, devices, or triggers.");
		let mut table = Vec::with_capacity_in(cells, self.retained.allocator().clone());
		table.resize(cells, Record::EMPTY);
		let previous = std::mem::replace(&mut self.retained, table);
		(self.seats, self.devices, self.triggers) = (seats, devices, triggers);
		for record in previous.iter().filter(|record| record.sequence != 0) {
			let cell = self.cell(&record.source());
			self.retained[cell] = *record;
		}
	}

	fn cell(&self, (seat, device, trigger): &Source) -> usize {
		((*seat as usize * self.devices as usize) + *device as usize) * self.triggers as usize + *trigger as usize
	}

	fn retained(&self, source: &Source) -> Option<&Record> {
		self.retained.get(self.cell(source)).filter(|record| record.sequence != 0)
	}

	/// Appends a record, inheriting the sink that captured the press it continues.
	///
	/// `repeat` marks a platform key repeat. A down on a control that is already down is a repeat too, whether or not
	/// the platform marked it, and a marked repeat of a control that isn't down is dropped: its press went to a seat
	/// that was reset since, so it must not start a new one.
	#[allow(clippy::too_many_arguments)]
	pub(super) fn push(
		&mut self,
		seat: SeatHandle,
		device: DeviceHandle,
		trigger: u32,
		value: Value,
		window: Option<Handle>,
		transient: bool,
		repeat: bool,
	) {
		// Decode opaque identities once; queued records and gesture rules use dense indices.
		let (seat, device) = (seat.index(), device.index());
		debug_assert!(
			device < self.devices && trigger < self.triggers,
			"Input record names an unknown device or trigger. The most likely cause is a handle from another collector."
		);
		if seat >= self.seats {
			self.rebuild(seat + 1, self.devices, self.triggers);
		}
		let source = (seat, device, trigger);
		// A release and platform repeats belong to the sink that took the press,
		// even when they arrive on a later tick. Impulses and analog values never claim.
		let previous = if transient || !matches!(value, Value::Bool(_)) {
			None
		} else {
			self.record_at(self.records.len(), &source)
		};
		// A previous down sample supplies both the owner and repeat classification; inspect it only once.
		let (repeated, owner) = match previous {
			Some(previous) if matches!(previous.value, Value::Bool(true)) => (
				matches!(value, Value::Bool(true)),
				previous.owner.filter(|_| !previous.transient),
			),
			_ if repeat => return,
			_ => (false, None),
		};
		self.sequence += 1;
		self.records.push(Record {
			seat,
			device,
			trigger,
			value,
			window,
			sequence: self.sequence,
			transient,
			repeated,
			owner,
		});
	}

	/// Returns the index of the first record `sink` has not pulled yet.
	pub(super) fn unseen(&self, sink: SinkHandle) -> usize {
		let cursor = self.cursors[sink.index()];
		self.records.partition_point(|record| record.sequence <= cursor)
	}

	/// Marks every queued record as pulled by `sink` and retains the records every sink passed.
	///
	/// Only a captured press keeps its owner; every other record is released.
	pub(super) fn advance(&mut self, sink: SinkHandle) {
		self.cursors[sink.index()] = self.sequence;
		let floor = self.cursors.iter().copied().min().unwrap_or(self.sequence);
		let passed = self.records.partition_point(|record| record.sequence <= floor);
		for index in 0..passed {
			let mut record = self.records[index];
			if !record.claims() {
				record.owner = None;
			}
			let cell = self.cell(&record.source());
			self.retained[cell] = record;
		}
		self.records.drain(..passed);
	}

	pub(super) fn len(&self) -> usize {
		self.records.len()
	}

	pub(super) fn records(&self) -> &[Record] {
		&self.records
	}

	/// Borrows the record at `index` when `sink` may act on it.
	///
	/// A record captured by another sink is hidden. A key repeat follows the same rule, so it reaches the sink that
	/// captured its press, or every sink while nobody did; see [`Record::repeated`].
	pub(super) fn pending(&self, sink: SinkHandle, index: usize) -> Option<&Record> {
		let record = &self.records[index];
		if record.owner.is_some_and(|owner| owner != sink) {
			return None;
		}
		Some(record)
	}

	/// Gives the record at `index` to `sink`, including the rest of a captured press.
	pub(super) fn claim(&mut self, sink: SinkHandle, index: usize) {
		let record = self.records[index];
		debug_assert!(
			record.owner.is_none_or(|owner| owner == sink),
			"Input record is already captured. The most likely cause is a sink acting on a record it was not offered."
		);
		self.records[index].owner = Some(sink);
		if !record.claims() {
			return;
		}
		// Records already queued through the release take the same owner now;
		// records pushed later inherit it from the retained press.
		for next in &mut self.records[index + 1..] {
			if next.source() == record.source() {
				// An earlier sink may already hold a later record.
				next.owner.get_or_insert(sink);
				if next.value == Value::Bool(false) {
					break;
				}
			}
		}
	}

	/// Gives every record `sink` could still act on to that sink.
	pub(super) fn claim_pending(&mut self, sink: SinkHandle) {
		for index in 0..self.records.len() {
			if self.pending(sink, index).is_some() {
				self.claim(sink, index);
			}
		}
	}

	/// Returns a control's value as `sink` sees it at `position` in the queue.
	///
	/// Reading at a position instead of the queue end keeps a click's snapshot at
	/// the pointer position recorded before the click, not after it.
	pub(super) fn visible(&self, sink: SinkHandle, position: usize, source: &Source) -> Option<&Record> {
		self.record_at(position, source)
			.filter(|record| record.owner.is_none_or(|owner| owner == sink))
	}

	/// Borrows a control's latest record, queued or retained.
	pub(super) fn latest(&self, source: &Source) -> Option<&Record> {
		if source.0 >= self.seats || source.1 >= self.devices || source.2 >= self.triggers {
			return None;
		}
		self.record_at(self.records.len(), source)
	}

	/// Discards queued and retained records for a seat, releasing any capture.
	pub(super) fn reset_seat(&mut self, seat: SeatHandle) {
		let seat = seat.index();
		self.records.retain(|record| record.seat != seat);
		if seat < self.seats {
			let block = self.devices as usize * self.triggers as usize;
			let start = seat as usize * block;
			self.retained[start..start + block].fill(Record::EMPTY);
		}
	}

	/// Reads backwards so a snapshot only sees records up to its own position.
	fn record_at(&self, position: usize, source: &Source) -> Option<&Record> {
		self.records[..position]
			.iter()
			.rev()
			.find(|record| record.source() == *source)
			.or_else(|| self.retained(source))
	}
}
