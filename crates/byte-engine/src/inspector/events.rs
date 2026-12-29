//! Inspector events: what changed in the application since a client's cursor.
//!
//! Clients long-poll [`DefaultInspector::wait_for_events`](super::DefaultInspector::wait_for_events) with the
//! [`EventCursor`] of their previous batch. Events are read from stores that already keep their history, the
//! [`Metrics`] tick ring and the [`Configuration`] update list, so the inspector keeps no queue or state per client.
//! The application loop raises the [`EventSignal`] after every tick to wake waiting requests.
//! The [inspector reference](/docs/reference/inspector#events) specifies the events and their rules.

use std::{
	fmt,
	str::FromStr,
	sync::{
		Condvar, Mutex,
		atomic::{AtomicBool, AtomicU64, AtomicUsize, Ordering},
	},
	time::Instant,
};

use serde::{Serialize, Serializer};

use crate::{
	configuration::{Configuration, ConfigurationEvent},
	core::{
		handle::Handle,
		log_capture::{self, CapturedLog},
		messaging::message_observer::MessageObserver,
		metrics::{Metrics, Sample},
	},
	inspector::{InspectedEntity, properties::Properties},
};

/// The longest a request may wait for events.
pub(crate) const MAX_EVENT_WAIT: std::time::Duration = std::time::Duration::from_secs(30);

/// The number of requests that may wait for events at once, so waiting clients leave the transport's connection
/// threads free for other requests.
pub(crate) const MAX_EVENT_WAITERS: usize = 4;

/// The `EventSignal` struct wakes inspector requests that wait for events when the application loop has news.
///
/// The graphics application calls [`Self::notify`] after every tick and [`Self::close`] when it closes. Raising it
/// costs one atomic increment and one load while no request waits.
pub(crate) struct EventSignal {
	/// Counts notifications, so a waiter can tell whether one arrived since it last looked.
	generation: AtomicU64,
	closed: AtomicBool,
	/// The requests blocked in [`Self::wait`], so [`Self::notify`] only takes the lock when one exists.
	sleepers: AtomicUsize,
	/// The requests holding one of the [`MAX_EVENT_WAITERS`] slots.
	waiters: AtomicUsize,
	lock: Mutex<()>,
	condvar: Condvar,
}

impl EventSignal {
	pub(crate) fn new() -> Self {
		Self {
			generation: AtomicU64::new(0),
			closed: AtomicBool::new(false),
			sleepers: AtomicUsize::new(0),
			waiters: AtomicUsize::new(0),
			lock: Mutex::new(()),
			condvar: Condvar::new(),
		}
	}

	/// Wakes every waiting request so it reads what changed.
	pub(crate) fn notify(&self) {
		// Sequentially consistent with the waiter's increment and load in `wait`: either the waiter sees the new
		// generation, or this load sees the waiter and notifies after it released the lock into the condvar.
		self.generation.fetch_add(1, Ordering::SeqCst);
		if self.sleepers.load(Ordering::SeqCst) > 0 {
			let _guard = self.lock.lock().unwrap_or_else(|poison| poison.into_inner());
			self.condvar.notify_all();
		}
	}

	/// Marks the application as closing and wakes every waiting request; every later request reports it.
	#[cfg(any(feature = "headed", test))]
	pub(crate) fn close(&self) {
		self.closed.store(true, Ordering::SeqCst);
		self.notify();
	}

	fn generation(&self) -> u64 {
		self.generation.load(Ordering::SeqCst)
	}

	/// Returns the current notification generation for in-process event loops.
	#[cfg(feature = "headed")]
	pub(crate) fn generation_raw(&self) -> u64 {
		self.generation()
	}

	/// Blocks until a notification after `seen` arrives or `deadline` passes.
	#[cfg(feature = "headed")]
	pub(crate) fn wait_until(&self, seen: u64, deadline: Instant) {
		self.wait(seen, deadline);
	}

	fn is_closed(&self) -> bool {
		self.closed.load(Ordering::SeqCst)
	}

	/// Blocks until a notification after `seen` arrives or `deadline` passes.
	fn wait(&self, seen: u64, deadline: Instant) {
		let mut guard = self.lock.lock().unwrap_or_else(|poison| poison.into_inner());
		self.sleepers.fetch_add(1, Ordering::SeqCst);
		while self.generation.load(Ordering::SeqCst) == seen {
			let Some(remaining) = deadline.checked_duration_since(Instant::now()) else {
				break;
			};
			guard = self
				.condvar
				.wait_timeout(guard, remaining)
				.unwrap_or_else(|poison| poison.into_inner())
				.0;
		}
		self.sleepers.fetch_sub(1, Ordering::SeqCst);
	}

	/// Takes a waiting slot, or returns `None` when [`MAX_EVENT_WAITERS`] requests already hold one.
	fn try_slot(&self) -> Option<WaitSlot<'_>> {
		let previous = self.waiters.fetch_add(1, Ordering::SeqCst);
		if previous >= MAX_EVENT_WAITERS {
			self.waiters.fetch_sub(1, Ordering::SeqCst);
			return None;
		}
		Some(WaitSlot(&self.waiters))
	}
}

/// Releases a waiting slot when the request that took it returns.
struct WaitSlot<'a>(&'a AtomicUsize);

impl Drop for WaitSlot<'_> {
	fn drop(&mut self) {
		self.0.fetch_sub(1, Ordering::SeqCst);
	}
}

/// The `EventCursor` struct marks how far a client has read, so the next request returns only later events.
///
/// It serializes as an opaque string, which [`FromStr`] parses back.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct EventCursor {
	/// The next tick to report.
	tick: u64,
	/// The completed renderer frames already reported.
	frames: u64,
	/// The [`Configuration::changes_since`] revision already reported.
	configuration: u64,
	/// The [`Properties::changes_since`] revision already reported.
	entity: u64,
	/// The [`log_capture::logs_since`] revision already reported.
	log: u64,
}

impl fmt::Display for EventCursor {
	fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
		write!(
			f,
			"{}-{}-{}-{}-{}",
			self.tick, self.frames, self.configuration, self.entity, self.log
		)
	}
}

impl FromStr for EventCursor {
	type Err = ();

	fn from_str(cursor: &str) -> Result<Self, ()> {
		let mut parts = cursor.split('-').map(|part| part.parse::<u64>().map_err(|_| ()));
		let tick = parts.next().ok_or(())??;
		let frames = parts.next().ok_or(())??;
		let configuration = parts.next().ok_or(())??;
		let (entity, log) = match parts.next() {
			None => (0, 0),
			Some(entity) => {
				let entity = entity?;
				let log = parts.next().ok_or(())??;
				if parts.next().is_some() {
					return Err(());
				}
				(entity, log)
			}
		};
		Ok(Self {
			tick,
			frames,
			configuration,
			entity,
			log,
		})
	}
}

impl Serialize for EventCursor {
	fn serialize<S: Serializer>(&self, serializer: S) -> Result<S::Ok, S::Error> {
		serializer.collect_str(self)
	}
}

/// The `EventFilter` struct selects the optional events a client wants; `lagged` and `closing` are always sent.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct EventFilter {
	pub tick: bool,
	pub gpu: bool,
	pub configuration: bool,
	pub entity: bool,
	pub log: bool,
}

impl Default for EventFilter {
	fn default() -> Self {
		Self {
			tick: true,
			gpu: true,
			configuration: true,
			entity: false,
			log: false,
		}
	}
}

impl FromStr for EventFilter {
	type Err = ();

	/// Parses a comma-separated list of `tick`, `gpu`, `configuration`, `entity`, and `log`, rejecting any other name.
	fn from_str(names: &str) -> Result<Self, ()> {
		let mut filter = Self {
			tick: false,
			gpu: false,
			configuration: false,
			entity: false,
			log: false,
		};
		for name in names.split(',') {
			match name {
				"tick" => filter.tick = true,
				"gpu" => filter.gpu = true,
				"configuration" => filter.configuration = true,
				"entity" => filter.entity = true,
				"log" => filter.log = true,
				_ => return Err(()),
			}
		}
		Ok(filter)
	}
}

/// The `Event` enum is one change a client learns about, serialized as `{"event": <name>, "data": <data>}`.
#[derive(Serialize)]
#[serde(tag = "event", content = "data", rename_all = "kebab-case")]
pub enum Event {
	/// A tick ended.
	Tick(Sample),
	/// The frame an already reported tick submitted completed, so its row now has GPU times.
	Gpu(Sample),
	/// A configuration update was requested or its state changed.
	Configuration(ConfigurationEvent),
	/// Entities were spawned, updated, or deleted since the previous cursor.
	Entity {
		updated: Vec<InspectedEntity>,
		removed: Vec<u32>,
		lagged: bool,
	},
	/// A log record was emitted since the previous cursor.
	Log(CapturedLog),
	/// Ticks left the ring before the client read them.
	Lagged { first: u64, missed: u64 },
	/// The application is closing.
	Closing,
}

/// The `EventBatch` struct is one response: the events after the request's cursor and the cursor to pass next.
#[derive(Serialize)]
pub struct EventBatch {
	pub cursor: EventCursor,
	pub events: Vec<Event>,
}

/// The `EventWaitError` enum reports why a request for events was refused.
#[derive(Debug, PartialEq, Eq)]
pub enum EventWaitError {
	/// The maximum number of concurrent event waiters is already reached.
	Busy,
}

/// Returns the cursor at the current tick, entity revision, and log revision, before any new event, with the
/// configuration revision at zero so the first batch carries every retained configuration update.
fn start_cursor(metrics: &Metrics, properties: &Properties) -> EventCursor {
	let now = metrics.updates(u64::MAX, u64::MAX);
	EventCursor {
		tick: now.next_tick,
		frames: now.completed_frames,
		configuration: 0,
		entity: properties.revision(),
		log: log_capture::revision(),
	}
}

/// Materializes current [`InspectedEntity`] snapshots for `handles` (sorted by handle ID).
fn snapshot_handles(observer: &MessageObserver, properties: &Properties, handles: &[Handle]) -> Vec<InspectedEntity> {
	let mut entities: Vec<_> = handles
		.iter()
		.filter_map(|&handle| observer.entity(handle))
		.map(|entity| InspectedEntity {
			entity,
			properties: Vec::new(),
		})
		.collect();
	properties.read(&mut entities);
	entities
}

/// Appends the events after `cursor` to `events`, in the order the reference specifies, and returns the cursor
/// past them. Filtered events are skipped, but the cursor still moves past them.
#[expect(clippy::too_many_arguments)]
fn collect(
	metrics: &Metrics,
	configuration: &Configuration,
	properties: &Properties,
	observer: &MessageObserver,
	closed: bool,
	cursor: EventCursor,
	filter: EventFilter,
	events: &mut Vec<Event>,
) -> EventCursor {
	let ticks = metrics.updates(cursor.tick, cursor.frames);
	if let Some(first) = ticks.oldest.filter(|&oldest| oldest > cursor.tick) {
		events.push(Event::Lagged {
			first,
			missed: first - cursor.tick,
		});
	}
	if filter.gpu {
		events.extend(ticks.completed.into_iter().map(Event::Gpu));
	}
	if filter.tick {
		events.extend(ticks.ticks.into_iter().map(Event::Tick));
	}
	let (changes, revision) = configuration.changes_since(cursor.configuration);
	if filter.configuration {
		events.extend(changes.into_iter().map(Event::Configuration));
	}
	let entity_revision = if filter.entity {
		let entity_changes = properties.changes_since(cursor.entity);
		if entity_changes.lagged || !entity_changes.updated.is_empty() || !entity_changes.removed.is_empty() {
			let updated = snapshot_handles(observer, properties, &entity_changes.updated);
			let removed = entity_changes.removed.into_iter().map(Handle::id).collect();
			events.push(Event::Entity {
				updated,
				removed,
				lagged: entity_changes.lagged,
			});
		}
		entity_changes.next
	} else {
		cursor.entity
	};
	let log_revision = if filter.log {
		let (newest, logs) = log_capture::logs_since(cursor.log);
		events.extend(logs.into_iter().map(Event::Log));
		newest
	} else {
		cursor.log
	};
	if closed {
		events.push(Event::Closing);
	}
	EventCursor {
		tick: ticks.next_tick.max(cursor.tick),
		frames: ticks.completed_frames,
		configuration: revision,
		entity: entity_revision,
		log: log_revision,
	}
}

/// Returns the events after `after`, waiting up to `wait` for one, or at once with a start cursor when `after` is
/// `None`. Waiting takes one of [`MAX_EVENT_WAITERS`] slots.
pub(crate) fn wait_for_events(
	metrics: &Metrics,
	configuration: &Configuration,
	properties: &Properties,
	observer: &MessageObserver,
	signal: &EventSignal,
	after: Option<EventCursor>,
	filter: EventFilter,
	wait: std::time::Duration,
) -> Result<EventBatch, EventWaitError> {
	let mut events = Vec::new();
	let Some(mut cursor) = after else {
		let cursor = collect(
			metrics,
			configuration,
			properties,
			observer,
			signal.is_closed(),
			start_cursor(metrics, properties),
			filter,
			&mut events,
		);
		return Ok(EventBatch { cursor, events });
	};
	let deadline = Instant::now() + wait.min(MAX_EVENT_WAIT);
	let mut slot = None;
	loop {
		// Read the generation before the stores, so a notification raised while collecting ends the next wait.
		let generation = signal.generation();
		cursor = collect(
			metrics,
			configuration,
			properties,
			observer,
			signal.is_closed(),
			cursor,
			filter,
			&mut events,
		);
		if !events.is_empty() || Instant::now() >= deadline {
			return Ok(EventBatch { cursor, events });
		}
		if slot.is_none() {
			slot = Some(signal.try_slot().ok_or(EventWaitError::Busy)?);
		}
		signal.wait(generation, deadline);
	}
}
