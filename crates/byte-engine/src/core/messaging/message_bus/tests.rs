use std::{
	panic::{AssertUnwindSafe, catch_unwind},
	sync::Barrier,
	sync::atomic::{AtomicUsize, Ordering},
	time::{Duration, Instant},
};

use super::{CHUNK_BYTES, MAX_CAPACITY, MessageBus, MessageBusConfig, MessageBusConfigError, MessageRouteError};
use crate::core::{
	messaging::channel::{Channel as _, DefaultChannel},
	messaging::listener::Listener as _,
};

/// Creates a bus without ticks whose pool holds exactly `chunks` chunks.
fn test_bus(chunks: usize) -> MessageBus {
	MessageBus::new(MessageBusConfig {
		capacity: chunks * CHUNK_BYTES,
		ticks: false,
		observed: true,
	})
	.expect("valid test bus")
}

/// Creates a ticking bus whose pool holds exactly `chunks` chunks.
fn ticking_bus(chunks: usize) -> MessageBus {
	MessageBus::new(MessageBusConfig::new(chunks * CHUNK_BYTES)).expect("valid test bus")
}

#[test]
fn messages_sent_at_once_arrive_in_order_across_chunks() {
	let channel: DefaultChannel<u64> = test_bus(8).root_scope("test").channel();
	let mut listener = channel.listener();
	// One message was sent before, so the run starts inside a chunk and ends in the third one after it.
	let count = 2 * u64_slots_per_chunk() + 5;

	channel.send(u64::MAX);
	channel.send_many((0..count).map(|message| message as u64));
	channel.send_many(std::iter::empty());

	assert_eq!(listener.read(), Some(u64::MAX));
	assert!((0..count).all(|message| listener.read() == Some(message as u64)));
	assert_eq!(listener.read(), None);
}

#[test]
fn runs_of_messages_from_several_threads_each_stay_in_order() {
	let channel: DefaultChannel<(u8, u32)> = test_bus(8).root_scope("test").channel();
	let mut listener = channel.listener();

	std::thread::scope(|scope| {
		for thread in 0..4u8 {
			let channel = &channel;
			scope.spawn(move || channel.send_many((0..3_000u32).map(move |message| (thread, message))));
		}
	});

	// The runs of different threads come one after the other or mixed, but each thread's messages keep their order.
	let mut next = [0u32; 4];
	while let Some((thread, message)) = listener.read() {
		assert_eq!(message, next[thread as usize]);
		next[thread as usize] += 1;
	}
	assert_eq!(next, [3_000; 4]);
}

/// Returns how many `u64` messages one chunk holds: each slot is an 8-byte stamp plus the value.
fn u64_slots_per_chunk() -> usize {
	CHUNK_BYTES / 16
}

/// Publishes one producer's tagged sequence after every producer is ready.
fn publish_tagged_sequence(channel: DefaultChannel<(usize, usize)>, start: &Barrier, producer: usize, message_count: usize) {
	start.wait();
	for sequence in 0..message_count {
		channel.send((producer, sequence));
	}
}

#[test]
fn chunks_return_to_the_pool_once_every_listener_passes_them() {
	let bus = test_bus(2);
	let channel = bus.new_scope("application").channel::<u64>();
	let mut listener = channel.listener();
	let slots = u64_slots_per_chunk() as u64;

	for round in 0..10 {
		for value in 0..slots {
			channel.send(round * slots + value);
		}
		assert_eq!(listener.to_vec(), (round * slots..(round + 1) * slots).collect::<Vec<_>>());
	}

	assert_eq!(bus.pool().waits, 0);
	assert!(bus.topics()[0].chunks <= 2);
}

#[test]
fn a_route_nobody_reads_pins_only_its_own_chunks() {
	let bus = test_bus(4);
	let messages = bus.new_scope("application");
	let pinned = messages.channel::<u64>();
	let flowing = messages.channel::<i64>();
	let _unread = pinned.listener();
	let mut reader = flowing.listener();
	let slots = u64_slots_per_chunk() as u64;

	// The unread route fills two chunks and keeps both.
	for value in 0..2 * slots - 1 {
		pinned.send(value);
	}
	// The flowing route cycles far more than the two remaining chunks.
	for value in 0..6 * slots as i64 {
		flowing.send(value);
		assert_eq!(reader.read(), Some(value));
	}

	assert_eq!(bus.pool().waits, 0);
}

#[test]
fn a_publisher_waits_for_the_slowest_listener_instead_of_dropping() {
	let bus = test_bus(2);
	let channel = bus.new_scope("application").channel::<u64>();
	let mut listener = channel.listener();
	let slots = u64_slots_per_chunk() as u64;
	// Two chunks hold two chunks of messages; the next one needs a third chunk.
	for value in 0..2 * slots {
		channel.send(value);
	}

	let blocked = std::thread::spawn(move || channel.send(2 * slots));
	let deadline = Instant::now() + Duration::from_secs(5);
	while bus.pool().waits == 0 {
		assert!(Instant::now() < deadline, "the publisher did not wait for a chunk");
		std::thread::yield_now();
	}
	assert!(!blocked.is_finished());

	// Reading the first chunk and stepping into the second returns the first one.
	for value in 0..2 * slots {
		assert_eq!(listener.read(), Some(value));
	}
	blocked.join().expect("the publisher completes once a chunk is free");
	assert_eq!(listener.read(), Some(2 * slots));
	assert_eq!(listener.read(), None);
}

#[test]
fn equal_message_types_in_independent_scopes_do_not_cross_routes() {
	let bus = test_bus(4);
	let left = bus.new_scope("left").channel::<u64>();
	let right = bus.new_scope("right").channel::<u64>();
	let mut left_listener = left.listener();
	let mut right_listener = right.listener();

	left.send(11);
	assert_eq!(left_listener.read(), Some(11));
	assert_eq!(right_listener.read(), None);

	right.send(29);
	assert_eq!(right_listener.read(), Some(29));
	assert_eq!(left_listener.read(), None);
	assert_eq!(bus.topics().len(), 2);
}

#[test]
fn a_late_listener_replays_its_tick_across_every_chunk_only_on_a_ticking_bus() {
	let bus = ticking_bus(8);
	let channel = bus.new_scope("application").channel::<u64>();
	let count = 3 * u64_slots_per_chunk() as u64 + 1;
	for value in 0..count {
		channel.send(value);
	}

	let mut same_tick = channel.listener();
	assert_eq!(same_tick.to_vec(), (0..count).collect::<Vec<_>>());

	bus.begin_tick();
	let mut next_tick = channel.listener();
	assert_eq!(next_tick.read(), None);
	channel.send(count);
	assert_eq!(same_tick.to_vec(), [count]);
	assert_eq!(next_tick.to_vec(), [count]);

	// Without ticks, a listener sees only what's sent after it.
	let tickless = test_bus(2).new_scope("application").channel::<u64>();
	tickless.send(1);
	let mut late = tickless.listener();
	tickless.send(2);
	assert_eq!(late.to_vec(), [2]);
}

#[test]
fn passive_observation_collapses_publications_without_applying_backpressure() {
	let bus = test_bus(2);
	let observer = bus.observe().expect("attach observer");
	let channel = bus.new_scope("application").channel::<u64>();
	let mut listener = channel.listener();

	channel.send(3);
	channel.send(5);

	assert_eq!(listener.to_vec(), [3, 5]);
	let batch = observer.drain_messages(&bus.topics());
	assert_eq!(batch.messages().len(), 1);
	assert_eq!(batch.messages()[0].first_sequence(), 0);
	assert_eq!(batch.messages()[0].count(), 2);
	assert!(observer.drain_messages(&bus.topics()).messages().is_empty());
}

#[repr(align(8192))]
#[derive(Clone, Copy)]
/// The `Overaligned` struct exercises route alignment validation.
struct Overaligned;

#[test]
fn lazy_routes_report_payload_limits() {
	let bus = test_bus(2);
	let messages = bus.new_scope("application");

	match messages.try_channel::<[u8; CHUNK_BYTES]>() {
		Err(MessageRouteError::MessageTooLarge {
			message_bytes,
			chunk_bytes,
			..
		}) => assert_eq!((message_bytes, chunk_bytes), (CHUNK_BYTES, CHUNK_BYTES)),
		Err(error) => panic!("expected oversized payload error, got {error}"),
		Ok(_) => panic!("an oversized payload acquired a route"),
	}

	match messages.try_channel::<Overaligned>() {
		Err(MessageRouteError::MessageOveraligned {
			required_alignment,
			chunk_alignment,
			..
		}) => assert_eq!((required_alignment, chunk_alignment), (8192, 4096)),
		Err(error) => panic!("expected over-aligned payload error, got {error}"),
		Ok(_) => panic!("an over-aligned payload acquired a route"),
	}
}

#[test]
fn snapshots_report_the_slowest_listener_and_where_it_was_created() {
	let bus = test_bus(2);
	let channel = bus.new_scope("application").channel::<u64>();
	let mut reading = channel.listener();
	let _stalled = channel.listener();
	let created_line = line!() - 1;

	for value in 0..5 {
		channel.send(value);
	}
	assert_eq!(reading.to_vec(), [0, 1, 2, 3, 4]);

	let snapshot = &bus.topics()[0];
	assert_eq!(snapshot.active_listeners, 2);
	assert_eq!(snapshot.published, 5);
	let slowest = snapshot.slowest_listener.expect("two listeners are registered");
	assert_eq!(slowest.behind, 5);
	assert_eq!(slowest.created_at.line(), created_line);
	assert_eq!(slowest.created_at.file(), file!());
}

/// Leaks one counter so `'static` messages can report back to the test without shared ownership.
fn counter() -> &'static AtomicUsize {
	Box::leak(Box::new(AtomicUsize::new(0)))
}

#[derive(Clone)]
/// The `DropTracked` struct counts destruction of retained values.
struct DropTracked {
	drops: &'static AtomicUsize,
}

impl Drop for DropTracked {
	fn drop(&mut self) {
		self.drops.fetch_add(1, Ordering::Relaxed);
	}
}

#[test]
fn unread_values_drop_when_the_last_listener_leaves() {
	let drops = counter();
	let bus = test_bus(2);
	let messages = bus.new_scope("application");
	let channel = messages.channel::<DropTracked>();
	let first = channel.listener();
	let second = channel.listener();

	for _ in 0..2 {
		channel.send(DropTracked { drops });
	}

	drop(first);
	assert_eq!(drops.load(Ordering::Relaxed), 0, "the second listener still owes both reads");
	drop(second);
	assert_eq!(drops.load(Ordering::Relaxed), 2);

	drop(channel);
	drop(messages);
	drop(bus);
	assert_eq!(drops.load(Ordering::Relaxed), 2);
}

#[test]
fn dropping_a_listener_parked_at_the_end_of_a_full_chunk_releases_the_chunk() {
	let drops = counter();
	let bus = test_bus(4);
	let channel = bus.new_scope("application").channel::<DropTracked>();
	let mut parked = channel.listener();
	let mut published = 0;
	while bus.topics()[0].chunks < 2 {
		channel.send(DropTracked { drops });
		published += 1;
	}
	// Read the whole first chunk, which leaves the one message in the second chunk unread.
	for _ in 0..published - 1 {
		parked.read().expect("delivery");
	}
	assert_eq!(drops.load(Ordering::Relaxed), published - 1);

	drop(parked);

	assert_eq!(drops.load(Ordering::Relaxed), published, "the unread message is released");
	assert_eq!(bus.topics()[0].chunks, 1, "the first chunk returned to the pool");
}

#[test]
fn same_tick_replay_keeps_exact_ownership_of_retained_values() {
	let drops = counter();
	let bus = ticking_bus(2);
	let channel = bus.new_scope("application").channel::<DropTracked>();
	let mut early = channel.listener();
	channel.send(DropTracked { drops });
	channel.send(DropTracked { drops });
	let mut late = channel.listener();

	let early_values = early.to_vec();
	let late_values = late.to_vec();
	assert_eq!((early_values.len(), late_values.len()), (2, 2));
	drop((early_values, late_values));
	assert_eq!(drops.load(Ordering::Relaxed), 4, "each listener dropped its own clones");

	bus.begin_tick();
	assert_eq!(
		drops.load(Ordering::Relaxed),
		6,
		"the sweep destroys both originals exactly once"
	);
	drop(late);
	drop(early);
	drop(channel);
	drop(bus);
	assert_eq!(drops.load(Ordering::Relaxed), 6);
}

/// The `CloneTracked` struct reports whether delivery cloned or moved its retained value.
struct CloneTracked {
	value: u32,
	clones: &'static AtomicUsize,
	drops: &'static AtomicUsize,
}

impl Clone for CloneTracked {
	fn clone(&self) -> Self {
		self.clones.fetch_add(1, Ordering::Relaxed);
		Self {
			value: self.value,
			clones: self.clones,
			drops: self.drops,
		}
	}
}

impl Drop for CloneTracked {
	fn drop(&mut self) {
		self.drops.fetch_add(1, Ordering::Relaxed);
	}
}

#[test]
fn multiple_listeners_clone_then_move_one_retained_message() {
	let clones = counter();
	let drops = counter();
	let bus = test_bus(2);
	let channel = bus.new_scope("application").channel::<CloneTracked>();
	let mut first = channel.listener();
	let mut second = channel.listener();
	channel.send(CloneTracked {
		value: 73,
		clones,
		drops,
	});

	let first_value = first.read().expect("first delivery");
	let second_value = second.read().expect("second delivery");
	assert_eq!((first_value.value, second_value.value), (73, 73));
	assert_eq!(clones.load(Ordering::Relaxed), 1);
	drop((first_value, second_value));
	assert_eq!(drops.load(Ordering::Relaxed), 2);
}

/// The `PanicClone` struct exercises unwind cleanup for a reserved clone reader.
struct PanicClone {
	value: u32,
	clone_attempts: &'static AtomicUsize,
	drops: &'static AtomicUsize,
}

impl Clone for PanicClone {
	fn clone(&self) -> Self {
		self.clone_attempts.fetch_add(1, Ordering::Relaxed);
		panic!("intentional clone failure")
	}
}

impl Drop for PanicClone {
	fn drop(&mut self) {
		self.drops.fetch_add(1, Ordering::Relaxed);
	}
}

#[test]
fn a_panicking_clone_advances_its_cursor_and_releases_its_read() {
	let clone_attempts = counter();
	let drops = counter();
	let bus = test_bus(2);
	let channel = bus.new_scope("application").channel::<PanicClone>();
	let mut panicking = channel.listener();
	let mut last = channel.listener();
	let make_message = |value| PanicClone {
		value,
		clone_attempts,
		drops,
	};
	channel.send(make_message(1));

	let failure = catch_unwind(AssertUnwindSafe(|| panicking.read()));
	assert!(failure.is_err());
	assert_eq!(clone_attempts.load(Ordering::Relaxed), 1);
	let retained = last.read().expect("last listener moves the retained original");
	assert_eq!(retained.value, 1);
	drop(retained);
	assert_eq!(drops.load(Ordering::Relaxed), 1);

	channel.send(make_message(2));
	assert!(catch_unwind(AssertUnwindSafe(|| panicking.read())).is_err());
	assert_eq!(
		clone_attempts.load(Ordering::Relaxed),
		2,
		"the panicking listener skipped message 1"
	);
	drop(panicking);
	drop(last);
	assert_eq!(drops.load(Ordering::Relaxed), 2);
}

#[test]
fn concurrent_producers_preserve_the_complete_broadcast_order() {
	const PRODUCERS: usize = 4;
	const MESSAGES_PER_PRODUCER: usize = 10_000;
	const TOTAL_MESSAGES: usize = PRODUCERS * MESSAGES_PER_PRODUCER;

	let bus = test_bus(64);
	let channel = bus.new_scope("application").channel::<(usize, usize)>();
	let mut first_listener = channel.listener();
	let mut second_listener = channel.listener();
	let start = Barrier::new(PRODUCERS);

	std::thread::scope(|threads| {
		for producer in 0..PRODUCERS {
			let channel = channel.clone();
			let start = &start;
			threads.spawn(move || publish_tagged_sequence(channel, start, producer, MESSAGES_PER_PRODUCER));
		}
	});

	let first = first_listener.to_vec();
	let second = second_listener.to_vec();
	assert_eq!(first.len(), TOTAL_MESSAGES);
	assert_eq!(first, second, "each listener must observe the same global order");

	let mut complete_set = first.clone();
	complete_set.sort_unstable();
	let expected = (0..PRODUCERS)
		.flat_map(|producer| (0..MESSAGES_PER_PRODUCER).map(move |sequence| (producer, sequence)))
		.collect::<Vec<_>>();
	assert_eq!(complete_set, expected);

	for producer in 0..PRODUCERS {
		let observed = first
			.iter()
			.filter_map(|&(source, sequence)| (source == producer).then_some(sequence))
			.collect::<Vec<_>>();
		assert_eq!(observed, (0..MESSAGES_PER_PRODUCER).collect::<Vec<_>>());
	}
}

#[test]
fn concurrent_producers_and_a_draining_consumer_recycle_a_small_pool() {
	const PRODUCERS: usize = 4;
	const MESSAGES_PER_PRODUCER: usize = 20_000;

	let bus = test_bus(3);
	let channel = bus.new_scope("application").channel::<(usize, usize)>();
	let mut listener = channel.listener();
	let start = Barrier::new(PRODUCERS + 1);

	std::thread::scope(|threads| {
		for producer in 0..PRODUCERS {
			let channel = channel.clone();
			let start = &start;
			threads.spawn(move || publish_tagged_sequence(channel, start, producer, MESSAGES_PER_PRODUCER));
		}
		start.wait();
		let mut next_expected = [0; PRODUCERS];
		let mut received = 0;
		while received < PRODUCERS * MESSAGES_PER_PRODUCER {
			let Some((producer, sequence)) = listener.read() else {
				std::thread::yield_now();
				continue;
			};
			assert_eq!(sequence, next_expected[producer]);
			next_expected[producer] += 1;
			received += 1;
		}
	});

	assert_eq!(listener.read(), None);
}

#[test]
fn config_rejects_capacities_below_minimum_or_above_maximum() {
	assert!(matches!(
		MessageBus::new(MessageBusConfig::new(0)),
		Err(MessageBusConfigError::CapacityTooSmall { .. })
	));
	assert!(matches!(
		MessageBus::new(MessageBusConfig::new(CHUNK_BYTES)),
		Err(MessageBusConfigError::CapacityTooSmall { .. })
	));
	assert!(matches!(
		MessageBus::new(MessageBusConfig::new(usize::MAX)),
		Err(MessageBusConfigError::CapacityTooLarge { .. })
	));
	let over_limit = MAX_CAPACITY.saturating_add(CHUNK_BYTES);
	let error = MessageBus::new(MessageBusConfig::new(over_limit))
		.err()
		.expect("oversized capacity must fail validation");
	assert!(matches!(error, MessageBusConfigError::CapacityTooLarge { .. }));
	assert!(error.to_string().contains("messages.capacity"));
}
