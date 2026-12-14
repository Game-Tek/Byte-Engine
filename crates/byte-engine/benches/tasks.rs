//! Run with `cargo bench -p byte-engine --bench tasks`.

#![expect(
	clippy::disallowed_types,
	reason = "Not given one owner yet; see \"Give the remaining shared state one owner\" in todo.md"
)]

use byte_engine::{
	MediaTime,
	core::{
		messaging::channel::Channel as _,
		messaging::message_bus::MessageScope,
	},
	gameplay::Runtime,
	simulation::time::Time,
};
use divan::{Bencher, counter::ItemsCount};

/// One task per entity, the scale the runtime is meant for.
const TASK_COUNT: usize = 4096;

fn main() {
	divan::main();
}

/// Starts a tick the way an application does, with a fixed 16 ms step.
fn advance<C: 'static>(runtime: &mut Runtime<C>) {
	runtime.advance(Time::new(MediaTime::ZERO, MediaTime::from_millis(16)));
}

/// Measures one tick of tasks that each wait for the next tick and add its delta to a total.
#[divan::bench(sample_count = 20, sample_size = 8)]
fn tick_waits(bencher: Bencher) {
	let world = MessageScope::standalone("tasks");
	// The runtime owns the total, which every task adds its delta to.
	let mut runtime = Runtime::new(&world, MediaTime::ZERO);
	let game = runtime.game_loop();
	for _ in 0..TASK_COUNT {
		runtime.spawn(move |tasks| async move {
			loop {
				let delta = game.tick().await;
				tasks.with(|total| *total += delta).await;
			}
		});
	}
	runtime.poll();

	bencher.counter(ItemsCount::new(TASK_COUNT)).bench_local(|| {
		advance(&mut runtime);
		runtime.poll();
	});
	divan::black_box(*runtime.context());
}

/// Measures one tick in which the host sends one message on a channel every task awaits through its own listener.
///
/// Every send wakes every waiting listener, so this is the fan-out cost of one broadcast.
#[divan::bench(sample_count = 20, sample_size = 8)]
fn listener_waits(bencher: Bencher) {
	let world = MessageScope::standalone("tasks");
	// The runtime owns the total, which every task adds the received value to.
	let mut runtime = Runtime::new(&world, 0u64);
	let channel = byte_engine::core::standalone::channel::<u64>();
	for _ in 0..TASK_COUNT {
		let mut messages = channel.listener();
		runtime.spawn(|tasks| async move {
			loop {
				let value = messages.recv().await;
				tasks.with(|total| *total += value).await;
			}
		});
	}
	runtime.poll();

	bencher.counter(ItemsCount::new(TASK_COUNT)).bench_local(|| {
		advance(&mut runtime);
		channel.send(1);
		runtime.poll();
	});
	assert!(*runtime.context() > 0, "The tasks must receive the message the host sends");
}
