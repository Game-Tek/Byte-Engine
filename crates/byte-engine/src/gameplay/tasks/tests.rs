#![expect(
	clippy::disallowed_types,
	reason = "Not given one owner yet; see \"Give the remaining shared state one owner\" in todo.md"
)]
use std::{
	future::ready,
	sync::{
		Arc,
		atomic::{AtomicBool, Ordering::Relaxed},
	},
};

use utils::r#async::{FutureExt as _, select_biased};

use super::*;
use crate::{
	core::{messaging::channel::Channel as _, standalone::channel},
};

#[derive(Default)]
struct Log(Vec<String>);

struct Guard(Arc<AtomicBool>);
impl Drop for Guard {
	fn drop(&mut self) {
		self.0.store(true, Relaxed);
	}
}

struct Rig {
	world: MessageScope,
	runtime: Runtime<Log>,
	game: Loop<Log>,
}

impl Rig {
	fn new() -> Self {
		let world = MessageScope::standalone("tasks");
		let runtime = Runtime::new(&world, Log::default());
		let game = runtime.game_loop();
		Self { world, runtime, game }
	}

	fn start<F: Future<Output = ()> + 'static>(f: impl FnOnce(Tasks<Log>, Loop<Log>) -> F) -> Self {
		let mut rig = Self::new();
		rig.spawn_g(f);
		rig.poll();
		rig
	}

	fn spawn_g<F: Future<Output = ()> + 'static>(&mut self, f: impl FnOnce(Tasks<Log>, Loop<Log>) -> F) {
		let game = self.game;
		self.runtime.spawn(move |tasks| f(tasks, game));
	}

	fn poll(&mut self) { self.runtime.poll(); }
	fn advance(&mut self, ms: i64) { self.runtime.advance(Time::new(MediaTime::ZERO, ms_t(ms))); }
	fn step(&mut self, ms: i64) { self.advance(ms); self.poll(); }
	fn steps(&mut self, steps: &[i64]) { for &ms in steps { self.step(ms); } }
	fn log(&self) -> &[String] { &self.runtime.context().0 }

	fn activate(&mut self, next: Loop<Log>) {
		self.runtime.spawn(move |tasks| async move {
			let prev = tasks.activate(next).await;
			note(&tasks, format!("replaced {prev:?}")).await;
		});
		self.poll();
	}
}

fn ms_t(ms: i64) -> MediaTime { MediaTime::from_millis(ms) }
fn millis(t: MediaTime) -> i64 { t.as_ticks() / (MediaTime::TICKS_PER_SECOND / 1000) }
fn note(tasks: &Tasks<Log>, line: impl Into<String>) -> impl Future<Output = ()> {
	let line = line.into();
	tasks.with(move |log: &mut Log| log.0.push(line))
}

#[test]
fn tasks_share_time_and_borrow_the_owned_context() {
	let mut rig = Rig::new();
	for _ in 0..2 {
		rig.spawn_g(|tasks, game| async move {
			note(&tasks, game.tick().await.as_seconds_f64().to_string()).await;
		});
	}
	rig.poll();
	rig.step(20);
	rig.poll();
	assert_eq!(rig.log(), ["0.02", "0.02"]);
	assert_eq!(rig.runtime.now(rig.game), ms_t(20));
}

#[test]
fn and_finishes_each_activity_before_the_next_borrows_shared_state() {
	let mut rig = Rig::start(|tasks, game| async move {
		let mut order = Vec::new();
		and! {
			async { note(&tasks, "waiting").await; game.tick().await; order.push("walk"); };
			async { order.push("follow"); };
			async { order.push("shoot"); note(&tasks, order.join(", ")).await; };
		}
	});
	assert_eq!(rig.log(), ["waiting"]);
	rig.step(10);
	assert_eq!(rig.log(), ["waiting", "walk, follow, shoot"]);
}

#[test]
fn and_checks_events_without_stalling_or_repeating_a_consumed_event() {
	let events = channel::<()>();
	let mut shooting = events.listener();
	let mut rig = Rig::start(|tasks, game| async move {
		for _ in 0..3 {
			game.tick().await;
			and! {
				note(&tasks, "follow");
				when shooting.recv() => { note(&tasks, "shoot"); }
				note(&tasks, "finished");
			}
		}
	});
	rig.step(10);
	assert_eq!(rig.log(), ["follow", "finished"]);
	events.send(());
	rig.steps(&[10, 10]);
	assert_eq!(rig.log(), ["follow", "finished", "follow", "shoot", "finished", "follow", "finished"]);
}

#[test]
fn and_guards_keep_task_context_and_await_selected_activities_in_order() {
	let mut rig = Rig::start(|tasks, game| async move {
		let mut order = Vec::new();
		and! {
			when note(&tasks, "guard") => {
				async { order.push("shoot"); game.tick().await; };
				async { order.push("shot finished"); };
			}
			async { order.push("next activity"); };
			note(&tasks, order.join(", "));
		}
	});
	assert_eq!(rig.log(), ["guard"]);
	rig.step(10);
	assert_eq!(rig.log(), ["guard", "shoot, shot finished, next activity"]);
}

#[test]
fn always_runs_initially_and_between_branches_with_the_same_mutable_state() {
	let mut rig = Rig::start(|tasks, game| async move {
		let mut value = 0;
		perform! {
			each _ = ready(()) => {
				assert_eq!(value % 2, 1);
				value += 1;
				note(&tasks, format!("branch {value}")).await;
				if value == 4 { break; }
			}
			always {
				value += 1;
				note(&tasks, format!("always {value}")).await;
				game.tick().await;
			}
		}
		note(&tasks, "finished").await;
	});
	assert_eq!(rig.log(), ["always 1"]);
	rig.step(10);
	assert_eq!(rig.log(), ["always 1", "branch 2", "always 3"]);
	rig.step(10);
	assert_eq!(rig.log(), ["always 1", "branch 2", "always 3", "branch 4", "finished"]);
}

#[test]
fn always_runs_after_a_suspended_branch_finishes_and_preserves_raw_select_syntax() {
	let mut rig = Rig::start(|tasks, game| async move {
		let mut finished = false;
		perform! {
			always { note(&tasks, "always").await; }
			_ = ready(()).fuse() => {
				if finished { break; }
				note(&tasks, "waiting").await;
				game.tick().await;
				finished = true;
				note(&tasks, "branch finished").await;
			}
		}
	});
	rig.poll();
	assert_eq!(rig.log(), ["always", "waiting"]);
	rig.step(10);
	assert_eq!(rig.log(), ["always", "waiting", "branch finished", "always"]);
}

#[test]
fn perform_handles_repeated_updates_and_prioritizes_the_first_ready_wait() {
	let stop = channel::<()>();
	let mut stopped = stop.listener();
	let mut rig = Rig::start(|tasks, game| async move {
		perform! {
			when stopped.recv() => { break; }
			each delta = game.tick() => {
				assert_eq!(delta, ms_t(10));
				note(&tasks, "tick").await;
			}
		}
		note(&tasks, "stopped").await;
	});
	rig.steps(&[10, 10]);
	stop.send(());
	rig.step(10);
	assert_eq!(rig.log(), ["tick", "tick", "stopped"]);
}

#[test]
fn perform_checks_ready_events_in_written_order() {
	let rig = Rig::start(|tasks, _| async move {
		perform! {
			each _ = ready(()) => { break; }
			when ready(()) => { note(&tasks, "started").await; }
		}
		note(&tasks, "stopped").await;
	});
	assert_eq!(rig.log(), ["stopped"]);
}

#[test]
fn perform_finishes_selected_actions_before_handling_another_event() {
	let stop = channel::<()>();
	let mut stopped = stop.listener();
	let dropped = Arc::new(AtomicBool::new(false));
	let observed = Arc::clone(&dropped);
	let mut rig = Rig::start(|tasks, game| async move {
		perform! {
			when stopped.recv() => { break; }
			each _ = ready(()) => {
				let _guard = Guard(Arc::clone(&observed));
				note(&tasks, "started").await;
				game.sleep(ms_t(100)).await;
				note(&tasks, "finished").await;
			}
		}
		note(&tasks, "stopped").await;
	});
	assert!(!dropped.load(Relaxed));
	stop.send(());
	rig.poll();
	assert!(!dropped.load(Relaxed));
	rig.step(100);
	assert!(dropped.load(Relaxed));
	assert_eq!(rig.log(), ["started", "finished", "stopped"]);
}

#[test]
fn a_nested_performance_replaces_outer_updates_until_it_ends() {
	let events = channel::<()>();
	let mut changed = events.listener();
	let mut rig = Rig::start(|tasks, game| async move {
		perform! {
			when changed.recv() => {
				note(&tasks, "paused").await;
				perform! {
					when changed.recv() => { break; }
					each _ = game.tick() => { note(&tasks, "inner").await; }
				}
				note(&tasks, "resumed").await;
			}
			each _ = game.tick() => { note(&tasks, "outer").await; }
		}
	});
	rig.step(10);
	events.send(());
	rig.poll();
	rig.step(10);
	events.send(());
	rig.poll();
	rig.step(10);
	assert_eq!(rig.log(), ["outer", "paused", "inner", "resumed", "outer"]);
}

#[test]
fn tick_resolves_with_the_time_since_the_wait_began() {
	let mut rig = Rig::start(|tasks, game| async move {
		loop {
			note(&tasks, millis(game.tick().await).to_string()).await;
		}
	});
	rig.step(10);
	rig.advance(20);
	rig.step(30);
	assert_eq!(rig.log(), ["10", "50"]);
}

#[test]
fn perform_repeats_in_branch_order_and_returns_a_break_value() {
	let rig = Rig::start(|tasks, _| async move {
		let mut iterations = 0;
		let result = perform! {
			value = ready(3).fuse() => { iterations += value; if iterations == 6 { break iterations; } },
			_ = ready(()).fuse() => panic!("first ready branch must win"),
		};
		note(&tasks, result.to_string()).await;
	});
	assert_eq!(rig.log(), ["6"]);
}

#[test]
fn a_tick_wait_dropped_mid_poll_hands_its_ticks_to_the_next_one() {
	let switch = channel::<()>();
	let mut switched = switch.listener();
	let mut rig = Rig::start(|tasks, game| async move {
		select_biased! {
			_ = switched.recv() => {}
			_ = async { loop { game.tick().await; } }.fuse() => {}
		}
		note(&tasks, format!("switched after {}", millis(game.tick().await))).await;
	});
	rig.advance(16);
	switch.send(());
	rig.poll();
	assert_eq!(rig.log(), ["switched after 16"]);
}

#[test]
fn a_task_selecting_over_messages_and_ticks_counts_every_tick() {
	let ch = channel::<u32>();
	let mut messages = ch.listener();
	let mut rig = Rig::start(|tasks, game| async move {
		loop {
			select_biased! {
				msg = messages.recv() => note(&tasks, format!("message {msg}")).await,
				delta = game.tick() => note(&tasks, format!("tick {}", millis(delta))).await,
			}
		}
	});
	rig.advance(10);
	ch.send(1);
	rig.poll();
	assert_eq!(rig.log(), ["message 1", "tick 10"]);
}

#[test]
fn sleep_waits_for_simulation_time() {
	let mut rig = Rig::start(|tasks, game| async move {
		game.sleep(ms_t(25)).await;
		note(&tasks, format!("woke at {}", millis(game.now().await))).await;
	});
	rig.steps(&[10, 0, 10]);
	assert!(rig.log().is_empty());
	rig.step(10);
	assert_eq!(rig.log(), ["woke at 30"]);
}

#[test]
fn a_task_awaiting_a_listener_reads_every_message_sent_on_its_channel() {
	let ch = channel::<u32>();
	let mut messages = ch.listener();
	ch.send(1);
	let mut rig = Rig::start(|tasks, _| async move {
		loop {
			note(&tasks, messages.recv().await.to_string()).await;
		}
	});
	ch.send(2);
	ch.send(3);
	rig.poll();
	assert_eq!(rig.log(), ["1", "2", "3"]);
}

#[test]
fn a_listener_dropped_from_a_select_keeps_its_messages() {
	let (first, second) = (channel::<u32>(), channel::<u32>());
	let (mut firsts, mut seconds) = (first.listener(), second.listener());
	let mut rig = Rig::start(|tasks, _| async move {
		select_biased! {
			_ = firsts.recv() => {}
			_ = seconds.recv() => {}
		}
		note(&tasks, seconds.recv().await.to_string()).await;
	});
	first.send(1);
	rig.poll();
	second.send(2);
	rig.poll();
	assert_eq!(rig.log(), ["2"]);
}

#[test]
fn a_message_or_a_foreign_future_completed_on_another_thread_wakes_the_awaiting_task() {
	let ch = channel::<u32>();
	let mut messages = ch.listener();
	let (sender, receiver) = utils::r#async::oneshot::channel::<u32>();
	let mut rig = Rig::start(|tasks, _| async move {
		note(&tasks, messages.recv().await.to_string()).await;
		note(&tasks, receiver.await.unwrap().to_string()).await;
	});
	std::thread::spawn(move || ch.send(7)).join().unwrap();
	rig.poll();
	std::thread::spawn(move || sender.send(8).unwrap()).join().unwrap();
	rig.poll();
	assert_eq!(rig.log(), ["7", "8"]);
}

#[test]
fn deleting_an_entity_ends_the_tasks_spawned_on_it() {
	let mut rig = Rig::new();
	let game = rig.game;
	let owner = Handle::new();
	let dropped = Arc::new(AtomicBool::new(false));
	let guard = Guard(Arc::clone(&dropped));
	rig.runtime.spawn_on(owner, |tasks| async move {
		let _guard = guard;
		loop {
			game.tick().await;
			note(&tasks, "tick").await;
		}
	});
	rig.poll();
	rig.step(10);
	rig.world.channel::<DeleteMessage>().send(DeleteMessage::new(owner));
	rig.step(10);
	assert_eq!(rig.log(), ["tick"]);
	assert!(dropped.load(Relaxed));
}

#[test]
fn tasks_spawned_by_a_task_run_in_the_same_poll() {
	let rig = Rig::start(|tasks, _| async move {
		tasks.spawn(async move { note(&tasks, "child").await }).await;
		note(&tasks, "parent").await;
	});
	assert_eq!(rig.log(), ["parent", "child"]);
}

#[test]
fn dropping_the_runtime_drops_tasks_it_never_polled() {
	let mut rig = Rig::new();
	let dropped = Arc::new(AtomicBool::new(false));
	let guard = Guard(Arc::clone(&dropped));
	rig.spawn_g(|_, game| async move { let _guard = guard; game.tick().await; });
	drop(rig);
	assert!(dropped.load(Relaxed));
}

fn fires(period: i64, phase: i64, new_period: Option<i64>, steps: &[i64]) -> Vec<String> {
	let mut rig = Rig::start(move |tasks, game| async move {
		let mut interval = game.every(ms_t(period)).await.phase(ms_t(phase));
		loop {
			let since = interval.next().await;
			note(&tasks, format!("{}+{}", millis(game.now().await), millis(since))).await;
			if let Some(next) = new_period {
				interval.set_period(ms_t(next));
			}
		}
	});
	rig.steps(steps);
	std::mem::take(&mut rig.runtime.context_mut().0)
}

#[test]
fn an_interval_fires_once_per_advance_that_passes_a_deadline() {
	let cases: [(i64, i64, Option<i64>, &[i64], &[&str]); 6] = [
		(100, 0, None, &[30; 10], &["120+120", "210+90", "300+90"]),
		(100, 0, None, &[350, 0, 40, 10], &["350+350", "400+50"]),
		(10, 0, None, &[30, 0, 30], &["30+30", "60+30"]),
		(100, 50, None, &[50; 5], &["150+150", "250+100"]),
		(100, 0, Some(50), &[30; 5], &["120+120", "150+30"]),
		(100, 0, Some(10), &[120, 0, 30], &["120+120", "150+30"]),
	];
	for (period, phase, new_period, steps, expected) in cases {
		assert_eq!(fires(period, phase, new_period, steps), expected, "({period}, {phase}, {new_period:?})");
	}
}

#[test]
fn an_interval_wait_that_loses_a_select_keeps_its_deadline() {
	let messages = channel::<()>();
	let mut received = messages.listener();
	let mut rig = Rig::start(|tasks, game| async move {
		let mut interval = game.every(ms_t(100)).await;
		perform! {
			when received.recv() => {}
			each since = interval.next() => {
				note(&tasks, format!("{}+{}", millis(game.now().await), millis(since))).await;
			}
		}
	});
	for _ in 0..4 {
		messages.send(());
		rig.step(20);
	}
	assert!(rig.log().is_empty());
	rig.step(20);
	assert_eq!(rig.log(), ["100+100"]);
}

#[test]
#[should_panic(expected = "interval period")]
fn an_interval_period_must_be_greater_than_zero() {
	Rig::start(|_, game| async move { game.every(MediaTime::ZERO).await; });
}

#[derive(Clone)]
struct Patrol(&'static str);

#[test]
fn an_attached_task_starts_for_each_entity_that_gets_its_kind_and_ends_with_it() {
	use crate::core::factory::Creator as _;

	let mut rig = Rig::new();
	let game = rig.game;
	rig.world.create(Patrol("early"));
	rig.runtime.attach(move |tasks: Tasks<Log>, _, patrol: Patrol| async move {
		loop { note(&tasks, patrol.0).await; game.tick().await; }
	});
	let guard = rig.world.create(Patrol("guard")).handle();
	rig.world.factory::<Patrol>().derive(guard, Patrol("again"));
	rig.poll();
	rig.world.channel::<DeleteMessage>().send(DeleteMessage::new(guard));
	rig.step(10);
	assert_eq!(rig.log(), ["guard"]);
}

#[test]
fn only_the_active_loop_moves_and_its_waits_alone_resolve() {
	let mut rig = Rig::new();
	let (game, cinematic) = (rig.game, rig.runtime.add_loop());
	for (name, lp) in [("game", game), ("cinematic", cinematic)] {
		rig.runtime.spawn(move |tasks| async move {
			note(&tasks, format!("{name} {}", millis(lp.tick().await))).await;
		});
	}
	rig.poll();
	rig.activate(cinematic);
	rig.step(10);
	assert_eq!(rig.log(), ["replaced Loop(0)", "cinematic 10"]);
	assert_eq!((rig.runtime.now(game), rig.runtime.now(cinematic)), (MediaTime::ZERO, ms_t(10)));
}

#[test]
fn a_wait_on_an_inactive_loop_keeps_what_it_counted() {
	let mut rig = Rig::start(|tasks, game| async move {
		game.sleep(ms_t(30)).await;
		note(&tasks, format!("slept until {}", millis(game.now().await))).await;
		note(&tasks, format!("tick {}", millis(game.tick().await))).await;
	});
	let (game, cinematic) = (rig.game, rig.runtime.add_loop());
	rig.step(20);
	rig.activate(cinematic);
	rig.steps(&[10; 50]);
	rig.activate(game);
	rig.steps(&[10, 10]);
	assert_eq!(rig.log(), ["replaced Loop(0)", "replaced Loop(1)", "slept until 30", "tick 10"]);
}

#[test]
fn messages_wake_tasks_whichever_loop_is_active() {
	let mut rig = Rig::new();
	let cinematic = rig.runtime.add_loop();
	let mut doors = rig.world.channel::<DeleteMessage>().listener();
	rig.spawn_g(move |tasks, _| async move { doors.recv().await; note(&tasks, "door").await; });
	rig.poll();
	rig.activate(cinematic);
	rig.world.channel::<DeleteMessage>().send(DeleteMessage::new(Handle::new()));
	rig.poll();
	assert_eq!(rig.log(), ["replaced Loop(0)", "door"]);
}
