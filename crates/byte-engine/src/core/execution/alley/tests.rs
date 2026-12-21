use std::{
	panic::{AssertUnwindSafe, catch_unwind, resume_unwind},
	sync::{
		Barrier,
		atomic::{AtomicBool, AtomicUsize, Ordering},
	},
	thread::sleep,
	time::{Duration, Instant},
};

use crate::core::execution::alley::{Alley, Lane};

/// A value that can't leave its thread, which the caller's closure captures and returns to show it may be `!Send`.
#[derive(Clone, Copy, Debug, PartialEq)]
struct NotSend(u32, std::marker::PhantomData<*const ()>);

impl NotSend {
	fn new(value: u32) -> Self {
		Self(value, std::marker::PhantomData)
	}
}

fn unwrap_dispatch<R>(result: std::thread::Result<Vec<R>>) -> Vec<R> {
	result.unwrap_or_else(|payload| resume_unwind(payload))
}

/// Waits until `done` holds, for five seconds at most, so that a test of lanes that must not wait for each other
/// fails instead of hanging when they do.
fn wait_until(done: impl Fn() -> bool) {
	let deadline = Instant::now() + Duration::from_secs(5);
	while !done() && Instant::now() < deadline {
		std::thread::yield_now();
	}
}

#[test]
fn join_overlaps_borrowed_work_and_keeps_caller_state_on_its_thread() {
	let mut alley = Alley::with_parallelism(1);
	let caller_thread = std::thread::current().id();
	let local = NotSend::new(7);
	let mut value = 3;
	let (started, waiting) = std::sync::mpsc::channel();
	let (release, released) = std::sync::mpsc::channel();
	let value_ref = &mut value;
	let ((worker_thread,), returned) = alley
		.join(
			(move || {
				started.send(()).unwrap();
				released.recv_timeout(Duration::from_secs(5)).unwrap();
				*value_ref *= 2;
				std::thread::current().id()
			},),
			|| {
				waiting.recv_timeout(Duration::from_secs(5)).unwrap();
				assert_eq!(std::thread::current().id(), caller_thread);
				release.send(()).unwrap();
				local
			},
		)
		.unwrap();
	assert_ne!(worker_thread, caller_thread);
	assert_eq!(value, 6);
	assert_eq!(returned, NotSend::new(7));
	assert_eq!(alley.join((std::thread::current,), || ()).unwrap().0.0.id(), worker_thread);
	assert_eq!(unwrap_dispatch(alley.execute(|lane| lane.idx())), [0]);
}

#[test]
fn join_waits_for_borrowed_worker_after_caller_panics() {
	let mut alley = Alley::with_parallelism(1);
	let mut finished = false;
	let (release, released) = std::sync::mpsc::channel();
	let finished_ref = &mut finished;
	let result = alley.join(
		(move || {
			released.recv_timeout(Duration::from_secs(5)).unwrap();
			sleep(Duration::from_millis(10));
			*finished_ref = true;
		},),
		|| {
			release.send(()).unwrap();
			panic!("caller failed");
		},
	);
	assert!(result.is_err());
	assert!(finished);
	assert_eq!(alley.join((|| 2,), || 3).unwrap(), ((2,), 3));
}

#[test]
fn join_runs_different_jobs_on_separate_workers_and_returns_them_in_order() {
	let mut alley = Alley::with_parallelism(2);
	let caller_thread = std::thread::current().id();
	// Each job waits for the other, so the join finishes only if they run at the same time.
	let (first_started, first_waiting) = std::sync::mpsc::channel();
	let (second_started, second_waiting) = std::sync::mpsc::channel();
	let ((text, (number, second_thread)), local) = alley
		.join(
			(
				move || {
					first_started.send(()).unwrap();
					second_waiting.recv_timeout(Duration::from_secs(5)).unwrap();
					String::from("storage")
				},
				move || {
					second_started.send(()).unwrap();
					first_waiting.recv_timeout(Duration::from_secs(5)).unwrap();
					(4_u32, std::thread::current().id())
				},
			),
			|| NotSend::new(5),
		)
		.unwrap();
	assert_eq!(text, "storage");
	assert_eq!(number, 4);
	assert_ne!(second_thread, caller_thread);
	assert_eq!(local, NotSend::new(5));
}

#[test]
fn join_runs_every_job_when_there_are_more_jobs_than_workers() {
	let mut alley = Alley::with_parallelism(1);
	let mut first = 0;
	let first_ref = &mut first;
	let result = alley
		.join(
			(
				move || {
					*first_ref = 1;
					10
				},
				|| 20,
				|| 30,
				|| 40,
			),
			|| (),
		)
		.unwrap();
	assert_eq!(result, ((10, 20, 30, 40), ()));
	assert_eq!(first, 1);
}

#[test]
fn resource_lanes_overlap_caller_and_remain_reusable_after_panics() {
	for panic_lane in [None, Some(0), Some(1), Some(2)] {
		let mut alley = Alley::with_parallelism(2);
		let mut first = None;
		let mut second = None;
		let barrier = Barrier::new(3);
		let caller_thread = std::thread::current().id();
		let local = NotSend::new(7);
		let result = alley.join_with_mut(
			(&mut first, &mut second),
			|lane, (first, second)| {
				lane.only_one_runs_mut(first, |value| {
					*value = Some(std::thread::current().id());
					barrier.wait();
					assert_ne!(panic_lane, Some(0), "first worker failed");
				});
				lane.only_one_runs_mut(second, |value| {
					*value = Some(std::thread::current().id());
					barrier.wait();
					assert_ne!(panic_lane, Some(1), "second worker failed");
				});
			},
			|| {
				barrier.wait();
				assert_eq!(std::thread::current().id(), caller_thread);
				assert_ne!(panic_lane, Some(2), "caller failed");
				local
			},
		);
		assert_ne!(first, second);
		assert_ne!(first, Some(caller_thread));
		assert_ne!(second, Some(caller_thread));
		assert_eq!(result.is_err(), panic_lane.is_some());
		if let Ok(value) = result {
			assert_eq!(value, NotSend::new(7));
		}
		assert_eq!(unwrap_dispatch(alley.execute(|lane| lane.idx())), [0, 1]);
	}
}

#[test]
fn resource_join_runs_all_initializers_on_a_single_available_lane() {
	let mut alley = Alley::with_parallelism(1);
	let (mut first, mut second) = (0, 0);
	alley
		.join_with_mut(
			(&mut first, &mut second),
			|lane, (first, second)| {
				lane.only_one_runs_mut(first, |value| *value = 4);
				lane.only_one_runs_mut(second, |value| *value = 9);
			},
			|| (),
		)
		.unwrap();
	assert_eq!((first, second), (4, 9));
}

#[test]
fn beside_overlaps_a_job_with_dispatches_on_every_lane() {
	let mut alley = Alley::with_parallelism(3);
	// The barrier opens only when the job and every lane of the caller's dispatch wait at it together.
	let barrier = Barrier::new(4);
	let borrowed = AtomicUsize::new(0);
	let local = NotSend::new(7);

	let (job, (lanes, returned)) = alley
		.beside(
			|| {
				barrier.wait();
				borrowed.fetch_add(1, Ordering::Relaxed);
				11
			},
			|alley| {
				let lanes = unwrap_dispatch(alley.execute(|lane| {
					barrier.wait();
					lane.idx()
				}));
				(lanes, local)
			},
		)
		.unwrap();

	assert_eq!(job, 11);
	assert_eq!(lanes, [0, 1, 2]);
	assert_eq!(returned, local);
	assert_eq!(borrowed.into_inner(), 1);
}

#[test]
fn beside_waits_for_the_job_after_the_caller_panics_and_stays_usable() {
	let mut alley = Alley::with_parallelism(2);
	let finished = AtomicBool::new(false);

	let result = alley.beside(
		|| {
			sleep(Duration::from_millis(20));
			finished.store(true, Ordering::Release);
		},
		|_| panic!("caller failure"),
	);

	assert!(result.is_err());
	assert!(finished.load(Ordering::Acquire));
	assert_eq!(alley.beside(|| 1, |_| 2).unwrap(), (1, 2));
}

#[test]
fn beside_returns_the_panic_of_its_job_after_the_caller_finished() {
	let mut alley = Alley::with_parallelism(2);
	let finished = AtomicBool::new(false);

	let result = alley.beside(|| panic!("job failure"), |_| finished.store(true, Ordering::Release));

	assert!(result.is_err());
	assert!(finished.load(Ordering::Acquire));
	assert_eq!(unwrap_dispatch(alley.execute(|lane| lane.idx())), [0, 1]);
}

#[test]
fn a_dispatch_that_needs_the_busy_worker_fails_inside_beside() {
	let mut alley = Alley::with_parallelism(2);

	let result = alley.beside(|| (), |alley| alley.join((|| (),), || ()).map(|_| ()));

	assert!(result.is_err());
	assert_eq!(alley.join((|| 3,), || 4).unwrap(), ((3,), 4));
}

#[test]
fn execute_returns_one_ordered_value_per_lane() {
	let mut alley = Alley::with_parallelism(4);

	let values = unwrap_dispatch(alley.execute(|lane| lane.idx() * 10));

	assert_eq!(values, [0, 10, 20, 30]);
}

#[test]
fn execute_runs_the_first_lane_on_the_calling_thread() {
	let mut alley = Alley::with_parallelism(3);
	let caller = std::thread::current().id();

	let threads = unwrap_dispatch(alley.execute(|_| std::thread::current().id()));

	assert_eq!(threads[0], caller);
	assert!(threads[1..].iter().all(|thread| *thread != caller));
	assert_ne!(threads[1], threads[2]);
}

#[test]
fn execute_with_caller_overlaps_every_lane_with_caller_bound_work() {
	let mut alley = Alley::with_parallelism(3);
	// Every lane and the caller must wait together, so the barrier only opens when all of them overlap.
	let barrier = Barrier::new(4);
	let caller_thread = std::thread::current().id();
	let local = NotSend::new(7);

	let (lanes, returned) = alley
		.execute_with_caller(
			|lane| {
				barrier.wait();
				assert_ne!(std::thread::current().id(), caller_thread);
				lane.idx()
			},
			|| {
				barrier.wait();
				assert_eq!(std::thread::current().id(), caller_thread);
				local
			},
		)
		.unwrap_or_else(|payload| resume_unwind(payload));

	assert_eq!(lanes, [0, 1, 2]);
	assert_eq!(returned, NotSend::new(7));
}

#[test]
fn execute_with_caller_waits_for_the_caller_after_a_lane_panics() {
	let mut alley = Alley::with_parallelism(2);
	let mut finished = false;

	let result = alley.execute_with_caller(
		|lane| assert_ne!(lane.idx(), 0, "expected lane panic"),
		|| {
			sleep(Duration::from_millis(10));
			finished = true;
		},
	);

	assert!(result.is_err());
	assert!(finished);
	assert_eq!(unwrap_dispatch(alley.execute(|lane| lane.idx())), [0, 1]);
}

#[test]
fn execute_waits_for_all_lanes_after_a_panic_and_remains_reusable() {
	let mut alley = Alley::with_parallelism(4);
	let started = Barrier::new(4);
	let completed = AtomicUsize::new(0);

	let result = alley.execute(|lane| {
		// Start every lane before the panic so completion proves the whole batch was joined.
		started.wait();
		if lane.idx() == 0 {
			panic!("expected lane panic");
		}

		sleep(Duration::from_millis(10));
		completed.fetch_add(1, Ordering::Relaxed);
		lane.idx()
	});

	assert!(result.is_err());
	assert_eq!(completed.load(Ordering::Relaxed), 3);

	let values = unwrap_dispatch(alley.execute(|lane| lane.idx()));

	assert_eq!(values, [0, 1, 2, 3]);
}

#[test]
fn a_failed_dispatch_returns_the_panic_of_the_lane_that_failed_it() {
	let mut alley = Alley::with_parallelism(4);

	let result = alley.execute(|lane| {
		if lane.idx() == 2 {
			panic!("expected lane panic");
		}
		// The other lanes wait for the panicking one here, and stop once it failed the dispatch.
		let _ = lane.each(|| ());
	});

	let message = crate::core::execution::alley::split::tests::message(result.unwrap_err());
	assert_eq!(message, "expected lane panic");
}

#[test]
fn each_partition_receives_its_lane_index() {
	let mut alley = Alley::with_parallelism(3);
	let mut counters = [0; 10];

	alley.for_each_mut(&mut counters, 3, |lane, partition| {
		partition.fill(lane.idx());
	});

	assert_eq!(counters, [0, 0, 0, 0, 1, 1, 1, 2, 2, 2]);
}

#[test]
fn a_lane_count_splits_the_items_among_that_many_lanes() {
	let mut alley = Alley::with_parallelism(3);
	let mut counters = [usize::MAX; 10];

	alley.for_each_mut(&mut counters, 2, |lane, partition| {
		partition.fill(lane.idx());
	});

	assert_eq!(counters, [0, 0, 0, 0, 0, 1, 1, 1, 1, 1]);
}

#[test]
fn only_one_runs() {
	let first_counter = AtomicUsize::new(0);
	let second_counter = AtomicUsize::new(0);

	let mut alley = Alley::with_parallelism(8);

	unwrap_dispatch(alley.execute(|lane| {
		lane.only_one_runs(|| {
			first_counter.fetch_add(1, Ordering::Relaxed);
		});
		lane.only_one_runs(|| {
			second_counter.fetch_add(1, Ordering::Relaxed);
		});
	}));

	assert_eq!(first_counter.load(Ordering::Relaxed), 1);
	assert_eq!(second_counter.load(Ordering::Relaxed), 1);
}

#[test]
fn limited_parallelism_runs_on_as_many_lanes_as_its_limit() {
	let mut alley = Alley::with_parallelism(8);
	let limits = [3, 5, 0, usize::MAX];
	let runs = limits.map(|_| AtomicUsize::new(0));

	unwrap_dispatch(alley.execute(|lane| {
		for (limit, runs) in limits.into_iter().zip(&runs) {
			lane.with_limited_parallelism(limit, || {
				runs.fetch_add(1, Ordering::Relaxed);
			});
			// A lane that falls a whole claim behind leaves it to fewer lanes, so the lanes meet between claims.
			let _ = lane.each(|| ());
		}
	}));

	assert_eq!(runs.map(AtomicUsize::into_inner), [3, 5, 0, 8]);
}

#[test]
fn a_claim_goes_to_the_first_lane_to_reach_it() {
	let mut alley = Alley::with_parallelism(4);
	let ran_on = AtomicUsize::new(usize::MAX);

	unwrap_dispatch(alley.execute(|lane| {
		let lane_idx = lane.idx();
		if lane_idx != 2 {
			// Every other lane is busy until the claim ran, so the third lane reaches it first.
			wait_until(|| ran_on.load(Ordering::Acquire) != usize::MAX);
		}
		lane.only_one_runs(|| ran_on.store(lane_idx, Ordering::Release));
	}));

	assert_eq!(ran_on.load(Ordering::Relaxed), 2);
}

#[test]
fn broadcast() {
	let counter = AtomicUsize::new(0);
	let initializer_count = AtomicUsize::new(0);

	let mut alley = Alley::with_parallelism(8);

	unwrap_dispatch(alley.execute(|lane| {
		let first = lane.broadcast(|| {
			initializer_count.fetch_add(1, Ordering::Relaxed);
			1usize
		});
		let second = lane.broadcast(|| {
			initializer_count.fetch_add(1, Ordering::Relaxed);
			2u16
		});

		counter.fetch_add(first + usize::from(second), Ordering::Relaxed);
	}));

	assert_eq!(initializer_count.load(Ordering::Relaxed), 2);
	assert_eq!(counter.load(Ordering::Relaxed), 24);
}

#[test]
fn a_busy_lane_holds_up_no_broadcast() {
	let mut alley = Alley::with_parallelism(4);
	let ran_on = AtomicUsize::new(usize::MAX);

	let values = unwrap_dispatch(alley.execute(|lane| {
		let lane_idx = lane.idx();
		if lane_idx == 0 {
			// The first lane is busy until another lane ran the broadcast, which none could if they waited for it.
			wait_until(|| ran_on.load(Ordering::Acquire) != usize::MAX);
		}
		lane.broadcast(|| {
			ran_on.store(lane_idx, Ordering::Release);
			lane_idx
		})
	}));

	let ran_on = ran_on.load(Ordering::Relaxed);
	assert_ne!(ran_on, 0);
	assert_eq!(values, [ran_on; 4]);
}

#[test]
fn a_busy_lane_holds_up_no_lane_that_enters_a_shared_stage() {
	let mut alley = Alley::with_parallelism(4);
	let mut value = 7usize;
	let entered = AtomicUsize::new(0);

	let others_went_first = unwrap_dispatch(alley.execute_phased(&mut value, 4, |lane, value| {
		if lane.idx() == 0 {
			// The first lane is busy until every other lane ran its share, which none could if they waited for it to
			// enter.
			wait_until(|| entered.load(Ordering::Acquire) == 3);
		}
		let others_went_first = entered.load(Ordering::Acquire) == 3;
		let _ = lane.each_ref(value, |value, _| {
			assert_eq!(*value, 7);
			entered.fetch_add(1, Ordering::AcqRel);
		});
		others_went_first
	}));

	assert!(others_went_first[0]);
}

#[test]
fn no_lane_reaches_the_resource_while_another_runs_an_exclusive_stage() {
	let mut alley = Alley::with_parallelism(4);
	let writing = AtomicBool::new(false);
	let overlapped = AtomicBool::new(false);
	let mut value = 0usize;

	for writer in 0..4 {
		let result = alley.execute_phased(&mut value, 4, |lane, value| {
			if lane.idx() == writer {
				lane.broadcast_mut(value, |value| {
					writing.store(true, Ordering::SeqCst);
					sleep(Duration::from_millis(1));
					*value += 1;
					writing.store(false, Ordering::SeqCst);
				});
			} else {
				// These lanes run a shared stage where the writer runs an exclusive one, which fails the dispatch.
				let _ = lane.each_ref(value, |_, _| {
					for _ in 0..2 {
						if writing.load(Ordering::SeqCst) {
							overlapped.store(true, Ordering::SeqCst);
						}
						sleep(Duration::from_millis(1));
					}
				});
			}
		});

		assert!(result.is_err());
	}

	assert!(!overlapped.load(Ordering::SeqCst));
}

#[test]
fn broadcast_panic_releases_waiting_lanes() {
	let mut alley = Alley::with_parallelism(8);
	let result = alley.execute(|lane| {
		let _: usize = lane.broadcast(|| panic!("expected broadcast panic"));
	});

	assert!(result.is_err());

	let completed = AtomicUsize::new(0);
	unwrap_dispatch(alley.execute(|_| {
		completed.fetch_add(1, Ordering::Relaxed);
	}));

	assert_eq!(completed.load(Ordering::Relaxed), 8);
}

#[test]
fn each() {
	let counter = AtomicUsize::new(0);
	let initializer_count = AtomicUsize::new(0);

	let mut alley = Alley::with_parallelism(8);

	unwrap_dispatch(alley.execute(|lane| {
		let lane_idx = lane.idx();
		let all = lane.each(|| {
			initializer_count.fetch_add(1, Ordering::Relaxed);
			1usize
		});
		let lane_indices = lane.each(|| lane_idx);

		assert_eq!(lane_indices.collect::<Vec<_>>(), [0, 1, 2, 3, 4, 5, 6, 7]);
		counter.fetch_add(all.sum::<usize>(), Ordering::Relaxed);
	}));

	assert_eq!(initializer_count.load(Ordering::Relaxed), 8);
	assert_eq!(counter.load(Ordering::Relaxed), 64);
}

#[test]
fn each_iterates_small_and_full_padded_values_in_lane_order() {
	#[derive(Copy, Clone, Debug, Eq, PartialEq)]
	struct Value64([u8; 64]);

	let mut alley = Alley::with_parallelism(8);

	unwrap_dispatch(alley.execute(|lane| {
		let lane_idx = lane.idx();
		let mut small = lane.each(|| lane_idx as u8);
		let full = lane.each(|| Value64([lane_idx as u8; 64]));

		assert_eq!(small.size_hint(), (8, Some(8)));
		assert_eq!(small.clone().collect::<Vec<_>>(), [0, 1, 2, 3, 4, 5, 6, 7]);
		assert_eq!(small.nth(2), Some(2));
		assert_eq!(small.len(), 5);
		for (expected_lane, value) in full.enumerate() {
			assert_eq!(value, Value64([expected_lane as u8; 64]));
		}
	}));
}

#[test]
fn each_keeps_values_for_any_number_of_lanes() {
	let mut alley = Alley::with_parallelism(66);

	let counts = unwrap_dispatch(alley.execute(|lane| {
		let lane_idx = lane.idx();
		let indices = lane.each(|| lane_idx);
		assert!(indices.eq(0..66));
		lane.broadcast(|| 66usize)
	}));

	assert_eq!(counts, [66; 66]);
}

#[test]
fn collective_operation_mismatch_releases_waiting_lanes() {
	let mut alley = Alley::with_parallelism(8);
	let result = alley.execute(|lane| {
		if lane.idx() == 0 {
			let _ = lane.broadcast(|| 1usize);
		} else {
			let _ = lane.each(|| 1usize);
		}
	});

	assert!(result.is_err());
}

#[test]
fn lanes_that_mix_each_with_each_ref_fail_the_dispatch() {
	let mut alley = Alley::with_parallelism(4);
	let mut value = 0usize;

	for plain_lane in [0, 2] {
		let result = alley.execute_phased(&mut value, 4, |lane, value| {
			if lane.idx() == plain_lane {
				let _ = lane.each(|| ());
			} else {
				let _ = lane.each_ref(value, |_, _| ());
			}
		});

		assert!(result.is_err());
	}
}

#[test]
fn a_lane_that_leaves_a_section_early_keeps_its_values_for_the_lanes_behind_it() {
	let mut alley = Alley::with_parallelism(3);

	unwrap_dispatch(alley.execute(|lane| {
		let lane_idx = lane.idx();
		for round in 0..30 {
			// The middle lane is slow, so the last lane often leaves each section and arrives at the next before
			// the first lane looks for it.
			let values = lane.each(|| {
				if lane_idx == 1 {
					sleep(Duration::from_micros(50));
				}
				lane_idx * 100 + round
			});
			assert!(values.eq([round, 100 + round, 200 + round]));
		}
	}));
}

#[test]
fn lanes_that_disagree_on_a_value_type_fail_the_dispatch() {
	let mut alley = Alley::with_parallelism(8);
	let result = alley.execute(|lane| {
		if lane.idx() == 0 {
			let _ = lane.each(|| 1u64);
		} else {
			let _ = lane.each(|| 1usize);
		}
	});

	assert!(result.is_err());
}

#[test]
fn lanes_that_disagree_on_whether_a_section_has_a_value_fail_the_dispatch() {
	let mut alley = Alley::with_parallelism(8);
	let result = alley.execute(|lane| {
		if lane.idx() == 0 {
			lane.broadcast(|| ());
		} else {
			let _ = lane.broadcast(|| 1usize);
		}
	});

	assert!(result.is_err());
}

#[test]
fn a_lane_that_enters_a_broadcast_late_with_another_kind_of_value_fails_the_dispatch() {
	let mut alley = Alley::with_parallelism(2);

	for late_has_value in [false, true] {
		let ahead = AtomicUsize::new(0);
		let result = alley.execute(|lane| {
			if lane.idx() == 0 {
				// The first lane runs both sections before the other one enters the first.
				for _ in 0..2 {
					if late_has_value {
						lane.broadcast(|| ());
					} else {
						let _ = lane.broadcast(|| 1usize);
					}
				}
				ahead.store(1, Ordering::Release);
				return;
			}
			while ahead.load(Ordering::Acquire) == 0 {
				std::thread::yield_now();
			}
			if late_has_value {
				let _ = lane.broadcast(|| 1usize);
			} else {
				lane.broadcast(|| ());
			}
		});

		assert!(result.is_err());
	}
}

#[test]
fn a_lane_that_panics_between_sections_fails_the_dispatch() {
	let mut alley = Alley::with_parallelism(4);

	let result = alley.execute(|lane| {
		if lane.idx() == 3 {
			panic!("expected lane panic");
		}
		// The other lanes would wait here for the lane that panicked.
		let _ = lane.each(|| ());
	});

	assert!(result.is_err());
	assert_eq!(unwrap_dispatch(alley.execute(|lane| lane.idx())), [0, 1, 2, 3]);
}

#[test]
fn lanes_that_run_different_numbers_of_sections_fail_the_dispatch() {
	let mut alley = Alley::with_parallelism(4);

	// The first lane runs out of sections, and then another lane does.
	for short_lane in [0, 2] {
		let result = alley.execute(|lane| {
			let _ = lane.each(|| ());
			if lane.idx() != short_lane {
				let _ = lane.each(|| ());
			}
		});

		assert!(result.is_err());
	}
}

#[test]
fn a_lane_that_catches_the_failure_of_its_dispatch_runs_no_further_section() {
	let mut alley = Alley::with_parallelism(2);
	let ran = AtomicUsize::new(0);

	let result = alley.execute(|lane| {
		let caught = catch_unwind(AssertUnwindSafe(|| {
			if lane.idx() == 0 {
				let _ = lane.each(|| 1usize);
			} else {
				let _ = lane.broadcast(|| 1usize);
			}
		}));
		if caught.is_err() {
			// The dispatch failed, so this broadcast panics before any lane runs it.
			lane.broadcast(|| {
				ran.fetch_add(1, Ordering::Relaxed);
			});
		}
	});

	assert!(result.is_err());
	assert_eq!(ran.load(Ordering::Relaxed), 0);
}

#[test]
fn a_dispatch_runs_any_number_of_sections_without_values() {
	let mut alley = Alley::with_parallelism(4);
	let broadcasts = AtomicUsize::new(0);
	let eaches = AtomicUsize::new(0);

	unwrap_dispatch(alley.execute(|lane| {
		for _ in 0..1_000 {
			lane.broadcast(|| {
				broadcasts.fetch_add(1, Ordering::Relaxed);
			});
			let all = lane.each(|| {
				eaches.fetch_add(1, Ordering::Relaxed);
			});
			assert_eq!(all.len(), 4);
		}
		// Sections with values still work after them.
		assert_eq!(lane.broadcast(|| 7usize), 7);
	}));

	assert_eq!(broadcasts.load(Ordering::Relaxed), 1_000);
	assert_eq!(eaches.load(Ordering::Relaxed), 4_000);
}

#[test]
fn a_dispatch_fails_when_it_runs_out_of_room_for_values() {
	let mut alley = Alley::with_parallelism(4);
	let result = alley.execute(|lane| {
		for value in 0..33usize {
			let _ = lane.broadcast(|| value);
		}
	});

	assert!(result.is_err());
}

#[test]
fn each_shared_balances_uneven_and_empty_partitions() {
	let mut alley = Alley::with_parallelism(5);
	let values = [1usize, 2, 3];

	unwrap_dispatch(alley.execute(|lane| {
		let lengths = lane.each_shared(&values, <[usize]>::len);
		let sums = lane.each_shared(&values, |partition| partition.iter().sum::<usize>());

		assert_eq!(lengths.collect::<Vec<_>>(), [1, 1, 1, 0, 0]);
		assert_eq!(sums.collect::<Vec<_>>(), [1, 2, 3, 0, 0]);
	}));
}

#[test]
fn each_shared_mut() {
	let value = AtomicUsize::new(0);
	let mut values = vec![0; 16];

	let mut alley = Alley::with_parallelism(8);

	alley.execute_shared_mut(&mut values, |lane| {
		let lane_idx = lane.idx();
		let all = lane.each_shared_mut(|partition| {
			for (offset, value) in partition.iter_mut().enumerate() {
				*value = lane_idx * 2 + offset + 1;
			}
			partition.iter().sum::<usize>()
		});

		lane.only_one_runs(|| {
			value.fetch_add(all.sum::<usize>(), Ordering::Relaxed);
		});
	});

	assert_eq!(values, (1..=16).collect::<Vec<_>>());
	assert_eq!(value.load(Ordering::Relaxed), 136);
}

#[test]
fn phased_resource_alternates_exclusive_and_shared_stages() {
	let mut alley = Alley::with_parallelism(4);
	let mut values = Vec::new();
	let writers = AtomicUsize::new(0);

	let totals = unwrap_dispatch(alley.execute_phased(&mut values, 4, |lane, values| {
		// One lane fills the resource while the others wait for it.
		let count = lane.broadcast_mut(values, |values| {
			writers.fetch_add(1, Ordering::Relaxed);
			values.extend(1..=10usize);
			values.len()
		});
		// Every lane then reads the finished resource and sums its own share.
		let sums = lane.each_ref(values, |values, lane| {
			assert_eq!(values.len(), count);
			lane.share(values).iter().sum::<usize>()
		});
		let total = sums.sum::<usize>();
		// A later exclusive stage sees the resource again after every reader left.
		lane.broadcast_mut(values, |values| {
			values.push(total);
			total
		})
	}));

	assert_eq!(writers.load(Ordering::Relaxed), 1);
	assert_eq!(totals, [55; 4]);
	assert_eq!(values.len(), 11);
	assert_eq!(values[10], 55);
}

#[test]
fn phased_stages_without_values_alternate_any_number_of_times() {
	let mut alley = Alley::with_parallelism(4);
	let mut values = vec![0usize; 64];
	let seen = AtomicUsize::new(0);

	unwrap_dispatch(alley.execute_phased(&mut values, 4, |lane, values| {
		for round in 0..500 {
			// One lane writes every value, then every lane checks its share of them.
			lane.broadcast_mut(values, |values| values.fill(round));
			let _ = lane.each_ref(values, |values, lane| {
				assert!(lane.share(values).iter().all(|value| *value == round));
				seen.fetch_add(lane.share(values).len(), Ordering::Relaxed);
			});
		}
	}));

	assert_eq!(seen.load(Ordering::Relaxed), 500 * 64);
	assert_eq!(values, [499; 64]);
}

#[test]
fn phased_exclusive_stage_panic_releases_waiting_lanes() {
	let mut alley = Alley::with_parallelism(4);
	let mut value = 0usize;

	let result = alley.execute_phased(&mut value, 4, |lane, value| {
		let _: usize = lane.broadcast_mut(value, |_| panic!("expected exclusive stage panic"));
	});

	assert!(result.is_err());
	assert_eq!(unwrap_dispatch(alley.execute(|lane| lane.idx())), [0, 1, 2, 3]);
}

#[test]
fn a_phased_dispatch_of_one_lane_runs_on_the_calling_thread() {
	let mut alley = Alley::with_parallelism(4);
	let caller = std::thread::current().id();
	let mut value = 0usize;

	let threads = unwrap_dispatch(alley.execute_phased(&mut value, 1, |lane, value| {
		lane.broadcast_mut(value, |value| *value += 1);
		let _ = lane.each_ref(value, |value, _| assert_eq!(*value, 1));
		std::thread::current().id()
	}));

	assert_eq!(threads, [caller]);
	assert_eq!(value, 1);

	// A panic on the calling thread is returned like one on a lane, and the alley stays usable.
	let panicked = alley.execute_phased(&mut value, 1, |_, _| panic!("expected lane panic"));
	assert!(panicked.is_err());
	assert_eq!(unwrap_dispatch(alley.execute(|lane| lane.idx())), [0, 1, 2, 3]);
}

#[test]
fn phased_dispatch_runs_only_the_lanes_it_is_given() {
	let mut alley = Alley::with_parallelism(4);
	let values = (1..=10usize).collect::<Vec<_>>();

	for (lanes, running) in [(1, 1), (2, 2), (4, 4), (9, 4)] {
		let mut shared = values.clone();
		let sums = unwrap_dispatch(alley.execute_phased(&mut shared, lanes, |lane, values| {
			// Each running lane sums its share, and every lane reads all the sums once the stage ends.
			let sums = lane.each_ref(values, |values, lane| lane.share(values).iter().sum::<usize>());
			let (count, total) = sums.fold((0, 0), |(count, total), sum| (count + 1, total + sum));
			(lane.idx(), count, total)
		}));

		// The running lanes are the first ones, they meet without the others, and their shares cover the values.
		let expected = (0..running).map(|lane| (lane, running, 55)).collect::<Vec<_>>();
		assert_eq!(sums, expected);
	}
}

#[test]
fn mutable_resources_use_round_robin_stable_owner_lanes() {
	let mut first_owner = usize::MAX;
	let mut second_owner = usize::MAX;
	let mut third_owner = usize::MAX;
	let mut fourth_owner = usize::MAX;
	let mut history = Vec::new();
	let mut alley = Alley::with_parallelism(3);

	unwrap_dispatch(alley.execute_with_mut(
		(
			&mut first_owner,
			&mut second_owner,
			&mut third_owner,
			&mut fourth_owner,
			&mut history,
		),
		|lane, (first, second, third, fourth, history)| {
			let lane_idx = lane.idx();
			let _ = lane.only_one_runs_mut(first, |owner| *owner = lane_idx);
			let _ = lane.only_one_runs_mut(second, |owner| *owner = lane_idx);
			let _ = lane.only_one_runs_mut(third, |owner| *owner = lane_idx);
			let _ = lane.only_one_runs_mut(fourth, |owner| *owner = lane_idx);
			let _ = lane.only_one_runs_mut(history, |values| values.push((lane_idx, 1)));
			let _ = lane.only_one_runs_mut(history, |values| values.push((lane_idx, 2)));
		},
	));

	assert_eq!([first_owner, second_owner, third_owner, fourth_owner], [0, 1, 2, 0]);
	assert_eq!(history, [(1, 1), (1, 2)]);
}
