use std::{
	panic::{AssertUnwindSafe, catch_unwind, resume_unwind},
	sync::{
		Barrier,
		atomic::{AtomicBool, AtomicUsize, Ordering},
		mpsc::{self, Receiver},
	},
	thread::{ThreadId, sleep},
	time::{Duration, Instant},
};

use crate::core::execution::alley::{Alley, Lane};

#[derive(Clone, Copy, Debug, PartialEq)]
struct NotSend(u32, std::marker::PhantomData<*const ()>);
impl NotSend {
	fn new(v: u32) -> Self { Self(v, std::marker::PhantomData) }
}

fn alley(lanes: usize) -> Alley { Alley::with_parallelism(lanes) }
fn tid() -> ThreadId { std::thread::current().id() }
fn ok<R>(r: std::thread::Result<Vec<R>>) -> Vec<R> { r.unwrap_or_else(|p| resume_unwind(p)) }
fn lane_ids(alley: &mut Alley) -> Vec<usize> { ok(alley.execute(|lane| lane.idx())) }
fn recv(rx: &Receiver<()>) { rx.recv_timeout(Duration::from_secs(5)).unwrap(); }
fn wait_until(done: impl Fn() -> bool) {
	let deadline = Instant::now() + Duration::from_secs(5);
	while !done() && Instant::now() < deadline { std::thread::yield_now(); }
}

#[test]
fn join_overlaps_borrowed_work_and_keeps_caller_state_on_its_thread() {
	let mut alley = alley(1);
	let (caller, local, mut value) = (tid(), NotSend::new(7), 3);
	let ((started, waiting), (release, released)) = (mpsc::channel(), mpsc::channel());
	let value_ref = &mut value;
	let ((worker,), returned) = alley.join(
		(move || { started.send(()).unwrap(); recv(&released); *value_ref *= 2; tid() },),
		|| { recv(&waiting); assert_eq!(tid(), caller); release.send(()).unwrap(); local },
	).unwrap();
	assert_ne!(worker, caller);
	assert_eq!((value, returned), (6, NotSend::new(7)));
	assert_eq!(alley.join((std::thread::current,), || ()).unwrap().0.0.id(), worker);
	assert_eq!(lane_ids(&mut alley), [0]);
}

#[test]
fn join_waits_for_borrowed_worker_after_caller_panics() {
	let mut alley = alley(1);
	let mut finished = false;
	let (release, released) = mpsc::channel();
	let finished_ref = &mut finished;
	let result = alley.join(
		(move || { recv(&released); sleep(Duration::from_millis(10)); *finished_ref = true; },),
		|| { release.send(()).unwrap(); panic!("caller failed"); },
	);
	assert!(result.is_err() && finished);
	assert_eq!(alley.join((|| 2,), || 3).unwrap(), ((2,), 3));
}

#[test]
fn join_runs_different_jobs_on_separate_workers_and_returns_them_in_order() {
	let caller = tid();
	let ((tx1, rx1), (tx2, rx2)) = (mpsc::channel(), mpsc::channel());
	let ((text, (number, second)), local) = alley(2).join(
		(
			move || { tx1.send(()).unwrap(); recv(&rx2); String::from("storage") },
			move || { tx2.send(()).unwrap(); recv(&rx1); (4_u32, tid()) },
		),
		|| NotSend::new(5),
	).unwrap();
	assert_eq!((text.as_str(), number, local), ("storage", 4, NotSend::new(5)));
	assert_ne!(second, caller);
}

#[test]
fn join_runs_every_job_when_there_are_more_jobs_than_workers() {
	let mut first = 0;
	let first_ref = &mut first;
	let result = alley(1).join((move || { *first_ref = 1; 10 }, || 20, || 30, || 40), || ()).unwrap();
	assert_eq!((result, first), (((10, 20, 30, 40), ()), 1));
}

#[test]
fn resource_lanes_overlap_caller_and_remain_reusable_after_panics() {
	for panic_lane in [None, Some(0), Some(1), Some(2)] {
		let mut alley = alley(2);
		let (mut first, mut second, barrier, caller, local) = (None, None, Barrier::new(3), tid(), NotSend::new(7));
		let result = alley.join_with_mut(
			(&mut first, &mut second),
			|lane, (a, b)| {
				lane.only_one_runs_mut(a, |v| { *v = Some(tid()); barrier.wait(); assert_ne!(panic_lane, Some(0), "first worker failed"); });
				lane.only_one_runs_mut(b, |v| { *v = Some(tid()); barrier.wait(); assert_ne!(panic_lane, Some(1), "second worker failed"); });
			},
			|| { barrier.wait(); assert_eq!(tid(), caller); assert_ne!(panic_lane, Some(2), "caller failed"); local },
		);
		assert!(first != second && first != Some(caller) && second != Some(caller));
		assert_eq!(result.is_err(), panic_lane.is_some());
		if let Ok(value) = result { assert_eq!(value, NotSend::new(7)); }
		assert_eq!(lane_ids(&mut alley), [0, 1]);
	}
}

#[test]
fn resource_join_runs_all_initializers_on_a_single_available_lane() {
	let (mut first, mut second) = (0, 0);
	alley(1).join_with_mut(
		(&mut first, &mut second),
		|lane, (a, b)| {
			lane.only_one_runs_mut(a, |v| *v = 4);
			lane.only_one_runs_mut(b, |v| *v = 9);
		},
		|| (),
	).unwrap();
	assert_eq!((first, second), (4, 9));
}

#[test]
fn beside_overlaps_a_job_with_dispatches_on_every_lane() {
	let (barrier, borrowed, local) = (Barrier::new(4), AtomicUsize::new(0), NotSend::new(7));
	let (job, (lanes, returned)) = alley(3).beside(
		|| { barrier.wait(); borrowed.fetch_add(1, Ordering::Relaxed); 11 },
		|alley| (ok(alley.execute(|lane| { barrier.wait(); lane.idx() })), local),
	).unwrap();
	assert_eq!((job, returned, borrowed.into_inner()), (11, local, 1));
	assert_eq!(lanes, [0, 1, 2]);
}

#[test]
fn beside_waits_for_the_job_after_the_caller_panics_and_stays_usable() {
	let mut alley = alley(2);
	let finished = AtomicBool::new(false);
	let result = alley.beside(
		|| { sleep(Duration::from_millis(20)); finished.store(true, Ordering::Release); },
		|_| panic!("caller failure"),
	);
	assert!(result.is_err() && finished.load(Ordering::Acquire));
	assert_eq!(alley.beside(|| 1, |_| 2).unwrap(), (1, 2));
}

#[test]
fn beside_returns_the_panic_of_its_job_after_the_caller_finished() {
	let mut alley = alley(2);
	let finished = AtomicBool::new(false);
	let result = alley.beside(|| panic!("job failure"), |_| finished.store(true, Ordering::Release));
	assert!(result.is_err() && finished.load(Ordering::Acquire));
	assert_eq!(lane_ids(&mut alley), [0, 1]);
}

#[test]
fn a_dispatch_that_needs_the_busy_worker_fails_inside_beside() {
	let mut alley = alley(2);
	assert!(alley.beside(|| (), |alley| alley.join((|| (),), || ()).map(|_| ())).is_err());
	assert_eq!(alley.join((|| 3,), || 4).unwrap(), ((3,), 4));
}

#[test]
fn execute_returns_one_ordered_value_per_lane() {
	assert_eq!(ok(alley(4).execute(|lane| lane.idx() * 10)), [0, 10, 20, 30]);
}

#[test]
fn execute_runs_the_first_lane_on_the_calling_thread() {
	let caller = tid();
	let threads = ok(alley(3).execute(|_| tid()));
	assert_eq!(threads[0], caller);
	assert!(threads[1..].iter().all(|&t| t != caller) && threads[1] != threads[2]);
}

#[test]
fn execute_with_caller_overlaps_every_lane_with_caller_bound_work() {
	let (barrier, caller, local) = (Barrier::new(4), tid(), NotSend::new(7));
	let (lanes, returned) = alley(3).execute_with_caller(
		|lane| { barrier.wait(); assert_ne!(tid(), caller); lane.idx() },
		|| { barrier.wait(); assert_eq!(tid(), caller); local },
	).unwrap_or_else(|p| resume_unwind(p));
	assert_eq!((lanes, returned), (vec![0, 1, 2], NotSend::new(7)));
}

#[test]
fn execute_with_caller_waits_for_the_caller_after_a_lane_panics() {
	let mut alley = alley(2);
	let mut finished = false;
	let result = alley.execute_with_caller(
		|lane| assert_ne!(lane.idx(), 0, "expected lane panic"),
		|| { sleep(Duration::from_millis(10)); finished = true; },
	);
	assert!(result.is_err() && finished);
	assert_eq!(lane_ids(&mut alley), [0, 1]);
}

#[test]
fn execute_waits_for_all_lanes_after_a_panic_and_remains_reusable() {
	let mut alley = alley(4);
	let (started, completed) = (Barrier::new(4), AtomicUsize::new(0));
	let result = alley.execute(|lane| {
		started.wait();
		assert_ne!(lane.idx(), 0, "expected lane panic");
		sleep(Duration::from_millis(10));
		completed.fetch_add(1, Ordering::Relaxed);
		lane.idx()
	});
	assert!(result.is_err());
	assert_eq!(completed.into_inner(), 3);
	assert_eq!(lane_ids(&mut alley), [0, 1, 2, 3]);
}

#[test]
fn a_failed_dispatch_returns_the_panic_of_the_lane_that_failed_it() {
	let result = alley(4).execute(|lane| {
		if lane.idx() == 2 { panic!("expected lane panic"); }
		let _ = lane.each(|| ());
	});
	assert_eq!(crate::core::execution::alley::split::tests::message(result.unwrap_err()), "expected lane panic");
}

#[test]
fn each_partition_receives_its_lane_index() {
	let mut counters = [0; 10];
	alley(3).for_each_mut(&mut counters, 3, |lane, part| part.fill(lane.idx()));
	assert_eq!(counters, [0, 0, 0, 0, 1, 1, 1, 2, 2, 2]);
}

#[test]
fn a_lane_count_splits_the_items_among_that_many_lanes() {
	let mut counters = [usize::MAX; 10];
	alley(3).for_each_mut(&mut counters, 2, |lane, part| part.fill(lane.idx()));
	assert_eq!(counters, [0, 0, 0, 0, 0, 1, 1, 1, 1, 1]);
}

#[test]
fn only_one_runs() {
	let (first, second) = (AtomicUsize::new(0), AtomicUsize::new(0));
	ok(alley(8).execute(|lane| {
		lane.only_one_runs(|| { first.fetch_add(1, Ordering::Relaxed); });
		lane.only_one_runs(|| { second.fetch_add(1, Ordering::Relaxed); });
	}));
	assert_eq!((first.into_inner(), second.into_inner()), (1, 1));
}

#[test]
fn limited_parallelism_runs_on_as_many_lanes_as_its_limit() {
	let limits = [3, 5, 0, usize::MAX];
	let runs = limits.map(|_| AtomicUsize::new(0));
	ok(alley(8).execute(|lane| {
		for (limit, count) in limits.into_iter().zip(&runs) {
			lane.with_limited_parallelism(limit, || { count.fetch_add(1, Ordering::Relaxed); });
			let _ = lane.each(|| ());
		}
	}));
	assert_eq!(runs.map(AtomicUsize::into_inner), [3, 5, 0, 8]);
}

#[test]
fn a_claim_goes_to_the_first_lane_to_reach_it() {
	let ran_on = AtomicUsize::new(usize::MAX);
	ok(alley(4).execute(|lane| {
		let idx = lane.idx();
		if idx != 2 { wait_until(|| ran_on.load(Ordering::Acquire) != usize::MAX); }
		lane.only_one_runs(|| ran_on.store(idx, Ordering::Release));
	}));
	assert_eq!(ran_on.into_inner(), 2);
}

#[test]
fn broadcast() {
	let (sum, inits) = (AtomicUsize::new(0), AtomicUsize::new(0));
	ok(alley(8).execute(|lane| {
		let a = lane.broadcast(|| { inits.fetch_add(1, Ordering::Relaxed); 1usize });
		let b = lane.broadcast(|| { inits.fetch_add(1, Ordering::Relaxed); 2u16 });
		sum.fetch_add(a + usize::from(b), Ordering::Relaxed);
	}));
	assert_eq!((inits.into_inner(), sum.into_inner()), (2, 24));
}

#[test]
fn a_busy_lane_holds_up_no_broadcast() {
	let ran_on = AtomicUsize::new(usize::MAX);
	let values = ok(alley(4).execute(|lane| {
		let idx = lane.idx();
		if idx == 0 { wait_until(|| ran_on.load(Ordering::Acquire) != usize::MAX); }
		lane.broadcast(|| { ran_on.store(idx, Ordering::Release); idx })
	}));
	let ran_on = ran_on.into_inner();
	assert_ne!(ran_on, 0);
	assert_eq!(values, [ran_on; 4]);
}

#[test]
fn a_busy_lane_holds_up_no_lane_that_enters_a_shared_stage() {
	let (mut value, entered) = (7usize, AtomicUsize::new(0));
	let others_first = ok(alley(4).execute_phased(&mut value, 4, |lane, value| {
		if lane.idx() == 0 { wait_until(|| entered.load(Ordering::Acquire) == 3); }
		let first = entered.load(Ordering::Acquire) == 3;
		let _ = lane.each_ref(value, |v, _| { assert_eq!(*v, 7); entered.fetch_add(1, Ordering::AcqRel); });
		first
	}));
	assert!(others_first[0]);
}

#[test]
fn no_lane_reaches_the_resource_while_another_runs_an_exclusive_stage() {
	let mut alley = alley(4);
	let (writing, overlapped, mut value) = (AtomicBool::new(false), AtomicBool::new(false), 0usize);
	for writer in 0..4 {
		assert!(alley.execute_phased(&mut value, 4, |lane, value| {
			if lane.idx() == writer {
				lane.broadcast_mut(value, |v| {
					writing.store(true, Ordering::SeqCst);
					sleep(Duration::from_millis(1));
					*v += 1;
					writing.store(false, Ordering::SeqCst);
				});
			} else {
				let _ = lane.each_ref(value, |_, _| {
					for _ in 0..2 {
						if writing.load(Ordering::SeqCst) { overlapped.store(true, Ordering::SeqCst); }
						sleep(Duration::from_millis(1));
					}
				});
			}
		}).is_err());
	}
	assert!(!overlapped.load(Ordering::SeqCst));
}

#[test]
fn broadcast_panic_releases_waiting_lanes() {
	let mut alley = alley(8);
	assert!(alley.execute(|lane| { let _: usize = lane.broadcast(|| panic!("expected broadcast panic")); }).is_err());
	let completed = AtomicUsize::new(0);
	ok(alley.execute(|_| { completed.fetch_add(1, Ordering::Relaxed); }));
	assert_eq!(completed.into_inner(), 8);
}

#[test]
fn each() {
	let (sum, inits) = (AtomicUsize::new(0), AtomicUsize::new(0));
	ok(alley(8).execute(|lane| {
		let idx = lane.idx();
		let all = lane.each(|| { inits.fetch_add(1, Ordering::Relaxed); 1usize });
		assert!(lane.each(|| idx).eq(0..8));
		sum.fetch_add(all.sum::<usize>(), Ordering::Relaxed);
	}));
	assert_eq!((inits.into_inner(), sum.into_inner()), (8, 64));
}

#[test]
fn each_iterates_small_and_full_padded_values_in_lane_order() {
	#[derive(Copy, Clone, Debug, Eq, PartialEq)]
	struct Value64([u8; 64]);

	ok(alley(8).execute(|lane| {
		let idx = lane.idx();
		let mut small = lane.each(|| idx as u8);
		let full = lane.each(|| Value64([idx as u8; 64]));
		assert_eq!(small.size_hint(), (8, Some(8)));
		assert!(small.clone().eq(0..8));
		assert_eq!((small.nth(2), small.len()), (Some(2), 5));
		assert!(full.enumerate().all(|(i, v)| v == Value64([i as u8; 64])));
	}));
}

#[test]
fn each_keeps_values_for_any_number_of_lanes() {
	let counts = ok(alley(66).execute(|lane| {
		let idx = lane.idx();
		assert!(lane.each(|| idx).eq(0..66));
		lane.broadcast(|| 66usize)
	}));
	assert_eq!(counts, [66; 66]);
}

#[test]
fn collective_operation_mismatch_releases_waiting_lanes() {
	assert!(alley(8).execute(|lane| {
		if lane.idx() == 0 { let _ = lane.broadcast(|| 1usize); } else { let _ = lane.each(|| 1usize); }
	}).is_err());
}

#[test]
fn lanes_that_mix_each_with_each_ref_fail_the_dispatch() {
	let (mut alley, mut value) = (alley(4), 0usize);
	for plain in [0, 2] {
		assert!(alley.execute_phased(&mut value, 4, |lane, value| {
			if lane.idx() == plain { let _ = lane.each(|| ()); } else { let _ = lane.each_ref(value, |_, _| ()); }
		}).is_err());
	}
}

#[test]
fn a_lane_that_leaves_a_section_early_keeps_its_values_for_the_lanes_behind_it() {
	ok(alley(3).execute(|lane| {
		let idx = lane.idx();
		for round in 0..30 {
			let values = lane.each(|| { if idx == 1 { sleep(Duration::from_micros(50)); } idx * 100 + round });
			assert!(values.eq([round, 100 + round, 200 + round]));
		}
	}));
}

#[test]
fn lanes_that_disagree_on_a_value_type_fail_the_dispatch() {
	assert!(alley(8).execute(|lane| {
		if lane.idx() == 0 { let _ = lane.each(|| 1u64); } else { let _ = lane.each(|| 1usize); }
	}).is_err());
}

#[test]
fn lanes_that_disagree_on_whether_a_section_has_a_value_fail_the_dispatch() {
	assert!(alley(8).execute(|lane| {
		if lane.idx() == 0 { lane.broadcast(|| ()); } else { let _ = lane.broadcast(|| 1usize); }
	}).is_err());
}

#[test]
fn a_lane_that_enters_a_broadcast_late_with_another_kind_of_value_fails_the_dispatch() {
	let mut alley = alley(2);
	for late_has_value in [false, true] {
		let ahead = AtomicUsize::new(0);
		assert!(alley.execute(|lane| {
			if lane.idx() == 0 {
				if !late_has_value { let _ = lane.broadcast(|| 1usize); let _ = lane.broadcast(|| 1usize); } else { lane.broadcast(|| ()); lane.broadcast(|| ()); }
				ahead.store(1, Ordering::Release);
			} else {
				while ahead.load(Ordering::Acquire) == 0 { std::thread::yield_now(); }
				if late_has_value { let _ = lane.broadcast(|| 1usize); } else { lane.broadcast(|| ()); }
			}
		}).is_err());
	}
}

#[test]
fn a_lane_that_panics_between_sections_fails_the_dispatch() {
	let mut alley = alley(4);
	assert!(alley.execute(|lane| { assert_ne!(lane.idx(), 3, "expected lane panic"); let _ = lane.each(|| ()); }).is_err());
	assert_eq!(lane_ids(&mut alley), [0, 1, 2, 3]);
}

#[test]
fn lanes_that_run_different_numbers_of_sections_fail_the_dispatch() {
	let mut alley = alley(4);
	for short in [0, 2] {
		assert!(alley.execute(|lane| { let _ = lane.each(|| ()); if lane.idx() != short { let _ = lane.each(|| ()); } }).is_err());
	}
}

#[test]
fn a_lane_that_catches_the_failure_of_its_dispatch_runs_no_further_section() {
	let ran = AtomicUsize::new(0);
	let result = alley(2).execute(|lane| {
		let caught = catch_unwind(AssertUnwindSafe(|| {
			if lane.idx() == 0 { let _ = lane.each(|| 1usize); } else { let _ = lane.broadcast(|| 1usize); }
		}));
		if caught.is_err() { lane.broadcast(|| { ran.fetch_add(1, Ordering::Relaxed); }); }
	});
	assert!(result.is_err() && ran.into_inner() == 0);
}

#[test]
fn a_dispatch_runs_any_number_of_sections_without_values() {
	let (broadcasts, eaches) = (AtomicUsize::new(0), AtomicUsize::new(0));
	ok(alley(4).execute(|lane| {
		for _ in 0..1_000 {
			lane.broadcast(|| { broadcasts.fetch_add(1, Ordering::Relaxed); });
			assert_eq!(lane.each(|| { eaches.fetch_add(1, Ordering::Relaxed); }).len(), 4);
		}
		assert_eq!(lane.broadcast(|| 7usize), 7);
	}));
	assert_eq!((broadcasts.into_inner(), eaches.into_inner()), (1_000, 4_000));
}

#[test]
fn a_dispatch_fails_when_it_runs_out_of_room_for_values() {
	assert!(alley(4).execute(|lane| { for v in 0..33usize { let _ = lane.broadcast(|| v); } }).is_err());
}

#[test]
fn each_shared_balances_uneven_and_empty_partitions() {
	let values = [1usize, 2, 3];
	ok(alley(5).execute(|lane| {
		assert!(lane.each_shared(&values, <[usize]>::len).eq([1, 1, 1, 0, 0]));
		assert!(lane.each_shared(&values, |p| p.iter().sum::<usize>()).eq([1, 2, 3, 0, 0]));
	}));
}

#[test]
fn each_shared_mut() {
	let (total, mut values) = (AtomicUsize::new(0), vec![0; 16]);
	alley(8).execute_shared_mut(&mut values, |lane| {
		let idx = lane.idx();
		let all = lane.each_shared_mut(|part| {
			for (i, v) in part.iter_mut().enumerate() { *v = idx * 2 + i + 1; }
			part.iter().sum::<usize>()
		});
		lane.only_one_runs(|| { total.fetch_add(all.sum::<usize>(), Ordering::Relaxed); });
	});
	assert_eq!(values, (1..=16).collect::<Vec<_>>());
	assert_eq!(total.into_inner(), 136);
}

#[test]
fn phased_resource_alternates_exclusive_and_shared_stages() {
	let (mut values, writers) = (Vec::new(), AtomicUsize::new(0));
	let totals = ok(alley(4).execute_phased(&mut values, 4, |lane, values| {
		let count = lane.broadcast_mut(values, |v| { writers.fetch_add(1, Ordering::Relaxed); v.extend(1..=10usize); v.len() });
		let total = lane.each_ref(values, |v, lane| { assert_eq!(v.len(), count); lane.share(v).iter().sum::<usize>() }).sum::<usize>();
		lane.broadcast_mut(values, |v| { v.push(total); total })
	}));
	assert_eq!((writers.into_inner(), values.len(), values[10]), (1, 11, 55));
	assert_eq!(totals, [55; 4]);
}

#[test]
fn phased_stages_without_values_alternate_any_number_of_times() {
	let (mut values, seen) = (vec![0usize; 64], AtomicUsize::new(0));
	ok(alley(4).execute_phased(&mut values, 4, |lane, values| {
		for round in 0..500 {
			lane.broadcast_mut(values, |v| v.fill(round));
			let _ = lane.each_ref(values, |v, lane| {
				let share = lane.share(v);
				assert!(share.iter().all(|&x| x == round));
				seen.fetch_add(share.len(), Ordering::Relaxed);
			});
		}
	}));
	assert_eq!((seen.into_inner(), values), (500 * 64, vec![499; 64]));
}

#[test]
fn phased_exclusive_stage_panic_releases_waiting_lanes() {
	let (mut alley, mut value) = (alley(4), 0usize);
	assert!(alley.execute_phased(&mut value, 4, |lane, v| {
		let _: usize = lane.broadcast_mut(v, |_| panic!("expected exclusive stage panic"));
	}).is_err());
	assert_eq!(lane_ids(&mut alley), [0, 1, 2, 3]);
}

#[test]
fn a_phased_dispatch_of_one_lane_runs_on_the_calling_thread() {
	let (mut alley, mut value) = (alley(4), 0usize);
	let threads = ok(alley.execute_phased(&mut value, 1, |lane, v| {
		lane.broadcast_mut(v, |v| *v += 1);
		let _ = lane.each_ref(v, |v, _| assert_eq!(*v, 1));
		tid()
	}));
	assert_eq!((threads, value), (vec![tid()], 1));
	assert!(alley.execute_phased(&mut value, 1, |_, _| panic!("expected lane panic")).is_err());
	assert_eq!(lane_ids(&mut alley), [0, 1, 2, 3]);
}

#[test]
fn phased_dispatch_runs_only_the_lanes_it_is_given() {
	let (mut alley, values) = (alley(4), (1..=10usize).collect::<Vec<_>>());
	for (lanes, running) in [(1, 1), (2, 2), (4, 4), (9, 4)] {
		let mut shared = values.clone();
		let sums = ok(alley.execute_phased(&mut shared, lanes, |lane, v| {
			let sums = lane.each_ref(v, |v, lane| lane.share(v).iter().sum::<usize>());
			let (count, total) = sums.fold((0, 0), |(c, t), s| (c + 1, t + s));
			(lane.idx(), count, total)
		}));
		assert_eq!(sums, (0..running).map(|lane| (lane, running, 55)).collect::<Vec<_>>());
	}
}

#[test]
fn mutable_resources_use_round_robin_stable_owner_lanes() {
	let (mut a, mut b, mut c, mut d, mut history) = (usize::MAX, usize::MAX, usize::MAX, usize::MAX, Vec::new());
	ok(alley(3).execute_with_mut((&mut a, &mut b, &mut c, &mut d, &mut history), |lane, (a, b, c, d, h)| {
		let idx = lane.idx();
		for slot in [a, b, c, d] { let _ = lane.only_one_runs_mut(slot, |owner| *owner = idx); }
		let _ = lane.only_one_runs_mut(h, |v| v.push((idx, 1)));
		let _ = lane.only_one_runs_mut(h, |v| v.push((idx, 2)));
	}));
	assert_eq!([a, b, c, d], [0, 1, 2, 0]);
	assert_eq!(history, [(1, 1), (1, 2)]);
}
