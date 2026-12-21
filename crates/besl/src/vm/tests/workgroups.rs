//! Tests of workgroup storage, subgroup collectives, barriers, and atomics.

use super::*;

#[test]
fn compute_subgroup_collectives_partition_two_subgroups_and_preserve_masks() {
	let executable = compile_source(
		r#"
		Result: struct { values: u32[64], floats: f32[64], lane_indices: u32[64] }
		result: descriptor<{ type: Result, binding: 0, access: read_write }>;
		main: fn () -> void {
			let lane: u32 = thread_idx();
			let active: vec4u = subgroup_ballot((lane & 3) != 0);
			let leader: u32 = subgroup_ballot_find_lsb(active);
			let leader_lane: u32 = subgroup_broadcast_u32(lane, leader);
			let leader_float: f32 = subgroup_broadcast_f32(f32(lane) * 0.5, leader);
			let removed: vec4u = subgroup_ballot((lane & 7) == 1);
			let remaining: vec4u = subgroup_ballot_and_not(active, removed);
			when subgroup_ballot_any(remaining) {
				true => {
					result.values[lane] = leader_lane + subgroup_ballot_count(remaining);
					result.floats[lane] = leader_float;
					result.lane_indices[lane] = subgroup_lane_index();
				}
				false => {}
			}
		}"#,
	);
	let result = run_workgroup_slot(&executable, 0, &indexed_lanes(64));
	for lane in 0..64 {
		let (expected_val, expected_f, expected_idx) = if lane < 32 {
			(21, 0.5, lane as u32)
		} else {
			(53, 16.5, (lane - 32) as u32)
		};
		assert_eq!(result.read(Place::from("values").at(lane)), Ok(Value::U32(expected_val)));
		assert_eq!(result.read(Place::from("floats").at(lane)), Ok(Value::F32(expected_f)));
		assert_eq!(result.read(Place::from("lane_indices").at(lane)), Ok(Value::U32(expected_idx)));
	}
}

#[test]
fn subgroup_exclusive_count_counts_earlier_active_lanes() {
	let executable = compile_source(
		r#"
		Result: struct { values: u32[64] }
		result: descriptor<{ type: Result, binding: 0, access: read_write }>;
		main: fn () -> void {
			let lane: u32 = thread_idx();
			result.values[lane] = subgroup_exclusive_count((lane & 1) != 0 && (lane & 31) != 3);
		}"#,
	);
	let result = run_workgroup_slot(&executable, 0, &indexed_lanes(64));
	for lane in 0..64u32 {
		let local = lane & 31;
		let expected = local / 2 - u32::from(local > 3);
		assert_eq!(result.read(Place::from("values").at(lane as usize)), Ok(Value::U32(expected)), "lane {lane}");
	}
}

#[test]
fn compute_collectives_in_called_functions_meet_their_peers() {
	let executable = compile_source(
		r#"
		Result: struct { values: u32[64] }
		result: descriptor<{ type: Result, binding: 0, access: read_write }>;
		shared: workgroup<u32, 64>;
		odd_lanes_before: fn (lane: u32) -> u32 {
			let odd: vec4u = subgroup_ballot((lane & 1) != 0);
			let leader: u32 = subgroup_broadcast_u32(lane, subgroup_ballot_find_lsb(odd));
			return subgroup_ballot_count(odd) * 100 + leader;
		}
		exchange: fn (lane: u32) -> u32 {
			shared[lane] = lane;
			workgroup_barrier();
			return shared[63 - lane] * 10000 + odd_lanes_before(lane);
		}
		main: fn () -> void { let lane: u32 = thread_idx(); result.values[lane] = exchange(lane); }"#,
	);
	let result = run_workgroup_slot(&executable, 0, &indexed_lanes(64));
	for lane in 0..64u32 {
		let leader = if lane < 32 { 1 } else { 33 };
		assert_eq!(
			result.read(Place::from("values").at(lane as usize)),
			Ok(Value::U32((63 - lane) * 10000 + 1600 + leader)),
			"lane {lane}"
		);
	}
}

#[test]
fn compute_subgroup_collectives_reject_divergent_lanes() {
	let executable = compile_source(
		"main: fn () -> void { when thread_idx() == 0 { true => { let mask: vec4u = subgroup_ballot(true); mask; } false => {} } }",
	);
	let mut descriptors = executable.bindings();
	let error = executable
		.run_workgroup(&mut descriptors, &ExecutionConfig::default(), &indexed_lanes(2))
		.unwrap_err();
	assert!(matches!(error, VmError::DivergentSubgroupCollective { lane: 1, found_instruction: None, .. }));
}

#[test]
fn compute_subgroup_shuffle_xor_reads_the_masked_lane_of_each_subgroup() {
	let executable = compile_source(
		r#"
		Result: struct { near: f32[64], far: f32[64] }
		result: descriptor<{ type: Result, binding: 0, access: read_write }>;
		main: fn () -> void {
			let lane: u32 = thread_idx();
			result.near[lane] = subgroup_shuffle_xor_f32(f32(lane), 1);
			result.far[lane] = subgroup_shuffle_xor_f32(f32(lane) * 0.5, 18);
		}"#,
	);
	let result = run_workgroup_slot(&executable, 0, &indexed_lanes(64));
	for lane in 0..64usize {
		assert_eq!(result.read(Place::from("near").at(lane)), Ok(Value::F32((lane ^ 1) as f32)));
		assert_eq!(result.read(Place::from("far").at(lane)), Ok(Value::F32((lane ^ 18) as f32 * 0.5)));
	}
}

#[test]
fn compute_subgroup_shuffle_xor_rejects_divergent_masks_and_inactive_sources() {
	let run = |mask: &str| {
		let executable = compile_source(&format!(
			"main: fn () -> void {{ let shuffled: f32 = subgroup_shuffle_xor_f32(1.0, {mask}); shuffled; }}"
		));
		let mut descriptors = executable.bindings();
		executable.run_workgroup(&mut descriptors, &ExecutionConfig::default(), &indexed_lanes(4))
	};
	assert_eq!(run("1 + thread_idx() / 2"), Err(VmError::DivergentSubgroupShuffleMask { lane: 2, expected: 1, found: 2 }));
	assert_eq!(run("4"), Err(VmError::SubgroupShuffleSourceInactive { lane: 0, source_lane: 4 }));
}

#[test]
fn compute_workgroup_array_shares_values_across_a_barrier() {
	let executable = compile_source(
		r#"
		Result: struct { values: u32[2] }
		result: descriptor<{ type: Result, binding: 0, access: read_write }>;
		scratch: workgroup<u32, 2>;
		main: fn () -> void {
			let lane: u32 = thread_idx();
			scratch[lane] = lane + 10;
			workgroup_barrier();
			result.values[lane] = scratch[1 - lane];
		}"#,
	);
	let result = run_workgroup_slot(&executable, 0, &indexed_lanes(2));
	assert_eq!(result.read(0), Ok(Value::U32(11)));
	assert_eq!(result.read(1), Ok(Value::U32(10)));
}

#[test]
fn atomic_compare_exchange_returns_previous_value_on_success_and_failure() {
	let executable = compile_source(
		r#"
		Result: struct { previous: u32[2], observed: u32[2] }
		result: descriptor<{ type: Result, binding: 0, access: read_write }>;
		shared_value: workgroup<atomicu32>;
		main: fn () -> void {
			let lane: u32 = thread_idx();
			when lane == 0 { true => { atomic_store(shared_value, 5); } false => {} }
			workgroup_barrier();
			result.previous[lane] = atomic_compare_exchange(shared_value, 5, 9);
			result.observed[lane] = atomic_load(shared_value);
		}"#,
	);
	let result = run_workgroup_slot(&executable, 0, &indexed_lanes(2));
	assert_eq!(result.read(Place::from("previous").at(0)), Ok(Value::U32(5)));
	assert_eq!(result.read(Place::from("previous").at(1)), Ok(Value::U32(9)));
	assert_eq!(result.read(Place::from("observed").at(0)), Ok(Value::U32(9)));
	assert_eq!(result.read(Place::from("observed").at(1)), Ok(Value::U32(9)));
}

#[test]
fn relaxed_integer_atomics_return_previous_values_for_signed_and_unsigned_storage() {
	let executable = compile_source(
		r#"
		Result: struct { unsigned_previous: u32[10], signed_previous: i32[10], unsigned_final: u32, signed_final: i32 }
		result: descriptor<{ type: Result, binding: 0, access: read_write }>;
		shared_unsigned: workgroup<atomicu32>;
		shared_signed: workgroup<atomici32>;
		main: fn () -> void {
			let n10: i32 = 0 - 10; let n5: i32 = 0 - 5; let n2: i32 = 0 - 2; let n9: i32 = 0 - 9;
			let s3: i32 = 3; let s4: i32 = 4; let s7: i32 = 7; let s8: i32 = 8; let s15: i32 = 15; let s20: i32 = 20;
			atomic_store(shared_unsigned, 10);
			result.unsigned_previous[0] = atomic_load(shared_unsigned);
			result.unsigned_previous[1] = atomic_exchange(shared_unsigned, 20);
			result.unsigned_previous[2] = atomic_add(shared_unsigned, 5);
			result.unsigned_previous[3] = atomic_sub(shared_unsigned, 3);
			result.unsigned_previous[4] = atomic_min(shared_unsigned, 30);
			result.unsigned_previous[5] = atomic_max(shared_unsigned, 40);
			result.unsigned_previous[6] = atomic_and(shared_unsigned, 15);
			result.unsigned_previous[7] = atomic_or(shared_unsigned, 3);
			result.unsigned_previous[8] = atomic_xor(shared_unsigned, 1);
			result.unsigned_previous[9] = atomic_compare_exchange(shared_unsigned, 10, 77);
			result.unsigned_final = atomic_load(shared_unsigned);

			atomic_store(shared_signed, n10);
			result.signed_previous[0] = atomic_load(shared_signed);
			result.signed_previous[1] = atomic_exchange(shared_signed, s20);
			result.signed_previous[2] = atomic_add(shared_signed, n5);
			result.signed_previous[3] = atomic_sub(shared_signed, s3);
			result.signed_previous[4] = atomic_min(shared_signed, n2);
			result.signed_previous[5] = atomic_max(shared_signed, s4);
			result.signed_previous[6] = atomic_and(shared_signed, s7);
			result.signed_previous[7] = atomic_or(shared_signed, s8);
			result.signed_previous[8] = atomic_xor(shared_signed, s3);
			result.signed_previous[9] = atomic_compare_exchange(shared_signed, s15, n9);
			result.signed_final = atomic_load(shared_signed);
		}"#,
	);
	let result = run_workgroup_slot(&executable, 0, &[Lane::default()]);
	for (i, expected) in [10, 10, 20, 25, 22, 22, 40, 8, 11, 10].into_iter().enumerate() {
		assert_eq!(result.read(Place::from("unsigned_previous").at(i)), Ok(Value::U32(expected)));
	}
	for (i, expected) in [-10, -10, 20, 15, 12, -2, 4, 4, 12, 15].into_iter().enumerate() {
		assert_eq!(result.read(Place::from("signed_previous").at(i)), Ok(Value::I32(expected)));
	}
	assert_members(&result, &[("unsigned_final", Value::U32(77)), ("signed_final", Value::I32(-9))]);
}

#[test]
fn relaxed_integer_atomics_update_signed_and_unsigned_buffer_members() {
	let executable = compile_source(
		r#"
		State: struct { unsigned_value: atomicu32, signed_value: atomici32, unsigned_previous: u32[2], signed_previous: i32[2] }
		state: descriptor<{ type: State, binding: 0, access: read_write }>;
		main: fn () -> void {
			let n10: i32 = 0 - 10; let n5: i32 = 0 - 5;
			atomic_store(state.unsigned_value, 10);
			state.unsigned_previous[0] = atomic_add(state.unsigned_value, 5);
			state.unsigned_previous[1] = atomic_compare_exchange(state.unsigned_value, 15, 77);
			atomic_store(state.signed_value, n10);
			state.signed_previous[0] = atomic_add(state.signed_value, n5);
			state.signed_previous[1] = atomic_compare_exchange(state.signed_value, n10 + n5, n10);
		}"#,
	);
	let state = run_slot(&executable, 0);
	assert_eq!(state.read(Place::from("unsigned_previous").at(0)), Ok(Value::U32(10)));
	assert_eq!(state.read(Place::from("unsigned_previous").at(1)), Ok(Value::U32(15)));
	assert_eq!(state.read("unsigned_value"), Ok(Value::U32(77)));
	assert_eq!(state.read(Place::from("signed_previous").at(0)), Ok(Value::I32(-10)));
	assert_eq!(state.read(Place::from("signed_previous").at(1)), Ok(Value::I32(-15)));
	assert_eq!(state.read("signed_value"), Ok(Value::I32(-10)));
}

#[test]
fn compute_workgroup_array_rejects_out_of_bounds_indices() {
	let executable = compile_source("scratch: workgroup<u32, 2>; main: fn () -> void { scratch[2] = 7; }");
	let mut descriptors = executable.bindings();
	let error = executable
		.run_workgroup(&mut descriptors, &ExecutionConfig::default(), &[Lane::default()])
		.unwrap_err();
	assert_eq!(error, VmError::WorkgroupIndexOutOfBounds { name: "scratch".to_string(), index: 2, count: 2 });
}

#[test]
fn single_invocation_execution_preserves_barriers_in_called_functions() {
	let executable = compile_source("wait_for_peers: fn () -> void { workgroup_barrier(); } main: fn () -> void { wait_for_peers(); }");
	let mut descriptors = executable.bindings();
	executable.run_main(&mut descriptors).unwrap();
}
