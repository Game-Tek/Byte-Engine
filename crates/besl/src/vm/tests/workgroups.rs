//! Tests of workgroup storage, subgroup collectives, barriers, and atomics.

use super::*;

#[test]
fn compute_subgroup_collectives_partition_two_subgroups_and_preserve_masks() {
	let builtins = crate::Builtins::new();
	let executable = compile_test_program(
		r#"
		Result: struct {
			values: u32[64],
			floats: f32[64],
			lane_indices: u32[64],
		}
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
		}
		"#,
		crate::Program::new(&builtins),
	);
	let mut result = executable.buffer(ResourceSlot::new(0));
	let lanes = (0..64)
		.map(|lane| Lane {
			thread_idx: lane,
			..Lane::default()
		})
		.collect::<Vec<_>>();
	let mut descriptors = executable.bindings();
	descriptors.bind_buffer(ResourceSlot::new(0), &mut result);
	executable
		.run_workgroup(&mut descriptors, &ExecutionConfig::default(), &lanes)
		.expect("Subgroup mask execution failed. The most likely cause is broken per-subgroup collective scheduling.");

	for lane in 0..32 {
		assert_eq!(
			result
				.read(Place::from("values").at(lane))
				.expect("Expected first subgroup result"),
			Value::U32(21)
		);
		assert_eq!(result.read(Place::from("floats").at(lane)), Ok(Value::F32(0.5)));
		assert_eq!(result.read(Place::from("lane_indices").at(lane)), Ok(Value::U32(lane as u32)));
	}
	for lane in 32..64 {
		assert_eq!(
			result
				.read(Place::from("values").at(lane))
				.expect("Expected second subgroup result"),
			Value::U32(53)
		);
		assert_eq!(result.read(Place::from("floats").at(lane)), Ok(Value::F32(16.5)));
		assert_eq!(
			result.read(Place::from("lane_indices").at(lane)),
			Ok(Value::U32((lane - 32) as u32))
		);
	}
}

/// Verifies `subgroup_exclusive_count` counts only the true predicates of the lanes below each lane, in each of two
/// subgroups.
#[test]
fn subgroup_exclusive_count_counts_earlier_active_lanes() {
	let builtins = crate::Builtins::new();
	let executable = compile_test_program(
		r#"
		Result: struct {
			values: u32[64],
		}
		result: descriptor<{ type: Result, binding: 0, access: read_write }>;

		main: fn () -> void {
			let lane: u32 = thread_idx();
			// Odd lanes pass, except lane 3 of each subgroup.
			result.values[lane] = subgroup_exclusive_count((lane & 1) != 0 && (lane & 31) != 3);
		}
		"#,
		crate::Program::new(&builtins),
	);
	let mut result = executable.buffer(ResourceSlot::new(0));
	let lanes = (0..64)
		.map(|lane| Lane {
			thread_idx: lane,
			..Lane::default()
		})
		.collect::<Vec<_>>();
	let mut descriptors = executable.bindings();
	descriptors.bind_buffer(ResourceSlot::new(0), &mut result);
	executable
		.run_workgroup(&mut descriptors, &ExecutionConfig::default(), &lanes)
		.expect("Subgroup exclusive count failed. The most likely cause is broken per-subgroup collective scheduling.");

	for lane in 0..64u32 {
		let local = lane & 31;
		// The odd lanes below this one, without lane 3.
		let expected = local / 2 - u32::from(local > 3);
		assert_eq!(result.read(Place::from("values").at(lane as usize)), Ok(Value::U32(expected)), "lane {lane}");
	}
}

/// Verifies collectives and barriers inside called functions, two calls deep, meet their peers and return their values
/// to each lane's caller.
#[test]
fn compute_collectives_in_called_functions_meet_their_peers() {
	let builtins = crate::Builtins::new();
	let executable = compile_test_program(
		r#"
		Result: struct {
			values: u32[64],
		}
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

		main: fn () -> void {
			let lane: u32 = thread_idx();
			result.values[lane] = exchange(lane);
		}
		"#,
		crate::Program::new(&builtins),
	);
	let mut result = executable.buffer(ResourceSlot::new(0));
	let lanes = (0..64)
		.map(|lane| Lane {
			thread_idx: lane,
			..Lane::default()
		})
		.collect::<Vec<_>>();
	let mut descriptors = executable.bindings();
	descriptors.bind_buffer(ResourceSlot::new(0), &mut result);
	executable
		.run_workgroup(&mut descriptors, &ExecutionConfig::default(), &lanes)
		.expect("Collectives in called functions failed. The most likely cause is a lane call stack that lost a frame.");

	for lane in 0..64u32 {
		// Each 32-lane subgroup has 16 odd lanes; its first odd lane is its own lane 1.
		let leader = if lane < 32 { 1 } else { 33 };
		assert_eq!(
			result.read(Place::from("values").at(lane as usize)),
			Ok(Value::U32((63 - lane) * 10000 + 1600 + leader)),
			"Lane {lane}."
		);
	}
}

#[test]
fn compute_subgroup_collectives_reject_divergent_lanes() {
	let builtins = crate::Builtins::new();
	let executable = compile_test_program(
		r#"
		main: fn () -> void {
			when thread_idx() == 0 {
				true => {
					let mask: vec4u = subgroup_ballot(true);
					mask;
				}
				false => {}
			}
		}
		"#,
		crate::Program::new(&builtins),
	);
	let lanes = [
		Lane::default(),
		Lane {
			thread_idx: 1,
			..Lane::default()
		},
	];
	let mut descriptors = executable.bindings();
	let error = executable
		.run_workgroup(&mut descriptors, &ExecutionConfig::default(), &lanes)
		.expect_err(
			"Divergent subgroup collective was accepted. The most likely cause is missing subgroup rendezvous validation.",
		);

	assert!(matches!(
		error,
		VmError::DivergentSubgroupCollective {
			lane: 1,
			found_instruction: None,
			..
		}
	));
}

/// Verifies each lane reads the lane whose index differs by the mask, inside its own subgroup only.
#[test]
fn compute_subgroup_shuffle_xor_reads_the_masked_lane_of_each_subgroup() {
	let builtins = crate::Builtins::new();
	let executable = compile_test_program(
		r#"
		Result: struct {
			near: f32[64],
			far: f32[64],
		}
		result: descriptor<{ type: Result, binding: 0, access: read_write }>;

		main: fn () -> void {
			let lane: u32 = thread_idx();
			result.near[lane] = subgroup_shuffle_xor_f32(f32(lane), 1);
			result.far[lane] = subgroup_shuffle_xor_f32(f32(lane) * 0.5, 18);
		}
		"#,
		crate::Program::new(&builtins),
	);
	let mut result = executable.buffer(ResourceSlot::new(0));
	let lanes = (0..64)
		.map(|lane| Lane {
			thread_idx: lane,
			..Lane::default()
		})
		.collect::<Vec<_>>();
	let mut descriptors = executable.bindings();
	descriptors.bind_buffer(ResourceSlot::new(0), &mut result);
	executable
		.run_workgroup(&mut descriptors, &ExecutionConfig::default(), &lanes)
		.expect("Subgroup shuffle execution failed. The most likely cause is broken per-subgroup collective scheduling.");

	// Lane indices restart in the second subgroup, so a mask never crosses into the other subgroup.
	for lane in 0..64usize {
		assert_eq!(result.read(Place::from("near").at(lane)), Ok(Value::F32((lane ^ 1) as f32)));
		assert_eq!(
			result.read(Place::from("far").at(lane)),
			Ok(Value::F32((lane ^ 18) as f32 * 0.5))
		);
	}
}

/// Verifies a shuffle rejects masks that differ between lanes, which Metal leaves undefined, and masks that reach a
/// lane the subgroup does not run.
#[test]
fn compute_subgroup_shuffle_xor_rejects_divergent_masks_and_inactive_sources() {
	let builtins = crate::Builtins::new();
	let run = |mask: &str| {
		let executable = compile_test_program(
			&format!("main: fn () -> void {{ let shuffled: f32 = subgroup_shuffle_xor_f32(1.0, {mask}); shuffled; }}"),
			crate::Program::new(&builtins),
		);
		let lanes = (0..4)
			.map(|lane| Lane {
				thread_idx: lane,
				..Lane::default()
			})
			.collect::<Vec<_>>();
		let mut descriptors = executable.bindings();
		executable.run_workgroup(&mut descriptors, &ExecutionConfig::default(), &lanes)
	};

	// Lanes 0 and 1 pass mask 1, lanes 2 and 3 pass mask 2.
	assert_eq!(
		run("1 + thread_idx() / 2"),
		Err(VmError::DivergentSubgroupShuffleMask {
			lane: 2,
			expected: 1,
			found: 2,
		})
	);
	assert_eq!(
		run("4"),
		Err(VmError::SubgroupShuffleSourceInactive { lane: 0, source_lane: 4 })
	);
}

#[test]
fn compute_workgroup_array_shares_values_across_a_barrier() {
	let builtins = crate::Builtins::new();
	let executable = compile_test_program(
		r#"
		Result: struct {
			values: u32[2],
		}
		result: descriptor<{ type: Result, binding: 0, access: read_write }>;
		scratch: workgroup<u32, 2>;

		main: fn () -> void {
			let lane: u32 = thread_idx();
			scratch[lane] = lane + 10;
			workgroup_barrier();
			result.values[lane] = scratch[1 - lane];
		}
		"#,
		crate::Program::new(&builtins),
	);
	let mut result = executable.buffer(ResourceSlot::new(0));
	let lanes = [
		Lane::default(),
		Lane {
			thread_idx: 1,
			..Lane::default()
		},
	];
	let mut descriptors = executable.bindings();
	descriptors.bind_buffer(ResourceSlot::new(0), &mut result);
	executable
		.run_workgroup(&mut descriptors, &ExecutionConfig::default(), &lanes)
		.expect(
			"Compute workgroup exchange failed. The most likely cause is broken indexed shared storage or barrier scheduling.",
		);

	assert_eq!(result.read(0).expect("Expected lane zero result"), Value::U32(11));
	assert_eq!(result.read(1).expect("Expected lane one result"), Value::U32(10));
}

#[test]
fn atomic_compare_exchange_returns_previous_value_on_success_and_failure() {
	let builtins = crate::Builtins::new();
	let executable = compile_test_program(
		r#"
		Result: struct {
			previous: u32[2],
			observed: u32[2],
		}
		result: descriptor<{ type: Result, binding: 0, access: read_write }>;
		shared_value: workgroup<atomicu32>;

		main: fn () -> void {
			let lane: u32 = thread_idx();
			when lane == 0 {
				true => {
					atomic_store(shared_value, 5);
				}
				false => {}
			}
			workgroup_barrier();
			result.previous[lane] = atomic_compare_exchange(shared_value, 5, 9);
			result.observed[lane] = atomic_load(shared_value);
		}
		"#,
		crate::Program::new(&builtins),
	);
	let mut result = executable.buffer(ResourceSlot::new(0));
	let lanes = [
		Lane::default(),
		Lane {
			thread_idx: 1,
			..Lane::default()
		},
	];
	let mut descriptors = executable.bindings();
	descriptors.bind_buffer(ResourceSlot::new(0), &mut result);
	executable
		.run_workgroup(&mut descriptors, &ExecutionConfig::default(), &lanes)
		.expect(
			"Compare exchange failed. The most likely cause is broken shared-atomic scheduling or previous-value handling.",
		);

	assert_eq!(
		result
			.read(Place::from("previous").at(0))
			.expect("Expected successful previous value"),
		Value::U32(5)
	);
	assert_eq!(
		result
			.read(Place::from("previous").at(1))
			.expect("Expected failed previous value"),
		Value::U32(9)
	);
	assert_eq!(
		result
			.read(Place::from("observed").at(0))
			.expect("Expected lane zero observation"),
		Value::U32(9)
	);
	assert_eq!(
		result
			.read(Place::from("observed").at(1))
			.expect("Expected lane one observation"),
		Value::U32(9)
	);
}

#[test]
fn relaxed_integer_atomics_return_previous_values_for_signed_and_unsigned_storage() {
	let builtins = crate::Builtins::new();
	let executable = compile_test_program(
		r#"
		Result: struct {
			unsigned_previous: u32[10],
			signed_previous: i32[10],
			unsigned_final: u32,
			signed_final: i32,
		}
		result: descriptor<{ type: Result, binding: 0, access: read_write }>;
		shared_unsigned: workgroup<atomicu32>;
		shared_signed: workgroup<atomici32>;

		main: fn () -> void {
			let negative_ten: i32 = 0 - 10;
			let negative_five: i32 = 0 - 5;
			let negative_two: i32 = 0 - 2;
			let negative_nine: i32 = 0 - 9;
			let signed_three: i32 = 3;
			let signed_four: i32 = 4;
			let signed_seven: i32 = 7;
			let signed_eight: i32 = 8;
			let signed_fifteen: i32 = 15;
			let signed_twenty: i32 = 20;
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

			atomic_store(shared_signed, negative_ten);
			result.signed_previous[0] = atomic_load(shared_signed);
			result.signed_previous[1] = atomic_exchange(shared_signed, signed_twenty);
			result.signed_previous[2] = atomic_add(shared_signed, negative_five);
			result.signed_previous[3] = atomic_sub(shared_signed, signed_three);
			result.signed_previous[4] = atomic_min(shared_signed, negative_two);
			result.signed_previous[5] = atomic_max(shared_signed, signed_four);
			result.signed_previous[6] = atomic_and(shared_signed, signed_seven);
			result.signed_previous[7] = atomic_or(shared_signed, signed_eight);
			result.signed_previous[8] = atomic_xor(shared_signed, signed_three);
			result.signed_previous[9] = atomic_compare_exchange(shared_signed, signed_fifteen, negative_nine);
			result.signed_final = atomic_load(shared_signed);
		}
		"#,
		crate::Program::new(&builtins),
	);
	let slot = ResourceSlot::new(0);
	let mut result = executable.buffer(slot);
	let mut descriptors = executable.bindings();
	descriptors.bind_buffer(slot, &mut result);
	executable
		.run_workgroup(&mut descriptors, &ExecutionConfig::default(), &[Lane::default()])
		.expect("Relaxed integer atomic execution should succeed");

	let expected_unsigned = [10, 10, 20, 25, 22, 22, 40, 8, 11, 10];
	for (index, expected) in expected_unsigned.into_iter().enumerate() {
		assert_eq!(
			result
				.read(Place::from("unsigned_previous").at(index))
				.expect("Expected unsigned previous value"),
			Value::U32(expected)
		);
	}
	let expected_signed = [-10, -10, 20, 15, 12, -2, 4, 4, 12, 15];
	for (index, expected) in expected_signed.into_iter().enumerate() {
		assert_eq!(
			result
				.read(Place::from("signed_previous").at(index))
				.expect("Expected signed previous value"),
			Value::I32(expected)
		);
	}
	assert_eq!(result.read("unsigned_final").unwrap(), Value::U32(77));
	assert_eq!(result.read("signed_final").unwrap(), Value::I32(-9));
}

#[test]
fn relaxed_integer_atomics_update_signed_and_unsigned_buffer_members() {
	let builtins = crate::Builtins::new();
	let executable = compile_test_program(
		r#"
		State: struct {
			unsigned_value: atomicu32,
			signed_value: atomici32,
			unsigned_previous: u32[2],
			signed_previous: i32[2],
		}
		state: descriptor<{ type: State, binding: 0, access: read_write }>;
		main: fn () -> void {
			let negative_ten: i32 = 0 - 10;
			let negative_five: i32 = 0 - 5;
			atomic_store(state.unsigned_value, 10);
			state.unsigned_previous[0] = atomic_add(state.unsigned_value, 5);
			state.unsigned_previous[1] = atomic_compare_exchange(state.unsigned_value, 15, 77);
			atomic_store(state.signed_value, negative_ten);
			state.signed_previous[0] = atomic_add(state.signed_value, negative_five);
			state.signed_previous[1] = atomic_compare_exchange(state.signed_value, negative_ten + negative_five, negative_ten);
		}
		"#,
		crate::Program::new(&builtins),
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
	let builtins = crate::Builtins::new();
	let executable = compile_test_program(
		r#"
		scratch: workgroup<u32, 2>;
		main: fn () -> void {
			scratch[2] = 7;
		}
		"#,
		crate::Program::new(&builtins),
	);
	let mut descriptors = executable.bindings();
	let error = executable
		.run_workgroup(&mut descriptors, &ExecutionConfig::default(), &[Lane::default()])
		.expect_err("Out-of-bounds workgroup storage access should fail");

	assert_eq!(
		error,
		VmError::WorkgroupIndexOutOfBounds {
			name: "scratch".to_string(),
			index: 2,
			count: 2,
		}
	);
}

#[test]
fn single_invocation_execution_preserves_barriers_in_called_functions() {
	let builtins = crate::Builtins::new();
	let executable = compile_test_program(
		r#"
		wait_for_peers: fn () -> void {
			workgroup_barrier();
		}

		main: fn () -> void {
			wait_for_peers();
		}
		"#,
		crate::Program::new(&builtins),
	);
	let mut descriptors = executable.bindings();
	executable.run_main(&mut descriptors).expect(
		"Single-invocation helper barrier failed. The most likely cause is that ordinary VM execution attempted task rendezvous.",
	);
}
