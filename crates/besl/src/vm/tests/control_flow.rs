//! Tests of branches, loops, matches, calls, and evaluation order.

use super::*;

#[test]
fn discard_terminates_the_current_invocation_across_function_calls() {
	let builtins = crate::Builtins::new();
	let script = r#"
	discard_after_write: fn () -> void {
		buff.value = 1.0;
		discard;
		buff.value = 2.0;
	}

	main: fn () -> void {
		buff.value = 3.0;
		discard_after_write();
		buff.value = 4.0;
	}
	"#;

	let program = buffer_root(&builtins, "buff", 0, &[("value", "f32")]);

	let executable = compile_test_program(script, program);
	let buffer = run_slot(&executable, 0);

	assert_eq!(buffer.read_as::<f32>("value").expect("Expected f32 member"), 1.0);
}

#[test]
fn executable_program_calls_function_with_parameters_and_return_value() {
	let builtins = crate::Builtins::new();
	let script = r#"
	add: fn (lhs: f32, rhs: f32) -> f32 {
		return lhs + rhs;
	}

	main: fn () -> void {
		buff.value = add(3.0, 4.5);
	}
	"#;

	let program = buffer_root(&builtins, "buff", 0, &[("value", "f32")]);

	let executable = compile_test_program(script, program);

	let slot = ResourceSlot::new(0);
	let mut buffer = executable.buffer(slot);
	let mut descriptors = executable.bindings();
	descriptors.bind_buffer(slot, &mut buffer);
	for _ in 0..2 {
		executable
			.run_main(&mut descriptors)
			.expect("Expected repeated function-call execution to succeed");
	}

	assert_eq!(buffer.read_as::<f32>("value").expect("Expected f32 member"), 7.5);
}

/// Verifies that loops, `if` chains, and `match` run each iteration through the expected path.
#[test]
fn loops_branches_and_matches_take_the_expected_paths() {
	let builtins = crate::Builtins::new();
	let cases = [
		// `continue` skips the rest of the body for i = 2..4.
		(
			"for (let i: u32 = 0; i <= 4; i = i + 1) { if (i >= 2) { continue; } sum = sum + i; }",
			1,
		),
		// i = 0 takes the if branch, i = 1..2 the else-if branch, and i = 3..4 the else branch.
		(
			"for (let i: u32 = 0; i <= 4; i = i + 1) { if (i < 1) { sum = sum + 1; } else if (i < 3) { sum = sum + 10; } else { sum = sum + 100; } }",
			221,
		),
		// i = 0 takes the first arm, i = 1..2 the second, and i = 3..5 the wildcard. The `2` arm is unreachable.
		(
			"for (let i: u32 = 0; i < 6; i = i + 1) { match i { 0 => sum = sum + 1, 1 | 2 => { sum = sum + 10; } 2 => sum = sum + 1000, _ => sum = sum + 100, } }",
			321,
		),
		// `break` and `continue` inside a match arm act on the enclosing loop, so only i = 0 and i = 2 reach its end.
		(
			"for (let i: u32 = 0; i < 10; i = i + 1) { match i { 1 => continue, 3 => { break; } _ => {} } sum = sum + 1; }",
			2,
		),
		// A `bool` match needs no `_` when it covers both values.
		(
			"let signed: i32 = 7; for (let i: u32 = 0; i < 3; i = i + 1) { match i < 1 { true => sum = sum + 1, false => sum = sum + 10, } } match signed { -1 => sum = sum + 1000, 7 => sum = sum + 100, _ => {} }",
			121,
		),
		// `break` leaves only the innermost loop: each outer iteration counts two inner iterations, then its own ten.
		(
			"for (let i: u32 = 0; i < 3; i = i + 1) { for (let j: u32 = 0; j < 10; j = j + 1) { if (j == 2) { break; } sum = sum + 1; } sum = sum + 10; }",
			36,
		),
	];
	for (body, expected) in cases {
		let script = format!("main: fn () -> void {{ let sum: u32 = 0; {body} buff.sum = sum; }}");
		let executable = compile_test_program(&script, buffer_root(&builtins, "buff", 0, &[("sum", "u32")]));
		assert_eq!(
			run_slot(&executable, 0).read("sum").expect("Expected sum value"),
			Value::U32(expected),
			"{body}"
		);
	}
}

#[test]
fn execution_limit_stops_an_infinite_loop() {
	let builtins = crate::Builtins::new();
	let executable = compile_test_program(
		r#"
		main: fn () -> void {
			for (let i: u32 = 0; i >= 0; i = i + 1) {
				i = i;
			}
		}
		"#,
		crate::Program::new(&builtins),
	);
	let mut descriptors = executable.bindings();
	let error = executable
		.run_lane(
			&mut descriptors,
			&ExecutionConfig {
				instruction_limit: 32,
				..ExecutionConfig::default()
			},
			Lane::default(),
		)
		.expect_err("An infinite loop must exhaust its explicit instruction budget");

	assert_eq!(error, VmError::InstructionLimitExceeded { limit: 32 });
}

/// Verifies that branches with statements yield their value wherever an expression can stand, and that only the
/// taken branch runs its statements.
#[test]
fn if_and_match_values_run_their_statements_only_in_the_taken_branch() {
	let builtins = crate::Builtins::new();
	let script = r#"
	pick: fn (selector: u32, value: f32) -> f32 {
		return match selector {
			0 => value,
			1 | 2 => {
				let doubled: f32 = value * 2.0;
				doubled + 1.0
			}
			_ => return 0.5,
		};
	}

	main: fn () -> void {
		let zero: u32 = 0;
		let four: u32 = 4;
		let count: u32 = 0;
		// The run fails on division by zero, so the branch not taken must not run.
		let quotient: u32 = if (zero == 0) {
			count = count + 1;
			four / 2
		} else {
			count = count + 10;
			four / zero
		};
		result.quotient = quotient;
		result.count = count;
		result.lobe = match four {
			0 => 1,
			3 | 4 => {
				let base: u32 = four * 10;
				base + count
			}
			_ => 7,
		};
		result.picked = pick(2, 1.5);
		result.fallback = pick(9, 1.5);
		result.argument = pick(if (four > 2) { let selector: u32 = zero; selector } else { 1 }, 3.0);
		result.sum = 1.0 + if (four < 2) { 0.0 } else { let side: f32 = 2.0; side * side };
		result.nested = if (four > 1) {
			match zero {
				0 => {
					let seven: u32 = 6;
					seven + 1
				}
				_ => 0,
			}
		} else {
			100
		};
		result.chain = if (four < 2) { 1 } else if (four < 5) { let next: u32 = four + 1; next * 2 } else { 3 };
		result.y = if (zero == 0) { vec2f(1.0, 2.0) } else { vec2f(3.0, 4.0) }.y;
		let total: u32 = 0;
		for (let i: u32 = 0; i < 6; i = i + 1) {
			let step: u32 = match i {
				1 => {
					continue;
				}
				4 => {
					break;
				}
				_ => i * 10,
			};
			total = total + step;
		}
		result.total = total;
	}
	"#;
	let program = buffer_root(
		&builtins,
		"result",
		0,
		&[
			("quotient", "u32"),
			("count", "u32"),
			("lobe", "u32"),
			("picked", "f32"),
			("fallback", "f32"),
			("argument", "f32"),
			("sum", "f32"),
			("nested", "u32"),
			("chain", "u32"),
			("y", "f32"),
			("total", "u32"),
		],
	);
	let result = run_slot(&compile_test_program(script, program), 0);

	assert_eq!(result.read("quotient").expect("quotient"), Value::U32(2));
	assert_eq!(result.read("count").expect("count"), Value::U32(1));
	assert_eq!(result.read("lobe").expect("lobe"), Value::U32(41));
	assert_eq!(result.read("picked").expect("picked"), Value::F32(4.0));
	assert_eq!(result.read("fallback").expect("fallback"), Value::F32(0.5));
	assert_eq!(result.read("argument").expect("argument"), Value::F32(3.0));
	assert_eq!(result.read("sum").expect("sum"), Value::F32(5.0));
	assert_eq!(result.read("nested").expect("nested"), Value::U32(7));
	assert_eq!(result.read("chain").expect("chain"), Value::U32(10));
	assert_eq!(result.read("y").expect("y"), Value::F32(2.0));
	// `i = 1` continues and `i = 4` breaks, so only 0, 20, and 30 are added.
	assert_eq!(result.read("total").expect("total"), Value::U32(50));
}

/// Verifies that an `if` or `match` passed to a function or constructor takes the parameter's type, as a plain `if`
/// does, even when every branch is a literal.
#[test]
fn branch_value_arguments_take_the_parameter_type() {
	let builtins = crate::Builtins::new();
	let script = r#"
	Pair: struct { first: u16, second: u16 }

	pick: fn (selector: u8) -> u8 {
		return selector;
	}

	main: fn () -> void {
		let k: u32 = 1;
		result.picked = u32(pick(match k { 0 => 1, _ => 2 }));
		let pair: Pair = Pair(if (k > 0) { k = k + 1; 3 } else { 4 }, u16(5));
		result.first = u32(pair.first);
	}
	"#;
	let program = buffer_root(&builtins, "result", 0, &[("picked", "u32"), ("first", "u32")]);
	let result = run_slot(&compile_test_program(script, program), 0);

	assert_eq!(result.read("picked").expect("picked"), Value::U32(2));
	assert_eq!(result.read("first").expect("first"), Value::U32(3));
}

/// Verifies that a branch whose every path leaves, through a nested `if` or `match` whose branches all do, needs no
/// value, as in Rust.
#[test]
fn branches_whose_paths_all_exit_need_no_value() {
	let builtins = crate::Builtins::new();
	let script = r#"
	classify: fn (selector: u32) -> u32 {
		let value: u32 = if (selector > 1) {
			if (selector > 5) {
				return 50;
			} else {
				return 20;
			}
		} else if (selector == 1) {
			match selector {
				1 => return 10,
				_ => return 11,
			}
		} else {
			selector + 3
		};
		return value;
	}

	main: fn () -> void {
		result.large = classify(9);
		result.middle = classify(3);
		result.one = classify(1);
		result.zero = classify(0);
	}
	"#;
	let program = buffer_root(
		&builtins,
		"result",
		0,
		&[("large", "u32"), ("middle", "u32"), ("one", "u32"), ("zero", "u32")],
	);
	let result = run_slot(&compile_test_program(script, program), 0);

	assert_eq!(result.read("large").expect("large"), Value::U32(50));
	assert_eq!(result.read("middle").expect("middle"), Value::U32(20));
	assert_eq!(result.read("one").expect("one"), Value::U32(10));
	assert_eq!(result.read("zero").expect("zero"), Value::U32(3));
}

/// Verifies that a value whose branches run statements doesn't change what the parts of its statement that ran
/// before it read, and that the right side of `&&` and `||` still runs only when needed.
#[test]
fn values_with_statements_keep_left_to_right_order() {
	let builtins = crate::Builtins::new();
	let script = r#"
	combine: fn (left: u32, right: u32) -> u32 {
		return left * 10 + right;
	}

	main: fn () -> void {
		let zero: u32 = 0;
		let four: u32 = 4;
		let y: u32 = 1;
		result.sum = y + if (zero == 0) { y = 2; 10 } else { 0 };
		result.after = y;
		let a: u32 = 5;
		result.call = combine(a, match zero { _ => { a = 7; 1 } });
		// The index runs before the stored value, so the store lands at the old index.
		let values: u32[2] = u32[2](0, 0);
		let i: u32 = 0;
		values[i] = match zero { _ => { i = i + 1; 5 } };
		result.first = values[0];
		result.second = values[1];
		// The run fails on division by zero, so the right sides must not run.
		result.and = if (zero != 0 && match zero { _ => { let q: u32 = four / zero; q > 1 } }) { 1 } else { 2 };
		result.or = if (zero == 0 || match zero { _ => { let q: u32 = four / zero; q > 1 } }) { 3 } else { 4 };
	}
	"#;
	let program = buffer_root(
		&builtins,
		"result",
		0,
		&[
			("sum", "u32"),
			("after", "u32"),
			("call", "u32"),
			("first", "u32"),
			("second", "u32"),
			("and", "u32"),
			("or", "u32"),
		],
	);
	let result = run_slot(&compile_test_program(script, program), 0);

	assert_eq!(result.read("sum").expect("sum"), Value::U32(11));
	assert_eq!(result.read("after").expect("after"), Value::U32(2));
	assert_eq!(result.read("call").expect("call"), Value::U32(51));
	assert_eq!(result.read("first").expect("first"), Value::U32(5));
	assert_eq!(result.read("second").expect("second"), Value::U32(0));
	assert_eq!(result.read("and").expect("and"), Value::U32(2));
	assert_eq!(result.read("or").expect("or"), Value::U32(3));
}

#[test]
fn prefix_operators_reject_operands_they_do_not_apply_to() {
	let builtins = crate::Builtins::new();
	for (body, operand) in [
		("let x: f32 = 1.0; result.value = ~x;", "f32"),
		("let x: u32 = 1; result.value = !x;", "u32"),
	] {
		let script = format!("main: fn () -> void {{ {body} }}");
		let program = buffer_root(&builtins, "result", 0, &[("value", operand)]);
		let program = compile_to_besl(&script, program).expect("Expected lexed program");
		let Err(error) = ExecutableProgram::compile(&program) else {
			panic!("Expected the VM to reject the operand of `{body}`");
		};
		assert!(matches!(error, VmError::TypeMismatch { .. }), "{body}: {error:?}");
	}
}
