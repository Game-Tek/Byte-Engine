//! Tests of `when` branches, loops, calls, and evaluation order.

use super::*;

#[test]
fn bail_out_ends_the_invocation_across_function_calls() {
	let builtins = crate::Builtins::new();
	let script = r#"
	bail_after_write: fn () -> void | () {
		buff.value = 1.0;
		return ();
		buff.value = 2.0;
	}

	main: fn () -> void | () {
		buff.value = 3.0;
		bail_after_write()?;
		buff.value = 4.0;
	}
	"#;

	let program = buffer_root(&builtins, "buff", 0, &[("value", "f32")]);

	let executable = compile_test_program(script, program);
	let buffer = run_slot(&executable, 0);

	// The write before the bail-out lands, and nothing after it runs, in the helper or in `main`.
	assert_eq!(buffer.read_as::<f32>("value").expect("Expected f32 member"), 1.0);
}

#[test]
fn a_value_helper_that_does_not_bail_returns_its_value_through_question_mark() {
	let builtins = crate::Builtins::new();
	let script = r#"
	opacity_or_bail: fn (opacity: f32) -> f32 | () {
		when opacity < 0.5 {
			true => {
				return ();
			}
			false => {}
		}
		return opacity * 2.0;
	}

	main: fn () -> void | () {
		buff.value = opacity_or_bail(0.75)?;
		buff.value = buff.value + opacity_or_bail(0.25)?;
	}
	"#;

	let program = buffer_root(&builtins, "buff", 0, &[("value", "f32")]);

	let executable = compile_test_program(script, program);
	let buffer = run_slot(&executable, 0);

	// The first call returns 1.5. The second bails out before the addition is stored.
	assert_eq!(buffer.read_as::<f32>("value").expect("Expected f32 member"), 1.5);
}

#[test]
fn bail_out_rules_are_checked_when_linking() {
	let builtins = crate::Builtins::new();
	let cases = [
		(
			"main: fn () -> void { return (); }",
			"`return ();` in a function that can't bail out",
		),
		(
			"helper: fn () -> void | () { return (); } main: fn () -> void { helper()?; }",
			"`?` in a function that can't bail out",
		),
		(
			"helper: fn () -> void | () { return (); } main: fn () -> void | () { helper(); }",
			"ignores its bail-out",
		),
		(
			"helper: fn () -> f32 { return 1.0; } main: fn () -> void | () { buff.value = helper()?; }",
			"which can't bail out",
		),
		("main: fn () -> void | () { buff.value = f32(1)?; }", "which can't bail out"),
		("main: fn () -> void | f32 { return; }", "Expected `()` after `void |`"),
		// Only return types take `| ()`, so a variable written with it doesn't parse, whatever the parser reports.
		(
			"helper: fn () -> f32 | () { let x: f32 | () = 1.0; return x; } main: fn () -> void {}",
			"",
		),
	];

	for (script, expected) in cases {
		let program = buffer_root(&builtins, "buff", 0, &[("value", "f32")]);
		let error = crate::compile_to_besl(script, program).expect_err(script);
		assert!(format!("{error:?}").contains(expected), "{script}: {error:?}");
	}
}

#[test]
fn discard_is_no_longer_a_keyword() {
	let builtins = crate::Builtins::new();
	let program = buffer_root(&builtins, "buff", 0, &[("value", "f32")]);
	assert!(crate::compile_to_besl("main: fn () -> void { discard; }", program).is_err());
}

#[test]
fn loops_and_whens_take_the_expected_paths() {
	let builtins = crate::Builtins::new();
	let cases = [
		// `continue` skips the rest of the body for i = 2..4.
		(
			"for (let i: u32 = 0; i <= 4; i = i + 1) { when i >= 2 { true => { continue; } false => {} } sum = sum + i; }",
			1,
		),
		// i = 0 takes the outer `true` arm, i = 1..2 the nested `true` arm, and i = 3..4 the nested `false` arm.
		(
			"for (let i: u32 = 0; i <= 4; i = i + 1) { when i < 1 { true => { sum = sum + 1; } false => when i < 3 { true => { sum = sum + 10; } false => { sum = sum + 100; } } } }",
			221,
		),
		// i = 0 takes the first arm, i = 1..2 the second, and i = 3..5 the wildcard. The `2` arm is unreachable.
		(
			"for (let i: u32 = 0; i < 6; i = i + 1) { when i { 0 => sum = sum + 1, 1 | 2 => { sum = sum + 10; } 2 => sum = sum + 1000, _ => sum = sum + 100, } }",
			321,
		),
		// `break` and `continue` inside a `when` arm act on the enclosing loop, so only i = 0 and i = 2 reach its end.
		(
			"for (let i: u32 = 0; i < 10; i = i + 1) { when i { 1 => continue, 3 => { break; } _ => {} } sum = sum + 1; }",
			2,
		),
		// A `bool` `when` needs no `_` when it covers both values.
		(
			"let signed: i32 = 7; for (let i: u32 = 0; i < 3; i = i + 1) { when i < 1 { true => sum = sum + 1, false => sum = sum + 10, } } when signed { -1 => sum = sum + 1000, 7 => sum = sum + 100, _ => {} }",
			121,
		),
		// `break` leaves only the innermost loop: each outer iteration counts two inner iterations, then its own ten.
		(
			"for (let i: u32 = 0; i < 3; i = i + 1) { for (let j: u32 = 0; j < 10; j = j + 1) { when j == 2 { true => { break; } false => {} } sum = sum + 1; } sum = sum + 10; }",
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
fn when_values_run_their_statements_only_in_the_taken_branch() {
	let builtins = crate::Builtins::new();
	let script = r#"
	pick: fn (selector: u32, value: f32) -> f32 {
		return when selector {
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
		let quotient: u32 = when zero == 0 {
			true => {
				count = count + 1;
				four / 2
			}
			false => {
				count = count + 10;
				four / zero
			}
		};
		result.quotient = quotient;
		result.count = count;
		result.lobe = when four {
			0 => 1,
			3 | 4 => {
				let base: u32 = four * 10;
				base + count
			}
			_ => 7,
		};
		result.picked = pick(2, 1.5);
		result.fallback = pick(9, 1.5);
		result.argument = pick(when four > 2 { true => { let selector: u32 = zero; selector } false => { 1 } }, 3.0);
		result.sum = 1.0 + when four < 2 { true => { 0.0 } false => { let side: f32 = 2.0; side * side } };
		result.nested = when four > 1 {
			true => {
				when zero {
					0 => {
						let seven: u32 = 6;
						seven + 1
					}
					_ => 0,
				}
			}
			false => {
				100
			}
		};
		result.chain = when four < 2 { true => { 1 } false => when four < 5 { true => { let next: u32 = four + 1; next * 2 } false => { 3 } } };
		result.y = when zero == 0 { true => { vec2f(1.0, 2.0) } false => { vec2f(3.0, 4.0) } }.y;
		let total: u32 = 0;
		for (let i: u32 = 0; i < 6; i = i + 1) {
			let step: u32 = when i {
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
		result.sum = y + when zero == 0 { true => { y = 2; 10 } false => { 0 } };
		result.after = y;
		let a: u32 = 5;
		result.call = combine(a, when zero { _ => { a = 7; 1 } });
		// The index runs before the stored value, so the store lands at the old index.
		let values: u32[2] = u32[2](0, 0);
		let i: u32 = 0;
		values[i] = when zero { _ => { i = i + 1; 5 } };
		result.first = values[0];
		result.second = values[1];
		// The run fails on division by zero, so the right sides must not run.
		result.and = when zero != 0 && when zero { _ => { let q: u32 = four / zero; q > 1 } } { true => { 1 } false => { 2 } };
		result.or = when zero == 0 || when zero { _ => { let q: u32 = four / zero; q > 1 } } { true => { 3 } false => { 4 } };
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
