use besl::vm::{ExecutableProgram, ResourceSlot, Value, VmError};
use besl::{Expressions, Node, Nodes, Program, compile_to_besl};

#[test]
fn dynamic_buffer_index_is_evaluated_once_during_expression_lowering() {
	let builtins = besl::Builtins::new();
	let source = r#"
		Values: struct { values: u32[2] }
		Counter: struct { count: atomicu32 }
		Result: struct { value: u32 }
		values: descriptor<{ type: Values, binding: 0, access: read }>;
		counter: descriptor<{ type: Counter, binding: 1, access: read_write }>;
		result: descriptor<{ type: Result, binding: 2, access: write }>;

		main: fn () -> void {
			result.value = values.values[atomic_add(counter.count, 1)] + 0;
		}
	"#;
	let program = compile_to_besl(source, Program::new(&builtins)).expect("Expected lexed program");
	let executable = ExecutableProgram::compile(&program).expect("Expected executable program");

	let mut values = executable.buffer("values");
	let mut counter = executable.buffer("counter");
	let mut result = executable.buffer("result");
	values.write(0, Value::U32(10)).unwrap();
	values.write(1, Value::U32(20)).unwrap();
	counter.write("count", Value::U32(0)).unwrap();

	let mut descriptors = executable.bindings();
	descriptors.bind_buffer("values", &mut values);
	descriptors.bind_buffer("counter", &mut counter);
	descriptors.bind_buffer("result", &mut result);
	executable.run_main(&mut descriptors).expect("Expected execution to succeed");

	assert_eq!(result.read("value"), Ok(Value::U32(10)));
	assert_eq!(counter.read("count"), Ok(Value::U32(1)));
}

#[test]
fn non_void_function_fallthrough_reports_the_missing_return() {
	let builtins = besl::Builtins::new();
	let source = r#"
		Result: struct { value: u32 }
		result: descriptor<{ type: Result, binding: 0, access: write }>;

		missing_return: fn () -> u32 {
			let value: u32 = 1;
		}

		main: fn () -> void {
			result.value = missing_return();
		}
	"#;
	let program = compile_to_besl(source, Program::new(&builtins)).expect("Expected lexed program");
	let executable = ExecutableProgram::compile(&program).expect("Expected executable program");
	let mut result = executable.buffer("result");
	let mut descriptors = executable.bindings();
	descriptors.bind_buffer("result", &mut result);

	assert_eq!(
		executable.run_main(&mut descriptors),
		Err(VmError::UnsupportedStatement {
			message: "Function with return type `u32` ended without returning a value".to_string(),
		})
	);
}

#[test]
fn call_arity_is_validated_before_arguments_are_lowered() {
	let builtins = besl::Builtins::new();
	// Function call arity mismatch with an unlowerable first argument.
	let mut program = Program::new(&builtins);
	let u32_type = program.get_child(program.root(), "u32").expect("Expected u32 type");
	let void_type = program.get_child(program.root(), "void").expect("Expected void type");
	let value_name = program.intern("value");
	let parameter = program.add(Node::new(Nodes::Parameter {
		name: value_name,
		r#type: u32_type,
	}));
	let called_name = program.intern("called");
	let called_function = program.add_to_root(Node::function(called_name, vec![parameter], void_type, Vec::new()));
	let invalid_argument = program.add(Node::expression(Expressions::Continue));
	let extra_literal = program.intern("1");
	let extra_argument = program.add(Node::expression(Expressions::Literal { value: extra_literal }));
	let call = program.add(Node::expression(Expressions::FunctionCall {
		function: called_function,
		parameters: vec![invalid_argument, extra_argument],
	}));
	let main_name = program.intern("main");
	program.add_to_root(Node::function(main_name, Vec::new(), void_type, vec![call]));

	assert_eq!(
		ExecutableProgram::compile(&program).expect_err("Expected argument mismatch"),
		VmError::CallArgumentMismatch { expected: 1, found: 2 }
	);

	// Intrinsic call arity mismatch.
	let mut program = Program::new(&builtins);
	let void_type = program.get_child(program.root(), "void").expect("Expected void type");
	let write_name = program.intern("write");
	let intrinsic = program.add_to_root(Node::intrinsic(write_name, Vec::new(), void_type));
	let arg_literal = program.intern("1");
	let argument = program.add(Node::expression(Expressions::Literal { value: arg_literal }));
	let call = program.add(Node::expression(Expressions::intrinsic_call(
		intrinsic,
		vec![argument],
		Vec::new(),
	)));
	let main_name = program.intern("main");
	program.add_to_root(Node::function(main_name, Vec::new(), void_type, vec![call]));

	assert_eq!(
		ExecutableProgram::compile(&program).expect_err("Expected intrinsic argument mismatch"),
		VmError::CallArgumentMismatch { expected: 0, found: 1 }
	);
}

#[test]
fn comparison_operands_inherit_literals_and_reject_mismatched_types() {
	let builtins = besl::Builtins::new();
	let ok_program = compile_to_besl(
		r#"
		Result: struct { value: bool }
		result: descriptor<{ type: Result, binding: 0, access: read_write }>;
		main: fn () -> void {
			let signed: i32 = 2;
			result.value = signed < 3;
		}
		"#,
		Program::new(&builtins),
	)
	.expect("Expected lexed comparison");
	let executable = ExecutableProgram::compile(&ok_program).expect("Expected typed comparison lowering");
	let mut result = executable.buffer(ResourceSlot::new(0));
	let mut descriptors = executable.bindings();
	descriptors.bind_buffer(ResourceSlot::new(0), &mut result);
	executable.run_main(&mut descriptors).expect("Expected comparison execution");
	assert_eq!(result.read("_besl_bits0"), Ok(Value::U8(1)));

	let bad_program = compile_to_besl(
		r#"
		Result: struct { value: bool }
		result: descriptor<{ type: Result, binding: 0, access: read_write }>;
		main: fn () -> void {
			let signed: i32 = 1;
			let unsigned: u32 = 1;
			result.value = signed == unsigned;
		}
		"#,
		Program::new(&builtins),
	)
	.expect("Expected lexed comparison");
	assert_eq!(
		ExecutableProgram::compile(&bad_program).expect_err("Expected VM compilation to fail"),
		VmError::TypeMismatch {
			expected: "i32".to_string(),
			found: "u32".to_string(),
		}
	);
}
