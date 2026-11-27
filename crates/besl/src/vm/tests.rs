//! Focused regressions for the VM's private instruction and numeric semantics.

use super::{
	Buffer, DescriptorBindings, ExecutableProgram, ExecutionConfig, Lane, MeshOutputs, Place, ResourceSlot, Sampler,
	SpecializationValues, TaskOutputs, Texture, Value, VmError, f16,
};
use crate::sampler::Reduction;
use crate::{BindingTypes, Expressions, Node, Operators, Program, compile_to_besl};

mod control_flow;
mod stages;
mod textures;
mod workgroups;

fn read_f32s(buffer: &Buffer, count: usize) -> Vec<f32> {
	buffer
		.bytes()
		.as_chunks::<4>()
		.0
		.iter()
		.take(count)
		.map(|chunk| f32::from_ne_bytes(*chunk))
		.collect()
}

fn read_u32s(buffer: &Buffer, count: usize) -> Vec<u32> {
	buffer
		.bytes()
		.as_chunks::<4>()
		.0
		.iter()
		.take(count)
		.map(|chunk| u32::from_ne_bytes(*chunk))
		.collect()
}

fn compile_test_program(script: &str, program: Program<'_>) -> ExecutableProgram {
	let program = compile_to_besl(script, program).expect("Expected lexed program");
	ExecutableProgram::compile(&program).expect("Expected runnable program")
}

fn run_with_buffer(executable: &ExecutableProgram, slot: ResourceSlot, buffer: &mut Buffer) {
	let mut descriptors = executable.bindings();
	descriptors.bind_buffer(slot, buffer);
	executable.run_main(&mut descriptors).expect("Expected execution to succeed");
}

/// Builds a program with one read-write buffer binding `name` at `slot`, whose members have the named built-in types.
fn buffer_root<'b>(builtins: &'b crate::Builtins, name: &str, slot: u32, members: &[(&str, &str)]) -> Program<'b> {
	let mut program = Program::new(builtins);
	let members = members
		.iter()
		.map(|(member, type_name)| {
			let r#type = program.get_child(program.root(), type_name).expect("Expected built-in type");
			let member_name = program.intern(member);
			program.add(Node::member(member_name, r#type))
		})
		.collect();
	let name = program.intern(name);
	program.add_to_root(Node::binding(name, BindingTypes::Buffer { members }, slot, true, true));
	program
}

/// Runs `main` with a fresh buffer bound at `slot` and returns that buffer.
fn run_slot(executable: &ExecutableProgram, slot: u32) -> Buffer {
	let slot = ResourceSlot::new(slot);
	let mut buffer = executable.buffer(slot);
	run_with_buffer(executable, slot, &mut buffer);
	buffer
}

fn write_texture(texture: &mut Texture, texels: &[([u32; 2], [f32; 4])]) {
	for (coord, value) in texels {
		texture.write(*coord, *value).expect("Expected texture write to succeed");
	}
}

#[test]
fn executable_program_round_trips_vec4u16_construction_arithmetic_and_member_access() {
	let builtins = crate::Builtins::new();
	let script = r#"
	main: fn () -> void {
		let left: vec4u16 = vec4u16(1, 2, 3, 4);
		let right: vec4u16 = vec4u16(4, 3, 2, 1);
		buff.value = left + right;
		buff.last = buff.value.w;
	}
	"#;

	let program = buffer_root(&builtins, "buff", 0, &[("value", "vec4u16"), ("last", "u16")]);

	let executable = compile_test_program(script, program);
	let slot = ResourceSlot::new(0);
	let layout = executable.buffer_layout(slot).expect("Expected vec4u16 buffer layout");

	assert_eq!(layout.member("value").unwrap().value_type().size(), 8);
	assert_eq!(layout.member("last").unwrap().offset(), 8);
	let mut buffer = executable.buffer(slot);
	run_with_buffer(&executable, slot, &mut buffer);

	assert_eq!(buffer.read("value").unwrap(), Value::Vec4U16([5, 5, 5, 5]));
	assert_eq!(buffer.read("last").unwrap(), Value::U16(5));
}

#[test]
fn executable_program_round_trips_f16_arithmetic_casts_and_packed_buffer_values() {
	let builtins = crate::Builtins::new();
	let script = r#"
	main: fn () -> void {
		let left: vec2f16 = vec2f16(1.25, 2.0);
		let right: vec2f16 = vec2f16(0.5, 0.25);
		let source: vec2f = vec2f(3.5, 4.25);
		buff.value = left + right * 2.0;
		buff.narrowed = vec2f16(source);
		buff.widened = vec2f(buff.narrowed);
		buff.component = buff.value.y;
		buff.as_f32 = f32(buff.component);
		buff.as_u32 = u32(f16(7.8));
		let literal: f16 = 0.25;
		buff.literal = literal;
	}
	"#;

	let program = buffer_root(
		&builtins,
		"buff",
		0,
		&[
			("value", "vec2f16"),
			("narrowed", "vec2f16"),
			("widened", "vec2f"),
			("component", "f16"),
			("as_f32", "f32"),
			("as_u32", "u32"),
			("literal", "f16"),
		],
	);

	let executable = compile_test_program(script, program);
	let slot = ResourceSlot::new(0);
	let layout = executable.buffer_layout(slot).expect("Expected f16 buffer layout");

	assert_eq!(layout.member("value").unwrap().value_type().size(), 4);
	assert_eq!(layout.member("component").unwrap().value_type().size(), 2);
	assert_eq!(layout.member("component").unwrap().offset(), 16);
	let mut buffer = executable.buffer(slot);

	run_with_buffer(&executable, slot, &mut buffer);

	let half = |value| super::f16::from_f32(value);

	assert_eq!(buffer.read("value").unwrap(), Value::Vec2F16([half(2.25), half(2.5)]));
	assert_eq!(buffer.read("narrowed").unwrap(), Value::Vec2F16([half(3.5), half(4.25)]));
	assert_eq!(buffer.read("widened").unwrap(), Value::Vec2F([3.5, 4.25]));
	assert_eq!(buffer.read_as::<f16>("component").unwrap(), half(2.5));
	assert_eq!(buffer.read_as::<f32>("as_f32").unwrap(), 2.5);
	assert_eq!(buffer.read("as_u32").unwrap(), Value::U32(7));
	assert_eq!(buffer.read_as::<f16>("literal").unwrap(), half(0.25));
	assert_eq!(
		u16::from_ne_bytes(buffer.bytes()[16..18].try_into().expect("Expected f16 component bytes")),
		half(2.5).to_bits()
	);
}

#[test]
fn executable_program_reads_and_writes_vector_components_by_runtime_index() {
	let builtins = crate::Builtins::new();
	let script = r#"
	main: fn () -> void {
		let words: vec4u = vec4u(1, 2, 3, 4);
		let index: u32 = result.index;
		words[index] = words[index] | 16;
		words[index + 1] = 7;
		result.words = words;
		result.selected = words[index];
	}
	"#;
	let program = buffer_root(
		&builtins,
		"result",
		0,
		&[("index", "u32"), ("words", "vec4u"), ("selected", "u32")],
	);
	let executable = compile_test_program(script, program);
	let slot = ResourceSlot::new(0);
	let mut result = executable.buffer(slot);
	result
		.write("index", Value::U32(1))
		.expect("Failed to write the component index. The most likely cause is a mismatched result layout.");
	run_with_buffer(&executable, slot, &mut result);

	assert_eq!(
		result.read("words").expect("Missing vector result"),
		Value::Vec4U([1, 18, 7, 4])
	);
	assert_eq!(result.read("selected").expect("Missing component result"), Value::U32(18));

	// The last component has no successor, so `words[index + 1]` must fail instead of writing past the vector.
	result
		.write("index", Value::U32(3))
		.expect("Failed to write the component index. The most likely cause is a mismatched result layout.");
	let mut descriptors = executable.bindings();
	descriptors.bind_buffer(slot, &mut result);
	assert!(matches!(
		executable.run_main(&mut descriptors),
		Err(VmError::BufferArrayIndexOutOfBounds { index: 4, count: 4 })
	));
}

#[test]
fn executable_program_reads_and_writes_buffer_array_elements() {
	let builtins = crate::Builtins::new();
	let script = r#"
	main: fn () -> void {
		let index: u32 = 1;
		buff.values[index] = 7.5;
		buff.value = buff.values[index];
	}
	"#;

	let mut program = Program::new(&builtins);
	let float_type = program.get_child(program.root(), "f32").expect("Expected f32");

	let values_name = program.intern("values");
	let values = program.add(Node::array(values_name, float_type, 3));
	let value_name = program.intern("value");
	let value = program.add(Node::member(value_name, float_type));
	let buff_name = program.intern("buff");
	program.add_to_root(Node::binding(
		buff_name,
		BindingTypes::Buffer {
			members: vec![values, value],
		},
		0,
		true,
		true,
	));

	let executable = compile_test_program(script, program);

	let slot = ResourceSlot::new(0);
	let mut buffer = executable.buffer(slot);
	buffer
		.write(Place::from("values").at(1), Value::F32(2.5))
		.expect("Expected array element write to succeed");

	run_with_buffer(&executable, slot, &mut buffer);

	assert_eq!(read_f32s(&buffer, 4), vec![0.0, 7.5, 0.0, 7.5]);
}

#[test]
fn executable_program_reads_and_writes_same_named_buffer_members() {
	let builtins = crate::Builtins::new();
	let script = r#"
	main: fn () -> void {
		pixel_mapping.pixel_mapping[0] = meshes.meshes[1];
	}
	"#;

	let mut program = Program::new(&builtins);
	let u32_type = program.get_child(program.root(), "u32").expect("Expected u32");

	let meshes_name = program.intern("meshes");
	let meshes = program.add(Node::array(meshes_name, u32_type, 2));
	program.add_to_root(Node::binding(
		meshes_name,
		BindingTypes::Buffer { members: vec![meshes] },
		0,
		true,
		false,
	));
	let pixel_mapping_name = program.intern("pixel_mapping");
	let pixel_mapping = program.add(Node::array(pixel_mapping_name, u32_type, 2));
	program.add_to_root(Node::binding(
		pixel_mapping_name,
		BindingTypes::Buffer {
			members: vec![pixel_mapping],
		},
		1,
		false,
		true,
	));

	let executable = compile_test_program(script, program);

	let input_slot = ResourceSlot::new(0);
	let output_slot = ResourceSlot::new(1);
	let mut input = executable.buffer(input_slot);
	input
		.write(1, Value::U32(42))
		.expect("Expected array element write to succeed");

	let mut output = executable.buffer(output_slot);

	let mut descriptors = executable.bindings();
	descriptors.bind_buffer(input_slot, &mut input);
	descriptors.bind_buffer(output_slot, &mut output);
	executable.run_main(&mut descriptors).expect("Expected execution to succeed");

	assert_eq!(read_u32s(&output, 2), vec![42, 0]);
}

/// Verifies half FMA rounds the exact product and sum directly to binary16.
#[test]
fn executable_program_avoids_intermediate_f32_rounding_in_f16_fma() {
	let builtins = crate::Builtins::new();
	let executable = compile_test_program(
		r#"
		FmaCase: struct {
			first: f16,
			second: f16,
			third: f16,
			result: f16,
			first_vector: vec4f16,
			second_vector: vec4f16,
			third_vector: vec4f16,
			result_vector: vec4f16,
		}
		fma_case: descriptor<{ type: FmaCase, binding: 0, access: read_write }>;

		main: fn () -> void {
			fma_case.result = fma(fma_case.first, fma_case.second, fma_case.third);
			fma_case.result_vector = fma(fma_case.first_vector, fma_case.second_vector, fma_case.third_vector);
		}
		"#,
		crate::Program::new(&builtins),
	);
	let slot = ResourceSlot::new(0);
	let mut buffer = executable.buffer(slot);
	buffer
		.write("first", Value::F16(f16::from_bits(0x852b)))
		.expect("Expected first half input to fit the buffer");
	buffer
		.write("second", Value::F16(f16::from_bits(0x7603)))
		.expect("Expected second half input to fit the buffer");
	buffer
		.write("third", Value::F16(f16::from_bits(0x87f1)))
		.expect("Expected third half input to fit the buffer");
	buffer
		.write("first_vector", Value::Vec4F16([f16::from_bits(0x852b); 4]))
		.expect("Expected first half vector to fit the buffer");
	buffer
		.write("second_vector", Value::Vec4F16([f16::from_bits(0x7603); 4]))
		.expect("Expected second half vector to fit the buffer");
	buffer
		.write("third_vector", Value::Vec4F16([f16::from_bits(0x87f1); 4]))
		.expect("Expected third half vector to fit the buffer");

	run_with_buffer(&executable, slot, &mut buffer);

	assert_eq!(
		buffer.read_as::<f16>("result").expect("Expected half FMA result").to_bits(),
		0xbfc5,
		"FMA must round once to binary16 instead of first rounding to binary32"
	);
	assert_eq!(
		buffer.read("result_vector").expect("Expected half FMA vector"),
		Value::Vec4F16([f16::from_bits(0xbfc5); 4]),
		"Every vector FMA component must round once to binary16"
	);
}

#[test]
fn executable_program_evaluates_reflect_intrinsics() {
	let builtins = crate::Builtins::new();
	let mut program = buffer_root(&builtins, "buff", 0, &[("value", "vec3f")]);
	let void_type = program.get_child(program.root(), "void").expect("Expected void");
	let vec3f_type = program.get_child(program.root(), "vec3f").expect("Expected vec3f");
	let reflect = program
		.get_child(program.root(), "reflect")
		.expect("Expected reflect intrinsic");
	let buff = program.get_child(program.root(), "buff").expect("Expected buff binding");
	let mut literal = |value: &str| {
		program.add(Node::expression(Expressions::Literal {
			value: value.to_string(),
		}))
	};
	let incident = vec![literal("1.0"), literal("-1.0"), literal("0.0")];
	let normal = vec![literal("0.0"), literal("1.0"), literal("0.0")];
	let buff_name = program.intern("buff");
	let buff_reference = program.add(Node::expression(Expressions::Member {
		name: buff_name,
		source: buff,
	}));
	let value_name = program.intern("value");
	let value_reference = program.add(Node::expression(Expressions::Member {
		name: value_name,
		source: buff,
	}));
	let target = program.add(Node::expression(Expressions::Accessor {
		left: buff_reference,
		right: value_reference,
	}));
	let incident = program.add(Node::expression(Expressions::FunctionCall {
		function: vec3f_type,
		parameters: incident,
	}));
	let normal = program.add(Node::expression(Expressions::FunctionCall {
		function: vec3f_type,
		parameters: normal,
	}));
	let reflected = program.add(Node::expression(Expressions::IntrinsicCall {
		intrinsic: reflect,
		arguments: vec![incident, normal],
		elements: vec![],
	}));
	let assignment = program.add(Node::expression(Expressions::Operator {
		operator: Operators::Assignment,
		left: target,
		right: reflected,
	}));
	let main_name = program.intern("main");
	program.add_to_root(Node::function(main_name, Vec::new(), void_type, vec![assignment]));

	crate::place_descriptors(&mut program).expect("Expected the binding to take a descriptor set");
	let executable = ExecutableProgram::compile(&program).expect("Expected runnable program");

	let buffer = run_slot(&executable, 0);

	assert_eq!(read_f32s(&buffer, 3), vec![1.0, 1.0, 0.0]);
}

/// Runs a `main`, declared after `declarations`, that runs `prelude`, then stores each case's expression in a `buff`
/// member of the case's type, and checks that each member holds the case's value. `f32` results may differ from it by
/// rounding.
fn assert_results(declarations: &str, prelude: &str, cases: &[(&str, &str, Value)]) {
	let builtins = crate::Builtins::new();
	let names: Vec<String> = (0..cases.len()).map(|index| format!("v{index}")).collect();
	let members: Vec<(&str, &str)> = names.iter().zip(cases).map(|(name, case)| (name.as_str(), case.0)).collect();
	let stores: String = names
		.iter()
		.zip(cases)
		.map(|(name, case)| format!("buff.{name} = {};\n", case.1))
		.collect();
	let script = format!("{declarations}\nmain: fn () -> void {{\n{prelude}\n{stores}}}");
	let buffer = run_slot(&compile_test_program(&script, buffer_root(&builtins, "buff", 0, &members)), 0);
	for (name, (_, expression, expected)) in names.iter().zip(cases) {
		match (buffer.read(name.as_str()).expect("Expected a result member"), expected) {
			(Value::F32(found), Value::F32(expected)) => assert!(
				(found - expected).abs() <= 1e-5 || found.is_nan() && expected.is_nan(),
				"`{expression}` gave {found}, not {expected}"
			),
			(found, expected) => assert_eq!(found, *expected, "`{expression}`"),
		}
	}
}

#[test]
fn intrinsics_and_operators_compute_their_results() {
	use std::f32::consts::{E, FRAC_PI_2, PI};
	let half = |values: [f32; 3]| Value::Vec3F16(values.map(f16::from_f32));
	let identity = std::array::from_fn(|index| if index % 5 == 0 { 1.0 } else { 0.0 });
	let declarations = r#"
		mirror_indices: fn (indices: u32[3]) -> u32[3] {
			return indices;
		}
		two: fn () -> u32 {
			return 2;
		}
	"#;
	let prelude = r#"
		let projection: mat4f = mat4f(
			vec4f(1.0, 2.0, 3.0, 4.0),
			vec4f(5.0, 6.0, 7.0, 8.0),
			vec4f(9.0, 10.0, 11.0, 12.0),
			vec4f(13.0, 14.0, 15.0, 16.0)
		);
		let model: mat4x3f = mat4x3f(
			vec3f(1.0, 2.0, 3.0),
			vec3f(4.0, 5.0, 6.0),
			vec3f(7.0, 8.0, 9.0),
			vec3f(10.0, 11.0, 12.0)
		);
		let unit: mat4f = mat4f(
			vec4f(1.0, 0.0, 0.0, 0.0),
			vec4f(0.0, 1.0, 0.0, 0.0),
			vec4f(0.0, 0.0, 1.0, 0.0),
			vec4f(0.0, 0.0, 0.0, 1.0)
		);
		let indices: u32[3] = mirror_indices(u32[3](4, 8, 15));
		let signed: i32 = 3 - 7;
		let value: vec3f = vec3f(-2.25, 0.0, 4.0);
		let negative: i32 = 0 - 3;
		let low: i32 = 0 - 4;
		let high: i32 = 4;
		let zero: u32 = 0;
		let one: u32 = 1;
		let four: u32 = 4;
		let five: u32 = 5;
		let mask: u32 = 12;
		let top: u32 = one << 31;
		let x: f32 = 2.5;
		let zero_f16: f16 = f16(0.0);
		let one_f16: f16 = f16(1.0);
	"#;
	assert_results(
		declarations,
		prelude,
		&[
			("u32", "two() + 3", Value::U32(5)),
			("i32", "high + 5 - 4", Value::I32(5)),
			("u16", "u16(6) * u16(7)", Value::U16(42)),
			("f32", "9.0 / 2.0", Value::F32(4.5)),
			("u8", "u8(20) % u8(6)", Value::U8(2)),
			(
				"vec3f",
				"vec3f(1.0, 2.0, 3.0) + vec3f(4.0, 5.0, 6.0)",
				Value::Vec3F([5.0, 7.0, 9.0]),
			),
			("vec4f", "vec4f(1.0, 2.0, 3.0, 4.0) * 2.0", Value::Vec4F([2.0, 4.0, 6.0, 8.0])),
			(
				"mat4f",
				"unit + mat4f(vec4f(1.0, 1.0, 1.0, 1.0), vec4f(1.0, 1.0, 1.0, 1.0), vec4f(1.0, 1.0, 1.0, 1.0), vec4f(1.0, 1.0, 1.0, 1.0))",
				Value::Mat4F(identity.map(|value: f32| value + 1.0)),
			),
			("vec4f", "projection[2]", Value::Vec4F([9.0, 10.0, 11.0, 12.0])),
			("vec3f", "model[3]", Value::Vec3F([10.0, 11.0, 12.0])),
			("u32", "indices[1]", Value::U32(8)),
			// `reflect` keeps a normal that isn't unit length as it is.
			(
				"vec2f",
				"reflect(vec2f(1.0, 2.0), vec2f(2.0, 0.0))",
				Value::Vec2F([-7.0, 2.0]),
			),
			("f32", "dot(vec3f(1.0, 2.0, 3.0), vec3f(4.0, 5.0, 6.0))", Value::F32(32.0)),
			(
				"vec3f",
				"cross(vec3f(1.0, 0.0, 0.0), vec3f(0.0, 1.0, 0.0))",
				Value::Vec3F([0.0, 0.0, 1.0]),
			),
			("f32", "length(vec2f(3.0, 4.0))", Value::F32(5.0)),
			("f32", "distance(vec3f(1.0, 2.0, 3.0), vec3f(4.0, 6.0, 3.0))", Value::F32(5.0)),
			("f32", "f32(signed)", Value::F32(-4.0)),
			("u32", "u32(signed)", Value::U32(u32::MAX - 3)),
			(
				"vec2f",
				"mix(vec2f(0.0, 2.0), vec2f(4.0, 6.0), 0.25)",
				Value::Vec2F([1.0, 3.0]),
			),
			(
				"vec3f",
				"mix(vec3f(0.0, 2.0, 4.0), vec3f(4.0, 6.0, 8.0), 0.5)",
				Value::Vec3F([2.0, 4.0, 6.0]),
			),
			(
				"vec4f",
				"mix(vec4f(0.0, 2.0, 4.0, 6.0), vec4f(4.0, 6.0, 8.0, 10.0), 0.5)",
				Value::Vec4F([2.0, 4.0, 6.0, 8.0]),
			),
			("f32", "mix(2.0, 4.0, 0.25)", Value::F32(2.5)),
			("i32", "min(negative, high + 1)", Value::I32(-3)),
			("u32", "max(one + 2, five)", Value::U32(5)),
			("i32", "clamp(low - 3, low, high)", Value::I32(-4)),
			("u32", "clamp(five + 2, zero, four)", Value::U32(4)),
			("f32", "max(1.5, 2.5)", Value::F32(2.5)),
			("f32", "clamp(1.5, 0.0, 1.0)", Value::F32(1.0)),
			("vec3f16", "normalize(vec3f16(3.0, 4.0, 0.0))", half([0.6, 0.8, 0.0])),
			(
				"f16",
				"dot(normalize(vec3f16(3.0, 4.0, 0.0)), vec3f16(0.0, 1.0, 0.0))",
				Value::F16(f16::from_f32(0.8)),
			),
			("f16", "fma(f16(2.0), f16(3.0), f16(1.0))", Value::F16(f16::from_f32(7.0))),
			(
				"vec3f16",
				"fma(vec3f16(2.0, 3.0, 4.0), vec3f16(3.0, 4.0, 5.0), vec3f16(1.0, 2.0, 3.0))",
				half([7.0, 14.0, 23.0]),
			),
			("f32", "abs(0.0 - 2.5)", Value::F32(2.5)),
			("f32", "sqrt(9.0)", Value::F32(3.0)),
			("f32", "exp(1.0)", Value::F32(E)),
			("f32", "sin(0.0)", Value::F32(0.0)),
			("f32", "cos(0.0)", Value::F32(1.0)),
			("f32", "tan(0.0)", Value::F32(0.0)),
			("f32", "asin(1.0)", Value::F32(FRAC_PI_2)),
			("f32", "atan2(1.0, 0.0)", Value::F32(FRAC_PI_2)),
			("f32", "floor(1.75)", Value::F32(1.0)),
			("f32", "ceil(1.25)", Value::F32(2.0)),
			("f32", "ceil(0.0 - 1.75)", Value::F32(-1.0)),
			("f32", "fract(1.25)", Value::F32(0.25)),
			("f32", "round(2.5)", Value::F32(3.0)),
			("f32", "radians(180.0)", Value::F32(PI)),
			("f32", "inversesqrt(4.0)", Value::F32(0.5)),
			("f32", "smoothstep(0.0, 1.0, 0.5)", Value::F32(0.5)),
			("f32", "log2(8.0)", Value::F32(3.0)),
			("vec2f", "sincos(0.0)", Value::Vec2F([0.0, 1.0])),
			(
				"vec2f",
				"fma(vec2f(2.0, 3.0), vec2f(4.0, 5.0), vec2f(1.0, 2.0))",
				Value::Vec2F([9.0, 17.0]),
			),
			("vec2i", "round_to_i32(vec2f(0.0 - 1.6, 2.4))", Value::Vec2I([-2, 2])),
			(
				"vec4f",
				"sign(vec4f(-2.0, 0.0, 0.5, 3.0))",
				Value::Vec4F([-1.0, 0.0, 1.0, 1.0]),
			),
			("f32", "sign(0.0 / 0.0)", Value::F32(f32::NAN)),
			("vec2f", "exp2(vec2f(3.0, -1.0))", Value::Vec2F([8.0, 0.5])),
			// Component-wise intrinsics apply to each component of a vector.
			("vec3f", "min(value, vec3f(0.0, 1.0, 2.0))", Value::Vec3F([-2.25, 0.0, 2.0])),
			("vec3f", "max(value, vec3f(0.0, 1.0, 2.0))", Value::Vec3F([0.0, 1.0, 4.0])),
			(
				"vec3f",
				"clamp(value, vec3f(-1.0, -1.0, -1.0), vec3f(1.0, 1.0, 1.0))",
				Value::Vec3F([-1.0, 0.0, 1.0]),
			),
			("vec3f", "abs(value)", Value::Vec3F([2.25, 0.0, 4.0])),
			("vec3f", "sqrt(abs(value))", Value::Vec3F([1.5, 0.0, 2.0])),
			("vec3f", "floor(value)", Value::Vec3F([-3.0, 0.0, 4.0])),
			("vec3f", "ceil(value)", Value::Vec3F([-2.0, 0.0, 4.0])),
			("vec3f", "fract(value)", Value::Vec3F([0.75, 0.0, 0.0])),
			("vec3f", "step(vec3f(0.0, 0.0, 5.0), value)", Value::Vec3F([0.0, 1.0, 0.0])),
			(
				"vec3f",
				"smoothstep(vec3f(0.0, 0.0, 0.0), vec3f(4.0, 4.0, 8.0), vec3f(1.0, 2.0, 2.0))",
				Value::Vec3F([0.15625, 0.5, 0.15625]),
			),
			(
				"vec2f16",
				"floor(vec2f16(vec2f(1.5, -1.5)))",
				Value::Vec2F16([f16::from_f32(1.0), f16::from_f32(-2.0)]),
			),
			("vec2u", "min(vec2u(7, 2), vec2u(3, 9))", Value::Vec2U([3, 2])),
			("vec2u", "clamp(vec2u(7, 2), vec2u(3, 3), vec2u(5, 5))", Value::Vec2U([5, 3])),
			// `find_lsb` returns all ones for zero.
			("u32", "find_lsb(zero)", Value::U32(u32::MAX)),
			("u32", "find_lsb(top)", Value::U32(31)),
			("u32", "find_lsb(40)", Value::U32(3)),
			("u32", "find_lsb(1)", Value::U32(0)),
			("u32", "if (is_nan(zero_f16 / zero_f16)) { 1 } else { 0 }", Value::U32(1)),
			("u32", "if (is_infinite(one_f16 / zero_f16)) { 1 } else { 0 }", Value::U32(1)),
			(
				"u32",
				"if (is_finite(one_f16) && is_normal(one_f16)) { 1 } else { 0 }",
				Value::U32(1),
			),
			(
				"u32",
				"if (is_nan(0.0 / 0.0) && is_infinite(1.0 / 0.0)) { 1 } else { 0 }",
				Value::U32(1),
			),
			("u32", "if (is_finite(1.0) && is_normal(1.0)) { 1 } else { 0 }", Value::U32(1)),
			// `^` binds tighter than `|` and looser than `&`.
			("u32", "mask ^ 10", Value::U32(6)),
			("u32", "1 | mask ^ 6 & 3", Value::U32(1 | (12 ^ (6 & 3)))),
			// Unsigned negation wraps, as in C-family shading languages.
			("u32", "-one", Value::U32(u32::MAX)),
			("u32", "~one ^ 3", Value::U32(!1 ^ 3)),
			// Negation binds tighter than the product.
			("f32", "-x * 2.0", Value::F32(-5.0)),
			("vec3f", "-vec3f(1.0, -2.0, 3.0)", Value::Vec3F([-1.0, 2.0, -3.0])),
			("u32", "if (!(one == 1)) { 10 } else { 20 }", Value::U32(20)),
			// A run fails on division by zero, so these pass only when the branch or right side that divides by zero
			// doesn't run.
			("u32", "if (zero != 0) { four / zero } else { 7 }", Value::U32(7)),
			("u32", "four / (if (zero == 0) { four } else { zero })", Value::U32(1)),
			(
				"u32",
				"if (four < 2) { 10 } else if (four < 5) { 20 } else { 30 }",
				Value::U32(20),
			),
			("f32", "if (four > 3 || zero > 1) { 1.5 } else { 2.5 }", Value::F32(1.5)),
			("u32", "if (zero != 0 && four / zero > 1) { 1 } else { 2 }", Value::U32(2)),
			("u32", "if (zero == 0 || four / zero > 1) { 3 } else { 4 }", Value::U32(3)),
			("u32", "if (zero == 0 && four / 2 > 1) { 5 } else { 6 }", Value::U32(5)),
			("u32", "if (zero != 0 || four / 2 > 3) { 7 } else { 8 }", Value::U32(8)),
		],
	);
}

const TEXTURE_DESCRIPTOR_ARRAY_SHADER: &str = r#"
textures: descriptor<{ type: Texture2D, binding: 0, access: read, count: 3 }>;

main: fn (pipeline_input: interface { index: u32, uv: vec2f }) -> output { color: vec4f } {
	return { color: sample(textures[pipeline_input.index], pipeline_input.uv) };
}
"#;

#[test]
fn dynamic_const_array_indices_select_runtime_elements() {
	let builtins = crate::Builtins::new();
	let script = r#"
	WEIGHTS: const f32[3] = f32[3](0.25, 0.5, 0.75);
	main: fn () -> void {
		let index: u32 = 2;
		result.value = WEIGHTS[index];
	}
	"#;
	let program = buffer_root(&builtins, "result", 0, &[("value", "f32")]);
	let executable = compile_test_program(script, program);
	let result = run_slot(&executable, 0);

	assert_eq!(result.read("value").expect("Expected selected weight"), Value::F32(0.75));
}

#[test]
fn descriptor_binding_errors_report_resource_kinds_consistently() {
	let slot = ResourceSlot::new(2);
	let mut texture = Texture::new(1, 1).expect("Expected texture");
	// No program declares these slots, so the bindings resolve no names.
	let slots = std::collections::HashMap::new();
	let mut descriptors = DescriptorBindings::new(&slots);
	descriptors.bind_texture(slot, &mut texture);

	assert_eq!(
		descriptors.buffer_mut(slot).expect_err("A texture is not a buffer"),
		VmError::DescriptorTypeMismatch {
			slot,
			expected: "buffer",
			found: "texture",
		}
	);
	assert!(
		VmError::UnboundDescriptor { slot }
			.to_string()
			.contains("no resource was bound")
	);
}

#[test]
fn rebinding_a_descriptor_slot_replaces_its_previous_resource() {
	let slot = ResourceSlot::new(2);
	let mut previous = Texture::new(1, 1).expect("Expected previous texture");
	let mut replacement = Texture::new(1, 1).expect("Expected replacement texture");
	// No program declares these slots, so the bindings resolve no names.
	let slots = std::collections::HashMap::new();
	let mut descriptors = DescriptorBindings::new(&slots);
	descriptors.bind_image(slot, &mut previous);
	descriptors.bind_image(slot, &mut replacement);
	descriptors
		.image_mut(slot)
		.expect("Expected replacement image binding")
		.write([0, 0], [1.0, 2.0, 3.0, 4.0])
		.expect("Expected replacement image write");

	assert_eq!(previous.fetch([0, 0]).expect("Expected previous image texel"), [0.0; 4]);
	assert_eq!(
		replacement.fetch([0, 0]).expect("Expected replacement image texel"),
		[1.0, 2.0, 3.0, 4.0]
	);
}

#[test]
fn specialization_values_select_x_and_y_components() {
	let builtins = crate::Builtins::new();
	for (axis, expected) in [([1.0, 0.0], 1.0), ([0.0, 1.0], 2.0)] {
		let script = r#"
		main: fn () -> void {
			result.value = axis.x + axis.y * 2.0;
		}
		"#;
		let mut program = buffer_root(&builtins, "result", 0, &[("value", "f32")]);
		let vec2f = program.get_child(program.root(), "vec2f").expect("Expected vec2f");
		let axis_name = program.intern("axis");
		program.add_to_root(Node::specialization(axis_name, vec2f, 0));
		let program = compile_to_besl(script, program).expect("Expected lexed specialization program");
		let mut specializations = SpecializationValues::new();
		specializations.set("axis", Value::Vec2F(axis));
		let executable = ExecutableProgram::compile_with_specializations(&program, &specializations)
			.expect("Expected specialized executable");
		let result = run_slot(&executable, 0);

		assert_eq!(
			result.read("value").expect("Expected specialization result"),
			Value::F32(expected)
		);
	}
}

#[test]
fn bool_members_pack_into_bits_in_declaration_order() {
	let builtins = crate::Builtins::new();
	let executable = compile_test_program(
		r#"
		Flags: struct {
			a: bool,
			b: bool,
			value: u32,
			c: bool,
		}
		Many: struct {
			f0: bool, f1: bool, f2: bool, f3: bool, f4: bool, f5: bool, f6: bool, f7: bool, f8: bool,
		}
		flags: descriptor<{ type: Flags, binding: 0, access: read_write }>;
		many: descriptor<{ type: Many, binding: 1, access: read_write }>;
		main: fn () -> void {
			flags.b = true;
			flags.c = true;
			flags.a = flags.b;
			flags.b = false;
			let local: Flags = Flags(true, false, 7, flags.c);
			if (local.a && !local.b && local.c) {
				flags.value = local.value;
			}
			many.f8 = true;
			many.f0 = local.a;
		}
		"#,
		crate::Program::new(&builtins),
	);
	let mut flags = executable.buffer(ResourceSlot::new(0));
	let mut many = executable.buffer(ResourceSlot::new(1));
	let mut descriptors = executable.bindings();
	descriptors.bind_buffer(ResourceSlot::new(0), &mut flags);
	descriptors.bind_buffer(ResourceSlot::new(1), &mut many);
	executable.run_main(&mut descriptors).expect("Expected execution to succeed");

	// `a` and `b` share byte 0, `value` starts on its 4-byte alignment, and `c` starts a new byte after it. The struct
	// rounds up to its 4-byte alignment.
	let mut expected = vec![0b01, 0, 0, 0];
	expected.extend(7u32.to_ne_bytes());
	expected.extend([0b1, 0, 0, 0]);
	assert_eq!(flags.bytes(), expected);
	// The ninth `bool` of a run spills into a second byte.
	assert_eq!(many.bytes(), [0b1, 0b1]);
}

#[test]
fn buffer_members_start_on_their_scalar_alignment() {
	let builtins = crate::Builtins::new();
	let executable = compile_test_program(
		r#"
		Record: struct {
			small: u8,
			value: u32,
			half: f16,
			position: vec3f,
		}
		record: descriptor<{ type: Record, binding: 0, access: read_write }>;
		main: fn () -> void {
			record.value = 3;
		}
		"#,
		crate::Program::new(&builtins),
	);
	let layout = executable
		.buffer_layout(ResourceSlot::new(0))
		.expect("Expected buffer layout");

	let offsets = layout.members().iter().map(|member| member.offset()).collect::<Vec<_>>();
	assert_eq!(offsets, [0, 4, 8, 12]);
	assert_eq!(layout.size(), 24);
}
