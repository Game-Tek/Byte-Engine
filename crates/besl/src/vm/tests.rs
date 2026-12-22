//! Focused regressions for the VM's private instruction and numeric semantics.

use super::{
	Buffer, ExecutableProgram, ExecutionConfig, Lane, MeshOutputs, Place, ResourceSlot, Sampler,
	SpecializationValues, TaskOutputs, Texture, Value, VmError, f16,
};
use crate::sampler::Reduction;
use crate::{BindingTypes, Builtins, Node, Program, compile_to_besl};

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

fn compile_test_program(script: &str, program: Program<'_>) -> ExecutableProgram {
	let program = compile_to_besl(script, program).expect("lexed program");
	ExecutableProgram::compile(&program).expect("runnable program")
}

pub(super) fn compile_result(script: &str) -> Result<ExecutableProgram, VmError> {
	let builtins = Builtins::new();
	let program = compile_to_besl(script, Program::new(&builtins)).expect("lexed program");
	ExecutableProgram::compile(&program)
}

pub(super) fn compile_source(script: &str) -> ExecutableProgram {
	compile_result(script).expect("runnable program")
}

fn run_with_buffer(executable: &ExecutableProgram, slot: ResourceSlot, buffer: &mut Buffer) {
	let mut descriptors = executable.bindings();
	descriptors.bind_buffer(slot, buffer);
	executable.run_main(&mut descriptors).expect("execution");
}

fn buffer_root<'a>(builtins: &'a Builtins, name: &str, slot: u32, members: &[(&str, &str)]) -> Program<'a> {
	let mut program = Program::new(builtins);
	let members = members
		.iter()
		.map(|(member, type_name)| {
			let r#type = program.get_child(program.root(), type_name).expect(type_name);
			let member_name = program.intern(member);
			program.add(Node::member(member_name, r#type))
		})
		.collect();
	let name = program.intern(name);
	program.add_to_root(Node::binding(name, BindingTypes::Buffer { members }, slot, true, true));
	program
}

fn run_slot(executable: &ExecutableProgram, slot: u32) -> Buffer {
	let slot = ResourceSlot::new(slot);
	let mut buffer = executable.buffer(slot);
	run_with_buffer(executable, slot, &mut buffer);
	buffer
}

fn run_buffer_script(script: &str, name: &str, members: &[(&str, &str)]) -> Buffer {
	let builtins = Builtins::new();
	run_slot(&compile_test_program(script, buffer_root(&builtins, name, 0, members)), 0)
}

fn indexed_lanes(count: u32) -> Vec<Lane> {
	(0..count).map(|thread_idx| Lane { thread_idx, ..Lane::default() }).collect()
}

fn run_workgroup_slot(executable: &ExecutableProgram, slot: u32, lanes: &[Lane]) -> Buffer {
	let slot = ResourceSlot::new(slot);
	let mut buffer = executable.buffer(slot);
	let mut descriptors = executable.bindings();
	descriptors.bind_buffer(slot, &mut buffer);
	executable
		.run_workgroup(&mut descriptors, &ExecutionConfig::default(), lanes)
		.expect("workgroup execution");
	buffer
}

fn assert_members(buffer: &Buffer, expected: &[(&str, Value)]) {
	for (name, value) in expected {
		assert_eq!(buffer.read(*name).expect(name), *value, "{name}");
	}
}

fn write_texture(texture: &mut Texture, texels: &[([u32; 2], [f32; 4])]) {
	for (coord, value) in texels {
		texture.write(*coord, *value).expect("texture write");
	}
}

#[test]
fn executable_program_round_trips_f16_arithmetic_casts_and_packed_buffer_values() {
	let builtins = Builtins::new();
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
	}"#;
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
	let layout = executable.buffer_layout(slot).unwrap();
	assert_eq!(layout.member("value").unwrap().value_type().size(), 4);
	assert_eq!(layout.member("component").unwrap().value_type().size(), 2);
	assert_eq!(layout.member("component").unwrap().offset(), 16);

	let buffer = run_slot(&executable, 0);
	let half = f16::from_f32;
	assert_members(
		&buffer,
		&[
			("value", Value::Vec2F16([half(2.25), half(2.5)])),
			("narrowed", Value::Vec2F16([half(3.5), half(4.25)])),
			("widened", Value::Vec2F([3.5, 4.25])),
			("as_u32", Value::U32(7)),
		],
	);
	assert_eq!(buffer.read_as::<f16>("component").unwrap(), half(2.5));
	assert_eq!(buffer.read_as::<f32>("as_f32").unwrap(), 2.5);
	assert_eq!(buffer.read_as::<f16>("literal").unwrap(), half(0.25));
	assert_eq!(u16::from_ne_bytes(buffer.bytes()[16..18].try_into().unwrap()), half(2.5).to_bits());
}

#[test]
fn executable_program_reads_and_writes_vector_components_by_runtime_index() {
	let builtins = Builtins::new();
	let script = r#"
	main: fn () -> void {
		let words: vec4u = vec4u(1, 2, 3, 4);
		let index: u32 = result.index;
		words[index] = words[index] | 16;
		words[index + 1] = 7;
		result.words = words;
		result.selected = words[index];
	}"#;
	let program = buffer_root(&builtins, "result", 0, &[("index", "u32"), ("words", "vec4u"), ("selected", "u32")]);
	let executable = compile_test_program(script, program);
	let slot = ResourceSlot::new(0);
	let mut result = executable.buffer(slot);
	result.write("index", Value::U32(1)).unwrap();
	run_with_buffer(&executable, slot, &mut result);
	assert_members(&result, &[("words", Value::Vec4U([1, 18, 7, 4])), ("selected", Value::U32(18))]);

	result.write("index", Value::U32(3)).unwrap();
	let mut descriptors = executable.bindings();
	descriptors.bind_buffer(slot, &mut result);
	assert!(matches!(
		executable.run_main(&mut descriptors),
		Err(VmError::BufferArrayIndexOutOfBounds { index: 4, count: 4 })
	));
}

#[test]
fn executable_program_reads_and_writes_buffer_array_elements() {
	let builtins = Builtins::new();
	let mut program = Program::new(&builtins);
	let float_type = program.get_child(program.root(), "f32").unwrap();
	let values_name = program.intern("values");
	let values = program.add(Node::array(values_name, float_type, 3));
	let value_name = program.intern("value");
	let value = program.add(Node::member(value_name, float_type));
	let buff_name = program.intern("buff");
	program.add_to_root(Node::binding(buff_name, BindingTypes::Buffer { members: vec![values, value] }, 0, true, true));

	let executable = compile_test_program(
		"main: fn () -> void { let index: u32 = 1; buff.values[index] = 7.5; buff.value = buff.values[index]; }",
		program,
	);
	let slot = ResourceSlot::new(0);
	let mut buffer = executable.buffer(slot);
	buffer.write(Place::from("values").at(1), Value::F32(2.5)).unwrap();
	run_with_buffer(&executable, slot, &mut buffer);
	assert_eq!(read_f32s(&buffer, 4), vec![0.0, 7.5, 0.0, 7.5]);
}

#[test]
fn executable_program_avoids_intermediate_f32_rounding_in_f16_fma() {
	let executable = compile_source(
		r#"
		FmaCase: struct {
			first: f16, second: f16, third: f16, result: f16,
			first_vector: vec4f16, second_vector: vec4f16, third_vector: vec4f16, result_vector: vec4f16,
		}
		fma_case: descriptor<{ type: FmaCase, binding: 0, access: read_write }>;
		main: fn () -> void {
			fma_case.result = fma(fma_case.first, fma_case.second, fma_case.third);
			fma_case.result_vector = fma(fma_case.first_vector, fma_case.second_vector, fma_case.third_vector);
		}"#,
	);
	let slot = ResourceSlot::new(0);
	let mut buffer = executable.buffer(slot);
	let (a, b, c) = (f16::from_bits(0x852b), f16::from_bits(0x7603), f16::from_bits(0x87f1));
	for (name, val) in [
		("first", Value::F16(a)),
		("second", Value::F16(b)),
		("third", Value::F16(c)),
		("first_vector", Value::Vec4F16([a; 4])),
		("second_vector", Value::Vec4F16([b; 4])),
		("third_vector", Value::Vec4F16([c; 4])),
	] {
		buffer.write(name, val).unwrap();
	}
	run_with_buffer(&executable, slot, &mut buffer);
	assert_eq!(buffer.read_as::<f16>("result").unwrap().to_bits(), 0xbfc5);
	assert_eq!(buffer.read("result_vector").unwrap(), Value::Vec4F16([f16::from_bits(0xbfc5); 4]));
}

fn assert_results(declarations: &str, prelude: &str, cases: &[(&str, &str, Value)]) {
	let names: Vec<String> = (0..cases.len()).map(|i| format!("v{i}")).collect();
	let members: Vec<(&str, &str)> = names.iter().zip(cases).map(|(n, c)| (n.as_str(), c.0)).collect();
	let stores: String = names.iter().zip(cases).map(|(n, c)| format!("buff.{n} = {};\n", c.1)).collect();
	let script = format!("{declarations}\nmain: fn () -> void {{\n{prelude}\n{stores}}}");
	let buffer = run_buffer_script(&script, "buff", &members);
	for (name, (_, expr, expected)) in names.iter().zip(cases) {
		match (buffer.read(name.as_str()).unwrap(), expected) {
			(Value::F32(found), Value::F32(expected)) => assert!(
				(found - expected).abs() <= 1e-5 || found.is_nan() && expected.is_nan(),
				"`{expr}` gave {found}, not {expected}"
			),
			(found, expected) => assert_eq!(found, *expected, "`{expr}`"),
		}
	}
}

#[test]
fn intrinsics_and_operators_compute_their_results() {
	use std::f32::consts::{E, FRAC_PI_2, PI};
	let half = |values: [f32; 3]| Value::Vec3F16(values.map(f16::from_f32));
	let identity = std::array::from_fn(|i| if i % 5 == 0 { 1.0 } else { 0.0 });
	let declarations = r#"
		WEIGHTS: const f32[3] = f32[3](0.25, 0.5, 0.75);
		mirror_indices: fn (indices: u32[3]) -> u32[3] { return indices; }
		two: fn () -> u32 { return 2; }
	"#;
	let prelude = r#"
		let projection: mat4f = mat4f(vec4f(1.0, 2.0, 3.0, 4.0), vec4f(5.0, 6.0, 7.0, 8.0), vec4f(9.0, 10.0, 11.0, 12.0), vec4f(13.0, 14.0, 15.0, 16.0));
		let model: mat4x3f = mat4x3f(vec3f(1.0, 2.0, 3.0), vec3f(4.0, 5.0, 6.0), vec3f(7.0, 8.0, 9.0), vec3f(10.0, 11.0, 12.0));
		let unit: mat4f = mat4f(vec4f(1.0, 0.0, 0.0, 0.0), vec4f(0.0, 1.0, 0.0, 0.0), vec4f(0.0, 0.0, 1.0, 0.0), vec4f(0.0, 0.0, 0.0, 1.0));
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
			("vec4u16", "vec4u16(1, 2, 3, 4) + vec4u16(4, 3, 2, 1)", Value::Vec4U16([5, 5, 5, 5])),
			("u16", "(vec4u16(1, 2, 3, 4) + vec4u16(4, 3, 2, 1)).w", Value::U16(5)),
			("f32", "WEIGHTS[two()]", Value::F32(0.75)),
			("vec3f", "vec3f(1.0, 2.0, 3.0) + vec3f(4.0, 5.0, 6.0)", Value::Vec3F([5.0, 7.0, 9.0])),
			("vec4f", "vec4f(1.0, 2.0, 3.0, 4.0) * 2.0", Value::Vec4F([2.0, 4.0, 6.0, 8.0])),
			(
				"mat4f",
				"unit + mat4f(vec4f(1.0, 1.0, 1.0, 1.0), vec4f(1.0, 1.0, 1.0, 1.0), vec4f(1.0, 1.0, 1.0, 1.0), vec4f(1.0, 1.0, 1.0, 1.0))",
				Value::Mat4F(identity.map(|v: f32| v + 1.0)),
			),
			("vec4f", "projection[2]", Value::Vec4F([9.0, 10.0, 11.0, 12.0])),
			("vec3f", "model[3]", Value::Vec3F([10.0, 11.0, 12.0])),
			("u32", "indices[1]", Value::U32(8)),
			("vec2f", "reflect(vec2f(1.0, 2.0), vec2f(2.0, 0.0))", Value::Vec2F([-7.0, 2.0])),
			("f32", "dot(vec3f(1.0, 2.0, 3.0), vec3f(4.0, 5.0, 6.0))", Value::F32(32.0)),
			("vec3f", "cross(vec3f(1.0, 0.0, 0.0), vec3f(0.0, 1.0, 0.0))", Value::Vec3F([0.0, 0.0, 1.0])),
			("f32", "length(vec2f(3.0, 4.0))", Value::F32(5.0)),
			("f32", "distance(vec3f(1.0, 2.0, 3.0), vec3f(4.0, 6.0, 3.0))", Value::F32(5.0)),
			("f32", "f32(signed)", Value::F32(-4.0)),
			("u32", "u32(signed)", Value::U32(u32::MAX - 3)),
			("vec2f", "mix(vec2f(0.0, 2.0), vec2f(4.0, 6.0), 0.25)", Value::Vec2F([1.0, 3.0])),
			("vec3f", "mix(vec3f(0.0, 2.0, 4.0), vec3f(4.0, 6.0, 8.0), 0.5)", Value::Vec3F([2.0, 4.0, 6.0])),
			("vec4f", "mix(vec4f(0.0, 2.0, 4.0, 6.0), vec4f(4.0, 6.0, 8.0, 10.0), 0.5)", Value::Vec4F([2.0, 4.0, 6.0, 8.0])),
			("f32", "mix(2.0, 4.0, 0.25)", Value::F32(2.5)),
			("i32", "min(negative, high + 1)", Value::I32(-3)),
			("u32", "max(one + 2, five)", Value::U32(5)),
			("i32", "clamp(low - 3, low, high)", Value::I32(-4)),
			("u32", "clamp(five + 2, zero, four)", Value::U32(4)),
			("f32", "max(1.5, 2.5)", Value::F32(2.5)),
			("f32", "clamp(1.5, 0.0, 1.0)", Value::F32(1.0)),
			("vec3f16", "normalize(vec3f16(3.0, 4.0, 0.0))", half([0.6, 0.8, 0.0])),
			("f16", "dot(normalize(vec3f16(3.0, 4.0, 0.0)), vec3f16(0.0, 1.0, 0.0))", Value::F16(f16::from_f32(0.8))),
			("f16", "fma(f16(2.0), f16(3.0), f16(1.0))", Value::F16(f16::from_f32(7.0))),
			("vec3f16", "fma(vec3f16(2.0, 3.0, 4.0), vec3f16(3.0, 4.0, 5.0), vec3f16(1.0, 2.0, 3.0))", half([7.0, 14.0, 23.0])),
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
			("vec2f", "fma(vec2f(2.0, 3.0), vec2f(4.0, 5.0), vec2f(1.0, 2.0))", Value::Vec2F([9.0, 17.0])),
			("vec2i", "round_to_i32(vec2f(0.0 - 1.6, 2.4))", Value::Vec2I([-2, 2])),
			("vec4f", "sign(vec4f(-2.0, 0.0, 0.5, 3.0))", Value::Vec4F([-1.0, 0.0, 1.0, 1.0])),
			("f32", "sign(0.0 / 0.0)", Value::F32(f32::NAN)),
			("vec2f", "exp2(vec2f(3.0, -1.0))", Value::Vec2F([8.0, 0.5])),
			("vec3f", "min(value, vec3f(0.0, 1.0, 2.0))", Value::Vec3F([-2.25, 0.0, 2.0])),
			("vec3f", "max(value, vec3f(0.0, 1.0, 2.0))", Value::Vec3F([0.0, 1.0, 4.0])),
			("vec3f", "clamp(value, vec3f(-1.0, -1.0, -1.0), vec3f(1.0, 1.0, 1.0))", Value::Vec3F([-1.0, 0.0, 1.0])),
			("vec3f", "abs(value)", Value::Vec3F([2.25, 0.0, 4.0])),
			("vec3f", "sqrt(abs(value))", Value::Vec3F([1.5, 0.0, 2.0])),
			("vec3f", "floor(value)", Value::Vec3F([-3.0, 0.0, 4.0])),
			("vec3f", "ceil(value)", Value::Vec3F([-2.0, 0.0, 4.0])),
			("vec3f", "fract(value)", Value::Vec3F([0.75, 0.0, 0.0])),
			("vec3f", "step(vec3f(0.0, 0.0, 5.0), value)", Value::Vec3F([0.0, 1.0, 0.0])),
			("vec3f", "smoothstep(vec3f(0.0, 0.0, 0.0), vec3f(4.0, 4.0, 8.0), vec3f(1.0, 2.0, 2.0))", Value::Vec3F([0.15625, 0.5, 0.15625])),
			("vec2f16", "floor(vec2f16(vec2f(1.5, -1.5)))", Value::Vec2F16([f16::from_f32(1.0), f16::from_f32(-2.0)])),
			("vec2u", "min(vec2u(7, 2), vec2u(3, 9))", Value::Vec2U([3, 2])),
			("vec2u", "clamp(vec2u(7, 2), vec2u(3, 3), vec2u(5, 5))", Value::Vec2U([5, 3])),
			("u32", "find_lsb(zero)", Value::U32(u32::MAX)),
			("u32", "find_lsb(top)", Value::U32(31)),
			("u32", "find_lsb(40)", Value::U32(3)),
			("u32", "find_lsb(1)", Value::U32(0)),
			("u32", "when is_nan(zero_f16 / zero_f16) { true => { 1 } false => { 0 } }", Value::U32(1)),
			("u32", "when is_infinite(one_f16 / zero_f16) { true => { 1 } false => { 0 } }", Value::U32(1)),
			("u32", "when is_finite(one_f16) && is_normal(one_f16) { true => { 1 } false => { 0 } }", Value::U32(1)),
			("u32", "when is_nan(0.0 / 0.0) && is_infinite(1.0 / 0.0) { true => { 1 } false => { 0 } }", Value::U32(1)),
			("u32", "when is_finite(1.0) && is_normal(1.0) { true => { 1 } false => { 0 } }", Value::U32(1)),
			("u32", "mask ^ 10", Value::U32(6)),
			("u32", "1 | mask ^ 6 & 3", Value::U32(1 | (12 ^ (6 & 3)))),
			("u32", "-one", Value::U32(u32::MAX)),
			("u32", "~one ^ 3", Value::U32(!1 ^ 3)),
			("f32", "-x * 2.0", Value::F32(-5.0)),
			("vec3f", "-vec3f(1.0, -2.0, 3.0)", Value::Vec3F([-1.0, 2.0, -3.0])),
			("u32", "when !(one == 1) { true => { 10 } false => { 20 } }", Value::U32(20)),
			("u32", "when zero != 0 { true => { four / zero } false => { 7 } }", Value::U32(7)),
			("u32", "four / (when zero == 0 { true => { four } false => { zero } })", Value::U32(1)),
			("u32", "when four < 2 { true => { 10 } false => when four < 5 { true => { 20 } false => { 30 } } }", Value::U32(20)),
			("f32", "when four > 3 || zero > 1 { true => { 1.5 } false => { 2.5 } }", Value::F32(1.5)),
			("u32", "when zero != 0 && four / zero > 1 { true => { 1 } false => { 2 } }", Value::U32(2)),
			("u32", "when zero == 0 || four / zero > 1 { true => { 3 } false => { 4 } }", Value::U32(3)),
			("u32", "when zero == 0 && four / 2 > 1 { true => { 5 } false => { 6 } }", Value::U32(5)),
			("u32", "when zero != 0 || four / 2 > 3 { true => { 7 } false => { 8 } }", Value::U32(8)),
		],
	);
}

#[test]
fn specialization_values_select_x_and_y_components() {
	let builtins = Builtins::new();
	for (axis, expected) in [([1.0, 0.0], 1.0), ([0.0, 1.0], 2.0)] {
		let mut program = buffer_root(&builtins, "result", 0, &[("value", "f32")]);
		let vec2f = program.get_child(program.root(), "vec2f").unwrap();
		let axis_name = program.intern("axis");
		program.add_to_root(Node::specialization(axis_name, vec2f, 0));
		let program = compile_to_besl("main: fn () -> void { result.value = axis.x + axis.y * 2.0; }", program).unwrap();
		let mut specializations = SpecializationValues::new();
		specializations.set("axis", Value::Vec2F(axis));
		let executable = ExecutableProgram::compile_with_specializations(&program, &specializations).unwrap();
		assert_eq!(run_slot(&executable, 0).read("value").unwrap(), Value::F32(expected));
	}
}

#[test]
fn bool_members_pack_into_bits_in_declaration_order() {
	let executable = compile_source(
		r#"
		Flags: struct { a: bool, b: bool, value: u32, c: bool }
		Many: struct { f0: bool, f1: bool, f2: bool, f3: bool, f4: bool, f5: bool, f6: bool, f7: bool, f8: bool }
		flags: descriptor<{ type: Flags, binding: 0, access: read_write }>;
		many: descriptor<{ type: Many, binding: 1, access: read_write }>;
		main: fn () -> void {
			flags.b = true;
			flags.c = true;
			flags.a = flags.b;
			flags.b = false;
			let local: Flags = Flags(true, false, 7, flags.c);
			when local.a && !local.b && local.c { true => { flags.value = local.value; } false => {} }
			many.f8 = true;
			many.f0 = local.a;
		}"#,
	);
	let mut flags = executable.buffer(ResourceSlot::new(0));
	let mut many = executable.buffer(ResourceSlot::new(1));
	let mut descriptors = executable.bindings();
	descriptors.bind_buffer(ResourceSlot::new(0), &mut flags);
	descriptors.bind_buffer(ResourceSlot::new(1), &mut many);
	executable.run_main(&mut descriptors).unwrap();

	let mut expected = vec![0b01, 0, 0, 0];
	expected.extend(7u32.to_ne_bytes());
	expected.extend([0b1, 0, 0, 0]);
	assert_eq!(flags.bytes(), expected);
	assert_eq!(many.bytes(), [0b1, 0b1]);
}

#[test]
fn buffer_members_start_on_their_scalar_alignment() {
	let executable = compile_source(
		r#"
		Record: struct { small: u8, value: u32, half: f16, position: vec3f }
		record: descriptor<{ type: Record, binding: 0, access: read_write }>;
		main: fn () -> void { record.value = 3; }"#,
	);
	let layout = executable.buffer_layout(ResourceSlot::new(0)).unwrap();
	let offsets: Vec<_> = layout.members().iter().map(|m| m.offset()).collect();
	assert_eq!(offsets, [0, 4, 8, 12]);
	assert_eq!(layout.size(), 24);
}

#[test]
fn buffer_write_bytes_checks_length_and_overwrites_storage() {
	let executable = compile_source(
		r#"
		Data: struct { first: u32, second: f32 }
		data: descriptor<{ type: Data, binding: 0, access: read_write }>;
		main: fn () -> void { data.first = 0; }"#,
	);
	let mut buffer = executable.buffer(ResourceSlot::new(0));
	let mut bytes = Vec::with_capacity(8);
	bytes.extend(42u32.to_ne_bytes());
	bytes.extend(3.5f32.to_ne_bytes());

	buffer.write_bytes(&bytes).unwrap();
	assert_members(&buffer, &[("first", Value::U32(42)), ("second", Value::F32(3.5))]);
	assert!(matches!(buffer.write_bytes(&bytes[..4]), Err(VmError::UnsupportedBufferLayout { .. })));
	assert!(matches!(buffer.write_bytes(&[0u8; 12]), Err(VmError::UnsupportedBufferLayout { .. })));
}
