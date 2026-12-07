//! Run with `cargo bench -p byte-engine-besl --bench vm`.

use besl::{
	BindingTypes, Node, Program, compile_to_besl,
	vm::{Buffer, ExecutableProgram, ResourceSlot},
};
use divan::{Bencher, counter::ItemsCount};

const ARITHMETIC_SHADER: &str = r#"
main: fn () -> void {
	let first: f32 = 1.25;
	let second: f32 = 3.5;
	let product: f32 = first * second;
	let normalized: f32 = (product + second) / (first + 1.0);
	output.value = normalized * normalized - first;
}
"#;

const CALLS_SHADER: &str = r#"
add: fn (lhs: f32, rhs: f32) -> f32 {
	return lhs + rhs;
}

main: fn () -> void {
	output.value = add(2.0, 1.5);
	output.value = add(0.75, 0.5);
}
"#;

const LOOP_VECTORS_SHADER: &str = r#"
main: fn () -> void {
	let acc: vec3f = vec3f(0.0, 0.0, 0.0);
	let step: vec3f = vec3f(0.125, 0.25, 0.5);
	let dir: vec3f = vec3f(0.6, 0.8, 0.0);
	for (let i: u32 = 0; i < 64; i = i + 1) {
		acc = acc + step;
		let d: f32 = dot(acc, dir);
		when d > 10.0 {
			true => {
				acc = acc * 0.5;
			}
			false => {}
		}
	}
	output.value = dot(acc, dir);
}
"#;

const BRANCHING_CALLS_SHADER: &str = r#"
mix_step: fn (a: f32, b: f32, t: f32) -> f32 {
	when t > 0.5 {
		true => {
			return a * t + b * (1.0 - t);
		}
		false => {
			return b * t + a * (1.0 - t);
		}
	}
}

main: fn () -> void {
	let total: f32 = 0.0;
	for (let i: u32 = 0; i < 32; i = i + 1) {
		let t: f32 = f32(i) / 32.0;
		total = total + mix_step(1.5, 0.25, t);
	}
	output.value = total;
}
"#;

fn main() {
	divan::main();
}

/// Compiles one shader and creates the output storage that remains bound while Divan measures execution.
fn setup(script: &str) -> (ExecutableProgram, Buffer) {
	let builtins = besl::Builtins::new();
	let mut program = Program::new(&builtins);
	let float_type = program
		.get_child(program.root(), "f32")
		.expect("The standard BESL scope defines f32");
	let value_name = program.intern("value");
	let value = program.add(Node::member(value_name, float_type));
	let output_name = program.intern("output");
	program.add_to_root(Node::binding(
		output_name,
		BindingTypes::Buffer { members: vec![value] },
		0,
		true,
		true,
	));

	let program = compile_to_besl(script, program).expect("The benchmark shader must lex successfully");
	let executable = ExecutableProgram::compile(&program).expect("The benchmark shader must compile for the VM");
	let output = executable.buffer(ResourceSlot::new(0));
	(executable, output)
}

/// Measures repeated main-frame execution after compilation, descriptor binding, and frame storage setup.
fn benchmark(bencher: Bencher, script: &str) {
	let (executable, mut output) = setup(script);
	let mut descriptors = executable.bindings();
	descriptors.bind_buffer(ResourceSlot::new(0), &mut output);

	bencher.counter(ItemsCount::new(1_usize)).bench_local(|| {
		divan::black_box(&executable)
			.run_main(&mut descriptors)
			.expect("The benchmark shader must execute successfully");
	});
}

/// Measures arithmetic, comparison-independent VM instructions, and one output-buffer store.
#[divan::bench]
fn arithmetic(bencher: Bencher) {
	benchmark(bencher, ARITHMETIC_SHADER);
}

/// Measures nested VM frame creation and return-value propagation.
#[divan::bench]
fn nested_calls(bencher: Bencher) {
	benchmark(bencher, CALLS_SHADER);
}

/// Measures a loop with vector arithmetic, dot products, and conditional branches.
#[divan::bench]
fn loop_vectors(bencher: Bencher) {
	benchmark(bencher, LOOP_VECTORS_SHADER);
}

/// Measures repeated function calls with branches inside a loop.
#[divan::bench]
fn branching_calls(bencher: Bencher) {
	benchmark(bencher, BRANCHING_CALLS_SHADER);
}
