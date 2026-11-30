//! Executes the shared particle prepare kernel in the BESL VM and through the platform shader compiler.
//!
//! Resource management tests the kernels it generates from `.particles` assets.

use besl::vm::{ExecutableProgram, Value};

use crate::rendering::render_pass::simple_compute::compile_test_program;
use crate::rendering::shaders::shader_vm_test::{compile, run_at};

const CAPACITY: u32 = 4096;

fn prepare_program<'b>(builtins: &'b besl::Builtins) -> besl::Program<'b> {
	compile_test_program(builtins, include_str!("../../../assets/rendering/particles/prepare.besl"))
}

/// Runs the prepare pass for a frame that writes half 0 and returns the simulation's workgroup count and the reset
/// draw record.
fn prepare(previous_vertex_count: u32, spawn_total: u32, reset: bool) -> ([u32; 3], [u32; 4]) {
	let builtins = besl::Builtins::new();
	let linked = prepare_program(&builtins);
	let program: ExecutableProgram = compile(&linked);
	let mut frame = program.buffer("frame");
	for (field, value) in [
		("side", 0),
		("capacity", CAPACITY),
		("spawn_total", spawn_total),
		("reset", u32::from(reset)),
	] {
		frame.write(field, Value::U32(value)).expect("frame field");
	}
	let mut draws = program.buffer("draws");
	draws
		.write(4, Value::U32(previous_vertex_count))
		.expect("previous draw count");
	// Leftovers from an older frame that the pass must reset.
	draws.write(0, Value::U32(600)).expect("stale draw count");
	let mut dispatch = program.buffer("dispatch");

	let mut descriptors = program.bindings();
	descriptors.bind_buffer("frame", &mut frame);
	descriptors.bind_buffer("draws", &mut draws);
	descriptors.bind_buffer("dispatch", &mut dispatch);
	run_at(&program, &mut descriptors, [0, 0]);

	let group_count = dispatch.read_as::<[u32; 3]>("group_count").expect("group count");
	let record = std::array::from_fn(|index| draws.read_as::<u32>(index).expect("draw record"));
	(group_count, record)
}

/// Verifies the simulation covers last frame's particles plus this frame's spawns, and starts an empty draw.
#[test]
fn prepare_covers_live_and_new_particles() {
	// 100 live and 28 new particles fill exactly two workgroups of 64.
	assert_eq!(prepare(100 * 6, 28, false), ([2, 1, 1], [0, 1, 0, 0]));
}

/// Verifies spawns stop at the free capacity, and that a reset frame ignores the previous half.
#[test]
fn prepare_clamps_spawns_and_honors_reset() {
	assert_eq!(prepare((CAPACITY - 3) * 6, 1000, false).0, [CAPACITY / 64, 1, 1]);
	assert_eq!(prepare((CAPACITY - 3) * 6, 10, true).0, [1, 1, 1]);
}
