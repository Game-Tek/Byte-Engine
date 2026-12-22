//! Tests of stage interfaces, push constants, and task and mesh outputs.

use super::*;

fn quad_lanes() -> [Lane; 4] {
	[0u32, 1, 2, 3].map(|i| Lane { thread_id: [i & 1, i >> 1], thread_idx: i, ..Lane::default() })
}

#[test]
fn executable_program_requires_bound_push_constant() {
	let builtins = Builtins::new();
	let mut program = buffer_root(&builtins, "buff", 0, &[("value", "f32")]);
	let float_type = program.get_child(program.root(), "f32").unwrap();
	let member_name = program.intern("material_id");
	let member = program.add(Node::member(member_name, float_type));
	program.add_to_root(Node::push_constant(vec![member]));

	let executable = compile_test_program("main: fn () -> void { buff.value = push_constant.material_id; }", program);
	let slot = ResourceSlot::new(0);
	let mut buffer = executable.buffer(slot);
	let mut descriptors = executable.bindings();
	descriptors.bind_buffer(slot, &mut buffer);
	assert_eq!(executable.run_main(&mut descriptors).unwrap_err(), VmError::MissingPushConstant);
}

#[test]
fn executable_program_reads_implicit_vertex_invocation_indices() {
	let executable = compile_source(
		r#"
		out_vertex_index: output<u32, 0>;
		out_instance_index: output<u32, 1>;
		main: fn (input: StageInput) -> void {
			out_vertex_index = input.vertex_index;
			out_instance_index = input.instance_index;
		}"#,
	);
	let mut descriptors = executable.bindings();
	descriptors.set_vertex_index(17);
	descriptors.set_instance_index(23);
	executable.run_main(&mut descriptors).unwrap();
	assert_eq!(descriptors.output(0), Some(Value::U32(17)));
	assert_eq!(descriptors.output(1), Some(Value::U32(23)));
}

#[test]
fn stage_interfaces_enforce_direction_and_transfer_between_stages() {
	assert!(matches!(
		compile_result("in_color: input<vec4f, 0>; main: fn () -> void { in_color = vec4f(1.0, 0.0, 0.0, 1.0); }"),
		Err(VmError::UnsupportedAssignmentTarget { .. } | VmError::UnsupportedExpression { .. })
	));
	assert!(matches!(
		compile_result("out_color: output<vec4f, 0>; main: fn () -> void { let color: vec4f = out_color; }"),
		Err(VmError::UnsupportedExpression { .. })
	));

	let vertex_exe = compile_source(
		"in_color: input<vec4f, 0>; out_color: output<vec4f, 0>; main: fn () -> void { out_color = in_color * 0.5; }",
	);
	let fragment_exe = compile_source(
		"in_color: input<vec4f, 0>; out_color: output<vec4f, 0>; main: fn () -> void { out_color = in_color + vec4f(0.25, 0.0, 0.0, 0.0); }",
	);
	let mut vertex = vertex_exe.bindings();
	vertex.set_input(0, Value::Vec4F([0.8, 0.4, 0.2, 1.0]));
	vertex_exe.run_main(&mut vertex).unwrap();

	let mut fragment = fragment_exe.bindings();
	fragment.set_input(0, vertex.output(0).unwrap());
	fragment_exe.run_main(&mut fragment).unwrap();
	assert_eq!(fragment.output(0), Some(Value::Vec4F([0.65, 0.2, 0.1, 0.5])));
}

#[test]
fn mesh_intrinsics_capture_geometry_and_indexed_outputs() {
	let builtins = Builtins::new();
	let mut program = Program::new(&builtins);
	let u32_type = program.get_child(program.root(), "u32").unwrap();
	let out_name = program.intern("out_index");
	program.add_to_root(Node::output_array(out_name, u32_type, 0, std::num::NonZeroUsize::new(1), false));
	let executable = compile_test_program(
		r#"main: fn () -> void {
			set_mesh_output_counts(1, 1);
			set_mesh_vertex_position(0, vec4f(1.0, 2.0, 3.0, 1.0));
			set_mesh_triangle(0, vec3u(0, 0, 0));
			set_mesh_primitive_render_target_array_index(0, 3);
			out_index[0] = 17;
		}"#,
		program,
	);
	let mut mesh_outputs = MeshOutputs::new();
	let mut descriptors = executable.bindings();
	descriptors.bind_mesh_outputs(&mut mesh_outputs);
	executable.run_main(&mut descriptors).unwrap();

	assert_eq!(descriptors.output_element(0, 0), Some(Value::U32(17)));
	assert_eq!((mesh_outputs.vertex_count(), mesh_outputs.primitive_count()), (1, 1));
	assert_eq!(mesh_outputs.vertex_position(0), Some([1.0, 2.0, 3.0, 1.0]));
	assert_eq!(mesh_outputs.triangle(0), Some([0, 0, 0]));
	assert_eq!(mesh_outputs.render_target_array_index(0), Some(3));
}

#[test]
fn authored_mesh_shader_reads_bound_task_payload_elements() {
	let executable = compile_source(
		r#"
		Result: struct { meshlet_index: u32 }
		result: descriptor<{ type: Result, binding: 0, access: read_write }>;
		visible_meshlets: task_payload<u32, 32>;
		main: fn () -> void { result.meshlet_index = visible_meshlets[threadgroup_position()]; }"#,
	);
	let mut result = executable.buffer(ResourceSlot::new(0));
	let mut descriptors = executable.bindings();
	descriptors.bind_buffer(ResourceSlot::new(0), &mut result);
	descriptors.bind_task_payload("visible_meshlets", [Value::U32(5)]);
	executable.run_main(&mut descriptors).unwrap();
	assert_eq!(result.read("meshlet_index"), Ok(Value::U32(5)));
}

#[test]
fn task_stage_intrinsics_capture_payload_and_mesh_output_count() {
	let executable = compile_source(
		r#"
		visible_meshlets: task_payload<u32, 4>;
		visible_count: workgroup<atomicu32>;
		main: fn () -> void {
			when thread_idx() == 0 { true => { atomic_store(visible_count, 0); } false => {} }
			workgroup_barrier();
			when thread_position() < 10 {
				true => { let payload_index: u32 = atomic_add(visible_count, 1); visible_meshlets[payload_index] = thread_position(); }
				false => {}
			}
			workgroup_barrier();
			when thread_idx() == 0 { true => { set_task_mesh_output_count(atomic_load(visible_count)); } false => {} }
		}"#,
	);
	let mut outputs = TaskOutputs::new();
	let lanes: Vec<_> = [7, 8, 9]
		.into_iter()
		.enumerate()
		.map(|(i, pos)| Lane { thread_idx: i as u32, thread_position: pos, ..Lane::default() })
		.collect();
	let mut descriptors = executable.bindings();
	descriptors.bind_task_outputs(&mut outputs);
	executable.run_workgroup(&mut descriptors, &ExecutionConfig::default(), &lanes).unwrap();

	assert_eq!(outputs.mesh_output_count(), Some(3));
	for (i, v) in [7, 8, 9].into_iter().enumerate() {
		assert_eq!(outputs.payload_value("visible_meshlets", i), Some(&Value::U32(v)));
	}

	let mut descriptors = executable.bindings();
	descriptors.bind_task_outputs(&mut outputs);
	executable
		.run_workgroup(&mut descriptors, &ExecutionConfig::default(), &[Lane { thread_position: 10, ..Lane::default() }])
		.unwrap();
	assert_eq!(outputs.mesh_output_count(), Some(0));
	assert_eq!(outputs.payload_value("visible_meshlets", 0), None);
}

#[test]
fn task_mesh_output_counts_respect_execution_limits() {
	let executable = compile_source("main: fn () -> void { set_task_mesh_output_count(2); }");
	let mut outputs = TaskOutputs::new();
	let config = ExecutionConfig { max_task_mesh_output_count: 1, ..ExecutionConfig::default() };
	let mut descriptors = executable.bindings();
	descriptors.bind_task_outputs(&mut outputs);
	let error = executable.run_workgroup(&mut descriptors, &config, &[Lane::default()]).unwrap_err();
	assert_eq!(error, VmError::TaskMeshOutputCountLimitExceeded { requested: 2, limit: 1 });
}

#[test]
fn task_workgroup_rejects_barrier_divergence() {
	let lanes = indexed_lanes(2);
	for (script, expected_lane, expect_some) in [
		("main: fn () -> void { when thread_idx() == 1 { true => { workgroup_barrier(); } false => {} } }", 0, false),
		("main: fn () -> void { when thread_idx() == 0 { true => { workgroup_barrier(); } false => {} } when thread_idx() == 1 { true => { workgroup_barrier(); } false => {} } }", 1, true),
	] {
		let executable = compile_source(script);
		let mut descriptors = executable.bindings();
		let error = executable.run_workgroup(&mut descriptors, &ExecutionConfig::default(), &lanes).unwrap_err();
		assert!(
			matches!(error, VmError::DivergentWorkgroupBarrier { lane, found_instruction, .. } if lane == expected_lane && found_instruction.is_some() == expect_some),
			"{script}: {error:?}"
		);
	}
}

#[test]
fn task_workgroup_reuse_clears_shared_storage() {
	let executable = compile_source(
		r#"
		shared_count: workgroup<atomicu32>;
		main: fn () -> void {
			when thread_position() == 0 { true => { atomic_store(shared_count, 1); } false => {} }
			set_task_mesh_output_count(atomic_load(shared_count));
		}"#,
	);
	let mut outputs = TaskOutputs::new();
	let mut descriptors = executable.bindings();
	descriptors.bind_task_outputs(&mut outputs);
	executable
		.run_workgroup(&mut descriptors, &ExecutionConfig::default(), &[Lane { thread_position: 0, ..Lane::default() }])
		.unwrap();
	assert_eq!(outputs.mesh_output_count(), Some(1));

	let mut descriptors = executable.bindings();
	descriptors.bind_task_outputs(&mut outputs);
	let error = executable
		.run_workgroup(&mut descriptors, &ExecutionConfig::default(), &[Lane { thread_position: 1, ..Lane::default() }])
		.unwrap_err();
	assert_eq!(error, VmError::UninitializedWorkgroupValue { name: "shared_count".to_string() });
}

#[test]
fn task_payload_writes_respect_the_declared_count() {
	let executable = compile_source("visible_meshlets: task_payload<u32, 4>; main: fn () -> void { visible_meshlets[4] = 9; }");
	let mut outputs = TaskOutputs::new();
	let mut descriptors = executable.bindings();
	descriptors.bind_task_outputs(&mut outputs);
	assert_eq!(
		executable.run_main(&mut descriptors).unwrap_err(),
		VmError::TaskPayloadOutputIndexOutOfBounds { name: "visible_meshlets".to_string(), index: 4, count: 4 }
	);
}

#[test]
fn a_task_shader_reads_back_the_payload_elements_it_wrote() {
	let executable = compile_source(
		"visible_meshlets: task_payload<u32, 4>; main: fn () -> void { visible_meshlets[0] = 5; visible_meshlets[1] = visible_meshlets[0] | 16; }",
	);
	let mut outputs = TaskOutputs::new();
	let mut descriptors = executable.bindings();
	descriptors.bind_task_outputs(&mut outputs);
	executable.run_main(&mut descriptors).unwrap();
	assert_eq!(outputs.payload_value("visible_meshlets", 1), Some(&Value::U32(21)));
}

#[test]
fn mesh_output_counts_respect_execution_limits_before_resizing() {
	let executable = compile_source("main: fn () -> void { set_mesh_output_counts(2, 3); }");
	let mut outputs = MeshOutputs::new();
	outputs.set_counts(1, 1, 1, 1, false).unwrap();
	outputs.write_vertex_position(0, [1.0, 2.0, 3.0, 1.0]).unwrap();
	outputs.write_triangle(0, [7, 8, 9]).unwrap();

	let run_with = |outputs: &mut MeshOutputs, max_v, max_p| {
		let mut descriptors = executable.bindings();
		descriptors.bind_mesh_outputs(outputs);
		let config = ExecutionConfig { max_mesh_vertex_count: max_v, max_mesh_primitive_count: max_p, ..ExecutionConfig::default() };
		executable.run_lane(&mut descriptors, &config, Lane::default()).unwrap_err()
	};
	assert_eq!(
		run_with(&mut outputs, 1, 3),
		VmError::MeshOutputCountLimitExceeded { kind: "vertex", requested: 2, limit: 1 }
	);
	assert_eq!((outputs.vertex_count(), outputs.primitive_count()), (1, 1));
	assert_eq!(outputs.vertex_position(0), Some([1.0, 2.0, 3.0, 1.0]));
	assert_eq!(outputs.triangle(0), Some([7, 8, 9]));
	assert_eq!(
		run_with(&mut outputs, 2, 2),
		VmError::MeshOutputCountLimitExceeded { kind: "primitive", requested: 3, limit: 2 }
	);
}

#[test]
fn screen_derivatives_compute_fine_2x2_quad_differences() {
	let executable = compile_source(
		r#"
		Result: struct { dx: vec3f, dy: vec3f, fw: vec3f, bilinear_dx: f32, bilinear_dy: f32, bilinear_fw: f32 }
		results: descriptor<{ type: Result[], binding: 0, access: read_write }>;
		helper_dx: fn (v: vec3f) -> vec3f { return dfdx(v); }
		main: fn (input: StageInput) -> void {
			let x: f32 = f32(input.thread_id.x);
			let y: f32 = f32(input.thread_id.y);
			let linear: vec3f = vec3f(2.0 * x + 3.0 * y, 5.0 * x - y, 7.0);
			let bilinear: f32 = x * y;
			let idx: u32 = input.thread_idx;
			results[idx].dx = helper_dx(linear);
			results[idx].dy = dfdy(linear);
			results[idx].fw = fwidth(linear);
			results[idx].bilinear_dx = dfdx(bilinear);
			results[idx].bilinear_dy = dfdy(bilinear);
			results[idx].bilinear_fw = fwidth(bilinear);
		}"#,
	);
	let slot = ResourceSlot::new(0);
	let mut buffer = executable.array_buffer(slot, 4);
	{
		let mut descriptors = executable.bindings();
		descriptors.bind_buffer(slot, &mut buffer);
		executable.run_workgroup(&mut descriptors, &ExecutionConfig::default(), &quad_lanes()).unwrap();
	}
	for (idx, (bdx, bdy, bfw)) in [(0.0, 0.0, 0.0), (0.0, 1.0, 1.0), (1.0, 0.0, 1.0), (1.0, 1.0, 2.0)].into_iter().enumerate() {
		assert_eq!(buffer.read(Place::from(idx).member("dx")), Ok(Value::Vec3F([2.0, 5.0, 0.0])));
		assert_eq!(buffer.read(Place::from(idx).member("dy")), Ok(Value::Vec3F([3.0, -1.0, 0.0])));
		assert_eq!(buffer.read(Place::from(idx).member("fw")), Ok(Value::Vec3F([5.0, 6.0, 0.0])));
		assert_eq!(buffer.read(Place::from(idx).member("bilinear_dx")), Ok(Value::F32(bdx)));
		assert_eq!(buffer.read(Place::from(idx).member("bilinear_dy")), Ok(Value::F32(bdy)));
		assert_eq!(buffer.read(Place::from(idx).member("bilinear_fw")), Ok(Value::F32(bfw)));
	}

	let mut single = executable.array_buffer(slot, 1);
	run_with_buffer(&executable, slot, &mut single);
	for member in ["dx", "dy", "fw"] {
		assert_eq!(single.read(Place::from(0).member(member)), Ok(Value::Vec3F([0.0, 0.0, 0.0])));
	}
}

#[test]
fn divergent_screen_derivative_fails_in_workgroup() {
	let executable = compile_source(
		r#"
		out_values: descriptor<{ type: f32[], binding: 0, access: read_write }>;
		main: fn (input: StageInput) -> void {
			when input.thread_idx == 0 { true => { return; } false => {} }
			out_values[input.thread_idx] = dfdx(f32(input.thread_id.x));
		}"#,
	);
	let slot = ResourceSlot::new(0);
	let mut buffer = executable.array_buffer(slot, 4);
	let mut descriptors = executable.bindings();
	descriptors.bind_buffer(slot, &mut buffer);
	let error = executable.run_workgroup(&mut descriptors, &ExecutionConfig::default(), &quad_lanes()).unwrap_err();
	assert!(matches!(error, VmError::DivergentScreenDerivative { lane: 0, .. }));
}

#[test]
fn a_descriptor_name_two_layers_share_means_the_one_in_the_later_set() {
	const READS: &str = "Reads: layer { values: descriptor<{ type: f32[], binding: 0, access: read }>; }";
	const WRITES: &str = "Writes: layer { values: descriptor<{ type: f32[], binding: 0, access: write }>; }";
	const MAIN: &str = "main: fn (reads: Reads, writes: Writes) -> void { writes.values[0] = reads.values[0] + 1.0; }";

	for layers in [[READS, WRITES], [WRITES, READS]] {
		let executable = compile_source(&format!("{}\n{}\n{MAIN}", layers[0], layers[1]));
		let read_slot = ResourceSlot::in_set(0, 0);
		let mut read = executable.array_buffer(read_slot, 1);
		read.write(0, Value::F32(2.0)).unwrap();
		let mut written = executable.array_buffer("values", 1);

		let mut descriptors = executable.bindings();
		descriptors.bind_buffer(read_slot, &mut read);
		descriptors.bind_buffer("values", &mut written);
		executable.run_main(&mut descriptors).unwrap();
		assert_eq!(written.read(0), Ok(Value::F32(3.0)));
	}
}
