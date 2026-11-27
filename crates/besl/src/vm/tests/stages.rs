//! Tests of stage interfaces, push constants, and task and mesh outputs.

use super::*;

#[test]
fn executable_program_requires_bound_push_constant() {
	let builtins = crate::Builtins::new();
	let script = r#"
	main: fn () -> void {
		buff.value = push_constant.material_id;
	}
	"#;

	let mut program = buffer_root(&builtins, "buff", 0, &[("value", "f32")]);
	let float_type = program.get_child(program.root(), "f32").expect("Expected f32");
	let material_id_name = program.intern("material_id");
	let material_id = program.add(Node::member(material_id_name, float_type));
	program.add_to_root(Node::push_constant(vec![material_id]));

	let executable = compile_test_program(script, program);

	let slot = ResourceSlot::new(0);
	let mut buffer = executable.buffer(slot);

	let error = {
		let mut descriptors = executable.bindings();
		descriptors.bind_buffer(slot, &mut buffer);
		executable
			.run_main(&mut descriptors)
			.expect_err("Expected missing push constant error")
	};

	assert_eq!(error, VmError::MissingPushConstant);
}

#[test]
fn executable_program_reads_implicit_vertex_invocation_indices() {
	let builtins = crate::Builtins::new();
	let script = r#"
	out_vertex_index: output<u32, 0>;
	out_instance_index: output<u32, 1>;
	main: fn (input: StageInput) -> void {
		out_vertex_index = input.vertex_index;
		out_instance_index = input.instance_index;
	}
	"#;

	let executable = compile_test_program(script, crate::Program::new(&builtins));
	let mut descriptors = executable.bindings();
	descriptors.set_vertex_index(17);
	descriptors.set_instance_index(23);
	executable.run_main(&mut descriptors).expect("Expected execution to succeed");

	assert_eq!(descriptors.output(0), Some(Value::U32(17)));
	assert_eq!(descriptors.output(1), Some(Value::U32(23)));
}

#[test]
fn executable_program_rejects_writing_to_input_interfaces() {
	let builtins = crate::Builtins::new();
	let script = r#"
	main: fn () -> void {
		in_color = vec4f(1.0, 0.0, 0.0, 1.0);
	}
	"#;

	let mut program = Program::new(&builtins);
	let vec4f_type = program.get_child(program.root(), "vec4f").expect("Expected vec4f");
	let in_color_name = program.intern("in_color");
	program.add_to_root(Node::input(in_color_name, vec4f_type, 0));

	let program = compile_to_besl(script, program).expect("Expected lexed program");
	let error = ExecutableProgram::compile(&program).expect_err("Expected input write rejection");

	assert!(matches!(
		error,
		VmError::UnsupportedAssignmentTarget { .. } | VmError::UnsupportedExpression { .. }
	));
}

#[test]
fn executable_program_rejects_reading_from_output_interfaces() {
	let builtins = crate::Builtins::new();
	let script = r#"
	main: fn () -> void {
		let color: vec4f = out_color;
	}
	"#;

	let mut program = Program::new(&builtins);
	let vec4f_type = program.get_child(program.root(), "vec4f").expect("Expected vec4f");
	let out_color_name = program.intern("out_color");
	program.add_to_root(Node::output(out_color_name, vec4f_type, 0));

	let program = compile_to_besl(script, program).expect("Expected lexed program");
	let error = ExecutableProgram::compile(&program).expect_err("Expected output read rejection");

	assert!(matches!(error, VmError::UnsupportedExpression { .. }));
}

#[test]
fn executable_program_supports_vertex_to_fragment_interface_workflows() {
	let builtins = crate::Builtins::new();
	let vertex_script = r#"
	main: fn () -> void {
		out_color = in_color * 0.5;
	}
	"#;
	let fragment_script = r#"
	main: fn () -> void {
		out_color = in_color + vec4f(0.25, 0.0, 0.0, 0.0);
	}
	"#;

	let mut vertex_program = Program::new(&builtins);
	let vertex_vec4f = vertex_program
		.get_child(vertex_program.root(), "vec4f")
		.expect("Expected vec4f");
	let in_color_name = vertex_program.intern("in_color");
	vertex_program.add_to_root(Node::input(in_color_name, vertex_vec4f, 0));
	let out_color_name = vertex_program.intern("out_color");
	vertex_program.add_to_root(Node::output(out_color_name, vertex_vec4f, 0));

	let mut fragment_program = Program::new(&builtins);
	let fragment_vec4f = fragment_program
		.get_child(fragment_program.root(), "vec4f")
		.expect("Expected vec4f");
	let in_color_name = fragment_program.intern("in_color");
	fragment_program.add_to_root(Node::input(in_color_name, fragment_vec4f, 0));
	let out_color_name = fragment_program.intern("out_color");
	fragment_program.add_to_root(Node::output(out_color_name, fragment_vec4f, 0));

	let vertex_executable = compile_test_program(vertex_script, vertex_program);
	let fragment_executable = compile_test_program(fragment_script, fragment_program);

	let mut vertex = vertex_executable.bindings();
	vertex.set_input(0, Value::Vec4F([0.8, 0.4, 0.2, 1.0]));
	vertex_executable
		.run_main(&mut vertex)
		.expect("Expected vertex execution to succeed");

	// The fragment stage reads what the vertex stage wrote at the same location.
	let mut fragment = fragment_executable.bindings();
	fragment.set_input(0, vertex.output(0).expect("Expected vertex output"));
	fragment_executable
		.run_main(&mut fragment)
		.expect("Expected fragment execution to succeed");

	assert_eq!(fragment.output(0), Some(Value::Vec4F([0.65, 0.2, 0.1, 0.5])));
}

#[test]
fn mesh_intrinsics_capture_geometry_and_indexed_outputs() {
	let builtins = crate::Builtins::new();
	let script = r#"
	main: fn () -> void {
		set_mesh_output_counts(1, 1);
		set_mesh_vertex_position(0, vec4f(1.0, 2.0, 3.0, 1.0));
		set_mesh_triangle(0, vec3u(0, 0, 0));
		set_mesh_primitive_render_target_array_index(0, 3);
		out_index[0] = 17;
	}
	"#;
	let mut program = Program::new(&builtins);
	let u32_type = program.get_child(program.root(), "u32").expect("Expected u32");
	let out_index_name = program.intern("out_index");
	program.add_to_root(Node::output_array(
		out_index_name,
		u32_type,
		0,
		std::num::NonZeroUsize::new(1),
		false,
	));
	let executable = compile_test_program(script, program);
	let mut mesh_outputs = MeshOutputs::new();
	let mut descriptors = executable.bindings();
	descriptors.bind_mesh_outputs(&mut mesh_outputs);
	executable
		.run_main(&mut descriptors)
		.expect("Expected mesh capture execution");
	let out_index = descriptors.output_element(0, 0);

	assert_eq!(mesh_outputs.vertex_count(), 1);
	assert_eq!(mesh_outputs.primitive_count(), 1);
	assert_eq!(mesh_outputs.vertex_position(0), Some([1.0, 2.0, 3.0, 1.0]));
	assert_eq!(mesh_outputs.triangle(0), Some([0, 0, 0]));
	assert_eq!(mesh_outputs.render_target_array_index(0), Some(3));
	assert_eq!(out_index, Some(Value::U32(17)));
}

#[test]
fn authored_mesh_shader_reads_bound_task_payload_elements() {
	let builtins = crate::Builtins::new();
	let executable = compile_test_program(
		r#"
		Result: struct {
			meshlet_index: u32,
		}
		result: descriptor<{ type: Result, binding: 0, access: read_write }>;
		visible_meshlets: task_payload<u32, 32>;

		main: fn () -> void {
			result.meshlet_index = visible_meshlets[threadgroup_position()];
		}
		"#,
		crate::Program::new(&builtins),
	);
	let mut result = executable.buffer(ResourceSlot::new(0));
	let mut descriptors = executable.bindings();
	descriptors.bind_buffer(ResourceSlot::new(0), &mut result);
	descriptors.bind_task_payload("visible_meshlets", [Value::U32(5)]);
	executable
		.run_main(&mut descriptors)
		.expect("Expected the authored mesh shader to read its bound task payload");

	assert_eq!(
		result.read("meshlet_index").expect("Expected captured meshlet index"),
		Value::U32(5)
	);
}

#[test]
fn task_stage_intrinsics_capture_payload_and_mesh_output_count() {
	let builtins = crate::Builtins::new();
	let executable = compile_test_program(
		r#"
		visible_meshlets: task_payload<u32, 4>;
		visible_count: workgroup<atomicu32>;

		main: fn () -> void {
			if (thread_idx() == 0) {
				atomic_store(visible_count, 0);
			}
			workgroup_barrier();
			let payload_index: u32 = atomic_add(visible_count, 1);
			visible_meshlets[payload_index] = thread_position();
			workgroup_barrier();
			if (thread_idx() == 0) {
				set_task_mesh_output_count(atomic_load(visible_count));
			}
		}
		"#,
		crate::Program::new(&builtins),
	);
	let mut outputs = TaskOutputs::new();
	let lanes = [
		Lane {
			thread_position: 7,
			..Lane::default()
		},
		Lane {
			thread_idx: 1,
			thread_position: 8,
			..Lane::default()
		},
		Lane {
			thread_idx: 2,
			thread_position: 9,
			..Lane::default()
		},
	];
	let mut descriptors = executable.bindings();
	descriptors.bind_task_outputs(&mut outputs);
	executable
		.run_workgroup(&mut descriptors, &ExecutionConfig::default(), &lanes)
		.expect("Task workgroup execution failed. The most likely cause is broken barrier or shared-atomic scheduling.");

	assert_eq!(outputs.mesh_output_count(), Some(3));
	assert_eq!(outputs.payload_value("visible_meshlets", 0), Some(&Value::U32(7)));
	assert_eq!(outputs.payload_value("visible_meshlets", 1), Some(&Value::U32(8)));
	assert_eq!(outputs.payload_value("visible_meshlets", 2), Some(&Value::U32(9)));
}

#[test]
fn task_workgroup_reuse_clears_stale_payload_values() {
	let builtins = crate::Builtins::new();
	let executable = compile_test_program(
		r#"
		visible_meshlets: task_payload<u32, 4>;
		visible_count: workgroup<atomicu32>;

		main: fn () -> void {
			if (thread_idx() == 0) {
				atomic_store(visible_count, 0);
			}
			workgroup_barrier();
			if (thread_position() == 7) {
				let payload_index: u32 = atomic_add(visible_count, 1);
				visible_meshlets[payload_index] = thread_position();
			}
			workgroup_barrier();
			if (thread_idx() == 0) {
				set_task_mesh_output_count(atomic_load(visible_count));
			}
		}
		"#,
		crate::Program::new(&builtins),
	);
	let mut outputs = TaskOutputs::new();

	for (position, expected_count) in [(7, 1), (8, 0)] {
		let lane = Lane {
			thread_position: position,
			..Lane::default()
		};
		let mut descriptors = executable.bindings();
		descriptors.bind_task_outputs(&mut outputs);
		executable
			.run_workgroup(&mut descriptors, &ExecutionConfig::default(), &[lane])
			.expect("Task capture reuse failed. The most likely cause is stale workgroup or task-output state.");

		assert_eq!(outputs.mesh_output_count(), Some(expected_count));
	}

	assert_eq!(outputs.payload_value("visible_meshlets", 0), None);
}

#[test]
fn task_mesh_output_counts_respect_execution_limits() {
	let builtins = crate::Builtins::new();
	let executable = compile_test_program(
		r#"
		main: fn () -> void {
			set_task_mesh_output_count(2);
		}
		"#,
		crate::Program::new(&builtins),
	);
	let mut outputs = TaskOutputs::new();
	let config = ExecutionConfig {
		max_task_mesh_output_count: 1,
		..ExecutionConfig::default()
	};
	let error = {
		let mut descriptors = executable.bindings();
		descriptors.bind_task_outputs(&mut outputs);
		executable
			.run_workgroup(&mut descriptors, &config, &[Lane::default()])
			.expect_err("Task output limit was ignored. The most likely cause is missing task-count validation.")
	};

	assert_eq!(error, VmError::TaskMeshOutputCountLimitExceeded { requested: 2, limit: 1 });
}

#[test]
fn task_workgroup_rejects_barrier_divergence() {
	let builtins = crate::Builtins::new();
	let executable = compile_test_program(
		r#"
		main: fn () -> void {
			if (thread_idx() == 1) {
				workgroup_barrier();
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
		.expect_err("Barrier divergence was accepted. The most likely cause is a broken task rendezvous check.");

	assert!(matches!(
		error,
		VmError::DivergentWorkgroupBarrier {
			lane: 0,
			found_instruction: None,
			..
		}
	));
}

#[test]
fn task_workgroup_rejects_different_static_barriers_in_one_phase() {
	let builtins = crate::Builtins::new();
	let executable = compile_test_program(
		r#"
		main: fn () -> void {
			if (thread_idx() == 0) {
				workgroup_barrier();
			}
			if (thread_idx() == 1) {
				workgroup_barrier();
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
		.expect_err("Static barrier divergence was accepted. The most likely cause is a broken rendezvous phase check.");

	assert!(matches!(
		error,
		VmError::DivergentWorkgroupBarrier {
			lane: 1,
			found_instruction: Some(_),
			..
		}
	));
}

#[test]
fn task_workgroup_reuse_clears_shared_storage() {
	let builtins = crate::Builtins::new();
	let executable = compile_test_program(
		r#"
		shared_count: workgroup<atomicu32>;

		main: fn () -> void {
			if (thread_position() == 0) {
				atomic_store(shared_count, 1);
			}
			set_task_mesh_output_count(atomic_load(shared_count));
		}
		"#,
		crate::Program::new(&builtins),
	);
	let mut outputs = TaskOutputs::new();
	let mut descriptors = executable.bindings();
	descriptors.bind_task_outputs(&mut outputs);
	executable
		.run_workgroup(
			&mut descriptors,
			&ExecutionConfig::default(),
			&[Lane {
				thread_position: 0,
				..Lane::default()
			}],
		)
		.expect("Initial workgroup execution failed. The most likely cause is broken workgroup storage initialization.");

	assert_eq!(outputs.mesh_output_count(), Some(1));

	let error = {
		let mut descriptors = executable.bindings();
		descriptors.bind_task_outputs(&mut outputs);
		executable
			.run_workgroup(
				&mut descriptors,
				&ExecutionConfig::default(),
				&[Lane {
					thread_position: 1,
					..Lane::default()
				}],
			)
			.expect_err(
				"Stale workgroup storage was visible. The most likely cause is that scheduler reuse did not clear shared values.",
			)
	};

	assert_eq!(
		error,
		VmError::UninitializedWorkgroupValue {
			name: "shared_count".to_string()
		}
	);
}

#[test]
fn task_payload_writes_respect_the_declared_count() {
	let builtins = crate::Builtins::new();
	let executable = compile_test_program(
		r#"
		visible_meshlets: task_payload<u32, 4>;

		main: fn () -> void {
			visible_meshlets[4] = 9;
		}
		"#,
		crate::Program::new(&builtins),
	);
	let mut outputs = TaskOutputs::new();
	let error = {
		let mut descriptors = executable.bindings();
		descriptors.bind_task_outputs(&mut outputs);
		executable.run_main(&mut descriptors).expect_err(
			"Out-of-bounds task payload write was accepted. The most likely cause is missing payload declaration bounds checking.",
		)
	};

	assert_eq!(
		error,
		VmError::TaskPayloadOutputIndexOutOfBounds {
			name: "visible_meshlets".to_string(),
			index: 4,
			count: 4,
		}
	);
}

#[test]
fn a_task_shader_reads_back_the_payload_elements_it_wrote() {
	let builtins = crate::Builtins::new();
	let executable = compile_test_program(
		r#"
		visible_meshlets: task_payload<u32, 4>;

		main: fn () -> void {
			visible_meshlets[0] = 5;
			visible_meshlets[1] = visible_meshlets[0] | 16;
		}
		"#,
		crate::Program::new(&builtins),
	);
	let mut outputs = TaskOutputs::new();
	let mut descriptors = executable.bindings();
	descriptors.bind_task_outputs(&mut outputs);
	executable
		.run_main(&mut descriptors)
		.expect("a task shader should read the payload element it wrote");

	assert_eq!(outputs.payload_value("visible_meshlets", 1), Some(&Value::U32(21)));
}

#[test]
fn mesh_output_counts_clear_reused_capture_ranges() {
	let mut outputs = MeshOutputs::new();
	outputs.set_counts(2, 2, 2, 2, false).expect("Expected bounded mesh outputs");
	outputs.write_vertex_position(0, [1.0, 2.0, 3.0, 1.0]).unwrap();
	outputs.write_triangle(0, [4, 5, 6]).unwrap();
	outputs.write_render_target_array_index(0, 3).unwrap();

	outputs.set_counts(2, 2, 2, 2, true).expect("Expected capture reuse");

	for index in 0..2 {
		assert_eq!(outputs.vertex_position(index), Some([0.0; 4]));
		assert_eq!(outputs.triangle(index), Some([0; 3]));
		assert_eq!(outputs.render_target_array_index(index), Some(0));
	}
}

#[test]
fn mesh_output_counts_respect_execution_limits_before_resizing() {
	let builtins = crate::Builtins::new();
	let executable = compile_test_program(
		r#"
		main: fn () -> void {
			set_mesh_output_counts(2, 3);
		}
		"#,
		crate::Program::new(&builtins),
	);
	let mut outputs = MeshOutputs::new();
	outputs.set_counts(1, 1, 1, 1, false).expect("Expected initial capture");
	outputs.write_vertex_position(0, [1.0, 2.0, 3.0, 1.0]).unwrap();
	outputs.write_triangle(0, [7, 8, 9]).unwrap();
	let config = ExecutionConfig {
		max_mesh_vertex_count: 1,
		max_mesh_primitive_count: 3,
		..ExecutionConfig::default()
	};

	let error = {
		let mut descriptors = executable.bindings();
		descriptors.bind_mesh_outputs(&mut outputs);
		executable
			.run_lane(&mut descriptors, &config, Lane::default())
			.expect_err("Shader-controlled mesh counts must be bounded")
	};

	assert_eq!(
		error,
		VmError::MeshOutputCountLimitExceeded {
			kind: "vertex",
			requested: 2,
			limit: 1,
		}
	);
	assert_eq!(outputs.vertex_count(), 1);
	assert_eq!(outputs.primitive_count(), 1);
	assert_eq!(outputs.vertex_position(0), Some([1.0, 2.0, 3.0, 1.0]));
	assert_eq!(outputs.triangle(0), Some([7, 8, 9]));

	let primitive_config = ExecutionConfig {
		max_mesh_vertex_count: 2,
		max_mesh_primitive_count: 2,
		..ExecutionConfig::default()
	};
	let primitive_error = {
		let mut descriptors = executable.bindings();
		descriptors.bind_mesh_outputs(&mut outputs);
		executable
			.run_lane(&mut descriptors, &primitive_config, Lane::default())
			.expect_err("Primitive counts must use their independent limit")
	};

	assert_eq!(
		primitive_error,
		VmError::MeshOutputCountLimitExceeded {
			kind: "primitive",
			requested: 3,
			limit: 2,
		}
	);
}
